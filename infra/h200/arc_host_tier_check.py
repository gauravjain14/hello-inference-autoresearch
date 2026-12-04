"""Host-DRAM prefix tier check (lead, 2026-12-02): the bytes and the numerics of a host restore.

* ChecksumStorage wraps the engine's CacheStorage (MemoryCacheStorage). While armed, every stored region is hashed on
  the device side when its store completes (the engine still holds the source pages then) and every loaded region is
  hashed on the device after its load completes, before the engine sees the load finish. A restore is byte-exact
  when each loaded region's hash equals the hash of the region it was stored from. Disarmed, it passes through.
* corrupt_next_store=True flips one byte of the next stored history payload in host memory after its store completes
  (the negative control): the following restore must report a mismatch.
* compare_paths(): logprob agreement of two greedy generations from the same prompt on the positions where both
  contexts are still identical (up to and including the first differing token). Our engine is not bit-deterministic
  across repeats under ADP4 on long prompts, so restore-vs-fresh is judged against a measured fresh-vs-fresh floor.
"""
from __future__ import annotations

import hashlib
import threading
from concurrent.futures import Future


def _digest(region) -> str:
    return hashlib.sha256(region.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class ChecksumStorage:
    def __init__(self, inner):
        self.inner = inner
        self.armed = False
        self.corrupt_next_store = False
        self._lock = threading.Lock()
        self.source: dict[tuple[bytes, str], str] = {}   # (key, region name) -> device hash at store
        self.stats = {"stored_regions": 0, "host_mismatch": 0, "loaded_regions": 0, "verified": 0, "mismatch": 0,
                      "unverified": 0, "corrupted": 0, "errors": []}

    def reset(self) -> None:
        with self._lock:
            self.source.clear()
            for key in self.stats:
                self.stats[key] = [] if key == "errors" else 0

    # CacheStorage protocol -------------------------------------------------------------------------------------
    def lookup(self, keys):
        return self.inner.lookup(keys)

    def store(self, keys, buffers):
        if not self.armed:
            return self.inner.store(keys, buffers)
        fresh = [k for k in keys if k not in getattr(self.inner, "objects", {})]  # before the write can publish
        inner = self.inner.store(keys, buffers)
        return self._chain(inner, lambda ok: self._after_store(ok, keys, buffers, set(fresh)))

    def load(self, keys, buffers):
        inner = self.inner.load(keys, buffers)
        if not self.armed:
            return inner
        return self._chain(inner, lambda ok: self._after_load(ok, keys, buffers))

    def __getattr__(self, name):  # close() and anything else the owner calls on the real storage
        return getattr(self.inner, name)

    # -----------------------------------------------------------------------------------------------------------
    def _chain(self, inner: Future, check) -> Future:
        outer: Future = Future()

        def done(future):
            try:
                value = future.result()
            except BaseException as error:  # noqa: BLE001 - forwarded unchanged
                outer.set_exception(error)
                return
            try:
                check(value)
            except BaseException as error:  # noqa: BLE001 - the check never changes the transfer's outcome
                with self._lock:
                    self.stats["errors"].append(f"{type(error).__name__}: {error}")
            outer.set_result(value)

        inner.add_done_callback(done)
        return outer

    def _payload(self, key, name):
        """The host bytes MemoryCacheStorage holds for (key, region name), or None."""
        entry = getattr(self.inner, "objects", {}).get(key)
        pool = getattr(self.inner, "pool", None)
        if entry is None or pool is None or name not in entry[0]:
            return None
        offset, size = entry[0][name]
        return pool[offset: offset + size]

    def _after_store(self, ok, keys, buffers, fresh) -> None:
        if not ok:
            return
        for key, regions in zip(keys, buffers):
            if key not in fresh:
                continue  # already stored earlier: this call copied nothing
            for name, region in regions.items():
                device = _digest(region)
                host = self._payload(key, name)
                with self._lock:
                    self.source[key, name] = device
                    self.stats["stored_regions"] += 1
                    if host is not None and _digest(host) != device:
                        self.stats["host_mismatch"] += 1
                    # Negative control: one byte of the first history payload (key suffix b"h": every restore of
                    # this prefix loads it; tail/state objects are per checkpoint and may never be read back).
                    if self.corrupt_next_store and key.endswith(b"h") and host is not None and host.numel():
                        host[0] ^= 0xFF
                        self.corrupt_next_store = False
                        self.stats["corrupted"] += 1

    def _after_load(self, ok, keys, buffers) -> None:
        if not ok:
            return
        for key, regions in zip(keys, buffers):
            for name, region in regions.items():
                got = _digest(region)
                with self._lock:
                    self.stats["loaded_regions"] += 1
                    want = self.source.get((key, name))
                    if want is None:
                        self.stats["unverified"] += 1
                    elif want == got:
                        self.stats["verified"] += 1
                    else:
                        self.stats["mismatch"] += 1


def compare_paths(a: list, b: list) -> dict:
    """a, b: greedy events [(token, logprob, top[[token, logprob], ...]), ...] from the same prompt. Compares the
    top-k logprobs of tokens present in both lists at positions 0..d, where d is the first position whose chosen
    tokens differ (its context is still shared), or the shorter length. Returns per-position max |dlogprob|."""
    n = min(len(a), len(b))
    d = next((i for i in range(n) if a[i][0] != b[i][0]), n - 1)
    diffs = []
    for i in range(d + 1):
        ta = {int(t): float(lp) for t, lp in (a[i][2] or [])}
        tb = {int(t): float(lp) for t, lp in (b[i][2] or [])}
        shared = ta.keys() & tb.keys()
        if a[i][1] is not None and b[i][1] is not None and a[i][0] == b[i][0]:
            shared_chosen = [abs(float(a[i][1]) - float(b[i][1]))]
        else:
            shared_chosen = []
        values = [abs(ta[t] - tb[t]) for t in shared] + shared_chosen
        if values:
            diffs.append(max(values))
    return {"positions": len(diffs), "first_divergence": d if d < n - 1 or a[n - 1][0] != b[n - 1][0] else None,
            "max_abs_dlogprob": diffs}


def summarize(per_prompt: list[dict]) -> dict:
    values = sorted(v for item in per_prompt for v in item["max_abs_dlogprob"])
    if not values:
        return {"positions": 0, "mean": None, "p99": None, "max": None}
    return {"positions": len(values), "mean": sum(values) / len(values),
            "p99": values[min(len(values) - 1, int(0.99 * len(values)))], "max": values[-1]}
