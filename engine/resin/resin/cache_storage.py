"""A DRAM LRU for immutable objects, budgeting keys, region names and payloads."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor

Regions = Mapping[str, "Tensor"]


class CacheStorage(Protocol):
    """Nonblocking submission; terminal transfer results prove buffer retirement.

    False reports an expected miss. An exception, raised at submission or through
    the future, is a failure: the Engine releases the operation's pages and
    raises it to its caller or detaches the tier (`prefix_cache_storage_errors`).
    A method that raises instead of returning a future must not have started any
    buffer access.
    """

    def lookup(self, keys: Sequence[bytes]) -> Future[tuple[bool, ...]]: ...
    def load(
        self, keys: Sequence[bytes], buffers: Sequence[Regions]
    ) -> Future[bool | None]: ...
    def store(
        self, keys: Sequence[bytes], buffers: Sequence[Regions]
    ) -> Future[bool | None]: ...


# A failed device fence cannot authorize reclaiming transfer memory.
_UNRETIRED = []


class MemoryCacheStorage:
    def __init__(self, max_bytes, refresh_on_store=None, promote_on_evict=None):
        """`refresh_on_store` (default: RESIN_HOST_TIER_REFRESH=1, else off): a store moves every key it names to the
        most recently used end, the ones already held too. A lookup restores only an unbroken chain of blocks from a
        prompt's start, and a conversation's later turn stores only its new blocks; without the refresh its first blocks
        stay where its first turn put them, become the oldest entries, and are evicted first, which breaks exactly the
        longest conversations' chains while their later blocks stay, unusable.

        `promote_on_evict` (default: RESIN_HOST_TIER_EVICTION_HINT=1, else off): the tier is ordered by the device
        cache's evictions (`promote`). Write-through stores copy what the device cache keeps, so in store order the
        oldest chains are the ones the device has since evicted, the only ones the tier is there for; the engine tells
        the tier when the device evicts a snapshot, and its chain moves to the most recently used end. A store's keys
        are a chain (each usable only with every key before it, the prefix adapter's order); `parents` keeps each
        held key's predecessor for that."""
        import os

        import torch

        if refresh_on_store is None:
            refresh_on_store = os.environ.get("RESIN_HOST_TIER_REFRESH") == "1"
        self.refresh_on_store = bool(refresh_on_store)
        if promote_on_evict is None:
            promote_on_evict = os.environ.get("RESIN_HOST_TIER_EVICTION_HINT") == "1"
        self.promote_on_evict = bool(promote_on_evict)
        # promote_on_evict: each held key's predecessor in its chain (None: a chain's first key); the hints' outcomes
        self.parents, self.hints = {}, {"promoted": 0, "unreachable": 0, "absent": 0}
        if max_bytes < 0:
            raise ValueError("max_bytes must be nonnegative")
        self.max_bytes, self.nbytes = max_bytes, 0
        self.objects, self.executor = OrderedDict(), ThreadPoolExecutor(1)
        self.pool = torch.empty(
            max_bytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available()
        )
        self.free = [(0, max_bytes)] if max_bytes else []
        self.streams, self.runtime = {}, None
        self.halted = self.closed = False
        self._lock, self._pending, self._retire_queued = Lock(), [], False
        self._closing = None
        # what the tier moved and how long it took, for the serving read-back: per direction (store: device to host,
        # load: host to device) the operations, bytes copied, seconds from submission to retirement (queueing
        # behind the tier's one thread included) and seconds the thread spent on them; the most operations queued
        self.counters = {d: {"ops": 0, "bytes": 0, "seconds": 0.0, "busy_seconds": 0.0} for d in ("store", "load")}
        self.queued, self.queued_max = 0, 0
        if torch.cuda.is_available():
            try:
                from cuda.bindings import runtime

                if (
                    min(
                        runtime.cudaDriverGetVersion()[1],
                        runtime.cudaRuntimeGetVersion()[1],
                    )
                    >= 13000
                ):
                    self.runtime = runtime
            except (ImportError, AttributeError, RuntimeError, TypeError):
                pass

    def lookup(self, keys):
        if self.closed:
            raise RuntimeError("cache storage is closed")
        future = Future()
        # Presence is advisory; load rechecks after any intervening eviction.
        future.set_result(tuple(not self.halted and k in self.objects for k in keys))
        return future

    def _release(self, start, size):
        if not size:
            return
        merged = []
        for start, size in sorted([*self.free, (start, size)]):
            if merged and merged[-1][0] + merged[-1][1] == start:
                old, count = merged.pop()
                merged.append((old, count + size))
            else:
                merged.append((start, size))
        self.free = merged

    def _reserve(self, size, protected):
        while True:
            for i, (start, available) in enumerate(self.free):
                if available >= size:
                    self.free[i : i + 1] = (
                        [(start + size, available - size)] if available > size else []
                    )
                    return start
            victim = next((k for k in self.objects if k not in protected), None)
            if victim is None:
                return None
            _, count, start = self.objects.pop(victim)
            self.parents.pop(victim, None)
            self.nbytes -= count
            self._release(start, count)

    def _copy(self, pairs, load):
        import torch

        devices = defaultdict(list)
        for region, offset in pairs:
            if region.nbytes:
                devices[region.device].append((region, offset))
        for device, rows in devices.items():
            sizes = [r.nbytes for r, _ in rows]
            pointers = [r.data_ptr() for r, _ in rows]
            # Batch copies have no defined order; preserve ordered scatter for aliases.
            intervals = sorted(zip(pointers, sizes)) if load else []
            aliases = any(a + n > b for (a, n), (b, _) in zip(intervals, intervals[1:]))
            if device.type != "cuda" or self.runtime is None or aliases:
                for region, offset in rows:
                    host = self.pool[offset : offset + region.nbytes]
                    target, source = (
                        (region.view(-1), host) if load else (host, region.view(-1))
                    )
                    target.copy_(source, non_blocking=True)
                continue
            with torch.cuda.device(device):
                hosts = [self.pool.data_ptr() + offset for _, offset in rows]
                destination, source = (pointers, hosts) if load else (hosts, pointers)
                attrs = self.runtime.cudaMemcpyAttributes()
                attrs.srcAccessOrder = (
                    self.runtime.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
                )
                if max(sizes) <= 128 << 10:
                    attrs.flags = self.runtime.cudaMemcpyFlags.cudaMemcpyFlagPreferOverlapWithCompute
                (status,) = self.runtime.cudaMemcpyBatchAsync(
                    destination,
                    source,
                    sizes,
                    len(rows),
                    [attrs],
                    [0],
                    1,
                    self.streams[device].cuda_stream,
                )
                if status != self.runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaMemcpyBatchAsync: {status}")

    def load(self, keys, buffers):
        def read():
            pairs = []
            for key, regions in zip(keys, buffers, strict=True):
                data, _, _ = self.objects[key]
                if data.keys() != regions.keys() or any(
                    data[name][1] != r.nbytes for name, r in regions.items()
                ):
                    return False
                self.objects.move_to_end(key)
                pairs.extend((r, data[name][0]) for name, r in regions.items())
            self._copy(pairs, True)
            moved[0] = sum(r.nbytes for r, _ in pairs)
            return True

        moved = [0]
        return self._submit(read, buffers, defer=True, kind="load", moved=moved)

    def store(self, keys, buffers):
        reservation, pending = [], []

        def write():
            planned = {}
            for key, regions in zip(keys, buffers, strict=True):
                if key not in self.objects and key not in planned:
                    size = len(key) + sum(
                        len(n.encode()) + r.nbytes for n, r in regions.items()
                    )
                    planned[key] = regions, size
            charge = sum(size for _, size in planned.values())
            protected = set(keys) & self.objects.keys()
            if charge + sum(self.objects[k][1] for k in protected) > self.max_bytes:
                return False
            start = self._reserve(charge, protected) if charge else 0
            if start is None:
                return False
            reservation.append((start, charge))
            pairs = []
            for key, (regions, size) in planned.items():
                cursor, data = start, {}
                for name, region in regions.items():
                    data[name] = cursor, region.nbytes
                    pairs.append((region, cursor))
                    cursor += region.nbytes
                pending.append((key, (data, size, start)))
                start += size
            self._copy(pairs, False)
            moved[0] = sum(r.nbytes for r, _ in pairs)
            return True

        moved = [0]

        def publish(success):
            if success:
                for key, value in pending:
                    self.objects[key] = value
                    self.nbytes += value[1]
                if self.refresh_on_store:  # the whole chain is recent again, its first blocks included
                    for key in keys:
                        if key in self.objects:
                            self.objects.move_to_end(key)
                if self.promote_on_evict:
                    for i, key in enumerate(keys):
                        if key in self.objects:
                            self.parents.setdefault(key, keys[i - 1] if i else None)
            else:
                for span in reservation:
                    self._release(*span)
            return success

        return self._submit(write, buffers, publish, kind="store", moved=moved)

    def promote(self, key):
        """promote_on_evict: the device cache evicted the snapshot whose chain ends at `key`, so the tier's copy is now
        the only one. The chain (`key` and every key before it, through `parents`) moves to the most recently used end,
        its first keys last, so a prefix other conversations share stays longest. A chain with a key already gone can
        never be restored (a lookup needs an unbroken chain from the prompt's start): the keys after the gap move to
        the evict-next end instead. Runs on the tier's thread, after every operation submitted before it; nothing is
        freed or copied, so no copy in flight is affected."""
        if not self.promote_on_evict:
            return

        def run():
            chain, at = [], key
            while at is not None and at in self.objects and len(chain) <= len(self.objects):
                chain.append(at)
                at = self.parents.get(at)
            whole = at is None
            for k in chain:  # from the chain's end to its start
                self.objects.move_to_end(k, last=whole)
            self.hints["promoted" if whole else "unreachable" if chain else "absent"] += 1

        with self._lock:
            if not self.closed:
                self.executor.submit(run)

    def _retire(self):
        pending, self._pending = self._pending, []
        if not pending:
            return
        try:
            for stream in self.streams.values():
                stream.synchronize()
        except BaseException:
            self.halted = True
            _UNRETIRED.append((self, pending))
        for future, _, _, _, finish, result in pending:
            try:
                future.set_result(None if self.halted else finish(result))
            except BaseException as error:
                future.set_exception(error)  # The fence already proved retirement.

    def _retire_task(self):
        self._retire_queued = False
        self._retire()

    def stats(self):
        """The counters above, a copy."""
        return {**{d: dict(c) for d, c in self.counters.items()}, "queued_max": self.queued_max,
                **({"evicted_hints": dict(self.hints)} if self.promote_on_evict else {})}

    def _submit(self, action, buffers, finish=lambda value: value, *, defer=False, kind=None, moved=None):
        import time

        import torch

        if self.closed:
            raise RuntimeError("cache storage is closed")

        devices = {r.device for b in buffers for r in b.values() if r.is_cuda}
        ready = {d: torch.cuda.current_stream(d).record_event() for d in devices}
        future = Future()
        submitted, started = time.perf_counter(), [None]
        if kind is not None:
            self.queued += 1
            self.queued_max = max(self.queued_max, self.queued)

            def account(_):
                self.queued -= 1
                done, c = time.perf_counter(), self.counters[kind]
                c["ops"] += 1
                c["bytes"] += moved[0] if moved else 0
                c["seconds"] += done - submitted
                c["busy_seconds"] += done - (started[0] or done)

            future.add_done_callback(account)

        def run():
            started[0] = time.perf_counter()
            if not future.set_running_or_notify_cancel():
                return
            if not defer:
                self._retire()  # Eviction must not reuse an earlier read's host bytes.
            if self.halted:
                future.set_result(False)
                return
            try:
                for device, event in ready.items():
                    if device not in self.streams:
                        self.streams[device] = torch.cuda.Stream(device=device)
                    self.streams[device].wait_event(event)
                    torch.cuda.set_stream(self.streams[device])
                with torch.inference_mode():
                    result = action()
            except BaseException:
                result = False
            self._pending.append((future, action, buffers, ready, finish, result))
            if not defer:
                self._retire()
            else:
                with self._lock:
                    if not self.closed and not self._retire_queued:
                        self._retire_queued = True
                        self.executor.submit(self._retire_task)

        with self._lock:
            if self.closed:
                raise RuntimeError("cache storage is closed")
            self.executor.submit(run)
        return future

    def close(self):
        with self._lock:
            if self._closing is None:
                self.closed = True
                self._closing = self.executor.submit(self._retire)
        self._closing.result()
        self.executor.shutdown(wait=True)
