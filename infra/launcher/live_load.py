"""Inside a load's container: a snapshot of the load while it runs, every EVERY_S seconds, so a fixed-benchmark load of
three and a half hours is not blind until it ends (the lead, 2026-12-04: the host-tier load was 2 h 25 min in and
showed only the harness's returned count).

Each snapshot holds:
  harness       the harness's own progress: its last progress line (phase, requests returned of the total)
  metrics       the engine's counters from its /metrics, named the same for both engines where they mean the same:
                ours: prefix lookups (hits, misses, hit rate), prompt tokens and the cached ones by where the prefix was
                found (device pages or the host tier), requests waiting and running, forward passes by kind, GPU
                execution seconds by category, scheduler idle seconds, KV slab use, speculative decoding's counters;
                vLLM: its prefix cache's queried and hit tokens (and the external tier's), prompt tokens and the cached
                ones, requests waiting and running, KV cache use, preemptions, engine steps, speculative decoding's
                counters
  since_last    the counters' change since the previous snapshot (interval_s): the same fields, counters only
  host_tier     ours with a host-DRAM prefix tier: bytes it holds of its size, and its entries (infra/launcher/
                resin_worker.py writes them beside each rank's status; the engine's /metrics does not have them)
  families      every metric family of the scrape, summed over its series (nothing the curated fields leave out is lost)

A snapshot is live, not final: counters at one moment, not the load's measurement (points.point is). It is written to
<load dir>/live/latest.json and appended to <load dir>/live/snapshots.jsonl (the outbox copies the folder home), and
handed to `publish` (the job's outbox.live: calls/<call id>/live.json on the volume, committed at once), which the
workstation's driver copies beside the job's record (infra/launcher/detached.wait) for `arc.fixed_bench_run --live` and
the run page. Nothing here may cost the load: a failure is written into the snapshot and the load goes on.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import threading
import time
import urllib.request

EVERY_S = 180.0
NOTE = "live, not final: the engine's counters and the harness's progress at this moment, not the load's measurement"
_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+-?\d+)?\s*$")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


# ---- the scrape ------------------------------------------------------------------------------------------------------
def parse(text: str) -> dict[str, list[tuple[dict, float]]]:
    """Prometheus text exposition: {sample name: [(labels, value)]}. Comments and lines that do not parse are skipped."""
    out: dict[str, list[tuple[dict, float]]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        labels = {k: _unescape(x) for k, x in _LABEL.findall(m.group(2) or "")}
        out.setdefault(m.group(1), []).append((labels, v))
    return out


def _unescape(x: str) -> str:
    """A label value's escapes (the exposition format has three: backslash, quote, newline)."""
    return re.sub(r"\\(.)", lambda m: {"n": "\n"}.get(m.group(1), m.group(1)), x)


def _series(fam: dict, name: str) -> list[tuple[dict, float]] | None:
    """A family's series by its name, with or without the counter suffix (`_total`)."""
    for n in (name, name + "_total"):
        if n in fam:
            return [(lab, v) for lab, v in fam[n] if math.isfinite(v)]
    return None


def total(fam: dict, name: str, **match) -> float | None:
    """The sum of a family's series whose labels match; None when the engine does not have the family."""
    s = _series(fam, name)
    if s is None:
        return None
    return float(sum(v for lab, v in s if all(lab.get(k) == x for k, x in match.items())))


def highest(fam: dict, name: str) -> float | None:
    s = _series(fam, name)
    return max((v for _, v in s), default=None) if s is not None else None


def by(fam: dict, name: str, label: str) -> dict[str, float] | None:
    """A family summed per value of one label (e.g. forward passes per mode)."""
    s = _series(fam, name)
    if s is None:
        return None
    out: dict[str, float] = {}
    for lab, v in s:
        out[lab.get(label, "")] = out.get(lab.get(label, ""), 0.0) + v
    return out


def ratio(a: float | None, b: float | None) -> float | None:
    return round(a / b, 4) if a is not None and b else None


def summarize(fam: dict, engine: str, interval: bool = False) -> dict:
    """The curated figures of one scrape (or, with `interval`, of the change between two: counters only)."""
    if engine == "resin":
        hits, misses = total(fam, "resin:prefix_cache_hits"), total(fam, "resin:prefix_cache_misses")
        cached = by(fam, "resin:cached_tokens", "cache_source") or {}
        prompt = total(fam, "resin:prompt_tokens")
        out = {"requests_done": total(fam, "resin:num_requests"),
               "prefix_lookups": {"hits": hits, "misses": misses,
                                  "hit_rate": ratio(hits, (hits or 0) + (misses or 0)) if hits is not None else None},
               "prompt_tokens": prompt,
               "cached_tokens": {"device": cached.get("device"), "host_tier": cached.get("host")},
               "cached_token_share": ratio(sum(cached.values()), prompt) if cached else None,
               "forward_passes": by(fam, "resin:cuda_graph_passes", "mode"),
               "gpu_execution_s": by(fam, "resin:forward_execution_seconds", "category"),
               "scheduler_idle_s": total(fam, "resin:scheduler_idle_seconds"),
               "spec": {"draft_tokens": total(fam, "resin:spec_draft_tokens"),
                        "accepted_tokens": total(fam, "resin:spec_accepted_tokens"),
                        "verify_rows": total(fam, "resin:spec_verify_rows")}}
        if not interval:
            out.update(requests_waiting=total(fam, "resin:num_queue_reqs"),
                       requests_waiting_http=total(fam, "resin:http_num_queue_reqs"),
                       requests_running=total(fam, "resin:num_running_reqs"),
                       kv_slab_use=highest(fam, "resin:token_usage"))
            out["spec"]["accept_length"] = highest(fam, "resin:spec_accept_length")
        return out
    q, h = total(fam, "vllm:prefix_cache_queries"), total(fam, "vllm:prefix_cache_hits")
    eq, eh = total(fam, "vllm:external_prefix_cache_queries"), total(fam, "vllm:external_prefix_cache_hits")
    prompt, cached = total(fam, "vllm:prompt_tokens"), total(fam, "vllm:prompt_tokens_cached")
    drafts, acc = total(fam, "vllm:spec_decode_num_drafts"), total(fam, "vllm:spec_decode_num_accepted_tokens")
    out = {"requests_done": total(fam, "vllm:request_success"),
           "prefix_cache": {"queried_tokens": q, "hit_tokens": h, "hit_rate": ratio(h, q)},
           "external_prefix_cache": {"queried_tokens": eq, "hit_tokens": eh, "hit_rate": ratio(eh, eq)},
           "prompt_tokens": prompt, "cached_tokens": cached, "cached_token_share": ratio(cached, prompt),
           "preemptions": total(fam, "vllm:num_preemptions"),
           "engine_steps": total(fam, "vllm:iteration_tokens_total_count"),
           "spec": {"drafts": drafts, "draft_tokens": total(fam, "vllm:spec_decode_num_draft_tokens"),
                    "accepted_tokens": acc,
                    "acceptance_length": round(1 + acc / drafts, 3) if drafts and acc is not None else None}}
    if not interval:
        out.update(requests_waiting=total(fam, "vllm:num_requests_waiting"),
                   requests_running=total(fam, "vllm:num_requests_running"),
                   kv_cache_use=highest(fam, "vllm:kv_cache_usage_perc"))
    return out


def change(prev: dict, cur: dict) -> dict:
    """Each series' change from `prev` to `cur` (matched by labels); a series that went down was reset (the engine
    restarted): its change is its new value, as Prometheus's increase() takes it."""
    out: dict[str, list[tuple[dict, float]]] = {}
    for name, series in cur.items():
        before = {tuple(sorted(lab.items())): v for lab, v in prev.get(name, [])}
        rows = []
        for lab, v in series:
            p = before.get(tuple(sorted(lab.items())))
            rows.append((lab, v if p is None or v < p else v - p))
        out[name] = rows
    return out


def families(fam: dict) -> dict[str, float]:
    """Every family summed over its series (histogram buckets left out: their _sum and _count stay)."""
    return {n: round(sum(v for _, v in s if math.isfinite(v)), 6) for n, s in sorted(fam.items())
            if not n.endswith("_bucket")}


def host_tier(root: str) -> dict | None:
    """The host tier of the engine started last under `root`: the newest folder with host_tier.rank*.json files, summed
    over its ranks. None when there is none (no host tier)."""
    files = glob.glob(os.path.join(root, "**", "host_tier.rank*.json"), recursive=True)
    if not files:
        return None
    newest = max({os.path.dirname(f) for f in files}, key=lambda d: max(os.path.getmtime(f) for f in files
                                                                        if os.path.dirname(f) == d))
    docs = []
    for f in sorted(x for x in files if os.path.dirname(x) == newest):
        try:
            with open(f) as fh:
                docs.append(json.load(fh))
        except (OSError, ValueError):
            continue
    if not docs:
        return None
    return {"bytes_held": sum(int(d.get("bytes_held") or 0) for d in docs),
            "max_bytes": sum(int(d.get("max_bytes") or 0) for d in docs),
            "entries": sum(int(d.get("entries") or 0) for d in docs), "ranks": len(docs),
            "t": min(float(d.get("t") or 0) for d in docs)}


# ---- the sampler -----------------------------------------------------------------------------------------------------
class Sampler:
    """Snapshots of one load into <d>/live/ (and `publish`), every `every_s` seconds from start() until stop(), and one
    at stop (`at_end`)."""

    def __init__(self, d: str, *, engine: str, metrics_url: str | None, conc: int, publish=None, progress=None,
                 host_tier_dir: str | None = None, every_s: float = EVERY_S, timeout_s: float = 10.0, log=print):
        self.d, self.engine, self.url, self.conc = d, engine, metrics_url, conc
        self.publish, self.progress, self.host_dir = publish, progress, host_tier_dir
        self.every_s, self.timeout_s, self.log = every_s, timeout_s, log
        self.prev: tuple[float, dict] | None = None
        self.seq, self.t0 = 0, time.time()
        self.halt = threading.Event()
        self.thread: threading.Thread | None = None

    def _scrape(self) -> tuple[dict | None, dict]:
        if not self.url:
            return None, {"ok": False, "error": "no metrics URL"}
        t = time.time()
        try:
            with urllib.request.urlopen(self.url, timeout=self.timeout_s) as r:
                text = r.read().decode(errors="replace")
            return parse(text), {"ok": True, "url": self.url, "ms": round((time.time() - t) * 1e3, 1)}
        except Exception as e:  # noqa: BLE001 - the snapshot says so; the load goes on
            return None, {"ok": False, "url": self.url, "error": f"{type(e).__name__}: {e}"[:300]}

    def snap(self, at_end: bool = False) -> dict:
        """One snapshot, written and published; it never raises."""
        now = time.time()
        self.seq += 1
        doc: dict = {"kind": "load_live", "final": False, "note": NOTE, "seq": self.seq, "t": now,
                     "time": time.strftime("%Y-%m-%d %H:%M:%S %z", time.localtime(now)), "engine": self.engine,
                     "conc": self.conc, "load_elapsed_s": round(now - self.t0), "every_s": self.every_s,
                     **({"at_end": True} if at_end else {})}
        try:
            doc["harness"] = self.progress() if self.progress else None
        except Exception as e:  # noqa: BLE001
            doc["harness"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        fam, doc["scrape"] = self._scrape()
        if fam is not None:
            doc["metrics"] = summarize(fam, self.engine)
            if self.prev is not None:
                doc["interval_s"] = round(now - self.prev[0], 1)
                doc["since_last"] = summarize(change(self.prev[1], fam), self.engine, interval=True)
            doc["families"] = families(fam)
            self.prev = (now, fam)
        if self.host_dir:
            try:
                doc["host_tier"] = host_tier(self.host_dir)
            except Exception as e:  # noqa: BLE001
                doc["host_tier"] = {"error": f"{type(e).__name__}: {e}"[:300]}
        self._write(doc)
        return doc

    def _write(self, doc: dict) -> None:
        try:
            folder = os.path.join(self.d, "live")
            os.makedirs(folder, exist_ok=True)
            tmp = os.path.join(folder, "latest.json.part")
            with open(tmp, "w") as fh:
                json.dump(doc, fh, indent=1, default=str)
            os.replace(tmp, os.path.join(folder, "latest.json"))
            with open(os.path.join(folder, "snapshots.jsonl"), "a") as fh:
                fh.write(json.dumps(doc, default=str) + "\n")
        except Exception as e:  # noqa: BLE001
            self.log(f"[live] snapshot not written: {type(e).__name__}: {e}"[:300])
        if self.publish is not None:
            try:
                self.publish(doc)
            except Exception as e:  # noqa: BLE001
                self.log(f"[live] snapshot not published: {type(e).__name__}: {e}"[:300])

    def _loop(self) -> None:
        while not self.halt.wait(self.every_s):
            self.snap()

    def start(self) -> "Sampler":
        self.t0 = time.time()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="live-load")
        self.thread.start()
        return self

    def stop(self) -> None:
        self.halt.set()
        if self.thread is not None:
            self.thread.join(timeout=self.timeout_s + 30)
        self.snap(at_end=True)


# ---- reading one (the workstation) -----------------------------------------------------------------------------------
def _pct(x) -> str:
    return f"{100 * x:.1f}%" if isinstance(x, (int, float)) else "n/a"


def _n(x) -> str:
    return f"{x:,.0f}" if isinstance(x, (int, float)) else "n/a"


def describe(doc: dict) -> list[str]:
    """A snapshot in a few lines for a person: what the harness has returned, the cache, the queue, the steps."""
    out = []
    h = doc.get("harness") or {}
    if h.get("returned") is not None:
        out.append(f"harness {h.get('phase')}: {_n(h['returned'])} of {_n(h.get('total'))} requests returned")
    elif h.get("error"):
        out.append(f"harness progress not read: {h['error']}")
    else:
        out.append("harness: no progress line yet")
    m, d = doc.get("metrics") or {}, doc.get("since_last") or {}
    span = f"last {doc['interval_s'] / 60:.0f} min" if doc.get("interval_s") is not None else None
    if not m:
        out.append(f"engine metrics not read: {(doc.get('scrape') or {}).get('error')}")
        return out
    if "prefix_lookups" in m:
        lk, dl = m["prefix_lookups"], d.get("prefix_lookups") or {}
        out.append(f"prefix lookups hit {_pct(lk.get('hit_rate'))}" + (f" ({span}: {_pct(dl.get('hit_rate'))})" if span else "")
                   + f"; cached prompt tokens {_pct(m.get('cached_token_share'))}"
                   + (f" ({span}: {_pct(d.get('cached_token_share'))})" if span else ""))
        ht, ct, dct = doc.get("host_tier") or {}, m.get("cached_tokens") or {}, d.get("cached_tokens") or {}
        if ht.get("max_bytes") or ct.get("host_tier"):
            out.append(f"host tier: {_n(ct.get('host_tier'))} prompt tokens found there"
                       + (f" ({span}: {_n(dct.get('host_tier'))})" if span else "")
                       + (f"; holds {ht['bytes_held'] / 2**30:.1f} of {ht['max_bytes'] / 2**30:.0f} GiB in "
                          f"{_n(ht.get('entries'))} entries" if ht.get("max_bytes") else ""))
        out.append(f"requests waiting {_n(m.get('requests_waiting'))}, running {_n(m.get('requests_running'))}, "
                   f"done {_n(m.get('requests_done'))}; KV slab use {_pct(m.get('kv_slab_use'))}")
        fp = d.get("forward_passes") if span else m.get("forward_passes")
        ge = d.get("gpu_execution_s") if span else m.get("gpu_execution_s")
        if fp or ge:
            out.append(f"steps{f' ({span})' if span else ''}: "
                       + ", ".join(f"{k} {_n(v)}" for k, v in sorted((fp or {}).items()) if v)
                       + "; GPU execution " + ", ".join(f"{k} {v:,.1f} s" for k, v in sorted((ge or {}).items()) if v))
    else:
        pc, dp = m.get("prefix_cache") or {}, d.get("prefix_cache") or {}
        ex = m.get("external_prefix_cache") or {}
        out.append(f"prefix cache hits {_pct(pc.get('hit_rate'))} of queried tokens"
                   + (f" ({span}: {_pct(dp.get('hit_rate'))})" if span else "")
                   + (f"; external tier {_pct(ex.get('hit_rate'))}" if ex.get("queried_tokens") else "")
                   + f"; cached prompt tokens {_pct(m.get('cached_token_share'))}")
        out.append(f"requests waiting {_n(m.get('requests_waiting'))}, running {_n(m.get('requests_running'))}, "
                   f"done {_n(m.get('requests_done'))}; KV cache use {_pct(m.get('kv_cache_use'))}; preemptions "
                   f"{_n(m.get('preemptions'))}")
        if m.get("engine_steps") is not None:
            out.append(f"engine steps {_n(m['engine_steps'])}" + (f" ({span}: {_n(d.get('engine_steps'))})" if span else ""))
    return out
