"""The diagnostic pass's analysis: inference-observe's own detectors over a recorded run, plus the signals.

Input: a directory with the in-container collector's collector.jsonl (tap + proxy + NVML, normalized exactly as
the board receives them) and the proxy's proxy.jsonl. inference-observe's harness package must be importable
(/opt/io in the container; ~/Work/inference/inference-observe on the workstation).

advisor_notes: harness.advisor's detectors, run as the live advisor runs them (events fed through Advisor.on_event,
every detector evaluated every EVAL_EVERY_S over its sliding window), on the recorded timeline: the advisor's clock is
the events' own timestamps. Each note is the detector's last output, verbatim, plus how often it fired.

Known gap for Resin: its tap names sequences by Resin's own ids (s<id>), which the HTTP layer does not carry, so the
proxy's request ids cannot be joined to engine steps. Detectors and breakdowns that need that join (frontend_bound,
queue_bound, diagnose.ttft_breakdown's engine split) see no rows; TTFT's tail cause is then inferred from the proxy
timeline against the engine's step stream (rule in `ttft.tail_rule`).
"""
from __future__ import annotations

import json
import sys
import time as _time
from pathlib import Path
from typing import Any

import os


def _io_roots() -> tuple[str, ...]:
    roots = ["/opt/io"]
    if env := os.environ.get("ARC_IO_REPO", "").strip():
        roots.append(str(Path(env).expanduser()))
    here = Path(__file__).resolve().parents[2]
    for cand in (here / "vendor" / "inference-observe", here.parent / "inference-observe",
                 here.parent.parent / "inference" / "inference-observe"):
        if cand.is_dir():
            roots.append(str(cand))
    return tuple(roots)


IO_ROOTS = _io_roots()


def _io() -> None:
    for r in IO_ROOTS:
        if Path(r, "harness", "advisor.py").exists() and r not in sys.path:
            sys.path.insert(0, r)
            return


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def _load(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


class _Clock:
    """Stands in for `time` inside harness.advisor: monotonic() is the replayed event time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(_time, name)


def run_advisor(events: list[dict]) -> list[dict]:
    _io()
    from harness import advisor as adv

    clock = _Clock()
    saved = adv.time
    adv.time = clock
    try:
        a = adv.Advisor("", "")
        notes: dict[str, dict] = {}
        evals = 0
        next_eval = None
        t0 = None
        for e in events:
            t = e.get("t_ns")
            if not isinstance(t, (int, float)):
                continue
            clock.now = t / 1e9
            t0 = t0 if t0 is not None else clock.now
            if next_eval is None:
                next_eval = clock.now + adv.EVAL_EVERY_S
            a.on_event(e)
            while clock.now >= next_eval:
                evals += 1
                for name, det in adv.DETECTORS.items():
                    try:
                        note = det(a.s)
                    except Exception as ex:  # noqa: BLE001 - a broken detector must not stop the others
                        notes.setdefault(name, {"detector": name, "error": f"{type(ex).__name__}: {ex}"[:200],
                                                "fired": 0})
                        continue
                    if note:
                        prev = notes.get(name) or {"fired": 0, "first_s": round(next_eval - t0, 1)}
                        notes[name] = {"detector": name, **note, "fired": prev.get("fired", 0) + 1,
                                       "first_s": prev.get("first_s"), "last_s": round(next_eval - t0, 1)}
                next_eval += adv.EVAL_EVERY_S
        for n in notes.values():
            n["evaluations"] = evals
            n["fired_frac"] = round(n.get("fired", 0) / max(1, evals), 3)
        return sorted(notes.values(), key=lambda n: -n.get("fired", 0))
    finally:
        adv.time = saved


def step_mix_of(it: list[dict]) -> dict:
    """How engine steps split between prompt work and decode, by count and by summed step time. A mixed step's time
    is split by its prompt tokens against its decode rows (gen_tokens when the tap reports them, else one row per
    decoding request, which makes the prompt share an upper bound under speculative verification)."""
    n = max(1, len(it))
    dec_b = [x.get("gen_reqs") for x in it if (x.get("gen_reqs") or 0) > 0]
    pre_ms = dec_ms = mixed_ms = mixed_pre_ms = 0.0
    for x in it:
        ms, ctx = x.get("elapsed_ms"), x.get("ctx_tokens") or 0
        if not ms:
            continue
        gen = x.get("gen_tokens") or x.get("gen_reqs") or 0
        if ctx and gen:
            mixed_ms += ms
            mixed_pre_ms += ms * ctx / (ctx + gen)
        elif ctx:
            pre_ms += ms
        else:
            dec_ms += ms
    total = pre_ms + mixed_ms + dec_ms
    return {"steps": len(it),
            "prefill_steps_frac": round(sum(1 for x in it if (x.get("ctx_tokens") or 0) > 0
                                            and not x.get("gen_reqs")) / n, 4),
            "mixed_steps_frac": round(sum(1 for x in it if (x.get("ctx_tokens") or 0) > 0
                                          and (x.get("gen_reqs") or 0) > 0) / n, 4),
            "decode_batch_p50": _pct(dec_b, 0.5),
            "decode_step_ms_p50": _pct([x["elapsed_ms"] for x in it if x.get("elapsed_ms") and
                                        not x.get("ctx_tokens")], 0.5),
            "prefill_step_ms_p50": _pct([x["elapsed_ms"] for x in it if x.get("elapsed_ms") and
                                         x.get("ctx_tokens")], 0.5),
            "time_ms": {"prefill": round(pre_ms, 1), "mixed": round(mixed_ms, 1),
                        "mixed_prefill": round(mixed_pre_ms, 1), "decode": round(dec_ms, 1)},
            "prefill_time_frac": round((pre_ms + mixed_pre_ms) / total, 4) if total else None,
            "basis": "summed step time; mixed steps split by prompt tokens against decode rows"}


def signals(events: list[dict], proxy: list[dict], windows: list[dict] | None = None) -> dict:
    steps = [e for e in events if e.get("type") == "engine.step"]
    t_start = min((e["t_ns"] for e in events if isinstance(e.get("t_ns"), (int, float))), default=0)
    rel = lambda t: round((t - t_start) / 1e9, 1)  # noqa: E731
    # KV: the tap reports live (held by running requests), cached (evictable prefix) and free shares per step
    live = [(s["t_ns"], s["kv_usage"]) for s in steps if isinstance(s.get("kv_usage"), (int, float))]
    cached = [s["kv_cached"] for s in steps if isinstance(s.get("kv_cached"), (int, float))]
    free = [s["kv_free"] for s in steps if isinstance(s.get("kv_free"), (int, float))]
    evict = [(s["t_ns"], s.get("evictions") or 0) for s in steps]
    thrash = None
    for t, v in live:
        if v >= 0.9 and any(0 <= (te - t) <= 5e9 and n > 0 for te, n in evict):
            thrash = rel(t)
            break
    kv = {"live_max": round(max((v for _, v in live), default=0.0), 4) if live else None,
          "cached_max": round(max(cached), 4) if cached else None,
          "free_min": round(min(free), 4) if free else None,
          "evictions": int(sum(n for _, n in evict)), "thrash_onset_s": thrash,
          "thrash_rule": "first step with live KV >= 90% followed by prefix-cache evictions within 5 s"}
    q = sum((s.get("prefix") or {}).get("queries", 0) for s in steps)
    h = sum((s.get("prefix") or {}).get("hits", 0) for s in steps)
    pst = [e for e in proxy if e.get("type") == "req.prefill_stats" and isinstance(e.get("prompt_tokens"), int)]
    pq = sum(e["prompt_tokens"] for e in pst)
    ph = sum(e.get("cached_tokens") or 0 for e in pst)
    step_mix = step_mix_of([s.get("iter") or {} for s in steps])
    by_conc = {}
    for w in windows or []:
        win = [s.get("iter") or {} for s in steps if w["t0_ns"] <= (s.get("t_ns") or 0) <= w["t1_ns"]]
        if win:
            by_conc[str(w["conc"])] = step_mix_of(win)
    # TTFT at the proxy, and where the tail goes
    arr = {e["rid"]: e for e in proxy if e.get("type") == "req.arrive" and e.get("rid")}
    ft = {e["rid"]: e["t_ns"] for e in proxy if e.get("type") == "req.first_token" and e.get("rid")}
    tt = {r: (t - arr[r]["t_ns"]) / 1e9 for r, t in ft.items() if r in arr}
    ttft: dict[str, Any] = {"n": len(tt), "p50": _pct(list(tt.values()), 0.5), "p90": _pct(list(tt.values()), 0.9),
                            "p99": _pct(list(tt.values()), 0.99)}
    if tt:
        cut = ttft["p90"]
        tail = [r for r, v in tt.items() if v >= cut]
        prompt = {r: arr[r].get("prompt_chars") or 0 for r in tt}
        p75 = _pct(list(prompt.values()), 0.75) or 0
        stepts = [(s["t_ns"], s) for s in steps]

        def waiting_at(t):
            prior = [s for ts, s in stepts if ts <= t]
            return (prior[-1].get("waiting") or 0) if prior else 0

        def mixed_share(a, b):
            win = [s.get("iter") or {} for ts, s in stepts if a <= ts <= b]
            if not win:
                return 0.0
            return sum(1 for x in win if (x.get("ctx_tokens") or 0) > 0) / len(win)

        w = [waiting_at(arr[r]["t_ns"]) for r in tail]
        mx = [mixed_share(arr[r]["t_ns"], ft[r]) for r in tail]
        lp = sum(1 for r in tail if prompt[r] >= p75) / len(tail)
        cause = ("queue" if (sum(w) / len(w)) >= 1 else "prefill" if lp >= 0.6
                 else "interference" if (sum(mx) / len(mx)) >= 0.5 else "unclear")
        ttft.update(tail_cause=cause, tail_n=len(tail), tail_waiting_at_arrival_mean=round(sum(w) / len(w), 2),
                    tail_long_prompt_frac=round(lp, 3), tail_prefill_step_share=round(sum(mx) / len(mx), 3),
                    tail_rule=("tail = TTFT >= p90. queue if the engine had >= 1 waiting request at arrival on "
                               "average; else prefill if >= 60% of tail prompts are in the top quartile by size; else "
                               "interference if >= 50% of the steps during their wait carried prefill tokens"))
    try:
        _io()
        from harness.diagnose import ttft_breakdown
        bd = ttft_breakdown(_DIR[0])
        if bd.get("n"):
            ttft["breakdown"] = bd
            comp = {k: (bd.get(k) or {}).get("p90_ms") or 0 for k in ("proxy_queue", "engine_queued",
                                                                       "engine_prefill", "outside_engine")}
            top = max(comp, key=comp.get)
            ttft["tail_cause"] = {"proxy_queue": "queue", "engine_queued": "queue", "engine_prefill": "prefill",
                                  "outside_engine": "frontend"}[top]
            ttft["tail_rule"] = ("from diagnose.ttft_breakdown (engine join available): the TTFT component with the "
                                 f"largest p90 ({top}, {comp[top]} ms)")
        else:
            ttft["breakdown"] = {"n": 0, "steps": bd.get("steps"),
                                 "note": "no engine join for Resin (see module doc)"}
    except Exception as ex:  # noqa: BLE001
        ttft["breakdown_error"] = f"{type(ex).__name__}: {ex}"[:200]
    moe = [e for e in events if e.get("type") == "moe.tick" and e.get("layer_imbalance")]
    ei = None
    if moe:
        L = len(moe[0]["layer_imbalance"])
        per = []
        for i in range(L):
            vals = [m["layer_imbalance"][i] for m in moe if i < len(m["layer_imbalance"])
                    and m["layer_imbalance"][i] is not None]
            per.append(round(sum(vals) / len(vals), 3) if vals else None)
        worst = max(range(L), key=lambda i: per[i] or 0)
        ei = {"max_over_mean_per_layer": per, "worst_layer": worst, "worst": per[worst], "ticks": len(moe),
              "experts": moe[0].get("experts"), "top_k": moe[0].get("top_k")}
    spec = [s["spec"] for s in steps if s.get("spec")]
    sa = None
    if spec:
        dt = sum(x.get("draft_tokens", 0) for x in spec)
        at = sum(x.get("accepted_tokens", 0) for x in spec)
        dr = sum(x.get("drafts", 0) for x in spec)
        sa = {"draft_tokens": dt, "accepted_tokens": at, "accept_rate": round(at / dt, 4) if dt else None,
              "mean_accept_len": round(1 + at / dr, 3) if dr else None}
    gpu = [e for e in events if e.get("type") == "gpu.tick"]
    util = [sum(g.get("util") or 0 for g in e.get("gpus") or []) / max(1, len(e.get("gpus") or [])) for e in gpu]
    return {"kv": kv, "prefix_hit_rate": round(h / q, 4) if q else None,
            "prefix_hit_rate_proxy": round(ph / pq, 4) if pq else None,
            "step_mix": step_mix, "step_mix_by_conc": by_conc, "ttft": ttft, "expert_imbalance": ei,
            "spec_acceptance": sa,
            "gpu_util_p50": _pct(util, 0.5), "events": len(events), "requests": len(arr)}


_DIR: list[Path] = [Path(".")]


def analyze(run_dir: str | Path, windows: list[dict] | None = None) -> dict:
    d = Path(run_dir)
    _DIR[0] = d
    events = _load(d / "collector.jsonl")
    proxy = _load(d / "proxy.jsonl")
    events.sort(key=lambda e: e.get("t_ns") or 0)
    return {"signals": signals(events, proxy, windows), "advisor_notes": run_advisor(events)}


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1]), indent=1, default=str)[:12000])
