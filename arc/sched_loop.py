"""The sched lane's diagnosis of a measured load against the reference, and the levers it proposes (docs/inkling_sched.md).

    python -m arc.sched_loop diagnose --model thinkingmachines/Inkling-2-Mini --load 16 [--setting release] [--out F]

What the app did by hand on 2026-12-03 for Inkling at 16 users, as its own step: from the fixed benchmark's records (the
latest load_done of our engine's setting and of the reference at the same load, in the shared runs), each load's own
records (arc/sched_load.py: the reads rebuilt, which were re-reads of evicted prompts, their share of reply stalls, the
cost per re-read token) and the servers' counters (hit rate, acceptance), and the pools (ours from the engine's cache
plan, the reference's from its log), the gaps between the two engines, each with its numbers; then the levers, in order,
each with the rule that put it there:
  KV          our hit rate under 0.9: capacity (KV dtype and pool size against the reference's), retention, a host tier;
              when both engines thrash on equal pools, a lever the reference does not have (a host tier) comes first
  read speed  our seconds per re-read token over 1.5x the reference's: prompt reading at depth (kernel work)
  acceptance  our acceptance length under 0.9x the reference's with the same drafter: the verification rule
  mixed steps re-reads a small share of the stalls (under 0.3) while stalls remain: the step policy
Every number says where it came from; a number a record does not hold is "not measured".
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from arc import fixed_bench_run as fbr
from arc import sched_load
from arc import gpu_lease
from arc.gpu_lease import ROOT

# the main checkout, where the shared runs are (arc.gpu_lease.CANONICAL once lane-v0-next is merged)
CANONICAL = getattr(gpu_lease, "CANONICAL", Path(__file__).resolve().parents[1])

KV_SIZE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
PLAN = re.compile(r"parent_capacity=(\d+)")


def latest_loads(model: str, load: int, setting: str | None, homes=None) -> dict:
    """The latest measured load_done of our engine (with `setting`, any when None) and of the reference at `load`."""
    best: dict[str, tuple] = {}
    for home in dict.fromkeys(homes or (ROOT, CANONICAL)):
        for f in sorted((Path(home) / "runs").glob("*/ledger/benchmark.jsonl")):
            run = f.parent.parent
            try:
                if json.loads((run / "spec.json").read_text()).get("model") != model:
                    continue
            except (OSError, ValueError):
                continue
            for i, sha, r in fbr._rows(f):
                if r.get("kind") != "load_done" or int(r.get("conc") or 0) != load or r.get("measured") != "measured":
                    continue
                if r.get("scored") is False:
                    continue  # a captured (diagnostic) load is never the one compared
                side = "ref" if r.get("engine") == "vllm" else "ours"
                if side == "ours" and setting and (r.get("named_setting") or {}).get("name") != setting:
                    continue
                if side not in best or str(r.get("t", "")) > str(best[side][0].get("t", "")):
                    best[side] = (r, {"run": run.name, "home": str(home), "index": i, "sha": sha})
    return {k: {"record": v[0], "source": v[1]} for k, v in best.items()}


def job_result(home: Path, run: str, r: dict) -> dict:
    """The job's own result.json behind a load_done (same Modal app), from whichever checkout's runner kept it: the full
    point (with its records folder) and the engine's cache plan are there, not in the ledger."""
    for c in fbr._checkouts(home):
        for f in sorted((c / "runs" / run / "jobs").glob("*/result.json")):
            try:
                res = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if r.get("app_id") and res.get("app_id") == r.get("app_id"):
                return {**res, "_file": str(f), "_checkout": str(c)}
    return {}


def load_dir(home: Path, r: dict) -> Path | None:
    """The load's harness records folder (c<load>/aiperf_artifacts), wherever its runner kept it."""
    folder = fbr.load_files(home, r, int(r["conc"]))
    if folder:
        return folder / f"c{r['conc']}" / "aiperf_artifacts"
    for p in r.get("points") or []:  # older records name the folder on the point only
        a = p.get("artifacts")
        if a:
            for c in fbr._checkouts(home):
                if (c / a / "profile_export.jsonl").is_file():
                    return c / a
    return None


def pool_tokens(side: str, r: dict, art: Path | None, tokens_per_parent: float | None) -> dict:
    """The KV pool in tokens: the reference's from its server log, ours from the engine's cache plan (parents x tokens per
    parent, the v1 records' figure)."""
    if side == "ref":
        for log in ([art.parent.parent / "server.log"] if art else []):
            m = KV_SIZE.search(log.read_text(errors="replace")) if log.is_file() else None
            if m:
                return {"tokens": int(m.group(1).replace(",", "")), "from": str(log)}
        return {"tokens": None, "from": "not measured"}
    cache = str((r.get("engine_config") or {}).get("cache") or r.get("cache") or "")
    m = PLAN.search(cache)
    if m and tokens_per_parent:
        return {"tokens": round(int(m.group(1)) * tokens_per_parent), "parents": int(m.group(1)),
                "from": f"cache plan parent_capacity x {tokens_per_parent} tokens per parent"}
    return {"tokens": None, "from": "not measured"}


def traffic(home: Path, run: str, setting: str | None) -> dict | None:
    """The newest traffic shares of our engine's load in run `run` (stream accounting, kind traffic_shares;
    arc/time_accounting.py): busy time by phase / replies / depth key, client side, with each key's step evidence."""
    best = None
    for i, sha, r in fbr._rows(Path(home) / "runs" / run / "ledger" / "accounting.jsonl"):
        if r.get("kind") != "traffic_shares" or r.get("engine") != "resin" or not isinstance(r.get("shares"), dict):
            continue
        if setting and r.get("setting") not in (None, setting):
            continue
        best = (i, sha, r)
    if best is None:
        return None
    i, sha, r = best
    share = lambda kind: round(sum(v for k, v in r["shares"].items() if k.startswith(kind + "/")), 4)  # noqa: E731
    return {"shares": r["shares"], "evidence": r.get("evidence") or {}, "mixed_share": share("mixed"),
            "decode_share": share("decode"), "prefill_share": share("prefill"), "setting": r.get("setting"),
            "source": {"run": run, "index": i, "sha": sha, "basis": r.get("basis")}}


def mixed_profile(model: str, homes) -> list[dict]:
    """The profile's mixed windows of `model` (replies decoding while a prompt is read): per shape, its traffic key, the
    median step and the drafts and verify rows per step (runs/profile-*/profile/<job>/<shape>.json, the job's spec in
    runs/profile-*/jobs/<job>.json), from every checkout of each home."""
    out: dict[str, dict] = {}
    for home in dict.fromkeys(homes):
        for c in fbr._checkouts(Path(home)):
            for f in sorted(c.glob("runs/profile-*/profile/*/*.json")):
                if f.name == "job_result.json":
                    continue
                try:
                    job = json.loads((f.parent.parent.parent / "jobs" / f"{f.parent.name}.json").read_text())
                    if (job.get("spec") or {}).get("model") != model:
                        continue
                    rec = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                sc = rec.get("scenario") or {}
                if sc.get("kind") != "mixed" or not rec.get("windows"):
                    continue
                w = rec["windows"][0]
                steps, cnt, ms = w.get("steps") or 0, w.get("counters") or {}, sorted(w.get("step_ms") or [])
                if not steps or not ms or "spec_draft_tokens" not in cnt:
                    continue
                key = f"mixed/{sc.get('batch')}/{sc.get('prompt_tokens')}"
                row = {"shape": sc.get("id"), "key": key, "batch": sc.get("batch"), "steps": steps,
                       "median_step_ms": ms[len(ms) // 2], "reply_tokens": sc.get("reply_tokens"),
                       "drafts_per_step": round(cnt["spec_draft_tokens"] / steps, 3),
                       "verify_rows_per_step": round(cnt.get("spec_verify_rows", 0.0) / steps, 3), "file": str(f)}
                if key not in out or (out[key].get("reply_tokens") and not row["reply_tokens"]):
                    out[key] = row  # a shape whose replies hold only their own prompt is the traffic's own
    return list(out.values())


def size_reply_drafts(tr: dict, windows: list[dict], acceptance: float) -> dict:
    """What drafting the replies inside mixed steps would give, from the measured numbers: per profiled mixed shape (its
    traffic share s, its median step m), a reply gets `acceptance` tokens per step instead of 1, for at most the time of
    our own decode step at that many replies (d, the load's decode evidence: the draft, verify and sampling it adds) per
    step. Reply tokens per second while a prompt is read: x acceptance * m / (m + d). Throughput: at most the pure-decode
    share freed (replies finish inside the reads), less the time added to every read, sum s * d / (m + d)."""
    dec = {int(k.split("/")[1]): v.get("mean_step_ms") for k, v in tr["evidence"].items()
           if k.startswith("decode/") and v.get("mean_step_ms")}
    rows, covered, added, gain = [], 0.0, 0.0, 0.0
    for w in windows:
        s = tr["shares"].get(w["key"])
        if not s or not dec:
            continue
        b = min(dec, key=lambda n: abs(n - int(w["batch"] or 1)))
        m, d = w["median_step_ms"], dec[b]
        g = acceptance * m / (m + d)
        rows.append({"key": w["key"], "share": s, "median_step_ms": m, "added_ms": d, "decode_evidence": f"decode/{b}",
                     "reply_rate_x": round(g, 3)})
        covered += s
        added += s * d / (m + d)
        gain += s * g
    if not covered:
        return {"measured": "not measured", "why": "no profiled mixed shape is a key of the load's traffic"}
    return {"shapes": rows, "covered_share": round(covered, 4), "mixed_share": tr["mixed_share"],
            "reply_rate_in_reads_x": round(gain / covered, 3),
            "throughput_pct": {"at_most": round(100 * (tr["decode_share"] - added), 2),
                               "at_least": round(-100 * added, 2)},
            "acceptance_length": acceptance}


def diagnose(model: str, load: int, setting: str | None = None, tokens_per_parent: float | None = 795.9,
             homes=None) -> dict:
    loads = latest_loads(model, load, setting, homes)
    out: dict = {"model": model, "load": load, "setting": setting, "sides": {}}
    for side in ("ours", "ref"):
        if side not in loads:
            out["sides"][side] = {"measured": "not measured"}
            continue
        r, src = loads[side]["record"], loads[side]["source"]
        full = job_result(Path(src["home"]), src["run"], r)
        if full:  # the job's own result: its full point and the engine's plan
            r = {**r, "points": full.get("points") or r.get("points"), "cache": full.get("cache"),
                 "artifacts_dir": r.get("artifacts_dir") or full.get("artifacts_dir")}
            src = {**src, "result": full["_file"]}
        pt = (r.get("points") or [{}])[0]
        art = load_dir(Path(src["home"]), r)
        rec = {"source": src, "measured_at": r.get("t"), "engine": r.get("engine"),
               "setting": (r.get("named_setting") or {}).get("name"),
               **{k: pt.get(k) for k in ("tput_per_gpu", "output_tput_per_gpu", "p50_ttft", "p90_ttft", "p50_itl",
                                         "p90_itl", "p50_intvty", "p90_intvty", "cache_hit_rate", "acceptance_length",
                                         "requests_finished")},
               "pool": pool_tokens(side, r, art, tokens_per_parent), "records": str(art) if art else "not measured"}
        if art:
            rec["load"] = sched_load.analyse(art.parent.parent)
            if side == "ours":
                rec["prefix"] = prefix_counters(art)
                from arc import neon_diag
                csv_path = art / "server_metrics_export.csv"
                if csv_path.is_file():
                    m_csv = neon_diag.parse_server_metrics_csv(csv_path)
                    rec["slabs"] = neon_diag.extract_slab_stats(m_csv)
                    rec["steps"] = neon_diag.extract_step_stats(m_csv)
                rec["engine_config"] = r.get("engine_config") or {}
        if side == "ours":
            rec["traffic"] = traffic(Path(src["home"]), src["run"], rec["setting"])
        out["sides"][side] = rec
    out["profile"] = mixed_profile(model, list(homes or (ROOT, CANONICAL)))
    o, f = out["sides"].get("ours", {}), out["sides"].get("ref", {})
    if "load" in o and "load" in f:
        out["compare"] = sched_load.compare({**o["load"], "cache_hit_rate_server": o.get("cache_hit_rate")},
                                            {**f["load"], "cache_hit_rate_server": f.get("cache_hit_rate")})
    out["levers"] = propose(out)
    return out


def diagnose_pair(ours: Path, ref: Path, label: str, tokens_per_parent: float | None = 795.9) -> dict:
    """The same diagnosis for any two loads of one harness given by their jobs' result.json (ours, the reference's),
    not only the fixed benchmark's ledger: another load profile (e.g. a fixed 4,096-in / 512-out load), labelled as
    such. No traffic shares or profile windows: the rules that need them do not fire."""
    out: dict = {"profile": label, "sides": {}}
    for side, path in (("ours", Path(ours)), ("ref", Path(ref))):
        r = json.loads(path.read_text())
        pt = (r.get("points") or [{}])[0]
        # the job's records sit in the checkout that ran it: the result's own, else any checkout of this repository
        own = next((c for c in path.parents if (c / ".git").exists()), Path(ROOT))
        art = next((c / pt["artifacts"] for c in [own, *fbr._checkouts(Path(ROOT))]
                    if pt.get("artifacts") and (c / pt["artifacts"] / "profile_export.jsonl").is_file()), None)
        rec = {"source": {"result": str(path), "app_id": r.get("app_id")}, "measured_at": None,
               "engine": "vllm" if side == "ref" else "resin", "setting": (r.get("named_setting") or {}).get("name"),
               **{k: pt.get(k) for k in ("tput_per_gpu", "output_tput_per_gpu", "p50_ttft", "p90_ttft", "p50_itl",
                                         "p90_itl", "p50_intvty", "p90_intvty", "cache_hit_rate", "acceptance_length",
                                         "requests_finished")},
               "pool": pool_tokens(side, r, art, tokens_per_parent), "records": str(art) if art else "not measured"}
        if art:
            rec["load"] = sched_load.analyse(art.parent.parent)
            if side == "ours":
                rec["prefix"] = prefix_counters(art)
                from arc import neon_diag
                csv_path = art / "server_metrics_export.csv"
                if csv_path.is_file():
                    m_csv = neon_diag.parse_server_metrics_csv(csv_path)
                    rec["slabs"] = neon_diag.extract_slab_stats(m_csv)
                    rec["steps"] = neon_diag.extract_step_stats(m_csv)
                rec["engine_config"] = r.get("engine_config") or {}
        out["sides"][side] = rec
    o, f = out["sides"]["ours"], out["sides"]["ref"]
    if "load" in o and "load" in f:
        out["compare"] = sched_load.compare({**o["load"], "cache_hit_rate_server": o.get("cache_hit_rate")},
                                            {**f["load"], "cache_hit_rate_server": f.get("cache_hit_rate")})
    out["levers"] = propose(out)
    return out


def _mul(a, b):
    return a * b if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def _ratio(a, b):
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None


def prefix_counters(art: Path | None) -> dict | None:
    """Our server's prefix-cache counters over the load (aiperf's server-metrics export, JSON or CSV:
    agentx_metrics.export_metrics; a load pulled back from Modal usually has only the CSV): lookups' hits and misses,
    LRU entries (mean, max) and evictions."""
    if not art:
        return None
    from arc import agentx_metrics
    try:
        m, _src = agentx_metrics.export_metrics(art)
    except ValueError:
        return None
    if not m:
        return None
    def stats(name):
        series = (m.get(name) or {}).get("series") or [{}]
        return series[0].get("stats") or {}
    out = {"hits": stats("resin:prefix_cache_hits").get("total"), "misses": stats("resin:prefix_cache_misses").get("total"),
           "entries_mean": stats("resin:prefix_cache_entries").get("avg"),
           "entries_max": stats("resin:prefix_cache_entries").get("max"),
           "evictions": stats("resin:prefix_cache_evictions").get("total")}
    return out if out["hits"] is not None else None


def reuse_failure(o: dict, f: dict) -> str | None:
    """Our cache holds entries and never matches while the reference hits on the same load: a matching rule, not
    capacity (e.g. a snapshot only at a prompt's end, which a lookup capped at the prompt's length - 1 can never use
    for a repeated or a partly shared prompt; resources/prefix.rs find)."""
    pc, hit, ref_hit = o.get("prefix") or {}, o.get("cache_hit_rate"), f.get("cache_hit_rate")
    if not pc or not isinstance(hit, (int, float)) or not isinstance(ref_hit, (int, float)):
        return None
    lookups = (pc.get("hits") or 0) + (pc.get("misses") or 0)
    if hit <= 0.05 and ref_hit >= 0.5 and lookups and (pc.get("entries_mean") or 0) >= 16:
        return (f"{int(pc.get('hits') or 0)} hits in {int(lookups)} lookups (hit rate {hit}) while the reference hit "
                f"{ref_hit} on the same load, with {pc.get('entries_mean'):.0f} entries held on average")
    return None


def propose(d: dict) -> list[dict]:
    """The levers in order, each with the rule and the numbers that put it there."""
    o, f = d["sides"].get("ours", {}), d["sides"].get("ref", {})
    levers = []
    hit, ref_hit = o.get("cache_hit_rate"), f.get("cache_hit_rate")
    pools = (o.get("pool") or {}).get("tokens"), (f.get("pool") or {}).get("tokens")
    failed = reuse_failure(o, f)
    if failed:
        levers.append({"lever": "prefix reuse short of a prompt's end (repeated and partly shared prompts)",
                       "lane": "sched", "why": failed + f"; TTFT p50 {o.get('p50_ttft')} s against {f.get('p50_ttft')} s",
                       "rule": "our hit rate 0.05 or less with entries held, the reference's 0.5 or more on the same "
                               "load: the cache does not match, it is not short of room (the KV capacity levers wait)"})
    elif (
        (isinstance(hit, (int, float)) and hit < 0.9)
        or (isinstance(hit, (int, float)) and isinstance(ref_hit, (int, float)) and hit < ref_hit - 0.025)
        or ((o.get("prefix") or {}).get("evictions") or 0) > 0
    ):
        from arc import neon_diag
        slab_diag = neon_diag.audit_cache_slabs(o.get("slabs"), o.get("engine_config") or {}, o, f)
        if slab_diag and slab_diag.get("code") == "kv_window_slab_bloat" and slab_diag.get("lever"):
            lv = slab_diag["lever"]
            levers.append({
                "lever": "Shrink sliding-window cache rings (chunk size and GPU memory share)",
                "lane": "sched",
                "why": slab_diag["plain_summary"],
                "rule": lv["rule"],
                "prediction": lv["prediction"],
                "config_patch": lv.get("config_patch"),
            })
        equal = isinstance(ref_hit, (int, float)) and abs(hit - ref_hit) < 0.05 and None not in pools and \
            abs(pools[0] - pools[1]) / max(pools) < 0.05 if isinstance(hit, (int, float)) else False
        why = (f"hit rate {hit:.3f} (reference {ref_hit if ref_hit is not None else 'not measured'}); pools "
               f"{pools[0]} / {pools[1]} tokens" if isinstance(hit, (int, float))
               else f"prefix evictions {(o.get('prefix') or {}).get('evictions')}; pools {pools[0]} / {pools[1]} tokens")
        rule = ("hit rate under 0.9 or >2.5 pts below reference / nonzero evictions"
                + (" on equal pools at the reference's hit rate" if equal else ""))
        kv = [{"lever": "host-DRAM prefix tier (write_through)", "lane": "sched", "why": why, "rule": rule,
               "first_because": "both engines thrash on equal pools; the reference's recipe has no host tier"
               if equal else None},
              {"lever": "KV capacity: KV dtype and pool size", "lane": "sched", "why": why, "rule": rule},
              {"lever": "KV retention: evict the conversation least likely to return", "lane": "sched", "why": why,
               "rule": rule}]
        levers += kv if equal else [kv[1], kv[2], kv[0]]
    # Pure-decode vs live-interactivity freeze check: distinguish prefill-induced decode starvation
    # (mixed_steps=false) from genuine decode step slowness before attributing the gap to decode kernels.
    from arc import neon_diag
    freeze_diag = neon_diag.audit_prefill_freeze(
        o.get("steps"),
        o.get("engine_config") or {},
        {**o, "conc": d.get("load") or 16},
        f,
    )
    prefill_frozen = bool(freeze_diag and freeze_diag.get("code") == "prefill_freeze_decode_starvation" and freeze_diag.get("lever"))
    if prefill_frozen:
        lv = freeze_diag["lever"]
        levers.append({
            "lever": "coordinated mixed steps with bucket-aligned prefill budget",
            "lane": "sched",
            "why": freeze_diag["plain_summary"],
            "rule": lv["rule"],
            "prediction": lv["prediction"],
            "config_patch": lv.get("config_patch"),
        })
    tr, windows, a_o = o.get("traffic") or {}, d.get("profile") or [], o.get("acceptance_length")
    mixed = tr.get("mixed_share")
    if isinstance(mixed, (int, float)) and mixed >= 0.3 and windows and all(w["drafts_per_step"] == 0 for w in windows) \
            and isinstance(a_o, (int, float)) and a_o > 1.2:
        size = size_reply_drafts(tr, windows, a_o)
        rate = size.get("reply_rate_in_reads_x")
        levers.append({"lever": "replies keep drafting while a prompt is read (drafts in mixed steps)", "lane": "sched",
                       "why": f"{mixed:.1%} of busy time is mixed steps (traffic shares, {tr['source']['basis']}) and the "
                              f"profile's {len(windows)} mixed windows run 0 drafts per step, so each reply gets 1 token "
                              f"per {min(w['median_step_ms'] for w in windows):.0f}-"
                              f"{max(w['median_step_ms'] for w in windows):.0f} ms step against {a_o} per decode step; "
                              + (f"sized: reply tokens per second during reads x{rate} on {size['covered_share']:.1%} "
                                 f"of busy time, throughput {size['throughput_pct']['at_least']:+.1f}% to "
                                 f"{size['throughput_pct']['at_most']:+.1f}%" if rate else "not sized: " + size["why"]),
                       "rule": "mixed steps 0.3 or more of busy time and 0 drafts per mixed step, with drafts accepted "
                               "in decode steps (acceptance over 1.2)",
                       "size": size})
    c = (d.get("compare") or {})
    r_o, r_f = (c.get("ours") or {}).get("s_per_1k"), (c.get("ref") or {}).get("s_per_1k")
    if (x := _ratio(r_o, r_f)) and x > 1.5:
        levers.append({"lever": "prompt reading at depth (attention kernel)", "lane": "kernels",
                       "why": f"{r_o} s per 1k re-read tokens against the reference's {r_f} ({x:.1f}x)",
                       "rule": "re-reads over 1.5x slower per token than the reference's"})
    a_o, a_f = o.get("acceptance_length"), f.get("acceptance_length")
    step_o, step_f = (_mul(o.get("p50_itl"), a_o), _mul(f.get("p50_itl"), a_f))
    if (x := _ratio(step_o, step_f)) and x > 1.3 and not prefill_frozen:
        levers.append({"lever": "decode step time (ITL x acceptance)", "lane": "step",
                       "why": f"p50 ITL x acceptance length: {1000 * step_o:.1f} ms per decode step against the "
                              f"reference's {1000 * step_f:.1f} ({x:.2f}x; ITL {o.get('p50_itl')} vs {f.get('p50_itl')} s,"
                              f" acceptance {a_o} vs {a_f})",
                       "rule": "a decode step (p50 ITL x acceptance length) over 1.3x the reference's"})
    if (x := _ratio(a_o, a_f)) and x < 0.9:
        levers.append({"lever": "draft verification: rejection sampling at temperature > 0", "lane": "specdec",
                       "why": f"acceptance length {a_o} against the reference's {a_f} with the same drafter ({x:.2f}x)",
                       "rule": "acceptance under 0.9x the reference's with the same drafter"})
    share = ((o.get("load") or {}).get("stalls") or {}).get("share") or {}
    if share and share.get("reread", 1) < 0.3:
        levers.append({"lever": "mixed steps with a step-time budget", "lane": "sched",
                       "why": f"re-reads are {share.get('reread')} of reply stalls: the step order is what is left",
                       "rule": "re-reads under 0.3 of reply stalls"})
    return levers


NUMBERS = ("tput_per_gpu", "output_tput_per_gpu", "p50_ttft", "p90_ttft", "p50_intvty", "p90_intvty", "cache_hit_rate",
           "acceptance_length", "requests_finished")
OPEN = ("proposed", "staffed", "testing")
# the phase each lever's lane works in, as the orchestrator names them (arc/orchestrator.py LANE_OF_NOTE)
PHASE = {"host-DRAM prefix tier (write_through)": "prefill", "KV capacity: KV dtype and pool size": "prefill",
         "Shrink sliding-window cache rings (chunk size and GPU memory share)": "prefill",
         "coordinated mixed steps with bucket-aligned prefill budget": "prefill",
         "KV retention: evict the conversation least likely to return": "prefill",
         "prompt reading at depth (attention kernel)": "attention",
         "draft verification: rejection sampling at temperature > 0": "weights (GEMM + MoE)",
         "mixed steps with a step-time budget": "prefill",
         "replies keep drafting while a prompt is read (drafts in mixed steps)": "prefill",
         "prefix reuse short of a prompt's end (repeated and partly shared prompts)": "prefill",
         "decode step time (ITL x acceptance)": "decode"}
# what each lever claims to move, and which way (the invention step's T2-T4 read it: a counter an open lever targets is
# not a new gap; a rejected lever whose target moved its way is a failed cause model, arc/invent.py T3)
TARGETS = {"host-DRAM prefix tier (write_through)": {"cache_hit_rate": "up", "reread_share": "down"},
           "KV capacity: KV dtype and pool size": {"cache_hit_rate": "up", "pool_tokens": "up",
                                                   "config:kv_dtype": "", "config:gmu": ""},
           "Shrink sliding-window cache rings (chunk size and GPU memory share)": {
               "cache_hit_rate": "up", "prefix_cache_evictions": "down", "config:chunk": "", "config:gmu": ""},
           "coordinated mixed steps with bucket-aligned prefill budget": {
               "p90_intvty": "up", "p90_itl": "down", "p90_ttft": "down",
               "config:mixed_steps": "", "config:prefill_budget_while_decoding": ""},
           "KV retention: evict the conversation least likely to return": {"cache_hit_rate": "up"},
           "prompt reading at depth (attention kernel)": {"reread_s_per_1k": "down"},
           "draft verification: rejection sampling at temperature > 0": {"acceptance_length": "up",
                                                                         "config:draft_sample_method": ""},
           "mixed steps with a step-time budget": {"p90_itl": "down", "config:chunk": ""},
           "replies keep drafting while a prompt is read (drafts in mixed steps)": {"drafts_per_mixed_step": "up",
                                                                                   "p90_itl": "down"},
           "prefix reuse short of a prompt's end (repeated and partly shared prompts)": {
               "cached_tokens_per_request": "up", "ttft_outliers": "down"},
           "decode step time (ITL x acceptance)": {"p50_itl": "down"}}


def numbers(done: dict) -> dict:
    pt = (done.get("points") or [{}])[0]
    return {k: pt.get(k) for k in NUMBERS}


def outcome(base: dict, now: dict, gate: str | None) -> tuple[str, dict, str]:
    """A lever's measured effect: its setting's scored load against the load it was proposed from (same benchmark, same
    load). rejected: throughput 3% or more lower, or p90 TTFT more than 10% worse; confirmed: throughput 3% or more
    higher and its setting's quality gate passed; neutral: in between; a gain whose gate has not passed stays testing."""
    delta = {}
    for k in NUMBERS:
        a, b = base.get(k), now.get(k)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
            delta[k] = round(100 * (b / a - 1), 1)
    t, ttft = delta.get("tput_per_gpu"), delta.get("p90_ttft")
    if t is None:
        return "testing", delta, "the load has no throughput: no outcome"
    if t <= -3:
        return "rejected", delta, f"throughput {t:+.1f}% (3% or more lower)"
    if ttft is not None and ttft > 10:
        return "rejected", delta, f"p90 TTFT {ttft:+.1f}% (more than 10% worse)"
    if t < 3:
        return "neutral", delta, f"throughput {t:+.1f}% (within 3%)"
    if gate != "passed":
        return "testing", delta, f"throughput {t:+.1f}%, but its quality gate is {gate or 'not recorded'}"
    return "confirmed", delta, f"throughput {t:+.1f}%, p90 TTFT {ttft if ttft is not None else 'not measured'}%, gate passed"


def artifacts_of(model: str, load: int, setting: str | None, homes=None) -> tuple[Path | None, dict]:
    """A setting's latest scored load at `load` users: its records folder and its job's own result (as diagnose finds
    them)."""
    got = latest_loads(model, load, setting, homes).get("ours")
    if not got:
        return None, {}
    r, src = got["record"], got["source"]
    full = job_result(Path(src["home"]), src["run"], r)
    if full:
        r = {**r, "points": full.get("points") or r.get("points"), "artifacts_dir": r.get("artifacts_dir") or
             full.get("artifacts_dir")}
    return load_dir(Path(src["home"]), r), full


def read_curve(homes=None) -> Path | None:
    """The latest measured prompt-reading curve of our engine at 8,192 tokens a step (a chunk-bench record)."""
    found = []
    for home in dict.fromkeys(homes or (ROOT, CANONICAL)):
        for f in Path(home).glob("runs/bench-*/chunk-bench-*.json"):
            if f.name.endswith(".apps.jsonl"):
                continue
            try:
                r = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if ((r.get("result") or r).get("chunks") or {}).get("8192", {}).get("steps"):
                found.append((f.name, f))
    return max(found)[1] if found else None


def explain_measured(model: str, load: int, measured: list[dict], states: dict, now: tuple, homes=None) -> list[dict]:
    """A lever whose load came out rejected or neutral is explained term by term against the load it was measured
    against (arc.sched_account: uncached, computed, re-read after retraction, the depth mix, the excess, the copies),
    so a mismatch -- the lever moved what it aimed at and throughput did not follow -- names what ate the gain."""
    from arc import sched_account
    out = []
    art, full = now
    for m in measured:
        if m["verdict"] not in ("rejected", "neutral"):
            continue
        base_setting = ((states.get(m["lever"]) or {}).get("baseline") or {}).get("setting")
        base_art, _ = artifacts_of(model, load, base_setting, homes) if base_setting else (None, {})
        if not art or not base_art:
            out.append({"lever": m["lever"], "explanation": "not measured: a load's records were not found"})
            continue
        e = sched_account.explain(base_art, art, read_curve(homes), (full or {}).get("host_tier"))
        out.append({"lever": m["lever"], "against": base_setting, "ate_the_gain": e["ate_the_gain"],
                    "terms": e["terms"], "excess_explained_by_re_read_s": e.get("excess_explained_by_re_read_s"),
                    "base": e["base"], "now": e["now"], "curve": e.get("curve", "not measured"),
                    "host_tier_copies": e["host_tier_copies"]})
    return out


def lever_states(read) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in read("levers"):
        if r.get("lever"):
            out.setdefault(r["lever"], {}).update({k: v for k, v in r.items() if k not in ("t", "kind")})
    return out


def after_load(rid: str, model: str, load: int, done: dict, record, read, homes=None) -> dict:
    """After a scored load lands in run `rid` (ours or the reference's; `done` is its load_done as stamped):
    1. if it is ours, each open lever tried as this load's setting (attach) gets its outcome against the load it was
       proposed from: the change in each number, the verdict and why;
    2. this load is diagnosed against the other engine's latest at the same load, and the levers, ranked, are recorded
       as proposals in the orchestrator's own shape (lever_proposed: lane, phase, evidence), each with the numbers and
       the rule that fired, so the lane that owns each is staffed on it; a lever already on record gets the new
       diagnosis (lever_diagnosed), its status untouched, when its loads, rank or evidence changed; the same diagnosis is
       never recorded twice.
    `record(stream, rec)` and `read(stream)` are the run's ledger."""
    side = "ref" if done.get("engine") == "vllm" else "ours"
    setting = (done.get("named_setting") or {}).get("name") if side == "ours" else None
    now = numbers(done)
    states = lever_states(read)
    measured = []
    if side == "ours" and setting:
        gate = (done.get("named_setting") or {}).get("gate")
        for lever, st in states.items():
            if st.get("setting") != setting or st.get("status") not in OPEN or not st.get("baseline"):
                continue
            verdict, delta, why = outcome(st["baseline"], now, gate)
            record("levers", {"kind": "lever_status", "lever": lever, "status": verdict, "lane": st.get("lane"),
                              "outcome": {"verdict": verdict, "why": why, "against": st["baseline"], "measured": now,
                                          "delta_pct": delta, "gate": gate, "load_done_at": done.get("t")},
                              "evidence": f"{setting} at {load} users against {st['baseline'].get('setting')}: "
                                          f"throughput/GPU {delta.get('tput_per_gpu')}%, p90 TTFT "
                                          f"{delta.get('p90_ttft')}%, p90 interactivity {delta.get('p90_intvty')}%, "
                                          f"hit rate {delta.get('cache_hit_rate')}%: {verdict} ({why})"})
            measured.append({"lever": lever, "verdict": verdict, "why": why})
    d = diagnose(model, load, setting, homes=homes)
    this = d["sides"].get(side) or {}
    if this.get("measured_at") != done.get("t"):
        return {"measured": measured, "proposed": [], "why": "the diagnosis did not find this load as the latest"}
    explained = []
    if measured:
        explained = explain_measured(model, load, measured, states, artifacts_of(model, load, setting, homes), homes)
        for x in explained:
            record("levers", {"kind": "lever_explained", "lever": x["lever"], "explanation": x,
                              "evidence": f"{setting} against {x.get('against')}: {x.get('ate_the_gain')} "
                                          f"({json.dumps(x.get('terms'))})"})
    ours, ref = (d["sides"].get("ours") or {}), (d["sides"].get("ref") or {})
    key = {s: ((d["sides"].get(s) or {}).get("source") or {}).get("sha", "")[:16] for s in ("ours", "ref")}
    base = {**numbers({"points": [ours]}), "setting": ours.get("setting")} if ours.get("measured_at") else None
    src = f"arc.sched_loop: {ours.get('setting') or 'ours'} against {ref.get('engine') or 'the reference'} at {load} users"
    proposed, again = record_levers(d["levers"], key, base, src, record, states)
    return {"measured": measured, "explained": explained, "proposed": proposed, "diagnosed_again": again,
            "diagnosis": d,
            "levers": [x["lever"] for x in d["levers"]]}


def record_levers(levers: list[dict], key: dict, base: dict | None, src: str, record, states: dict) -> tuple[list, list]:
    """The ranked levers into a run's levers stream: new ones as lever_proposed (the orchestrator's shape), known ones
    re-diagnosed when their loads, rank or evidence changed. Returns (proposed, diagnosed again)."""
    proposed, again = [], []
    for rank, lv in enumerate(levers, 1):
        evidence = f"{lv['why']}. Rule: {lv.get('rule')}." + (f" First: {lv['first_because']}." if lv.get("first_because")
                                                              else "")
        common = {"lever": lv["lever"], "lane": lv["lane"], "rank": rank, "rule": lv.get("rule"),
                  "diagnosis_evidence": evidence, "diagnosis": key}
        st = states.get(lv["lever"])
        if st is None:
            record("levers", {"kind": "lever_proposed", **common, "evidence": evidence, "phase": PHASE.get(lv["lever"]),
                              "targets": TARGETS.get(lv["lever"], {}),
                              "regime": None, "est_gain_pct": None, "status": "proposed", "source": src,
                              "baseline": base})
            proposed.append(lv["lever"])
        elif (st.get("diagnosis"), st.get("rank"), st.get("diagnosis_evidence")) != (key, rank, evidence):
            # new loads, or new rules; a lever past proposed keeps its own evidence (its trial, its outcome) on the page
            record("levers", {"kind": "lever_diagnosed", **common,
                              **({"evidence": evidence} if st.get("status") == "proposed" else {})})
            again.append(lv["lever"])
    return proposed, again


def attach(record, read, lever: str, setting: str, by: str, baseline: dict | None = None) -> None:
    """A lever is being tried as a named setting: its outcome is measured when a scored load of that setting lands,
    against the load the lever was proposed from (or `baseline`)."""
    st = lever_states(read).get(lever) or {}
    if not (baseline or st.get("baseline")):
        raise SystemExit(f"{lever}: no load to measure it against (propose it from a load first, or give --against)")
    record("levers", {"kind": "lever_status", "lever": lever, "status": "testing", "setting": setting,
                      "lane": st.get("lane"), "evidence": f"tried as setting {setting} ({by})",
                      **({"baseline": baseline} if baseline else {})})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["diagnose", "propose", "attach", "pair"])
    ap.add_argument("--model")
    ap.add_argument("--load", type=int)
    ap.add_argument("--setting")
    ap.add_argument("--rid", help="propose / attach: the run whose levers stream gets the records")
    ap.add_argument("--lever", help="attach: the lever's name")
    ap.add_argument("--by", default="the sched lane", help="attach: who tries it")
    ap.add_argument("--against", help="attach: the setting whose latest scored load at --load is the baseline")
    ap.add_argument("--ours", help="pair: our load's job result.json")
    ap.add_argument("--ref", help="pair: the reference's job result.json")
    ap.add_argument("--label", help="pair: what load this is (not the fixed benchmark)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.what == "pair":
        d = diagnose_pair(Path(a.ours), Path(a.ref), a.label or "a load pair")
        if a.rid:  # record the ranked levers in that run, labelled with the profile
            from arc import ledger
            record = lambda stream, r: ledger.append(a.rid, stream, r)  # noqa: E731
            states = lever_states(lambda stream: ledger.read(a.rid, stream))
            key = {"ours": d["sides"]["ours"]["source"]["app_id"], "ref": d["sides"]["ref"]["source"]["app_id"]}
            base = {**numbers({"points": [d["sides"]["ours"]]}), "profile": d["profile"]}
            d["recorded"] = record_levers(d["levers"], key, base, f"arc.sched_loop pair: {d['profile']}", record,
                                          states)
        text = json.dumps(d, indent=1, default=str)
        if a.out:
            Path(a.out).write_text(text)
        print(text)
        return
    if a.what in ("propose", "attach"):
        from arc import ledger
        record = lambda stream, r: ledger.append(a.rid, stream, r)  # noqa: E731
        read = lambda stream: ledger.read(a.rid, stream)  # noqa: E731
        model = a.model or json.loads((ledger.ROOT / "runs" / a.rid / "spec.json").read_text())["model"]
        if a.what == "attach":
            base = None
            if a.against:
                r = latest_loads(model, a.load, a.against).get("ours", {}).get("record")
                if not r:
                    raise SystemExit(f"no scored load of {a.against} at {a.load} users")
                base = {**numbers(r), "setting": a.against}
            attach(record, read, a.lever, a.setting, a.by, base)
            return
        done = latest_loads(model, a.load, a.setting).get("ours", {}).get("record")
        if not done:
            raise SystemExit(f"no scored load of {a.setting or 'our engine'} at {a.load} users for {model}")
        print(json.dumps(after_load(a.rid, model, a.load, done, record, read), indent=1))
        return
    d = diagnose(a.model, a.load, a.setting)
    text = json.dumps(d, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
