"""A model's results for the customer (/app/models/<slug>/results): ours against the reference engine on the standard
benchmark at the same load, every standard metric with its record, quality per setting with the rule, what the app did
to get there (the engine builds and settings measured, and the levers with a measured outcome), and what is live.

Nothing here is new data: it is the stage pages' evidence join (arc/stages_app.py) read for one model, every number
with the run, file and record it comes from. A number that is not measured is not shown; a box with nothing says so.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from arc import stages_app

# the models the Results page covers: their results run (built by hand from the result files) names the model's machine
MODELS = {"inkling-2-mini": ("thinkingmachines/Inkling-2-Mini", "inkling-2-mini-h200x1-1203"),
          "deepseek-v4.1-flash": ("deepseek-ai/DeepSeek-V4.1-Flash", "dsv41-h200")}
# (key, label, better, unit, scale) - every standard metric of a fixed-benchmark load
METRICS = [("tput_per_gpu", "Total tok/s/GPU", "higher", "tok/s/GPU", 1), ("output_tput_per_gpu", "Output tok/s/GPU", "higher", "tok/s/GPU", 1),
           ("p50_intvty", "Interactivity p50", "higher", "tok/s/user", 1), ("p90_intvty", "Interactivity p90", "higher", "tok/s/user", 1),
           ("p50_ttft", "TTFT p50", "lower", "s", 1), ("p90_ttft", "TTFT p90", "lower", "s", 1),
           ("p50_itl", "ITL p50", "lower", "ms", 1000), ("p90_itl", "ITL p90", "lower", "ms", 1000),
           ("cache_hit_rate", "Prefix cache hit rate", None, "%", 100), ("acceptance_length", "Acceptance length", None, "tokens", 1)]
RULE = "a benchmark passes when ours is at most 1.0 point below the reference engine on the same questions; a higher score always passes"


def _points(run: str) -> list[dict]:
    from arc import app_api   # the results runs' own points (the page's pareto), with the fixed-benchmark runs' loads
    pts = [{**p, "_fixed": True} for p in stages_app.fixed_points(run)] + app_api.results_points(run)
    out, seen = [], set()
    # one measurement shown once: the fixed-benchmark run's own record (it has every metric and its line) before a copy of it
    for p in sorted(pts, key=lambda p: not p.get("_fixed")):
        key = (p.get("role"), p.get("conc"), p.get("tput_per_gpu"), p.get("p90_ttft"))
        if key in seen:
            continue
        seen.add(key)
        if p.get("valid") is False or not str(p.get("mode") or "").startswith("official") or not stages_app._num(p.get("tput_per_gpu")):
            continue
        m = dict(p.get("metrics") or {})
        for k, *_ in METRICS:   # a results run's point carries its metrics flat
            if k not in m and stages_app._num(p.get(k)) is not None:
                m[k] = p[k]
        out.append({**p, "metrics": m})
    return out


def _src(p: dict) -> dict:
    return {"run": p.get("run_id"), "file": str(p.get("source") or "").split(" (")[0] or None, "line": p.get("line"), "t": p.get("t"),
            "setting": p.get("setting"), "commit": p.get("commit"), "tag": p.get("tag"), "note": p.get("measured_note") or p.get("note"),
            "forced_acceptance": p.get("forced_acceptance"),
            **({"duration_s": p.get("duration_s")} if p.get("duration_s") else {})}


def results(slug: str) -> dict:
    if slug not in MODELS:
        raise KeyError(slug)
    model, run = MODELS[slug]
    d = stages_app.run_dir(run)
    _, gpu, count = stages_app._model_hw(run, d) if d else (model, None, None)
    pts = _points(run)
    reg0 = stages_app.settings_registry(run)
    rel0 = next((g for g in reg0 if g["name"] == "release" and g["gate"] == "passed"), None)
    newest = {}
    # ours at each load is the release's (its setting) when it has one there, else the newest load of ours: a later load of
    # another setting (release-hosttier, Dec 4 02:15) is that setting's, shown under what the app did, not the release's
    is_rel = lambda p: bool(rel0) and p.get("setting") == rel0["name"]  # noqa: E731
    for p in sorted(pts, key=lambda p: (p["role"] == "ours" and is_rel(p), p.get("t") or 0, bool(p.get("_fixed")))):
        newest[(p["role"], p.get("conc"))] = p
    # the headline load first (InferenceX AgentX's official 16 users: the hero, the candidates, the Launch tile read
    # comparison[0]); the other loads of the sweep follow in order (the sweep chart and the per-load row show them all)
    loads = sorted({c for (role, c) in newest if role == "ours" and ("reference", c) in newest}, key=lambda c: (c != HEADLINE_USERS, c))
    comparison = []
    for c in loads:
        o, r = newest[("ours", c)], newest[("reference", c)]
        rows = []
        for k, label, better, unit, scale in METRICS:
            ov, rv = stages_app._num(o["metrics"].get(k)), stages_app._num(r["metrics"].get(k))
            if ov is None and rv is None:
                continue
            ratio = round(ov / rv, 3) if ov is not None and rv and better else None
            rows.append({"key": k, "label": label, "better": better, "unit": unit, "ours": None if ov is None else round(ov * scale, 4),
                         "reference": None if rv is None else round(rv * scale, 4), "ratio": ratio,
                         "forced": k == "acceptance_length" and o.get("forced_acceptance") is not None})
        comparison.append({"conc": c, "rows": rows, "ours": _src(o), "reference": _src(r), "reference_engine": r.get("engine"),
                           "cost": {"ours": _cost(o), "reference": _cost(r)}})
    # quality per setting and serving config (the stage pages' join), the release's own first
    try:
        st = stages_app.stages(run)
    except FileNotFoundError:
        st = {"stages": []}
    v4 = next((s for s in st["stages"] if s["id"] == "v4"), {})
    groups = [{k: f.get(k) for k in ("title", "value", "note", "setting", "config", "registry_gate", "sessions")}
              for f in v4.get("findings") or [] if f.get("sessions")]
    reg = stages_app.settings_registry(run)
    rel = next((g for g in reg if g["name"] == "release" and g["gate"] == "passed"), None)
    # what the app did: each named setting with its gate and its measured speed; ours on the standard benchmark over time
    settings = []
    for g in reg:
        speed = [p for p in pts if p["role"] == "ours" and p.get("setting") == g["name"]]
        q = [x for x in groups if x["setting"] == g["name"]]
        settings.append({"name": g["name"], "label": g.get("label") or g["name"], "gate": g["gate"], "engine_commit": g.get("engine_commit"), "source": g["source"],
                         "quality": [{"config": (x.get("config") or [None])[0], "value": x["value"]} for x in q],
                         "speed": [{"conc": p.get("conc"), "tput_per_gpu": p["metrics"].get("tput_per_gpu"), "source": _src(p)} for p in speed]})
    history = [{"conc": p.get("conc"), "tput_per_gpu": p["metrics"].get("tput_per_gpu"), "p90_ttft": p["metrics"].get("p90_ttft"),
                "source": _src(p)} for p in sorted(pts, key=lambda p: p.get("t") or 0) if p["role"] == "ours"]
    levers = _levers(run)
    return {"slug": slug, "model": model, "gpu": gpu, "count": count, "run": run, "reference_engine": comparison[0]["reference_engine"] if comparison else None,
            "release": rel and {"setting": rel["name"], "engine_commit": rel.get("engine_commit"), "source": rel["source"],
                                "superseded": rel.get("superseded") or []},
            "comparison": comparison, "quality": {"rule": RULE, "rule_doc": quality_rule(), "groups": groups}, "settings": settings, "history": history,
            "levers": levers, "live": _live(run, model), "market": market(model),
            "candidates": _candidates(model, pts, reg, groups), "sweep": _sweep(run, pts), "findings": _findings(model)}


def _findings(model: str) -> list[dict]:
    """Open correctness findings on this model's launch line (arc/alerts.py quality_open): said wherever the model is."""
    try:
        from arc import alerts
        stem = "launch-" + model.split("/")[-1].lower().replace(".", "-")
        return [{"scope": o["subject"].split(":", 1)[1], "title": (o["evidence"][-1] or {}).get("title"), "since": (o["evidence"][0] or {}).get("t")}
                for o in alerts._quality_open() if o["firing"] and o["subject"].split(":", 1)[0].startswith(stem)]
    except Exception:  # noqa: BLE001  (an unreadable stream is not a finding)
        return []


from arc.fixed_benchmark import GOAL_LOADS  # noqa: E402

SWEEP_LOADS = GOAL_LOADS   # the goal's loads (the owner, Dec 4 09:3x: "no 32 or 64 users"; was InferenceX's ladder to 128)


HEADLINE_USERS = 16   # InferenceX AgentX's official load (docs/benchmark_fixed.md), the load the page's claims lead with


def _sweep(run: str, pts: list[dict]) -> dict:
    """The load sweep, from the ledger records only: for each setting of ours and for the reference, the newest valid
    point at each concurrency (throughput per GPU against interactivity per user, the InferenceX chart), each with its
    record; and which concurrencies have a load started and no result yet (from stages_app.pending: "measuring").
    Nothing is interpolated: a load not measured has no point."""
    import re as _re
    def pick(rows):
        best: dict = {}
        for p in sorted(rows, key=lambda p: p.get("t") or 0):
            m = p.get("metrics") or {}
            if stages_app._num(m.get("tput_per_gpu")) is None:
                continue
            best[p.get("conc")] = {"conc": p.get("conc"), "tput_per_gpu": m.get("tput_per_gpu"), "p90_intvty": m.get("p90_intvty"),
                                   "p90_ttft": m.get("p90_ttft"), "source": _src(p),
                                   **({"duration_s": p.get("duration_s")} if p.get("duration_s") else {}),
                                   # a published row with the fixed benchmark's config (stages_app.fixed_points): said so
                                   **({"published": p.get("published_source") or True} if p.get("published") else {})}
        return [best[c] for c in sorted(best, key=lambda c: c or 0)]
    ours: dict = {}
    for p in pts:
        if p["role"] == "ours" and p.get("setting"):
            ours.setdefault(p["setting"], []).append(p)
    measuring: list = []   # loads started with no result yet: {side, setting, conc} (stages_app.pending, its "what")
    try:
        for q in stages_app.pending(run):
            m = _re.search(r"fixed benchmark, (ours|vllm)(?:, setting ([^,]+))?, (\d+) users", str(q.get("what") or ""))
            if m:
                # measuring once the load's GPU lease is acquired (load_start), queued while it waits (load_queued): the
                # sched lane's state (lane-inkling-sweep f8b3c029); older pending items without it were all started loads
                measuring.append({"side": "ours" if m.group(1) == "ours" else "reference", "setting": m.group(2), "conc": int(m.group(3)),
                                  "since": q.get("since"), "run": q.get("run_id"), "state": q.get("state") or "measuring"})
    except Exception:  # noqa: BLE001  (no pending list: nothing is said to be measuring)
        measuring = []
    return {"loads": list(SWEEP_LOADS), "ours": {k: pick(v) for k, v in ours.items()},
            "reference": pick([p for p in pts if p["role"] == "reference"]), "measuring": measuring,
            "benchmark": "InferenceX AgentX, official mode"}


def _candidates(model: str, pts: list[dict], reg: list[dict], groups: list[dict]) -> list[dict]:
    """Every named setting's scored load on the fixed benchmark, newest per setting and load, against the reference's
    newest load at the same concurrency: the standard metrics, the setting's gate (the registry's, and its quality by the
    rule in force on its own serving config), and the launch rule's verdict, launchable or the shortfall. The rule is the
    launch code's own (infra/launcher/launch.py launch_rule: the owner, 2026-12-04 01:05, "We don't launch a product that
    fails": its gate passed and its total tok/s/GPU at or above vLLM's at the same load)."""
    try:
        from infra.launcher import launch as L
    except Exception:  # noqa: BLE001  (the launch code is optional to this page: the rule is then worked out the same way here)
        L = None
    gate_of = {g["name"]: g for g in reg}
    newest: dict = {}
    for p in sorted((p for p in pts if p["role"] == "ours" and p.get("setting")), key=lambda p: p.get("t") or 0):
        newest[(p["setting"], p.get("conc"))] = p
    refs: dict = {}
    for p in sorted((p for p in pts if p["role"] == "reference"), key=lambda p: p.get("t") or 0):
        refs[p.get("conc")] = p
    out = []
    for (setting, conc), o in sorted(newest.items(), key=lambda kv: -(kv[1].get("t") or 0)):
        r = refs.get(conc)
        g = gate_of.get(setting) or {}
        # its quality by the rule in force: every block of this setting (its own serving config first; the same setting on
        # another engine than the registry's is its own block, named so)
        q = sorted((x for x in groups if x.get("setting") == setting or str(x.get("setting") or "").startswith(f"{setting} on engine ")),
                   key=lambda x: (x.get("setting") != setting, not any("own serving config" in str(c) for c in x.get("config") or [])))
        rows = []
        for k, label, better, unit, scale in METRICS:   # every standard metric of the load (the page compares them all)
            ov, rv = stages_app._num(o["metrics"].get(k)), stages_app._num((r or {}).get("metrics", {}).get(k))
            if ov is None:
                continue
            rows.append({"key": k, "label": label, "unit": unit, "better": better, "ours": round(ov * scale, 4),
                         "reference": None if rv is None else round(rv * scale, 4), "ratio": round(ov / rv, 3) if rv and better else None,
                         "forced": k == "acceptance_length" and o.get("forced_acceptance") is not None})
        rule = None
        rec = None
        try:
            d = stages_app.run_dir(o.get("run_id")) if o.get("run_id") else None
            if d and o.get("line"):
                rec = json.loads((Path(d) / "ledger" / "benchmark.jsonl").read_text().splitlines()[o["line"] - 1])
                rec = rec.get("rec", rec)
        except (OSError, ValueError, IndexError):
            rec = None
        if L is not None and hasattr(L, "verdict") and rec:
            # the launch code's own verdict for this model and setting (any model, lane-launch-endpoint 959f8196), when it
            # judges this very load (its citation names this load's run and record)
            try:
                v = L.verdict(model, setting=setting)
                cite = str((v.get("ours") or {}).get("record") or "")
                if f"{o.get('run_id')}/" in cite and f"record {o.get('line')} " in cite + " ":
                    rule = {**v, "by": "infra/launcher/launch.py verdict"}
            except (SystemExit, Exception):  # noqa: BLE001  (then the rule on this load's own record, below)
                rule = None
        if rule is None and L is not None and model == getattr(L, "MODEL", None) and rec:
            try:
                try:   # the v4 signature takes the model and setting (lane-launch-endpoint f9128741); the older one does not
                    rule = {**L.launch_rule(rec, g.get("gate"), model, setting), "by": "infra/launcher/launch.py launch_rule"}
                except TypeError:
                    rule = {**L.launch_rule(rec, g.get("gate")), "by": "infra/launcher/launch.py launch_rule"}
                if hasattr(L, "claim"):
                    rule["claim"] = L.claim(rule)
            except (SystemExit, Exception) as e:  # noqa: BLE001  (a refusal of the launch code is shown, never hidden)
                rule = {"launchable": False, "why": f"the launch rule could not be worked out: {e}", "by": "infra/launcher/launch.py launch_rule"}
        if rule is None:
            ours_t, ref_t = stages_app._num(o["metrics"].get("tput_per_gpu")), stages_app._num((r or {}).get("metrics", {}).get("tput_per_gpu"))
            why = []
            if g.get("gate") != "passed":
                why.append(f"its quality gate is {g.get('gate')!r}, not passed")
            if ref_t is None:
                why.append(f"no reference load at {conc} users to compare with")
            elif ours_t is not None and ours_t < ref_t:
                why.append(f"{ours_t:,} total tokens/s per GPU is {100 * (1 - ours_t / ref_t):.1f}% short of the reference's {ref_t:,} at {conc} users")
            rule = {"launchable": not why, "why": "; ".join(why) or "gate passed, and at or above the reference", "by": "the launch rule, worked out here"}
        every = lambda x: next((k.get("usd_per_1m") for k in ((x or {}).get("kinds") or []) if str(k.get("kind")).startswith("every token")), None)  # noqa: E731
        co, cr = _cost(o), (_cost(r) if r else None)
        out.append({"setting": setting, "label": g.get("label") or setting, "conc": conc, "ours": _src(o), "reference": _src(r) if r else None, "rows": rows,
                    "cost": {"ours": every(co), "reference": every(cr), "basis": (co or {}).get("basis"), "reference_basis": (cr or {}).get("basis") or (cr or {}).get("why"),
                             "flags": ((co or {}).get("check") or {}).get("flags") or [], "provisional": bool(((co or {}).get("check") or {}).get("provisional")),
                             # the numbers a cost sentence names: the billed rate per GPU-hour and the load's own throughput
                             "usd_per_gpu_hour": (co or {}).get("usd_per_gpu_hour"), "gpus": (co or {}).get("gpus"),
                             "tput_per_gpu": stages_app._num((o.get("metrics") or {}).get("tput_per_gpu"))},
                    "forced_acceptance": o.get("forced_acceptance"),
                    "gate": {"gate": g.get("gate"), "source": (g.get("source") or {}).get("file") if isinstance(g.get("source"), dict) else g.get("source")},
                    "quality": [{"block": x.get("setting"), "value": x.get("value"), "config": (x.get("config") or [None])[0]} for x in q],
                    # the owner's v4 rule (Dec 4 05:12): a launch candidate holds at every load of the sweep; swappable when the gate
                    # passed and every measured load holds; the per-load rows and the public claim, never extrapolated
                    "launch_rule": {k: rule.get(k) for k in ("launchable", "why", "by", "conc", "note", "swappable", "loads", "required", "measured",
                                                             "missing", "status", "claim")}})
    return out


MARKET = Path(__file__).resolve().parent.parent / "infra" / "market_prices.json"
RULE_DOC = Path(__file__).resolve().parent.parent / "docs" / "benchmark_fixed.md"


def quality_rule() -> dict | None:
    """The quality rule as the benchmark's own document states it (docs/benchmark_fixed.md, section Quality: the rule, its
    date and the owner's words, the paired-orders rule and why), and the order gate's thresholds as its code holds them."""
    try:
        text = RULE_DOC.read_text()
    except OSError:
        return None
    sec = text.split("\n## Quality", 1)[1] if "\n## Quality" in text else ""
    sec = sec.split("\n## ", 1)[0]
    paras = [" ".join(x.split()) for x in sec.split("\n\n") if x.strip()][:3]
    out = {"paragraphs": paras, "file": "docs/benchmark_fixed.md, Quality", "method_markdown": text}
    try:
        from infra.bench import order_gate as og
        out.update({"loss_points": getattr(og, "LOSS_POINTS", getattr(og, "RULE_POINTS", None)), "question_points": getattr(og, "QUESTION_POINTS", None),
                    "min_orders": og.MIN_ORDERS, "max_orders": og.MAX_ORDERS, "order_benches": sorted(og.QUESTIONS), "code": "infra/bench/order_gate.py"})
    except ImportError:
        pass
    return out


def market(model: str) -> dict:
    """Published per-1M prices for this model and for open models of similar size (infra/market_prices.json): each
    with its page, the date it was read and the page's own words. Nothing converted or estimated."""
    try:
        d = json.loads(MARKET.read_text())
    except (OSError, ValueError):
        return {"rows": [], "similar": [], "about": None, "file": None}
    meta = d.get("models") or {}
    rows = lambda m: [r for r in d.get("rows") or [] if r.get("model") == m]  # noqa: E731
    me = meta.get(model) or {}
    return {"about": d.get("about"), "file": "infra/market_prices.json", "params": me.get("params"), "params_source": me.get("params_source"),
            "rows": rows(model),
            "similar": [{"model": m, "params": (meta.get(m) or {}).get("params"), "params_source": (meta.get(m) or {}).get("params_source"),
                         "rows": rows(m)} for m in me.get("similar") or [] if rows(m)]}


# Modal's published GPU rate, the check beside each billed rate (GPU only: CPU and memory are billed on top of it)
LIST_RATE = {"H200": {"usd_per_s": 0.001386, "source": "modal.com/pricing, read 2026-12-04: NVIDIA H200 $0.001386 / sec; CPU $0.0000131 / core / sec "
                                                     "and memory $0.00000222 / GiB / sec are billed on top"}}
CHECK_OFF = 0.20   # a billed rate more than 20% from the list rate is flagged: the wall time may not be the app's whole life


def _bill() -> list[dict]:
    """Our Modal bill by app and hour (arc/spend.py's cached `modal billing report`, state/billing_cache.json)."""
    from arc import spend
    try:
        return json.loads(Path(spend.CACHE).read_text()).get("rows") or []
    except (OSError, ValueError, AttributeError):
        return []


def _cost(p: dict) -> dict | None:
    """What the load cost and what each kind of token cost at its measured throughput: the load's own Modal app as
    billed (GPU, CPU and memory of its container, over the load's wall time), over the load's own counters. Not a price:
    one GPU-hour makes every kind of token at once, so each kind's figure charges the whole hour to that kind alone."""
    rid, line = p.get("run_id"), p.get("line")
    rd = stages_app.run_dir(rid) if rid else None
    if not rd or not line:
        return None
    try:
        rec = json.loads((Path(rd) / "ledger" / "benchmark.jsonl").read_text().splitlines()[line - 1])
    except (OSError, ValueError, IndexError):
        return None
    rec = rec.get("rec", rec)
    # a load records its GPUs as a list of names; a published reference records a count (reference_published, Dec 4)
    g = rec.get("gpus")
    app, wall, gpus = rec.get("app_id"), stages_app._num(rec.get("wall_minutes")), (len(g) if isinstance(g, list) else int(g) if isinstance(g, (int, float)) else 0) or None
    rows = [b for b in _bill() if b.get("object_id") == app] if app else []
    m = p.get("metrics") or {}
    total, out, hit = (stages_app._num(m.get(k)) for k in ("tput_per_gpu", "output_tput_per_gpu", "cache_hit_rate"))
    if not rows or not wall or not gpus or not total:
        return {"billed": None, "why": "the load's Modal app is not in our bill" if app else "the load records no Modal app",
                "app_id": app}
    billed = round(sum(float(b.get("cost") or 0) for b in rows), 4)
    hours = wall / 60
    rate = billed / hours / gpus
    # the checks beside the rate: Modal's list rate for the GPU, and the hours billed in full (the app up the whole hour), which
    # do not depend on the wall time; from them, how long the bill says the app ran, against the wall time the record gives
    gpu = "H200" if any("H200" in str(x) for x in (g if isinstance(g, list) else [])) else None
    lst = LIST_RATE.get(gpu or "")
    inner = sorted(rows, key=lambda b: str(b.get("interval_start")))[1:-1]
    full = sorted(float(b.get("cost") or 0) for b in inner)
    full_h = full[len(full) // 2] if full else None
    implied = round(billed / full_h * 60, 1) if full_h else None
    check = {"list_usd_per_gpu_hour": round(lst["usd_per_s"] * 3600, 4) if lst else None, "list_source": lst and lst["source"],
             "vs_list": round(rate / (lst["usd_per_s"] * 3600) - 1, 3) if lst else None,
             "full_hours_usd_per_gpu": [round(x / gpus, 4) for x in full], "bill_implies_minutes": implied,
             "wall_minutes": wall}
    flags = []
    if check["vs_list"] is not None and abs(check["vs_list"]) > CHECK_OFF:
        flags.append(f"{check['vs_list']:+.0%} from the list rate: more than {CHECK_OFF:.0%}")
    ended = stages_app._t(rec.get("t"))
    if ended and time.time() - ended < 2 * 3600:   # Modal's bill lags about an hour: a load that ended lately is not all billed yet
        flags.append("the bill may still be incomplete: the load ended under two hours ago, and Modal's bill lags about an hour")
        check["provisional"] = True
    if implied and abs(implied - wall) / wall > 0.10:
        flags.append(f"the bill says the app ran {implied:g} minutes, the record's wall time is {wall:g}: the rate rests on the wrong time")
    check["flags"] = flags
    # the cost of every token together is exact (the bill over the load's own count); a cost per kind of token needs the
    # load's GPU time split by what the GPU was doing, which only step records (ours) or the server's prefill and decode
    # times (vLLM) measure: without them, each kind's rate is shown and its cost is not (the owner, Dec 4: charging the
    # whole hour to one kind misleads)
    kinds = []
    def kind(name: str, tps: float | None, how: str, usd: bool = False):
        ok = tps is not None and tps > 0
        kinds.append({"kind": name, "tok_s_gpu": round(tps, 1) if ok else None, "tok_per_gpu_hour": round(tps * 3600) if ok else None, "how": how,
                      "usd_per_1m": round(rate / (tps * 3600) * 1e6, 4) if ok and usd else None})
    prompt = total - out if out is not None else None
    kind("every token (prompt and output together)", total, "total tok/s/GPU, as measured", usd=True)
    kind("output tokens", out, "output tok/s/GPU, as measured")
    kind("prompt tokens, not from the cache", prompt * (1 - hit) if prompt is not None and hit is not None else None,
         "(total - output) x (1 - prefix cache hit rate)")
    kind("prompt tokens, from the prefix cache", prompt * hit if prompt is not None and hit is not None else None,
         "(total - output) x prefix cache hit rate")
    return {"billed": billed, "app_id": app, "hours_billed": [b.get("interval_start") for b in rows], "wall_minutes": wall, "gpus": gpus,
            "usd_per_gpu_hour": round(rate, 4), "kinds": kinds, "check": check, "attribution": _attribution(Path(rd), p, rate, gpus),
            "basis": f"Modal bill for app {app}: ${billed:,.4f} over {len(rows)} billed hours (UTC); the load ran {wall:g} minutes on {gpus} GPU"
                     f"{'s' if gpus > 1 else ''}: ${rate:.4f} per GPU-hour, GPU, CPU and memory together",
            "cache_hit_rate_means": "prompt tokens read from the prefix cache / prompt tokens, over the measured window (arc/agentx_metrics.py)",
            "source": {"bill": "state/billing_cache.json (arc/spend.py: modal billing report, hourly)",
                       "load": f"runs/{rid}/ledger/benchmark.jsonl record {line}"}}


def _attribution(rd: Path, p: dict, rate: float | None = None, gpus: int | None = None) -> dict:
    """The load's cost split by what the GPU was doing, from its time accounting (analysis/time_accounting_c<conc>_*.json,
    arc.time_accounting, which reads the server's own counters): ours from resin:forward_execution_seconds by phase
    (GPU execution intervals), each phase's cost = the billed $/GPU-hour x the phase's share of GPU busy time, over that
    kind's tokens per GPU-hour. A mixed step counts as prefill, so output's cost is a floor and the prompt's a ceiling:
    said with the numbers. vLLM exports no GPU time by phase: its request-seconds by phase are shown, not split into cost."""
    side = "ours" if p.get("role") == "ours" else "ref"
    out: dict = {"measured": False, "why": [], "sources": []}
    for f in sorted((rd / "analysis").glob(f"time_accounting_c{p.get('conc')}_*.json")):
        if "before-" in f.name:
            continue
        try:
            acc = json.loads(f.read_text()).get(side) or {}
        except (OSError, ValueError):
            continue
        m = acc.get("measured") or {}
        out["sources"].append(str(f.relative_to(rd.parent.parent)))
        g, tk, rq = m.get("gpu_time_by_phase"), m.get("tokens_by_kind") or {}, m.get("request_time_by_phase")
        window = stages_app._num(acc.get("window_s"))
        if g and g.get("share") and rate and gpus and window:
            out["measured"] = True
            out["server_file"] = str(g.get("source") or "").split("/Compilers/")[-1] or None   # from the checkout's folder on
            hours = window / 3600
            rows = []
            def row(kind: str, phase: str | None, tokens: float | None, bound: str | None, what: str):
                share = (g["share"].get(phase) if phase else None)
                per_h = tokens / hours / gpus if tokens else None
                usd = round(rate * share / per_h * 1e6, 4) if share and per_h else None
                rows.append({"kind": kind, "phase": phase, "share": share, "tokens": tokens, "tok_per_gpu_hour": round(per_h) if per_h else None,
                             "usd_per_1m": usd, "bound": bound, "what": what})
            row("prompt tokens computed (not from the cache)", "prefill", tk.get("uncached_prompt_completed"), "at most",
                "uncached prompt tokens of completed requests (resin:uncached_prompt_tokens_histogram sum)")
            row("output tokens", "decode", tk.get("generation_completed"), "at least", "output tokens of completed requests (resin:generation_tokens)")
            row("prompt tokens from the prefix cache", None, tk.get("prefill_cache"), None,
                "resin:realtime_tokens{mode=prefill_cache}: no GPU time of their own is measured; reading them is inside the prefill seconds")
            out.update({"rows": rows, "seconds": g.get("seconds"), "busy_s": g.get("busy_s"), "window_s": window, "rate": rate, "gpus": gpus,
                        "caveat": "A mixed step (prompts read and replies decoded in one step) counts as prefill, so the decode rows of mixed steps "
                                  "sit inside the prefill seconds: the output cost is a floor and the prompt cost a ceiling",
                        "replay": tk.get("prefill_compute")})
        elif rq:
            out["request_seconds"] = rq.get("seconds")
            out["why"].append(f"{rq.get('lacks')}; its request-seconds by phase (prefill {rq['seconds']['prefill']:,.0f} s, decode "
                              f"{rq['seconds']['decode']:,.0f} s) overlap across concurrent requests, so they do not split GPU time")
        else:
            for k, what in (("gpu_busy_share", "GPU busy time by step"), ("server_prompt_ms", "server time reading prompts")):
                nm = (m.get(k) or {}).get("not_measured")
                if nm:
                    out["why"].append(f"{what}: not measured ({nm})")
            if not m:
                out["why"].append("the time accounting has no measured section for this side")
        break
    if not out["sources"]:
        out["why"].append("no time accounting of this load is recorded")
    if side == "ours":
        for f in sorted((rd / "analysis").glob(f"traffic_shares_c{p.get('conc')}_*.json")):
            try:
                sh = json.loads(f.read_text()).get("shares") or {}
            except (OSError, ValueError):
                continue
            out["mixed_share"] = round(sum(v for k, v in sh.items() if k.startswith("mixed/")), 4)
            out["sources"].append(str(f.relative_to(rd.parent.parent)))
            break
    return out


def _levers(run: str) -> list[dict]:
    """The levers tried on this model with a measured outcome: a status or outcome record that carries numbers (a gain,
    before and after). A lever only proposed, or only tested, is not shown as an outcome."""
    out = []
    for rid, rd in stages_app._same_machine_runs(run):
        f = rd / "ledger" / "levers.jsonl"
        if not f.exists():
            continue
        for i, ln in enumerate(f.read_text().splitlines()):
            try:
                r = json.loads(ln).get("rec", {})
            except ValueError:
                continue
            nums = {k: r[k] for k in ("gain_pct", "measured_gain_pct", "before", "after", "outcome_numbers", "numbers") if r.get(k) is not None}
            if r.get("kind") in ("lever_status", "lever_outcome", "lever") and (nums or isinstance(r.get("outcome"), dict)):
                out.append({"lever": r.get("lever") or r.get("id"), "status": r.get("status"), "lane": r.get("lane") or r.get("owner"),
                            "what": r.get("what"), "result": r.get("result"), "outcome": r.get("outcome"), "numbers": nums, "evidence": r.get("evidence"), "t": stages_app._t(r.get("t")),
                            "source": {"file": f"runs/{rid}/ledger/levers.jsonl", "line": i + 1}})
    return sorted(out, key=lambda x: -(x["t"] or 0))


LAUNCH_KINDS = ("release_built", "deploy_started", "deploy_ready", "deploy_failed", "current", "smoke", "endpoint", "release_stopped", "rollback_done")


def _launch(model: str) -> list[dict]:
    """The launch endpoint's records (runs/launch-<model>-*/ledger/releases.jsonl in any home, the bench lane): what was
    built (version, engine, setting), each deploy step, the smoke test and the endpoint record. Keys are never read."""
    stem = "launch-" + model.split("/")[-1].lower().replace(".", "-")
    out = []
    for h in stages_app.homes():
        for f in sorted(h.glob(f"runs/{stem}*/ledger/releases.jsonl")):
            for i, ln in enumerate(f.read_text().splitlines()):
                try:
                    x = json.loads(ln)
                except ValueError:
                    continue
                r = x.get("rec", x) if isinstance(x, dict) else {}
                if r.get("kind") not in LAUNCH_KINDS or (r.get("model") not in (None, model)):
                    continue
                keep = {k: r.get(k) for k in ("kind", "version", "engine_commit", "setting", "url", "status", "summary", "reason", "error",
                                               "launcher_commit", "checkpoint_revision", "passed", "ok", "checks", "result", "measured_by")
                        if r.get(k) is not None}
                out.append({**keep, "t": stages_app._t(r.get("t")), "source": {"file": str(f.relative_to(h.parent)), "line": i + 1}})
    return sorted(out, key=lambda x: x["t"] or 0)


def _live(run: str, model: str) -> dict:
    """What is live: the launch endpoint's records, newest state first (an endpoint record says live only once its
    smoke test passed), and for Inkling the earlier live system's own deploy records, each with its engine."""
    steps = _launch(model)
    ep = next((x for x in reversed(steps) if x["kind"] == "endpoint"), None)
    # the address people use: the live endpoint record's own (the stable address), else the newest any step gave
    url = (ep or {}).get("url") or next((x.get("url") for x in reversed(steps) if x.get("url")), None)
    built = next((x for x in reversed(steps) if x["kind"] == "release_built"), None)
    state = (ep or {}).get("status") or (steps[-1]["kind"].replace("_", " ") if steps else None)
    system = None
    if model == "thinkingmachines/Inkling-2-Mini":
        from arc import inkling_app
        try:
            rows = inkling_app._live("releases")
            cur = next((r for r in reversed(rows) if r.get("kind") == "current"), None)
            lr = inkling_app.live_release()
            system = {"version": (cur or {}).get("version"), "engine_commit": (lr or {}).get("commit"),
                      "since": stages_app._t((cur or {}).get("t")), "reason": (cur or {}).get("reason"),
                      "source": {"file": str(Path(inkling_app.LIVE) / "releases.jsonl").split("Compilers/")[-1]}}
        except (OSError, ValueError, KeyError, TypeError):
            system = None
    # serving: the newest endpoint record's version is the current release and nothing stopped it since (a private test
    # serves too: the owner's v4 rule keeps a release with a partial sweep off "live", not off the endpoint)
    cur = next((x for x in reversed(steps) if x["kind"] == "current"), None)
    stopped = ep and any(x["kind"] == "release_stopped" and x.get("version") == ep.get("version") and (x["t"] or 0) >= (ep["t"] or 0) for x in steps)
    serving = bool(ep and cur and cur.get("version") == ep.get("version") and not stopped)
    return {"state": state, "live": (ep or {}).get("status") == "live", "serving": serving, "url": url, "built": built, "endpoint": ep, "steps": steps,
            "earlier_system": system,
            "price": "not set: a price is the owner's call; the cost at measured throughput is above"}
