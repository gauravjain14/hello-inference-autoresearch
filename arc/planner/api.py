"""POST /v1/plan: the planner's request and response, in the shape the product app reads (docs/api.md, "Plan").

The request names a model, one GPU type (and optionally a GPU count; otherwise the planner chooses, up to the
hardware's own limit), a workload as in a RunSpec, and an SLO. The response lists candidate deployments, each with its
pools, KV tiers, memory per GPU, predicted curve across load, binding resources and reasons; the four picks by id; and
the calibration rows for this hardware (measured against predicted per published point, with mean errors).
"""
from __future__ import annotations

import hashlib
import json
import statistics
from functools import lru_cache

from pydantic import BaseModel, Field

from arc.ledger import ROOT
from arc.planner import calibrate, cost, explain, hardware, model, search, workload
from arc.planner.config import Config
from arc.spec import Workload as SpecWorkload

PLAN_VERSION = "1"
MAX_CANDIDATES = 12


class PlanHardware(BaseModel):
    gpu: str = "H200"
    count: int | None = Field(None, ge=1, description="null: the planner chooses, up to the hardware's own limit")


class PlanSLO(BaseModel):
    p90_intvty: float | None = Field(None, gt=0, description="tok/s per user at p90; null: the default")
    p90_ttft: float | None = Field(None, gt=0, description="seconds at p90; null: the default")


class PlanRequest(BaseModel):
    model: str
    revision: str | None = None
    hardware: PlanHardware = Field(default_factory=PlanHardware)
    workload: SpecWorkload = Field(default_factory=SpecWorkload)
    slo: PlanSLO = Field(default_factory=PlanSLO)


MAX_TRACE_BYTES = 256 * 2**20  # the largest trace file the planner reads (a day of busy traffic is far below it)


def _trace_text(w: SpecWorkload) -> str | None:
    """A trace workload's content: given inline, or a file under ARC_HOME's runs/ (where the launcher and the live
    loop store traces). Any other path, a missing file and one over MAX_TRACE_BYTES read as None, alike, so the
    answer says nothing about files elsewhere on the server."""
    if w.trace_jsonl:
        return w.trace_jsonl
    if not w.trace_file:
        return None
    runs = (ROOT / "runs").resolve()
    f = (ROOT / w.trace_file).resolve()
    try:
        if runs not in f.parents or not f.is_file() or f.stat().st_size > MAX_TRACE_BYTES:
            return None
        return f.read_text(errors="replace")
    except OSError:
        return None


def _workload(w: SpecWorkload) -> tuple[workload.Workload, list[str]]:
    if w.kind == "fixed" and w.isl and w.osl:
        return workload.fixed(w.isl, w.osl), []
    if w.kind == "mix":  # the planner models one shape: the mix's mean, weighted by share
        isl, osl = (round(sum(b.share * getattr(b, k) for b in w.lengths)) for k in ("isl", "osl"))
        return workload.fixed(isl, osl), [f"the mix is planned at its mean shape, ISL {isl} / OSL {osl}"]
    if w.kind == "trace":
        text = _trace_text(w)
        rows, bad = workload.trace_rows(text) if text is not None else ([], 0)
        wl = workload.from_trace(rows, name=f"trace {w.trace_name or w.trace_file or ''}".strip())
        if wl is None:
            return workload.AGENTX, ["the trace could not be read (no file under runs/ with rows that have token "
                                     "counts): planned with AgentX's shapes"]
        return wl, [f"{bad:,} trace lines were not JSON objects and were skipped"] if bad else []
    return workload.AGENTX, []


def _pools(cfg: Config) -> list[dict]:
    def pool(role: str, side) -> dict:
        moe_tp = side.tp if side.ep == 1 else 1
        return {"role": role, "gpus": side.gpus, "engines": side.engines, "gpus_per_engine": side.tp,
                "tp": moe_tp if side.dp_attention else 1 if side.cp > 1 else side.tp, "pp": 1, "ep": side.ep,
                "dp_attention": side.cache_copies if side.dp_attention else 1, "cp": side.cp, "host_kv": cfg.host_kv}
    out = [pool("prefill", cfg.prefill)] if cfg.prefill else []
    if cfg.afd:
        out += [{"role": "attention", "gpus": cfg.afd.attn_gpus, "engines": 1, "gpus_per_engine": cfg.afd.attn_gpus,
                 "tp": 1, "pp": 1, "ep": 1, "dp_attention": cfg.afd.attn_gpus, "cp": 1, "host_kv": cfg.host_kv},
                {"role": "ffn", "gpus": cfg.afd.ffn_gpus, "engines": 1, "gpus_per_engine": cfg.afd.ffn_gpus,
                 "tp": 1, "pp": 1, "ep": cfg.afd.ffn_gpus, "dp_attention": 1, "cp": 1}]
    else:
        out.append(pool("decode" if cfg.prefill else "serve", cfg.decode))
    return out


def _deployable(model_id: str, gpu: str):
    """Why the engine job can't run a layout (infra/launcher/layout.py), for search.recommend: the layout's pools,
    then the Resin registry's runner for this model on one engine's GPUs."""
    from infra.launcher import layout, named_settings, registry

    runners: dict[int, dict] = {}
    caps: dict[str, dict | None] = {}

    def why(e: search.Evaluated) -> str | None:
        pools = _pools(e.cfg)
        reason = layout.why_not(pools)
        if reason:
            return reason
        n = int(pools[0]["gpus_per_engine"])
        if n not in runners:
            runners[n] = registry.resin_runner(model_id, gpu, n)
        reason = layout.runner_reason(runners[n])
        if reason:
            return reason
        try:
            topo = layout.topology({"chosen": e.id, "pools": pools}, runners[n].get("topology") or {}, int(pools[0]["gpus"]))
        except layout.NotDeployable as x:
            return str(x)
        fam = runners[n].get("family")
        if fam not in caps:
            caps[fam] = registry.parallel_capabilities(fam)
        return layout.unsupported(topo, caps[fam]) or named_settings.refusal(model_id, gpu, int(pools[0]["gpus"]), n, topo)
    return why


def _best_overall(p: search.Plan) -> dict | None:
    """The overall default for the SLO when the engine can't deploy it: what it predicts against the deployable pick."""
    if not p.best_overall:
        return None
    (e, pt, _), (ie, ipt, _) = p.best_overall
    return {"id": e.id, "label": e.cfg.label().split(" ", 2)[-1], "gpus": e.cfg.gpus,
            "reason": f"not deployable yet: {p.undeployable[e.id]}", "instead": ie.id,
            "gain_pct": round(100.0 * (pt.tput_per_gpu / ipt.tput_per_gpu - 1), 1) if ipt.tput_per_gpu else None,
            "predicted": {"tput_per_gpu": round(pt.tput_per_gpu), "p90_intvty": round(pt.intvty_p90, 1)},
            "instead_predicted": {"tput_per_gpu": round(ipt.tput_per_gpu), "p90_intvty": round(ipt.intvty_p90, 1)}}


def _point(p: cost.Point) -> dict:
    return {"conc": p.conc, "p90_intvty": round(p.intvty_p90, 1), "tput_per_gpu": round(p.tput_per_gpu),
            "p90_ttft": round(p.ttft_p90_s, 2), "usd_per_mtok": round(p.usd_per_mtok_out, 2),
            "usd_per_mtok_all": round(p.usd_per_mtok, 4), "tpot_ms": round(p.tpot_ms, 2),
            "prefill_busy": round(p.prefill_busy, 2), "healthy": p.kv_ok and p.ttft_s < 30, "note": p.note}


def _meets(p: cost.Point, slo: dict) -> bool:
    return p.kv_ok and p.ttft_p90_s <= slo["ttft_s"] and p.intvty_p90 >= slo["intvty"]


def _candidate(m, hw, e: search.Evaluated, w, c, slo: dict, ctx: int, role: str = "candidate",
               undeployable: dict | None = None) -> dict:
    ok = [p for p in e.points if _meets(p, slo)]
    healthy = [p for p in e.points if p.kv_ok and p.ttft_s < 30]
    best = max(ok, key=lambda p: p.tput_per_gpu) if ok else (max(healthy, key=lambda p: p.intvty_p90) if healthy
                                                             else e.points[0])
    cfg, mem = e.cfg, e.memory
    undeployable = undeployable or {}
    gap = search.extrapolation(hw, cfg, best, e.engine)
    side_gpus = cfg.afd.attn_gpus if cfg.afd else cfg.decode.gpus
    seq_gb = m.kv_bytes(ctx) / 1e9
    tiers = [{"tier": "hbm", "gb": round(mem.kv_gb * side_gpus, 1), "tokens": mem.kv_seqs_at_ctx * ctx}]
    if cfg.host_kv:
        tiers.append({"tier": "host", "gb": round(mem.host_seqs_at_ctx * seq_gb, 1),
                      "tokens": mem.host_seqs_at_ctx * ctx})
    return {
        "id": e.id, "label": cfg.label().split(" ", 2)[-1], "engine": e.engine, "gpus": cfg.gpus,
        "pd_ratio": [cfg.prefill.gpus, cfg.gpus - cfg.prefill.gpus] if cfg.prefill else None,
        "af_ratio": [cfg.afd.attn_gpus, cfg.afd.ffn_gpus] if cfg.afd else None,
        "pools": _pools(cfg),
        "kv": {"tiers": tiers, "context_tokens": ctx,
               "sessions_at_context": mem.kv_seqs_at_ctx + (mem.host_seqs_at_ctx if cfg.host_kv else 0)},
        "memory_per_gpu": {"weights_gb": round(mem.weights_gb, 1), "kv_gb": round(mem.kv_gb, 1),
                           "working_gb": round(max(0.0, hw.hbm_gb - mem.weights_gb - mem.kv_gb), 1),
                           "total_gb": hw.hbm_gb},
        "host_tables": cfg.host_tables,
        "curve": [_point(p) for p in e.points],
        "at_slo": _point(best) if ok else None, "meets_slo": bool(ok),
        "binding": explain.binding(m, hw, cfg, best),
        "why": " ".join(explain.why(m, hw, cfg, best, mem, w, c, role, e.engine)),
        "tradeoffs": explain.tradeoffs(m, hw, cfg, best, e.engine, gap),
        "extrapolated": gap,
        "deployable": e.id not in undeployable, "not_deployable": undeployable.get(e.id),
    }


def calibration_rows(hw: str) -> dict | None:
    """Every published point on this hardware: measured against predicted. Collapsed points (the published run lost
    its prefix cache or queued without bound) are listed with healthy=false and left out of the mean errors."""
    d = calibrate.saved()
    if not d:
        return None
    rows = []
    for r in d["points"]:
        if r["hw"] != hw:
            continue
        rows.append({"label": f"{r['framework']}, {r['model']}, {r['config'].split(' ', 2)[-1]} on "
                              f"{r['config'].split(' ')[0]} {hw}", "source": r["source"], "conc": r["conc"],
                     "healthy": r["healthy"],
                     "measured": {"p90_intvty": r["intvty"][0], "tput_per_gpu": r["tput_per_gpu"][0],
                                  "p90_ttft": r["ttft"][0], "tpot_ms": r["tpot_ms"][0]},
                     "predicted": {"p90_intvty": r["intvty"][1], "tput_per_gpu": r["tput_per_gpu"][1],
                                   "p90_ttft": r["ttft"][1], "tpot_ms": r["tpot_ms"][1]},
                     "err_tput_pct": r["tput_per_gpu"][2], "err_intvty_pct": r["intvty"][2],
                     "err_ttft_pct": r["ttft"][2], "err_tpot_pct": r["tpot_ms"][2]})
    good = [r for r in rows if r["healthy"]]

    def mape(k: str) -> float | None:
        return round(statistics.fmean(abs(r[k]) for r in good), 1) if good else None

    def median(k: str) -> float | None:
        return round(statistics.median(abs(r[k]) for r in good), 1) if good else None

    return {"source": "InferenceX published DeepSeek-V4.1-Flash curves on this hardware (data/infx), plus our own "
                      "measured points (gpt-oss-20b on H200); refit with python -m arc.planner.calibrate",
            "rows": rows, "points": len(rows), "collapsed": len(rows) - len(good),
            "mape_tput_pct": mape("err_tput_pct"), "mape_intvty_pct": mape("err_intvty_pct"),
            "mape_ttft_pct": mape("err_ttft_pct"), "median_tput_pct": median("err_tput_pct"),
            "median_intvty_pct": median("err_intvty_pct"),
            "note": None if rows else f"no measured point on {hw}: its efficiency factors come from its architecture's "
                                      f"other parts, so every figure is extrapolated"}


def plan(req: PlanRequest) -> dict:
    text = _trace_text(req.workload) if req.workload.kind == "trace" else None
    digest = hashlib.sha256(text.encode()).hexdigest() if text is not None else None
    return json.loads(_plan_cached(req.model_dump_json(), digest))


@lru_cache(maxsize=64)
def _plan_cached(req_json: str, trace_digest: str | None = None) -> str:  # the digest keys a trace file's content
    req = PlanRequest.model_validate_json(req_json)
    m = model.load(req.model, req.revision)
    hw = hardware.get(req.hardware.gpu)
    w, notes = _workload(req.workload)
    c = calibrate.load()
    defaults = []
    slo = {"ttft_s": req.slo.p90_ttft, "intvty": req.slo.p90_intvty}
    for k, d in search.DEFAULT_SLO.items():
        if slo[k] is None:
            slo[k] = d
            defaults.append(k)
    from infra.launcher import named_settings
    p = search.recommend(m, [hw], w, c, slo, gpus=req.hardware.count, deployable=_deployable(req.model, hw.name),
                         row_split=named_settings.row_split(req.model, hw.name, req.hardware.count))
    w = p.workload_obj or w
    ctx = int(w.at(max(w.concurrency)).isl)
    by_id = {e.id: e for e, _ in p.evaluated}
    best = _best_overall(p)
    # candidates: the picks, the best layout the engine can't deploy yet, then the frontier's, best first for the SLO
    roles = {"best latency": "latency", "best throughput": "throughput", "best cost": "cost",
             "default for the SLO": "slo"}
    picks = {"latency": None, "throughput": None, "cost": None, "slo": None,
             **{roles[r["role"]]: r["id"] for r in p.recommendations}}
    keep = {*picks.values(), *([best["id"]] if best else [])} - {None}
    chosen = list(dict.fromkeys([i for i in picks.values() if i] + ([best["id"]] if best else [])
                                + _frontier_ids(p, by_id)))
    cands = {i: _candidate(m, hw, by_id[i], w, c, slo, ctx,
                           next((r["role"] for r in p.recommendations if r["id"] == i), "candidate"),
                           p.undeployable) for i in chosen}
    order = _distinct(sorted(cands.values(), key=lambda x: (not x["meets_slo"],
                                                             -(x["at_slo"] or {}).get("tput_per_gpu", 0), x["gpus"])),
                      keep)
    if picks["slo"] and not cands[picks["slo"]]["meets_slo"]:
        picks["slo"] = None
    return json.dumps({
        "plan_version": PLAN_VERSION, "mock": False,
        "model": {"id": req.model, "family": m.family, "weights_gb": round(m.weight_bytes / 1e9, 1),
                  "moe": {"experts": m.moe.experts, "per_token": m.moe.active, "shared": m.moe.shared}
                  if m.moe else None,
                  "kv_bytes_per_token": m.attention.kv_bytes_per_token, "attention": m.attention.kind,
                  "active_params_b": round(m.active_params / 1e9, 2), "host_tables_gb": round(m.host_bytes / 1e9, 1),
                  "precision": m.precision, "weights_source": m.weights_source,
                  "drafter": {"method": m.drafter.method, "acceptance": m.drafter.acceptance} if m.drafter else None},
        "hardware": {"gpu": hw.name, "domain": _domain(hw), "domain_size": hw.domain, "max_gpus": hw.max_gpus,
                     "mem_gb": hw.hbm_gb, "hbm_tbs": hw.hbm_tbs, "tflops": hw.tflops, "link_gbs": hw.scaleup_gbs,
                     "scaleout_gbs": hw.scaleout_gbs, "host_gb": hw.host_gb, "host_link_gbs": hw.host_link_gbs,
                     "usd_per_h": hw.usd_per_h, "price_source": hw.price_source},
        "workload": {"label": w.name, "isl": round(w.at(16).isl), "osl": round(w.at(16).osl),
                     "prefix_hit": w.at(16).prefix_hit, "think_s": w.at(16).think_s},
        "slo": {"p90_intvty": slo["intvty"], "p90_ttft": slo["ttft_s"]},
        "candidates": _top(order, keep), "picks": picks, "searched": p.configs, "best_overall": best,
        "pick_points": {roles[r["role"]]: {k: r[k] for k in ("conc", "intvty_p90", "tput_per_gpu", "ttft_p90_s",
                                                              "usd_per_mtok_out")} for r in p.recommendations},
        "calibration": calibration_rows(hw.name),
        "knowledge": knowledge(m, hw, req.hardware.count),
        "notes": p.notes,
        "assumptions": [
            "precision as in the checkpoint; no extra quantization",
            "speculative decoding fixed at the checkpoint's drafter: "
            + (f"{m.drafter.method}, acceptance {m.drafter.acceptance}" if m.drafter else "none"),
            "tput_per_gpu counts input and output tokens (InferenceX's convention); usd_per_mtok is list price per "
            "million output tokens",
            f"prices: {hw.price_source}",
            *[f"no {('p90 TTFT' if k == 'ttft_s' else 'p90 interactivity')} given: the default "
              f"{search.DEFAULT_SLO[k]} {'s' if k == 'ttft_s' else 'tok/s/user'} applies" for k in defaults],
            *notes]}, default=str)


def _top(order: list, keep: set) -> list:
    """The first MAX_CANDIDATES, always including every pick, in the given order."""
    picked = [c for c in order if c["id"] in keep]
    rest = [c for c in order if c["id"] not in keep][:max(0, MAX_CANDIDATES - len(picked))]
    ids = {c["id"] for c in picked + rest}
    return [c for c in order if c["id"] in ids]


def _distinct(cands: list, keep: set) -> list:
    """Drop candidates that only repeat another's per-GPU result with more GPUs (more replicas of the same engine), unless
    one is a pick."""
    out, seen = [], {}
    for c in sorted(cands, key=lambda x: x["gpus"]):
        a = c["at_slo"] or {}
        key = (c["engine"], a.get("tput_per_gpu"), a.get("p90_intvty"), c["meets_slo"])
        if key in seen and c["id"] not in keep:
            continue
        seen[key] = c["id"]
        out.append(c)
    order = {c["id"]: i for i, c in enumerate(cands)}
    return sorted(out, key=lambda c: order[c["id"]])


def _frontier_ids(p: search.Plan, by_id: dict) -> list:
    """Layouts on the throughput/interactivity frontier, one per layout, most interactive first."""
    pts = p.frontier[0]["points"] if p.frontier else []
    ids = []
    for fp in pts:
        e = next((e for e in by_id.values() if e.cfg.label() == fp["config"] and e.engine == fp["engine"]), None)
        if e and e.id not in ids:
            ids.append(e.id)
    return ids


def knowledge(m, hw, gpus: int | None = None) -> list[dict]:
    """What the knowledge base (arc/kb) holds for this model on this hardware: priors with their evidence. Findings
    about another model family are left out, and so are general ones whose features this model or deployment lacks
    (a finding about prefix-state snapshots for a model without such state, a multi-GPU one for one GPU)."""
    from arc import kb
    tags = list(m.kb_tags) + (["multi_gpu" if gpus > 1 else "single_gpu"] if gpus else [])
    return [{"id": f.id, "claim": f.claim, "kind": f.kind, "confidence": f.confidence, "date": f.date,
             "measured_by": f.measured_by, "source": f.source, "condition": f.condition, "effect": f.effect,
             "topics": f.topics, "evidence": f.evidence}
            for f in kb.relevant(limit=48, family=m.family, hardware=hw.name, arch=hw.arch,
                                 features=tags if m.kb_tags else None)]


def _domain(hw) -> str:
    return "NVL72 rack" if hw.domain >= 72 else ("Infinity Fabric node" if hw.vendor == "amd" else "NVLink node")
