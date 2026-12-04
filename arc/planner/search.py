"""Search deployment layouts for a model on a piece of hardware, and pick recommendations.

Search space (per accelerator):
  GPU count     1 .. the accelerator's max deployment (a full NVL72 rack is 72)
  engine size   GPUs per engine: powers of two up to the scale-up domain (and 72 on NVL72)
  layout        TP; TP + EP; DP-attention + EP; DP-attention with experts sharded (MoE only for the EP variants)
  PD            disaggregated prefill on 20-50% of the GPUs (every prefill engine size), decode on the rest
  AFD           attention-FFN disaggregation (MoE, 16+ GPUs inside one domain)
  tiers         host-resident tables when HBM can't hold them; a host KV tier when HBM KV runs out
  engine        each layout under each reference engine (vLLM, SGLang; served by Dynamo when PD-disaggregated), with
                that engine's fitted efficiency (calibrate.py): the engines differ by up to 2x in step overhead
Speculative decoding is fixed at the checkpoint's own drafter; precision stays the checkpoint's.

Recommendations: best latency, best throughput, best cost, and the default for the SLO, each with its reasons.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from arc.planner import cost, explain
from arc.planner.config import AFD, Config, Side
from arc.planner.hardware import Accelerator
from arc.planner.model import ModelSpec
from arc.planner.workload import Workload
from arc.planner.workload import clip as workload_clip

# The SLO used when the user gives none: an agentic coding session that feels responsive.
DEFAULT_SLO = {"ttft_s": 3.0, "intvty": 30.0}
ENGINES = ("vllm", "sglang")
COUNTS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72)
PD_SHARES = (0.2, 0.25, 0.33, 0.43, 0.5)  # fraction of the GPUs that prefill


def engine_sizes(hw: Accelerator, n: int) -> list[int]:
    sizes = [g for g in (1, 2, 4, 8, 16, 32, 64) if g <= hw.domain and n % g == 0]
    if hw.domain >= 72 and n == 72:
        sizes.append(72)
    return sizes


def layouts(m: ModelSpec, g: int, engines: int, row_split: bool = False) -> list[Side]:
    """row_split: also one prompt's rows split over the engine's GPUs (context parallelism), which only some engines run."""
    out = [Side(tp=g, engines=engines)]
    if row_split and m.is_moe and g > 1:
        out.append(Side(tp=g, engines=engines, ep=g, cp=g))
    if m.is_moe and g > 1:
        out += [Side(tp=g, engines=engines, ep=g), Side(tp=g, engines=engines, ep=g, dp_attention=True),
                Side(tp=g, engines=engines, dp_attention=True)]
    return out


def candidates(m: ModelSpec, hw: Accelerator, c: cost.Coeffs, max_gpus: int | None = None, ctx: int = 150_000,
               gpus: int | None = None, row_split: bool = False) -> list:
    """Every layout whose weights fit, with host tables only where HBM can't hold them. `gpus`: exactly that many."""
    limit = min(max_gpus or hw.max_gpus, hw.max_gpus)
    counts = [gpus] if gpus else [x for x in COUNTS if x <= limit]
    out: list[Config] = []
    for n in counts:
        for g in engine_sizes(hw, n):
            for side in layouts(m, g, n // g, row_split):
                cfg = Config(gpu=hw.name, decode=side,
                             host_tables=not cost.tables_fit_in_hbm(m, hw, side, c))
                if cost.memory(m, hw, side, cfg, ctx, c).fits:
                    out.append(cfg)
        if n >= 4:  # PD disaggregation: a prefill side and a decode side, each inside the domain
            for p in sorted({max(1, round(n * f)) for f in PD_SHARES}):
                d = n - p
                for dg in (x for x in engine_sizes(hw, d) if x >= 2):
                    # many small prefill engines vs a few large ones: small ones queue less, large ones run faster
                    for pg in (x for x in (2, 4, 8, 16) if x <= hw.domain and p % x == 0):
                        dec = Side(tp=dg, engines=d // dg, ep=dg if m.is_moe else 1, dp_attention=m.is_moe)
                        pre = Side(tp=pg, engines=p // pg, ep=pg if m.is_moe else 1, dp_attention=m.is_moe)
                        if not cost.memory(m, hw, pre, Config(gpu=hw.name, decode=pre, host_tables=True), ctx, c).fits:
                            continue
                        cfg = Config(gpu=hw.name, decode=dec, prefill=pre,
                                     host_tables=not cost.tables_fit_in_hbm(m, hw, dec, c))
                        if cost.memory(m, hw, dec, cfg, ctx, c).fits:
                            out.append(cfg)
        if m.is_moe and 16 <= n <= hw.domain:  # attention-FFN disaggregation inside one domain
            for a in (n // 4, n // 2):
                cfg = Config(gpu=hw.name, decode=Side(tp=a, ep=a, dp_attention=True), afd=AFD(a, n - a),
                             host_tables=not cost.tables_fit_in_hbm(m, hw, Side(tp=n, ep=n), c))
                out.append(cfg)
    return out


@dataclass
class Evaluated:
    cfg: Config
    points: list
    memory: cost.Memory
    engine: str = "vllm"

    @property
    def id(self) -> str:
        """A stable id for this layout and engine, e.g. 'h200-16-pd8-dpa8ep8-dpa8ep8-sglang'."""
        import re
        return re.sub(r"[^a-z0-9]+", "-", f"{self.cfg.label()} {self.engine}".lower()).strip("-")


@dataclass
class Plan:
    model: str
    hardware: list
    workload: str
    slo: dict
    recommendations: list = field(default_factory=list)
    evaluated: list = field(default_factory=list, repr=False)  # (Evaluated, Accelerator) for every candidate
    frontier: list = field(default_factory=list)  # per-hardware Pareto frontier points (tput/GPU vs interactivity)
    configs: int = 0
    notes: list = field(default_factory=list)
    workload_obj: Workload | None = field(default=None, repr=False)  # the workload as planned (clipped to the context)
    # why the engine can't deploy a layout, by Evaluated.id (empty: every layout counts as deployable)
    undeployable: dict = field(default_factory=dict)
    # the overall default for the SLO when the engine can't deploy it: (its pick, the deployable one chosen instead)
    best_overall: tuple | None = None


def engine_name(engine: str, cfg: Config) -> str:
    """The serving stack a layout runs on: PD disaggregation is served by Dynamo over the engine."""
    return f"dynamo-{engine}" if cfg.prefill else engine


def evaluate(m: ModelSpec, hw: Accelerator, w: Workload, c: cost.Coeffs, max_gpus: int | None = None,
             gpus: int | None = None, engines: tuple = ENGINES, row_split: bool = False) -> list:
    """Curves for every candidate under every engine; a host KV tier is added where HBM alone can't hold the
    sessions."""
    out = []
    ctx = int(w.at(max(w.concurrency)).isl)
    for cfg in candidates(m, hw, c, max_gpus, ctx, gpus, row_split):
        for eng in engines:
            fw = engine_name(eng, cfg)
            mem = cost.memory(m, hw, cfg.decode, cfg, ctx, c, fw)
            pts = cost.curve(m, hw, cfg, w, c, fw)
            out.append(Evaluated(cfg, pts, mem, fw))
            if any(not p.kv_ok for p in pts) and hw.host_gb:
                cfg2 = cfg.with_(host_kv=True)
                out.append(Evaluated(cfg2, cost.curve(m, hw, cfg2, w, c, fw),
                                     cost.memory(m, hw, cfg2.decode, cfg2, ctx, c, fw), fw))
    return out


def _meets(p: cost.Point, slo: dict) -> bool:
    return p.ttft_p90_s <= slo["ttft_s"] and p.intvty_p90 >= slo["intvty"] and p.kv_ok


def frontier(evals: list) -> list:
    """Points no other point beats on both throughput per GPU and interactivity (healthy points only)."""
    pts = [(e, p) for e in evals for p in e.points if p.kv_ok and p.ttft_s < 30]
    front = [(e, p) for e, p in pts if not any(q.tput_per_gpu >= p.tput_per_gpu and q.intvty_p90 >= p.intvty_p90 and
                                                (q.tput_per_gpu > p.tput_per_gpu or q.intvty_p90 > p.intvty_p90)
                                                for _, q in pts)]
    return sorted(front, key=lambda ep: ep[1].intvty_p90)


def _deployable_points(pts: list, undeployable: dict) -> list:
    """The points of the layouts the engine can deploy when one of them is healthy, else every point (the picks then
    stay the planner's own, each marked with why it can't be deployed)."""
    ours = [x for x in pts if x[0].id not in undeployable]
    return ours if any(p.kv_ok and p.ttft_s < 30 for _, p, _ in ours) else pts


def _picks(pts: list, slo: dict) -> tuple[dict, bool]:
    """The four recommendations among `pts` [(Evaluated, Point, Accelerator)], and whether the SLO had to be relaxed
    to healthy points because no point meets it."""
    ok = [(e, p, hw) for e, p, hw in pts if _meets(p, slo)]
    relaxed = not ok
    if relaxed:
        ok = [(e, p, hw) for e, p, hw in pts if p.kv_ok and p.ttft_s < 30]
    picks = {
        "best latency": _fewest_gpus(ok, lambda x: x[1].intvty_p90),
        "best throughput": _fewest_gpus(ok, lambda x: x[1].tput_per_gpu),
        "best cost": _fewest_gpus(ok, lambda x: -x[1].usd_per_mtok_out),
    }
    # default: the best throughput per GPU at the SLO, among layouts that also serve the SLO's interactivity well
    picks["default for the SLO"] = max(ok, key=lambda x: (x[1].tput_per_gpu * min(1.0, x[1].intvty_p90 /
                                                                                 (2 * slo["intvty"])), -x[0].cfg.gpus))
    return picks, relaxed


def recommend(m: ModelSpec, hws: list, w: Workload, c: cost.Coeffs, slo: dict | None = None,
              max_gpus: int | None = None, gpus: int | None = None, engines: tuple = ENGINES,
              deployable=None, row_split: bool = False) -> Plan:
    """`deployable(e: Evaluated) -> str | None`: why the engine can't deploy a layout (None: it can). With it, the
    picks come from the deployable layouts when there are any, and the overall default for the SLO is kept in
    `best_overall` when the engine can't deploy it."""
    slo = {**DEFAULT_SLO, **{k: v for k, v in (slo or {}).items() if v is not None}}
    if m.max_context:
        w, clipped = workload_clip(w, m.max_context)
    else:
        clipped = False
    plan = Plan(model=m.name, hardware=[h.name for h in hws], workload=w.name, slo=slo)
    if clipped:
        plan.notes.append(f"the workload's prompts exceed {m.name}'s {m.max_context:,}-token context; each is clipped "
                          f"to its newest {m.max_context:,} tokens minus the output")
    plan.workload_obj = w
    allpts = []
    for hw in hws:
        evals = evaluate(m, hw, w, c, max_gpus, gpus, engines, row_split)
        plan.configs += len(evals)
        plan.evaluated += [(e, hw) for e in evals]
        front = frontier(evals)
        plan.frontier.append({"hardware": hw.name, "points": [_point_dict(e, p, hw) for e, p in front]})
        allpts += [(e, p, hw) for e in evals for p in e.points]
    if not allpts:
        smallest = [min((x.gpus for x in candidates(m, hw, c, ctx=int(w.at(max(w.concurrency)).isl))), default=None)
                    for hw in hws]
        plan.notes.append("no layout of " + (f"{gpus}x " if gpus else "") + "/".join(h.name for h in hws)
                          + f" holds {m.name}'s weights and one session's KV"
                          + "".join(f"; the smallest {h.name} deployment that does is {s} GPUs" if s else
                                    f"; no {h.name} deployment up to {h.max_gpus} GPUs does"
                                    for h, s in zip(hws, smallest)))
        return plan
    if deployable:
        plan.undeployable = {e.id: why for e, _ in plan.evaluated if (why := deployable(e))}
    ours = _deployable_points(allpts, plan.undeployable)
    picks, relaxed = _picks(ours, slo)
    if relaxed:
        plan.notes.append(f"no layout meets the SLO (p90 TTFT <= {slo['ttft_s']} s, >= {slo['intvty']} tok/s/user); "
                          f"recommendations below relax it to healthy points")
    if len(ours) < len(allpts):
        best = _picks(allpts, slo)[0]["default for the SLO"]
        if best[0].id in plan.undeployable:
            plan.best_overall = (best, picks["default for the SLO"])
    for role, (e, p, hw) in picks.items():
        rec = {"role": role, "id": e.id, **_point_dict(e, p, hw),
               "why": explain.why(m, hw, e.cfg, p, e.memory, w, c, role, e.engine)}
        gap = extrapolation(hw, e.cfg, p, e.engine)
        if gap:
            rec["extrapolated"] = gap
            rec["why"].append(f"Extrapolated: {gap}; the prediction is the model's, not a measurement.")
        plan.recommendations.append(rec)
    return plan


def coverage() -> dict:
    """What the calibration data covers per accelerator (from the saved fit's point table): max sessions per GPU,
    engine sizes, engines, tiers used."""
    from arc.planner import calibrate
    out: dict = {}
    for r in (calibrate.saved() or {}).get("points", []):
        if "gpus" not in r:
            continue
        d = out.setdefault(r["hw"], {"sessions_per_gpu": 0.0, "engine_sizes": set(), "host_kv": False, "pd": False,
                                     "engines": set()})
        d["engines"].add(cost._framework_family(r["framework"]))
        d["sessions_per_gpu"] = max(d["sessions_per_gpu"], r["conc"] / r["gpus"])
        d["engine_sizes"].add(r["decode_tp"])
        d["host_kv"] |= r["host_kv"]
        d["pd"] |= r["disaggregated"]
    return out


_COVERAGE: dict = {}


def extrapolation(hw: Accelerator, cfg: Config, p: cost.Point, engine: str = "vllm") -> str | None:
    """Why a predicted point lies outside the calibration data, or None if it lies inside."""
    if not _COVERAGE:
        _COVERAGE.update(coverage())
    cov = _COVERAGE.get(hw.name)
    if not cov:
        return f"no measured {hw.name} point calibrates this hardware"
    gaps = []
    if p.conc / cfg.gpus > 1.25 * cov["sessions_per_gpu"]:
        gaps.append(f"{p.conc / cfg.gpus:.0f} sessions per GPU (measured on {hw.name}: up to "
                    f"{cov['sessions_per_gpu']:.0f})")
    if cfg.host_kv and not cov["host_kv"]:
        gaps.append(f"a host KV tier (none measured on {hw.name})")
    if cfg.afd:
        gaps.append("attention-FFN disaggregation (no measured deployment anywhere)")
    if cost._framework_family(engine) not in cov["engines"]:
        gaps.append(f"{engine} (not measured on {hw.name}; its efficiency comes from other hardware)")
    if cfg.decode.tp not in cov["engine_sizes"]:
        gaps.append(f"{cfg.decode.tp}-GPU engines (measured on {hw.name}: {sorted(cov['engine_sizes'])})")
    return "; ".join(gaps) or None


def _fewest_gpus(items: list, score, within: float = 0.03):
    """The best item by `score`, preferring fewer GPUs among those within `within` of the best (a 1% gain is not
    worth 8x the hardware)."""
    best = max(score(x) for x in items)
    tol = abs(best) * within
    near = [x for x in items if score(x) >= best - tol]
    return min(near, key=lambda x: (x[0].cfg.gpus, -score(x)))


def _point_dict(e: Evaluated, p: cost.Point, hw: Accelerator) -> dict:
    return {"hardware": hw.name, "config": e.cfg.label(), "engine": e.engine, "gpus": e.cfg.gpus, "conc": p.conc,
            "intvty_p90": round(p.intvty_p90, 1), "tput_per_gpu": round(p.tput_per_gpu), "ttft_p90_s": round(p.ttft_p90_s, 2),
            "tpot_ms": round(p.tpot_ms, 2), "usd_per_mtok": round(p.usd_per_mtok, 4),
            "usd_per_mtok_out": round(p.usd_per_mtok_out, 2), "binding": p.step.binding, "step_ms": p.step.parts(),
            "prefill_busy": round(p.prefill_busy, 2), "note": p.note,
            "layout": {"decode": vars(e.cfg.decode), "prefill": vars(e.cfg.prefill) if e.cfg.prefill else None,
                       "afd": vars(e.cfg.afd) if e.cfg.afd else None, "host_kv": e.cfg.host_kv,
                       "host_tables": e.cfg.host_tables}}
