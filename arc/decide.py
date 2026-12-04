"""What to try next, and what to skip, decided from predictions (docs/decide.md).

Every choice is one Candidate: a GPU layout, or a kind of change (a single kernel, a fused kernel, a megakernel, splitting
a fused kernel again, the drafter, the scheduler, and the other approach types in arc/kernel_groups.py). Each has

  gain_pct   expected speed gain against what runs now, with a low and a high value
  band_pct   how wrong the prediction may be
  odds       how often this kind of change has worked (the knowledge base first, then this run)
  cost_usd   what the try costs in GPU time
  why        one short reason

`choose` sorts them into three piles:
  try    the best value for the money that the model trusts enough
  skip   predicted much worse than the best, or too small to matter. The reason names the numbers
  watch  promising, but the prediction is too uncertain to spend GPU time on yet

Nothing is tried in a fixed order: the order comes from the numbers and the history. No GPU is used here.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from arc import kernel_groups
from arc.planner import steps

SKIP_PCT = 30.0  # a prediction is "much worse" than the best when it is worse by this much plus its error band
MIN_GAIN_PCT = 0.3  # a smaller expected gain is not worth a GPU job
GPU_USD_H = 4.99  # H200, Modal list price
AGENTX_BAND = 25.0  # error band, in percent, of an AgentX speed prediction (see layout_band)
PROBE_USD = 5.0  # a layout probe: 100k-token prompts and decode steps on one layout (about 30 GPU-minutes)
TRIAL_USD = 25.0  # a full layout trial: engine start plus AgentX


@dataclass
class Candidate:
    id: str
    type: str  # layout, kernel, fusion, megakernel, split, drafter, scheduling, runtime, precision, cache, settings
    title: str
    gain_pct: float  # expected gain
    low_pct: float
    high_pct: float
    band_pct: float = 0.0
    odds: float = 0.5
    trusted: bool = True
    cost_usd: float = 0.0
    why: str = ""
    evidence: list = field(default_factory=list)
    layout: dict | None = None
    lever: str | None = None
    spot: str | None = None  # the slow spot this is one way to fix
    score: float = 0.0
    decision: str = ""
    reason: str = ""

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


# ---- what has worked before ------------------------------------------------------------------------------------
PRIOR = {"kernel": (1, 1), "split": (1, 1), "fusion": (1, 2), "megakernel": (1, 3), "layout": (1, 1), "drafter": (1, 2),
         "scheduling": (1, 1), "runtime": (1, 1), "precision": (1, 2), "cache": (1, 1), "settings": (1, 1)}


def odds(history: list[dict]) -> dict[str, float]:
    """How often each kind of change has worked: (worked + guess) / (measured + guesses). history: [{type, verdict}]."""
    out = {}
    for a, (w, f) in PRIOR.items():
        for h in history:
            if h.get("type") == a:
                w += h["verdict"] in ("merged", "confirmed")
                f += h["verdict"] in ("rejected", "neutral", "rolled_back", "no_candidate", "failed")
        out[a] = w / (w + f)
    return out


def kb_history(findings: list) -> list[dict]:
    """What the knowledge base measured for this model and hardware, as history: {type, verdict, finding}."""
    out = []
    for f in findings:
        v = (f.effect or {}).get("verdict")
        if f.kind != "lever_result" or v is None:
            continue
        for lid in f.levers:
            t = kernel_groups.approach_of({"lever": lid, "lane": None})
            if t in PRIOR:
                out.append({"type": t, "verdict": v, "finding": f.id})
    return out


# ---- layouts ----------------------------------------------------------------------------------------------------
def all_layouts(gpus: int, chunks=(2048, 4096, 8192), checkpoints=(None, 131072, 8192), kernels: str = "lc") -> list:
    """Every way to split `gpus` GPUs: one copy of the attention per GPU (ADP), one copy over all GPUs (CP), or in between.
    The chunk and the saved-point distance are part of the choice."""
    out = []
    for groups in [d for d in range(1, gpus + 1) if gpus % d == 0]:
        name = f"ADP{gpus}" if groups == gpus else f"CP{gpus}" if groups == 1 else f"DP{groups}CP{gpus // groups}"
        if gpus == 1:
            name = "1GPU"
        for ch in chunks:
            for ck in checkpoints:
                if ck and ck < ch:
                    continue
                g = steps.Layout(name, gpus, groups, gpus // groups, ch, kernels, ck)
                out.append(g)
    return out


def layout_pools(g) -> dict:
    """The layout as the engine job reads it (infra/launcher/layout.py)."""
    return {"role": "serve", "gpus": g.gpus, "engines": 1, "gpus_per_engine": g.gpus, "tp": 1, "pp": 1, "ep": g.gpus,
            "dp_attention": g.groups, "cp": g.per_request, "host_kv": False, "chunk": g.chunk, "checkpoint": g.checkpoint}


def layout_key(g) -> str:
    return f"{g.name}-chunk{g.chunk}-{g.checkpoint or 'end'}"


def predict_layout(t, g, shape, conc: int, pool_gb: float = 35.58, kv: float = 1584.0) -> dict:
    load = steps.agentx(t, g, shape.isl, shape.osl, shape.think_s, shape.prefix_hit, conc, pool_gb, kv)
    return {"tok_s_gpu": load.tok_s_gpu, "ttft_s": load.ttft_s, "thrash": load.cache.thrash, "cache": load.cache.why,
            "prompt_100k_s": steps.prompt_s(t, g, 100_000), "decode_ms": steps.decode_step_ms(t, g, 4)}


def layout_band(g, measured: set[str]) -> tuple[float, list[str]]:
    """(error band in percent, why) of this layout's predicted AgentX speed, given which layouts have been measured.
    AgentX errors so far: +27% and +17%, and the gap between two layouts was predicted 9% wrong. So the base band is 25%,
    or more where the layout was never run."""
    tr = steps.truth()
    band, why = max(AGENTX_BAND, steps.band(tr)), []
    if g.name not in measured | {r["layout"] for r in tr["prompts"]}:
        band, why = band + 25, [f"no {g.name} run was ever measured"]
    if not 2048 <= g.chunk <= 8192:
        band, why = band + 10, why + [f"chunk {g.chunk:,} was never measured"]
    if g.checkpoint and g.checkpoint not in (8192, 131072):
        band, why = band + 10, why + ["that distance between saved points was never measured"]
    return band, why


def layout_candidates(t, gpus: int, shape, conc: int, current, kernels: str = "lc", measured: set[str] | None = None,
                      history: list[dict] | None = None, pool_gb: float = 35.58, kv: float = 1584.0) -> list[Candidate]:
    """Every layout and chunk choice against the one running now, best first. `current` is a steps.Layout. A choice that
    is never better than another one of the same layout is listed too, so the record shows why it was left out."""
    measured = measured or set()
    od = odds(history or [])["layout"]
    base = predict_layout(t, current, shape, conc, pool_gb, kv)["tok_s_gpu"]
    out = []
    for g in all_layouts(gpus, kernels=kernels):
        p = predict_layout(t, g, shape, conc, pool_gb, kv)
        band, unsure = layout_band(g, measured)
        v = p["tok_s_gpu"] / base
        note = f"; {p['cache']}" if p["thrash"] else ""
        out.append(Candidate(
            id=f"layout:{layout_key(g)}", type="layout", title=f"{g.name}, {g.chunk:,}-token chunks, " +
            (f"a saved point every {g.checkpoint:,} tokens" if g.checkpoint else "one saved point per reply"),
            gain_pct=100 * (v - 1), low_pct=100 * (v * (1 - band / 100) - 1), high_pct=100 * (v * (1 + band / 100) - 1),
            band_pct=band, odds=od, trusted=band <= steps.TRUST_PCT,
            cost_usd=TRIAL_USD if band <= steps.TRUST_PCT else PROBE_USD,
            why=f"predicted {p['tok_s_gpu']:,.0f} tokens per second per GPU, {base:,.0f} now; a 100k prompt takes "
                f"{p['prompt_100k_s']:.1f} s; a decode step {p['decode_ms']:.1f} ms{note}"
                + (f"; unsure: {'; '.join(unsure)}" if unsure else ""),
            layout={**layout_pools(g), "name": g.name, "key": layout_key(g), "predicted_tok_s_gpu": p["tok_s_gpu"],
                    "thrash": p["thrash"], "prompt_100k_s": p["prompt_100k_s"], "decode_ms": p["decode_ms"],
                    "same_as": None}))
    return _prune(sorted(out, key=lambda c: -c.gain_pct))


def _prune(cands: list[Candidate]) -> list[Candidate]:
    """The best variant of each layout name stays open; the others carry the reason they were not the best."""
    best = {c.layout["name"]: c for c in reversed(cands)}
    for c in cands:
        top = best[c.layout["name"]]
        if c is not top:
            times = (1 + top.gain_pct / 100) / max(1e-6, 1 + c.gain_pct / 100)
            c.layout["same_as"] = top.id
            c.why += f"; best of this layout is {top.title}, predicted {times:.2f}x faster"
    return cands


# ---- kernels and structure ---------------------------------------------------------------------------------------
def kernel_candidates(arms: list[dict], kar_minutes: float = 60, agents: int = 3, floor_probed: bool = True,
                      min_gain_pct: float = MIN_GAIN_PCT) -> list[Candidate]:
    """The kernel loop's open choices (kernel_groups.arms) as candidates: one op alone, a region of ops as one kernel,
    a megakernel, or one op split back out."""
    out, regions = [], {a["site"]: set(a.get("members") or []) for a in arms if a.get("family") == "region"}
    for a in arms:
        around = [r for r in regions if a["site"] in regions[r] or r in (a.get("inside") or [])]
        spot = max(around, key=lambda r: (len(regions[r]), r), default=a["site"])  # an op belongs to the widest region around it
        lost = a.get("lost_s_per_h") or 0.0
        o = a.get("odds", 0.5)
        hi = 100 * lost / 3600
        out.append(Candidate(
            id=f"kernel:{a['approach']}:{a['site']}", type=a["approach"], title=f"{a['approach']} of {a['site']}",
            gain_pct=hi * o, low_pct=0.0, high_pct=hi, band_pct=100 * (1 - o), odds=o, trusted=bool(floor_probed),
            cost_usd=kar_minutes / 60 * GPU_USD_H * 0.6, lever=a["site"], spot=spot,
            why=f"{lost:.0f} s of each hour of traffic go to this ({hi:.1f}%); this kind of change worked {100 * o:.0f}% of the "
                "time so far" + ("" if floor_probed else "; its floor is a datasheet number, not a measurement")))
    return out


def structural_candidates(proposals: list[dict], history: list[dict] | None = None) -> list[Candidate]:
    """The structural causes (tokens per step, stalls, batching, fusion, megakernel, host time) as candidates of their
    own approach type: drafter, scheduling, runtime, fusion, megakernel, layout."""
    od, out = odds(history or []), []
    for p in proposals:
        t = kernel_groups.CAUSE.get(p.get("cause")) or kernel_groups.approach_of(p) or "kernel"
        lost = p.get("lost_s_per_h")
        hi = p.get("est_gain_pct") or 0.0
        if lost is None:
            out.append(Candidate(id=f"structural:{p['cause']}", type=t, title=p["lever"], gain_pct=0.0, low_pct=0.0,
                                 high_pct=0.0, odds=od.get(t, 0.5), trusted=False, why="not measured yet: measure first",
                                 lever=p["lever"], evidence=[p.get("evidence")]))
            continue
        o = od.get(t, 0.5)
        out.append(Candidate(id=f"structural:{p['cause']}", type=t, title=p["lever"], gain_pct=hi * o, low_pct=0.0, high_pct=hi,
                             band_pct=100 * (1 - o), odds=o, trusted=True, cost_usd=PROBE_USD, lever=p["lever"],
                             why=f"up to {hi:.1f}% of step time; this kind worked {100 * o:.0f}% of the time", evidence=[p.get("evidence")]))
    return out


# ---- the choice ---------------------------------------------------------------------------------------------------
def _skip_reason(c: Candidate, best: Candidate) -> str:
    """Why a layout is left out, in one sentence with the numbers."""
    times = (1 + best.gain_pct / 100) / max(1e-6, 1 + c.gain_pct / 100)
    band = f"error band {c.band_pct:.0f}%"
    if c.layout.get("thrash"):
        return f"skipped: the saved conversations do not fit in memory ({c.why.split('; ')[-1]}), predicted {times:.1f}x " \
               f"slower than {best.layout['name']} ({band})"
    if times < 1.05:
        return f"skipped: predicted the same as {best.title} (within {100 * (times - 1):.0f}%), and trying both would cost " \
               f"two runs for one answer"
    return f"skipped: predicted {times:.1f}x slower than {best.layout['name']} ({best.title}), {band}"


def hot_spots(cands: list[Candidate]) -> list[dict]:
    """For each slow spot: every kind of fix that was considered, and which one the numbers pick. A spot is an engine op or
    region (its kernel choices), or a cause from the whole step (drafter, scheduling, layout, host time)."""
    spots: dict[str, list[Candidate]] = {}
    for c in cands:
        if c.layout:  # a GPU split: a choice for the whole engine, not for one spot
            continue
        key = c.spot or c.lever or c.id.split(":", 1)[1]
        spots.setdefault(key, []).append(c)
    out = []
    for key, opts in spots.items():
        opts = sorted(opts, key=lambda c: -c.gain_pct)
        out.append({"spot": key, "pick": opts[0].type, "why": opts[0].why, "gain_pct": round(opts[0].gain_pct, 2),
                    "asked": [{"type": c.type, "what": c.title, "gain_pct": round(c.gain_pct, 2), "decision": c.decision, "reason": c.reason}
                              for c in opts]})
    return sorted(out, key=lambda x: -x["gain_pct"])


def choose(cands: list[Candidate], k: int = 3, budget_usd: float = 100.0, explore: float = 1.0,
           tried: dict[str, str] | None = None, history: list[dict] | None = None) -> dict:
    """Sort candidates into try / skip / watch. Nothing is picked just because of the order it was listed in."""
    tried = tried or {}  # candidate id -> its result, in words
    n_hist = len(history or [])
    layouts = [c for c in cands if c.layout]
    best = max(layouts, key=lambda c: c.gain_pct, default=None)
    best_low = best.low_pct if best else -100.0
    for c in cands:
        # a kind that was never tried gets a small bonus (a question worth a cheap answer), so one kind cannot hide the rest
        seen = sum(1 for h in history or [] if h.get("type") == c.type)
        bonus = explore * math.sqrt(math.log(n_hist + 2) / (seen + 1)) if c.trusted else 0.0
        c.score = c.gain_pct + bonus
        if c.id in tried:
            c.decision, c.reason = "skip", tried[c.id]
        elif c.layout and c.layout.get("same_as"):
            c.decision = "skip"
            c.reason = _skip_reason(c, best)
        elif not c.trusted and not c.layout and c.high_pct == 0:
            c.decision, c.reason = "watch", "never measured: measure it first, then decide"
        elif not c.trusted and c.gain_pct < 1:
            c.decision, c.reason = "watch", "the prediction is too uncertain and the gain is small"
        elif c.layout:
            if c.high_pct < best_low - SKIP_PCT and c is not best:
                c.decision = "skip"
                c.reason = _skip_reason(c, best)
            elif not c.trusted:
                c.decision, c.reason = "watch", f"the error band is {c.band_pct:.0f}%, too wide to spend a full trial on; a cheap probe first"
            elif c.gain_pct < MIN_GAIN_PCT:
                c.decision, c.reason = "skip", f"skipped: predicted {c.gain_pct:+.1f}% against the layout running now"
            else:
                c.decision, c.reason = "", ""
        elif c.high_pct < MIN_GAIN_PCT:
            c.decision, c.reason = "skip", f"skipped: at best {c.high_pct:.2f}% of step time"
        elif not c.trusted:
            c.decision, c.reason = "watch", "no measured number behind it yet"
    open_ = [c for c in cands if not c.decision]
    open_.sort(key=lambda c: (-(c.score / max(1.0, c.cost_usd) * 25), -c.gain_pct))
    spent, picked = 0.0, 0
    for c in open_:
        if picked < k and spent + c.cost_usd <= budget_usd:
            c.decision, c.reason = "try", f"expected {c.gain_pct:+.1f}% for ${c.cost_usd:.0f}; {c.odds:.0%} odds"
            picked, spent = picked + 1, spent + c.cost_usd
        else:
            c.decision = "watch" if picked >= k else "skip"
            c.reason = "waits: other choices come first" if picked >= k else f"does not fit the ${budget_usd:.0f} budget"
    return {"try": [c for c in cands if c.decision == "try"], "skip": [c for c in cands if c.decision == "skip"],
            "watch": [c for c in cands if c.decision == "watch"], "spent": round(spent, 2)}


def record(out: dict, **kw) -> dict:
    """The decision as one ledger record."""
    allc = out["try"] + out["watch"] + out["skip"]
    return {"try": [c.as_dict() for c in out["try"]], "skip": [c.as_dict() for c in out["skip"]],
            "watch": [c.as_dict() for c in out["watch"]], "n_candidates": len(allc), "spent_usd": out["spent"], **kw}


def summary(out: dict) -> str:
    t = "; ".join(f"{c.title[:60]} ({c.gain_pct:+.1f}%)" for c in out["try"]) or "nothing"
    return f"try: {t}. skip: {len(out['skip'])}. watch: {len(out['watch'])}."
