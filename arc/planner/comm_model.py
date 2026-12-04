"""The communication cost of a layout, per collective per decode step, calibrated against the engine's measured comm
accounting, and the layouts of a model ranked by predicted step time (stage v0.5, the owner: "projections of collective +
communication overhead ... changes with NVLink domains vs PCIe").

Per collective call:   t = latency + bus bytes / bus bandwidth
  bus bytes      NCCL's convention: an all-reduce moves 2(n-1)/n of its message per rank, an all-to-all or all-gather
                 (n-1)/n, a broadcast its message; the message from the model's shapes and the engine's code path
  latency        per call inside a CUDA graph (a decode step runs in one): fitted to the measured transfer times
                 (profile B-1); before the fit, the planner's 12 us (an assumption)
  bandwidth      the probe's marginal bus bandwidth between its 1 MB and 16 MB messages (its eager times carry about 30 us
                 of host launch per call, which the difference removes); for the all-reduce the fit to B-1 replaces it
  across         a collective that leaves the NVLink domain moves that share over the network card (datasheet 50 GB/s per
                 GPU) with 4x the latency (the planner's scale-out factor, an assumption)
Overlap: none. Measured: at most 0.0003 ms a step of the all-reduce hidden under compute on any rank of B-1; the engine
has no two-batch overlap. A layout that overlaps would subtract its hidden share here.
Skew (waiting for the slowest rank at each collective): sigma x the experts' time per step. sigma is measured from B-1
(the waiting is 94-98% the expert GEMMs of the rank whose shard drew the most rows, KB
dsv41/h200x4/decode/allreduce-skew-is-expert-imbalance): 0.35 at 1 user and at 32 users. Every layout that shards whole
experts over ranks (EP) has the same routing, so the same sigma; expert TP (every rank a slice of every expert) has none
but the measured residual (the 2-6% not in the experts).

The step of a layout (where measured anchors exist: DeepSeek-V4.1-Flash on 4x H200): each kernel group of the measured
profile per rank, as a + b x (rows that rank's attention copy processes) for the row groups and a + c x (share of experts
the step's rows touch) for the experts, fitted at 1 and 32 users; plus the comm model; plus skew. Checked against
measured steps it was not fitted to (4 users, 16 users, and the same-commit DP4 vs CP4 A/B).

    python -m arc.planner.comm_model            # writes runs/analysis/comm_model.json and docs/comm_model.md
    python -m arc.planner.comm_model check FILE  # a comm accounting (comm_accounting_*.json) against the frozen fit
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

FIX = Path(__file__).parent / "fixtures"
B1 = FIX / "comm_b1_1203.json"
ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "arc.comm_model/1"

H, LAYERS, DRAFT_LAYERS, DRAFTS, EXPERTS, ACTIVE = 5120, 40, 3, 5, 384, 6  # DeepSeek-V4.1-Flash (parallelism.work)
GPUS = 4
MAX_BATCH = 32  # frozen-1203: per attention copy (an assumption for DP copies: the engine's max_batch per scheduler)
PRIOR_LATENCY_US = 12.0  # arc/planner/cost.py Coeffs.coll_latency_us: the planner's assumption before any fit
PRIOR_GBS = 300.0  # the planner's bus bandwidth assumption where no probe has measured the machine
SCALEOUT_LATENCY_X = 4.0  # arc/planner/cost.py Coeffs.scaleout_latency_x (assumption)
NETWORK_GBS = 50.0  # network card per GPU, datasheet (arc/planner/hardware.py H200 scaleout_gbs)
BROADCAST_US = None  # filled from B-1: the token broadcasts' measured transfer per call
RESIDUAL_SKEW_SHARE = 0.04  # the share of B-1's skew not in the expert GEMMs (KB: experts 94-98%)
BUS = {"all-reduce": lambda n: 2 * (n - 1) / n, "all-to-all": lambda n: (n - 1) / n,
       "all-gather": lambda n: (n - 1) / n, "broadcast": lambda n: 1.0, "point-to-point": lambda n: 1.0}
EXPERT_GROUP = "MoE experts (Humming)"
NCCL_GROUP = "messages between GPUs (NCCL)"


def fixture() -> dict:
    return json.loads(B1.read_text())


# ---- the probe ------------------------------------------------------------------------------------------------------
PROBE_FIX = FIX / "comm_probe_h200.json"


def probe_fixture() -> dict:
    """For tests only: the probe's tables as the KB held them on 2026-12-03 (fixtures/comm_probe_h200.json). Production
    never reads it: another day's or another machine's numbers are not this machine's measurement."""
    d = json.loads(PROBE_FIX.read_text())
    return {"table": d["table"], "finding": f"{d['finding']} (test fixture)", "basis": "fixture"}


NO_PROBE = ("not probed: the knowledge base has no message tables for this machine; run its hardware probe (the run's "
            "`hardware` phase, infra/hwprobe.py) to measure them")


def probe_tables() -> dict:
    """The probe's per-message tables for H200 by GPU count ({"2": [...], "4": [...]}), from the knowledge base. With
    none, an empty table marked as such: the model then uses its stated priors (basis "prior") and says to run the probe,
    never a snapshot of another machine."""
    try:
        from arc import kb
        f = next((r for r in reversed(kb.load()) if r.id == "hw/h200x4/allreduce_gbs"
                  and (r.structured or {}).get("hw", {}).get("table")), None)
    except Exception:  # noqa: BLE001 - no KB here
        f = None
    if f:
        return {"table": f.structured["hw"]["table"], "finding": f.id, "basis": "measured"}
    return {"table": {}, "finding": None, "basis": "prior", "ask": NO_PROBE}


def marginal_gbs(table: dict, op: str, gpus: int, size: float) -> tuple[float | None, str]:
    """Bus bandwidth between two of the probe's message sizes (1 MB..16 MB, or 16 MB..256 MB above 16 MB): the difference
    of their eager times removes the host's launch time that each eager call carries."""
    rows = sorted((r for r in (table.get(str(gpus)) or []) if (r.get(op) or {}).get("us")), key=lambda r: r["bytes"])
    if len(rows) < 2:
        return None, "not probed"
    pairs = [(a, b) for a, b in zip(rows, rows[1:]) if a["bytes"] >= (1 << 20)]
    if not pairs:
        return None, "not probed"
    a, b = next(((a, b) for a, b in pairs if size <= b["bytes"]), pairs[-1])
    kind = {"allreduce": "all-reduce", "alltoall": "all-to-all", "allgather": "all-gather"}[op]
    f = BUS[kind](gpus)
    dt = (b[op]["us"] - a[op]["us"]) * 1e-6
    if dt <= 0:
        return None, "probe times do not grow with size"
    return (b["bytes"] - a["bytes"]) * f / dt / 1e9, f"probe {op} {gpus} GPUs, {a['bytes'] >> 20}..{b['bytes'] >> 20} MB"


# ---- one call ----------------------------------------------------------------------------------------------------------
@dataclass
class Rate:
    latency_us: float
    gbs: float
    basis: str


def call_us(kind: str, gpus: int, nbytes: float, rate: Rate, across: float = 0.0) -> dict:
    """One collective call: latency + bus bytes / bandwidth; the share `across` that leaves the NVLink domain goes over the
    network card at its datasheet speed with SCALEOUT_LATENCY_X times the latency."""
    bus = nbytes * BUS[kind](gpus)
    lat = rate.latency_us * (SCALEOUT_LATENCY_X if across else 1.0)
    bw_us = bus * (1 - across) / (rate.gbs * 1e9) * 1e6 + (bus * across / (NETWORK_GBS * 1e9) * 1e6 if across else 0.0)
    return {"latency_us": round(lat, 3), "bandwidth_us": round(bw_us, 3), "us": round(lat + bw_us, 3),
            "bus_bytes": round(bus), "basis": rate.basis + ("; across machines: network card datasheet" if across else "")}


_CAL: dict = {}


def rate_for(kind: str, gpus: int, hw: dict, gpu: str) -> Rate:
    """The latency and bandwidth the planner's table uses for one message kind (arc/planner/parallelism.messages):
    H200 inside one NVLink domain: the all-reduce as fitted to B-1, other kinds the probe's marginal bandwidth with the
    fitted latency; any other GPU: the planner's 12 us and the link's speed in `hw` (measured or datasheet, as labelled
    there) at the planner's 70% link efficiency."""
    if gpu == "H200" and gpus <= 8:
        if "cal" not in _CAL:
            _CAL["cal"] = calibrate(fixture(), {"table": hw.get("tables") or {}, "finding": hw.get("tables_finding")})
        fit = _CAL["cal"]["fitted"]
        if kind == "all-reduce":
            return Rate(fit["latency_us"], fit["gbs"], fit["basis"])
        op = {"all-to-all": "alltoall", "all-gather": "allgather", "point-to-point": "alltoall"}.get(kind, "allgather")
        gbs, basis = marginal_gbs(hw.get("tables") or {}, op, min(gpus, 4), 4 << 20)
        if gbs:
            return Rate(fit["latency_us"], gbs, f"latency: B-1's fitted in-graph latency (assumed for {kind}); {basis}")
    link = ((hw.get("link_in_gbs") or {}).get("value") or 0) * 0.70
    label = (hw.get("link_in_gbs") or {}).get("label", "unknown")
    return Rate(PRIOR_LATENCY_US, link or 1.0, f"prior: {PRIOR_LATENCY_US} us (planner assumption) + 70% of the link's "
                                               f"{label} speed")


# ---- calibration against B-1 -------------------------------------------------------------------------------------------
def allreduce_bytes(users: int, drafts: int = DRAFTS) -> tuple[float, float]:
    """(target layer, draft layer) message bytes of the replicated-rows all-reduce: FP32 partials of every row an
    attention copy holds. Target layers verify drafts + 1 rows per user (deepseek_v41/batch.py positions[batch, queries];
    experts.py replicated_experts all-reduces hidden.shape[0] rows); draft layers `drafts` rows per user (planner
    convention, parallelism.messages)."""
    return users * (drafts + 1) * H * 4.0, users * drafts * H * 4.0


def _mean_call_bytes(users: int) -> float:
    t, d = allreduce_bytes(users)
    return (LAYERS * t + DRAFT_LAYERS * d) / (LAYERS + DRAFT_LAYERS)


def calibrate(fix: dict | None = None, probe: dict | None = None) -> dict:
    """The all-reduce's latency and bandwidth fitted to B-1's measured transfer per call at 1 and 32 users (100k context),
    checked at 512 tokens of context (same messages, separate windows); sigma (skew / experts' time) per scenario."""
    fix = fix or fixture()
    probe = probe if probe is not None else probe_tables()
    sc = fix["scenarios"]
    per_call = {k: v["all_reduce"]["transfer_ms"] * 1e3 / v["all_reduce"]["calls_per_step"] for k, v in sc.items()}
    lo, hi = sc["D2"], sc["D4"]
    b_lo, b_hi = _mean_call_bytes(lo["users"]) * 1.5, _mean_call_bytes(hi["users"]) * 1.5
    gbs = (b_hi - b_lo) / ((per_call["D4"] - per_call["D2"]) * 1e-6) / 1e9
    lat = per_call["D2"] - b_lo / (gbs * 1e9) * 1e6
    pm, pbasis = marginal_gbs(probe.get("table") or {}, "allreduce", GPUS, b_hi / 1.5)
    prior = Rate(PRIOR_LATENCY_US, pm or PRIOR_GBS, f"prior: {PRIOR_LATENCY_US} us (planner assumption) + " + (
        pbasis if pm else f"{PRIOR_GBS:.0f} GB/s (planner assumption: {NO_PROBE})"))
    fit = Rate(round(lat, 3), round(gbs, 1), "fitted to profile B-1 (D2, D4): in-graph NCCL AllReduce RING_LL")
    bc = [v["broadcast"]["transfer_ms"] * 1e3 / v["broadcast"]["calls_per_step"] for v in sc.values()
          if v["broadcast"]["calls_per_step"]]
    rows = []
    for k, v in sorted(sc.items()):
        u = v["users"]
        t, d = allreduce_bytes(u)
        calls = v["all_reduce"]["calls_per_step"]
        mean_b = _mean_call_bytes(u)
        pred = {name: call_us("all-reduce", GPUS, mean_b, r)["us"] for name, r in (("prior", prior), ("fitted", fit))}
        exp_ms = sum(v["experts_ms_by_rank"]) / len(v["experts_ms_by_rank"])
        acct_bytes = u * H * 4.0  # what the B-1 accounting assumed: batch x 5120 x 4 (comm_accounting_B-1.py line 15)
        rows.append({
            "scenario": k, "users": u, "context": v["prompt_tokens"], "used_for_fit": k in ("D2", "D4"),
            "calls_per_step": {"predicted": LAYERS + DRAFT_LAYERS, "measured": calls},
            "bytes_per_call": {"predicted_target": t, "predicted_draft": d, "accounting_assumed": acct_bytes},
            "transfer_us_per_call": {"measured": round(per_call[k], 2), **{n: round(x, 2) for n, x in pred.items()}},
            "transfer_ms_per_step": {"measured": v["all_reduce"]["transfer_ms"],
                                     "fitted": round(pred["fitted"] * (LAYERS + DRAFT_LAYERS) / 1e3, 4),
                                     "prior": round(pred["prior"] * (LAYERS + DRAFT_LAYERS) / 1e3, 4)},
            "bus_gbs": {"with_engine_bytes": round(mean_b * 1.5 / (per_call[k] * 1e-6) / 1e9, 1),
                        "with_accounting_bytes": round(acct_bytes * 1.5 / (per_call[k] * 1e-6) / 1e9, 1)},
            "hidden_ms": {"measured": v["all_reduce"]["hidden_ms"], "assumed": 0.0},
            "skew_ms": {"measured": v["all_reduce"]["skew_ms"], "experts_ms": round(exp_ms, 4),
                        "sigma": round(v["all_reduce"]["skew_ms"] / exp_ms, 4)}})
    sig = [r["skew_ms"]["sigma"] for r in rows if r["used_for_fit"]]
    sigma = round(sum(sig) / len(sig), 4)
    for r in rows:
        r["skew_ms"]["predicted"] = round(sigma * r["skew_ms"]["experts_ms"], 4)
    return {"prior": asdict(prior), "fitted": asdict(fit), "sigma": sigma,
            "broadcast_us": round(sum(bc) / len(bc), 2) if bc else None, "probe_finding": probe.get("finding"),
            "rows": rows, "source": fix["source"], "files": fix["files"],
            "note": ("The B-1 accounting's 655,360 bytes and 24.7 GB/s at 32 users assumed one row per user "
                     "(batch x 5,120 x 4). A decode step verifies drafts + 1 = 6 rows per user, so the message is "
                     "3,932,160 bytes and the bus moved about 148 GB/s; the Dec 3 one-user profile already showed "
                     "6 rows x 5,120 x 4 = 122,880 bytes (arc/planner/fixtures/nccl_profile_1203.json).")}


# ---- layouts -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    key: str
    name: str
    attn_dp: int
    cp: int
    ep: int
    expert_tp: int = 1
    current: bool = False

    @property
    def copy(self) -> int:  # GPUs of one attention copy (CP copies decode rows on every GPU of the copy)
        return GPUS // self.attn_dp

    def engine_layout(self) -> dict:
        return {"attn_dp": self.attn_dp, "cp": self.cp, "ep": self.ep, **({"expert_tp": self.expert_tp}
                                                                          if self.expert_tp > 1 else {})}


LAYOUTS = (Layout("cp4-ep4", "CP4 x EP4", 1, 4, 4, current=True),
           Layout("dp4-ep4", "DP4 x EP4 (DP attention)", 4, 1, 4),
           Layout("dp2-cp2-ep4", "DP2 x CP2 x EP4", 2, 2, 4),
           Layout("cp4-etp4", "CP4 x expert-TP4", 1, 4, 1, expert_tp=4))


def engine_runs(lay: Layout) -> dict:
    """Whether the product's job may start it (infra/launcher/deepseek_v41.json `layouts`)."""
    try:
        allowed = json.loads((ROOT / "infra" / "launcher" / "deepseek_v41.json").read_text())["layouts"]
    except (OSError, ValueError, KeyError):
        allowed = []
    ok = lay.expert_tp == 1 and {"attn_dp": lay.attn_dp, "cp": lay.cp, "ep": lay.ep} in allowed
    why = ("a named layout of infra/launcher/deepseek_v41.json" if ok else
           "not a named layout; the replicated all-reduce path requires expert_tp = 1 (deepseek_v41/experts.py, "
           "cp_moe_reduce condition)" if lay.expert_tp > 1 else "not a named layout of infra/launcher/deepseek_v41.json")
    return {"can": ok, "why": why}


def reach(ep: int, active: int = ACTIVE) -> float:
    """Other ranks one row's experts sit on (uniform routing)."""
    return (ep - 1) * (1 - (1 - 1 / ep) ** active)


def collectives(lay: Layout, users: int, cal: dict, probe: dict, drafts: int = DRAFTS) -> list[dict]:
    """The collectives of one decode step of `lay` with `users` users, each with its message, count and cost."""
    fit = Rate(**cal["fitted"])
    tables = probe.get("table") or {}
    per_copy = math.ceil(users / lay.attn_dp)
    out = []

    def add(site, kind, transport, gpus, nbytes, count, rate, basis_extra=""):
        if count and nbytes > 0 and gpus > 1:
            c = call_us(kind, gpus, nbytes, rate)
            out.append({"site": site, "kind": kind, "transport": transport, "gpus": gpus, "bytes": round(nbytes),
                        "count": count, **c, "ms_per_step": round(c["us"] * count / 1e3, 4),
                        "basis": c["basis"] + basis_extra})
    if lay.attn_dp == 1:  # one copy over all GPUs: every rank holds every row; one all-reduce adds the experts' partials
        t, d = allreduce_bytes(per_copy, drafts)
        how = "every rank runs its experts on all rows, one all-reduce adds the FP32 partials (experts.py replicated_experts)"
        if lay.expert_tp > 1:
            how = "every rank runs its slice of every expert on all rows; one all-reduce adds the FP32 partials"
        add("MoE output, target layers", "all-reduce", "NCCL in the CUDA graph", GPUS, t, LAYERS, fit, f": {how}")
        add("MoE output, draft layers", "all-reduce", "NCCL in the CUDA graph", GPUS, d, DRAFT_LAYERS, fit, f": {how}")
    else:  # DP copies: each copy's source rank sends its rows only to the ranks owning their experts, and gets FP32 back
        gbs, basis = marginal_gbs(tables, "alltoall", GPUS, 4 << 20)
        a2a = Rate(fit.latency_us, gbs or fit.gbs, f"latency: the NCCL all-reduce's fitted in-graph latency (assumed; "
                                                   f"FlashInfer's moe_a2a is not measured); bandwidth: " + (basis if gbs else
                                                   "prior: the fitted all-reduce bandwidth stands in (no all-to-all probe)"))
        for site, rows, layers, active in (("target layers", per_copy * (drafts + 1), LAYERS, ACTIVE),
                                           ("draft layers", per_copy * drafts, DRAFT_LAYERS, 3)):
            rr = reach(lay.ep, active)
            # the all-to-all's message per rank is its buffer; the bus factor (n-1)/n of it is what leaves the rank
            add(f"MoE dispatch, {site}", "all-to-all", "FlashInfer moe_a2a (NVLink one-sided writes)", lay.ep,
                rows * rr * (2 * H + 8 * active) * lay.ep / (lay.ep - 1), layers, a2a,
                f": BF16 rows + top-k ids and weights to {rr:.2f} other ranks a row on average")
            add(f"MoE combine, {site}", "all-to-all", "FlashInfer moe_a2a (NVLink one-sided writes)", lay.ep,
                rows * rr * 4 * H * lay.ep / (lay.ep - 1), layers, a2a, ": FP32 partials back to the row's rank")
            if lay.copy > 1:  # one copy dispatches; the result is broadcast to the copy's other ranks
                gb2, b2 = marginal_gbs(tables, "allgather", lay.copy, rows * H * 4)
                bc = Rate(cal.get("broadcast_us") or fit.latency_us, gb2 or fit.gbs,
                          f"latency: B-1's token broadcasts in the graph; bandwidth: "
                          + (f"{b2} (no broadcast probe)" if gb2 else "prior: the fitted all-reduce bandwidth stands in"))
                add(f"copy broadcast, {site}", "broadcast", "NCCL in the CUDA graph", lay.copy, rows * H * 4, layers, bc,
                    ": the dispatching rank's FP32 result to the rest of its copy (expert_parallel.py _broadcast)")
    if cal.get("broadcast_us"):  # the decode step's 2 token broadcasts (measured; every layout)
        out.append({"site": "token broadcasts", "kind": "broadcast", "transport": "NCCL", "gpus": GPUS, "bytes": None,
                    "count": 2, "latency_us": cal["broadcast_us"], "bandwidth_us": 0.0, "us": cal["broadcast_us"],
                    "ms_per_step": round(2 * cal["broadcast_us"] / 1e3, 4), "basis": "measured in B-1 (every layout)"})
    return out


# ---- the measured step, by kernel group ------------------------------------------------------------------------------
def distinct_share(users: int, drafts: int = DRAFTS) -> float:
    picks = users * (drafts + 1) * ACTIVE
    return 1 - (1 - 1 / EXPERTS) ** picks


def fit_groups(fix: dict, lo: str = "D2", hi: str = "D4") -> dict:
    """Per kernel group (mean over ranks), from the scenarios at 1 and 32 users: rows groups a + b x rows-users; the
    experts a + c x distinct-experts share; host time outside the GPU's span the same way as the row groups."""
    a, b = fix["scenarios"][lo], fix["scenarios"][hi]
    ua, ub = a["users"], b["users"]
    out = {}
    for g in a["groups_ms"]:
        if g == NCCL_GROUP:
            continue
        ya, yb = a["groups_ms"][g], b["groups_ms"].get(g, 0.0)
        if g == EXPERT_GROUP:
            xa, xb = distinct_share(ua), distinct_share(ub)
        else:
            xa, xb = ua, ub
        slope = (yb - ya) / (xb - xa)
        out[g] = {"a": ya - slope * xa, "b": slope, "x": "experts share" if g == EXPERT_GROUP else "users"}
    host = {k: v["step_ms_p50"] - sum(v["groups_ms"].values()) for k, v in ((lo, a), (hi, b))}
    s = (host[hi] - host[lo]) / (ub - ua)
    out["host time outside the GPU span"] = {"a": host[lo] - s * ua, "b": s, "x": "users"}
    return out


def project(lay: Layout, users: int, groups: dict, cal: dict, probe: dict) -> dict:
    """One decode step of `lay` with `users` users: the busiest rank's row groups (its attention copy's users), the
    experts (every user's rows reach the expert shards), the collectives, the skew."""
    u_rank = math.ceil(users / lay.attn_dp)
    rows_ms = sum(g["a"] + g["b"] * u_rank for k, g in groups.items() if k != EXPERT_GROUP)
    e = groups[EXPERT_GROUP]
    exp_ms = e["a"] + e["b"] * distinct_share(users)
    coll = collectives(lay, users, cal, probe)
    comm_ms = sum(c["ms_per_step"] for c in coll)
    sigma = cal["sigma"] * (RESIDUAL_SKEW_SHARE if lay.expert_tp > 1 else 1.0)
    skew = sigma * exp_ms
    return {"layout": lay.name, "users": users, "users_per_copy": u_rank, "step_ms": round(rows_ms + exp_ms + comm_ms + skew, 3),
            "parts_ms": {"row groups (attention copy)": round(rows_ms, 3), "experts": round(exp_ms, 3),
                         "collectives": round(comm_ms, 3), "skew": round(skew, 3)},
            "collectives": coll, "extrapolated": users > 32 or u_rank > 32}  # the fit spans 1..32 users


# ---- checks it was not fitted to -------------------------------------------------------------------------------------
CHECKS = [  # measured steps of the frozen engine (CP4 x EP4) and of the same-commit DP4 vs CP4 A/B
    {"what": "CP4 x EP4, 1 user decoding at 100k cached (frozen engine ec2156a)", "layout": "cp4-ep4", "users": 1,
     "measured_ms": 14.088, "source": "runs/dsv41-h200/ledger/stack.jsonl line 6 (decode1)"},
    {"what": "CP4 x EP4, 4 users decoding at 100k cached (frozen engine ec2156a)", "layout": "cp4-ep4", "users": 4,
     "measured_ms": 20.483, "source": "runs/dsv41-h200/ledger/stack.jsonl line 6 (decode4)"},
    {"what": "CP4 x EP4, 16 users (frozen-1203 in the product's job, 4,096-token prompts)", "layout": "cp4-ep4",
     "users": 16, "measured_ms": 42.4, "fit": "D1/D3 (512-token context: the nearer)",
     "source": "infra/launcher/deepseek_v41.json frozen-1203 proof_b decode_step_ms_16_users"},
]
AB = {"what": "same commit da198d5, 100k prompt: DP4 x EP4 vs CP4 x EP4 (older engine than the fit)",
      "source": "runs/dsv41-h200/ledger/stack.jsonl line 1 (layout_bench adp4-lc, cp4-lc)",
      "ratio_dp4_over_cp4": {"1": round(21.789 / 22.779, 4), "4": round(23.916 / 27.999, 4)},
      "prefill_step_ms": {"one 100k prompt": {"DP4": 253.3, "CP4": 141.3}, "four 100k prompts": {"DP4": 281.9, "CP4": 538.2}}}


def checks(fix: dict, cal: dict, probe: dict) -> dict:
    by = {lay.key: lay for lay in LAYOUTS}
    g100, g512 = fit_groups(fix, "D2", "D4"), fit_groups(fix, "D1", "D3")
    out = []
    for c in CHECKS:
        g = g512 if c.get("fit", "").startswith("D1") else g100
        p = project(by[c["layout"]], c["users"], g, cal, probe)["step_ms"]
        out.append({**c, "predicted_ms": p, "error_pct": round((p / c["measured_ms"] - 1) * 100, 1)})
    ratio = {u: round(project(by["dp4-ep4"], int(u), g100, cal, probe)["step_ms"] /
                      project(by["cp4-ep4"], int(u), g100, cal, probe)["step_ms"], 4) for u in ("1", "4")}
    return {"steps": out, "ab": {**AB, "predicted_ratio": ratio}}


# ---- the ranking, as predictions the app can test ------------------------------------------------------------------
LOADS = (1, 2, 4, 8, 16, 32, 64, 128)  # arc.fixed_benchmark.settings()["loads"]


def _users(n: int) -> str:
    return f"{n} user" + ("" if n == 1 else "s")


def band(lay: Layout, err: float) -> float:
    """The kill band: the current layout's own checks' worst error, at least 10%; layouts with an unmeasured transport
    (FlashInfer's all-to-all, a broadcast) or an untested expert split twice that."""
    base = max(0.10, err)
    return round(base * (1 if lay.current else 2), 3)


KB_PREFIX = "layout/dsv41-h200x4/"
SETTING = "frozen-1203"  # the named setting the fit's profile (B-1) ran: absolute steps compare only under it


def measured_steps(findings=None) -> dict[str, dict]:
    """Layout steps measured by a run's layout A/B (the plan phase's loop, below), from the knowledge base: {prediction
    id: {"step_ms", "run", "date", "verdict"}}. A later finding with the same id replaces an earlier one."""
    if findings is None:
        try:
            from arc import kb
            findings = kb.load()
        except Exception:  # noqa: BLE001 - no KB: nothing measured
            findings = []
    out = {}
    for f in findings:
        st = (getattr(f, "structured", None) or {}).get("layout_step") if not isinstance(f, dict) else \
            (f.get("structured") or {}).get("layout_step")
        fid = f["id"] if isinstance(f, dict) else f.id
        if fid.startswith(KB_PREFIX) and isinstance(st, dict) and isinstance(st.get("step_ms"), (int, float)):
            out[fid] = {k: st.get(k) for k in ("step_ms", "run", "verdict", "predicted", "setting", "ratio_to_current",
                                               "current_step_ms")} | {
                "date": f.get("date") if isinstance(f, dict) else f.date}
    return out


def from_operator_jobs(jobs: list[dict], control: list[dict]) -> dict[str, dict]:
    """Layout steps a run measured with operator jobs (POST /v1/runs/{id}/jobs: jobs/operator_job_done, its prediction's
    id one of these): {prediction id: {"step_ms", "tag", "setting"}} (the setting from the request's params). With a
    candidate and its current layout both measured in the run, each also gets the ratio of the pair."""
    asked = {r.get("tag"): r for r in control if r.get("kind") == "job_requested_operator"}
    out = {}
    for r in jobs:
        pid = str(((r.get("prediction") or {}).get("id")) or "")
        if r.get("kind") == "operator_job_done" and pid.startswith(KB_PREFIX) and isinstance(r.get("measured"), (int, float)):
            out[pid] = {"step_ms": r["measured"], "tag": r.get("tag"),
                        "setting": ((asked.get(r.get("tag")) or {}).get("params") or {}).get("setting")}
    return pair_ratios(out)


def pair_ratios(found: dict[str, dict]) -> dict[str, dict]:
    """Each candidate's ratio to the current layout at the same users, when both were measured under one setting."""
    cur = next(x for x in LAYOUTS if x.current)
    for pid, m in found.items():
        tail = pid[len(KB_PREFIX):].split("/", 1)
        if len(tail) != 2 or tail[0] == cur.key:
            continue
        c = found.get(f"{KB_PREFIX}{cur.key}/{tail[1]}")
        if c and c.get("setting") == m.get("setting") and c.get("step_ms"):
            m.update(ratio_to_current=round(m["step_ms"] / c["step_ms"], 4), current_step_ms=c["step_ms"])
    return found


def equivalent(m: dict, lay: "Layout", users: int, measured: dict, cur_predicted: float | None) -> tuple:
    """A measured step as the ranking uses it: as measured under SETTING; under another setting (a split-gated setting
    refused the candidate, so both ran under another), the measured ratio to the current layout times the current
    layout's step under SETTING (measured there, else predicted); the current layout's own step under another setting
    stands for nothing here."""
    if (m.get("setting") or SETTING) == SETTING:
        return m["step_ms"], "measured"
    if lay.current or not m.get("ratio_to_current"):
        return cur_predicted if lay.current else None, f"tested under {m.get('setting')}: not like for like"
    c = measured.get(f"{KB_PREFIX}{next(x for x in LAYOUTS if x.current).key}/decode-{users}u-100k") or {}
    base = c["step_ms"] if (c.get("setting") or SETTING) == SETTING and c.get("step_ms") else cur_predicted
    return round(m["ratio_to_current"] * base, 3), f"measured ratio {m['ratio_to_current']} under {m.get('setting')}"


def rank(fix: dict | None = None, probe: dict | None = None, loads=LOADS, cal: dict | None = None,
         measured: dict | None = None) -> dict:
    """The layouts ranked by decode step at each load: a measured step (a layout A/B's, from the KB) where one exists for
    that layout, users and context, else the prediction."""
    measured = measured_steps() if measured is None else measured
    fix = fix or fixture()
    probe = probe if probe is not None else probe_tables()
    cal = cal or calibrate(fix, probe)
    groups = fit_groups(fix, "D2", "D4")
    chk = checks(fix, cal, probe)
    err = max(abs(c["error_pct"]) for c in chk["steps"]) / 100
    table, preds = [], []
    cur = next(lay for lay in LAYOUTS if lay.current)
    cur_pred = {min(x, MAX_BATCH): project(cur, min(x, MAX_BATCH), groups, cal, probe)["step_ms"] for x in loads}
    for load in loads:
        batch = min(load, MAX_BATCH)  # equal decode batch: the same users on every layout
        rows = []
        for lay in LAYOUTS:
            p = project(lay, batch, groups, cal, probe)
            cap = MAX_BATCH * lay.attn_dp
            more = project(lay, min(load, cap), groups, cal, probe) if load > MAX_BATCH and cap > MAX_BATCH else None
            m = measured.get(f"{KB_PREFIX}{lay.key}/decode-{batch}u-100k")
            step, basis = (p["step_ms"], "predicted") if not m else equivalent(m, lay, batch, measured, cur_pred[batch])
            if step is None:
                step, basis = p["step_ms"], f"predicted ({basis})"
            rows.append({"layout": lay.key, "name": lay.name, "engine": engine_runs(lay), "batch": batch,
                         "step_ms": step, "basis": basis,
                         "predicted_ms": p["step_ms"], **({"measured": m} if m else {}), "parts_ms": p["parts_ms"],
                         "at_load": None if more is None else {"batch": more["users"], "step_ms": more["step_ms"],
                                                               "extrapolated": more["extrapolated"]}})
        rows.sort(key=lambda r: r["step_ms"])
        for i, r in enumerate(rows, 1):
            r["rank"] = i
        table.append({"load": load, "decode_batch": batch, "rows": rows})
    for load in (1, 4, 32):
        t = next(x for x in table if x["load"] == load)
        base = next(r for r in t["rows"] if r["layout"] == cur.key)
        for r in t["rows"]:
            lay = next(x for x in LAYOUTS if x.key == r["layout"])
            bw = band(lay, err)
            p = r["step_ms"]
            pid = f"layout/dsv41-h200x4/{lay.key}/decode-{t['decode_batch']}u-100k"
            pr = {"id": pid, "layout": lay.name, "engine_layout": lay.engine_layout(), "engine": r["engine"],
                  "scenario": {"kind": "decode", "batch": t["decode_batch"], "prompt_tokens": 100_000},
                  "metric": "decode step ms (p50 of the profile window)", "predicted": p,
                  "band": [round(p * (1 - bw), 2), round(p * (1 + bw), 2)],
                  "kill_if": f"measured outside {round(p * (1 - bw), 2)}..{round(p * (1 + bw), 2)} ms",
                  "test": (f"the profile phase's decode scenario ({_users(t['decode_batch'])}, 100k prompt) on layout "
                           f"{lay.engine_layout()}" + ("" if r["engine"]["can"] else
                                                       f"; the engine job does not start it today: {r['engine']['why']}")),
                  "parts_ms": r["parts_ms"]}
            if not lay.current:
                d = round((p / base["step_ms"] - 1) * 100, 1)
                pr["claim"] = (f"{lay.name} decodes {_users(t['decode_batch'])} at 100k in {p:.1f} ms, {abs(d)}% "
                               f"{'below' if d < 0 else 'above'} {cur.name}'s {base['step_ms']:.1f} ms")
                pr["decisive"] = (f"if measured >= {base['step_ms']:.1f} ms, {lay.name} does not beat {cur.name} at "
                                  f"{_users(t['decode_batch'])}: drop it" if d < 0 else
                                  f"if measured < {base['step_ms']:.1f} ms, the model is wrong about {lay.name} at "
                                  f"{_users(t['decode_batch'])}")
            preds.append(pr)
    # the collectives' own predictions, for the next all-rank profile of the current layout (run 060603's first)
    for u in (1, 32):
        p = project(cur, u, groups, cal, probe)
        tr = sum(c["ms_per_step"] for c in p["collectives"] if c["kind"] == "all-reduce")
        preds.append({"id": f"comm/dsv41-h200x4/{cur.key}/allreduce-{u}u", "layout": cur.name,
                      "engine_layout": cur.engine_layout(), "scenario": {"kind": "decode", "batch": u,
                                                                         "prompt_tokens": 100_000},
                      "metric": "all-reduce transfer ms per step (arc/comm_accounting.py transfer_ms)",
                      "predicted": round(tr, 4), "band": [round(tr * 0.8, 4), round(tr * 1.2, 4)],
                      "kill_if": f"measured outside {tr * 0.8:.3f}..{tr * 1.2:.3f} ms, or calls per step not 42-43",
                      "test": "the next all-rank profile of the current layout (comm accounting)"})
        sk = p["parts_ms"]["skew"]
        preds.append({"id": f"comm/dsv41-h200x4/{cur.key}/skew-{u}u", "layout": cur.name,
                      "engine_layout": cur.engine_layout(), "scenario": {"kind": "decode", "batch": u,
                                                                         "prompt_tokens": 100_000},
                      "metric": "all-reduce skew ms per step (arc/comm_accounting.py skew_ms)", "predicted": sk,
                      "band": [round(sk * 0.7, 4), round(sk * 1.3, 4)],
                      "kill_if": "measured skew / experts' time outside 0.25..0.45",
                      "test": "the next all-rank profile of the current layout (comm accounting)"})
    for pr in preds:  # a prediction a layout A/B already tested says so, with what it stands for under SETTING
        if pr["id"] in measured:
            lay = next(x for x in LAYOUTS if pr["id"].startswith(f"{KB_PREFIX}{x.key}/"))
            u = pr["scenario"]["batch"]
            eq, basis = equivalent(measured[pr["id"]], lay, u, measured, cur_pred.get(u))
            pr["tested"] = {**measured[pr["id"]], "equivalent_ms": eq, "basis": basis}
    return {"loads": list(loads), "ranking": table, "predictions": preds, "checks": chk, "band_basis": (
        f"the current layout's worst error on steps it was not fitted to: {err * 100:.1f}% (at least 10%); twice that "
        "for a layout with an unmeasured transport or expert split")}


def decisive(comm: dict, done: set | None = None) -> dict | None:
    """The prediction a run tests first: a layout the engine runs that beats the current one at the same users by more
    than its own band (its band's upper end below the current layout's predicted step), at the most users there is such
    a prediction for; None when none does, or each such prediction already has a verdict (`done`: their ids)."""
    done = done or set()
    preds = comm.get("predictions") or []
    cur = {p["scenario"]["batch"]: p for p in preds if p["id"].startswith("layout/") and "claim" not in p}
    best: dict = {}  # the fastest measured step per users (any layout's A/B): a candidate must beat that too
    for p in preds:
        eq = (p.get("tested") or {}).get("equivalent_ms", (p.get("tested") or {}).get("step_ms"))
        if p["id"].startswith("layout/") and eq is not None:
            u = p["scenario"]["batch"]
            best[u] = min(best.get(u, float("inf")), eq)
    cands = []
    for p in preds:
        if not p["id"].startswith("layout/") or "claim" not in p or p["id"] in done or p.get("tested"):
            continue
        u = p["scenario"]["batch"]
        base = cur.get(u)
        if not base or not (p.get("engine") or {}).get("can"):
            continue
        bt = base.get("tested") or {}
        ref = min(bt.get("equivalent_ms", bt.get("step_ms")) or base["predicted"], best.get(u, float("inf")))
        if p["band"][1] < ref:
            cands.append((u, (ref - p["predicted"]) / ref, p, base))
    if not cands:
        return None
    users, gain, p, base = max(cands, key=lambda c: (c[0], c[1]))
    return {"prediction": p, "current": base, "gain": round(gain, 4),
            "why": f"{p['layout']} is predicted {gain * 100:.0f}% below the best known step at {_users(users)} "
                   f"({p['predicted']} ms; {base['layout']} {(base.get('tested') or {}).get('step_ms') or base['predicted']} "
                   f"ms), by more than its band ({p['band'][0]}..{p['band'][1]})"}


def ab_jobs(pick: dict, scens: list[dict]) -> list[dict]:
    """The A/B as profile jobs of the run (orchestrator._profile_job): the candidate layout first (the decisive
    prediction), then the current one on the same engine, each the decode scenario at the prediction's users and context
    (its batch set when the plan's own scenario has another)."""
    sc = pick["prediction"]["scenario"]
    long_ = [x for x in scens if x["kind"] == "decode" and x["prompt_tokens"] == sc["prompt_tokens"]]
    if not long_:
        raise ValueError(f"no decode scenario at {sc['prompt_tokens']} prompt tokens in the plan")
    base = max(long_, key=lambda x: x["batch"])  # D4: the max batch at the long prompt
    jobs = []
    for role, p in (("candidate", pick["prediction"]), ("current", pick["current"])):
        lay = next(x for x in LAYOUTS if x.engine_layout() == p["engine_layout"])
        jobs.append({"job": "A", "tag": f"layout-ab-{lay.key}-{sc['batch']}u", "tool": None, "only": [base["id"]],
                     **({"batch": {base["id"]: sc["batch"]}} if base["batch"] != sc["batch"] else {}),
                     "layout": plan_layout(lay), "role": role, "prediction": p["id"], "scenario_id": base["id"]})
    return jobs


def plan_layout(lay: Layout) -> dict:
    """The layout as the engine job takes a planned one (infra/launcher/layout.topology: one serve pool)."""
    return {"chosen": f"layout-ab-{lay.key}", "label": lay.name,
            "pools": [{"role": "serve", "gpus_per_engine": GPUS, "engines": 1, "dp_attention": lay.attn_dp,
                       "cp": lay.cp, "ep": lay.ep, "tp": 1}]}


def window_step_ms(record: dict) -> float | None:
    """A profile scenario record's decode step: the median of every window's step times (the same rule as
    runs.operator_measure, agreed with the DeepSeek lane, so an operator job and the loop compute one number)."""
    steps = sorted(float(x) for w in record.get("windows") or [] for x in (w.get("step_ms") or [])
                   if isinstance(x, (int, float)))
    if not steps:
        return None
    n = len(steps)
    return round(steps[n // 2] if n % 2 else (steps[n // 2 - 1] + steps[n // 2]) / 2, 3)


def ab_verdict(pick: dict, measured: float | None, current_measured: float | None, setting: str | None = None) -> dict:
    """The A/B's verdict. The decision is the pair on one engine: the lever is dead when the candidate is not faster than
    the current layout. The model: under SETTING, the candidate's own band; under another setting (the run's setting
    refused the candidate), the measured ratio candidate / current against the predicted ratio, within the candidate's
    relative band (agreed with the DeepSeek lane: DP4 / CP4 predicted 0.544, band 0.435..0.653); the absolute verdict is
    then information only."""
    p, c = pick["prediction"], pick["current"]
    setting = setting or SETTING
    if measured is None:
        return {"id": p["id"], "verdict": "not measured", "predicted": p["predicted"], "measured": None,
                "setting": setting, "summary": f"{p['layout']}: the A/B measured no step; nothing is decided"}
    absolute = check_prediction(p, measured)
    out = {**absolute, "band": p["band"], "setting": setting, "current_id": c["id"], "current_measured": current_measured,
           "current_predicted": c["predicted"], "beats_current": current_measured is not None and measured < current_measured}
    rel = (p["band"][1] - p["predicted"]) / p["predicted"]
    pred_ratio = p["predicted"] / c["predicted"]
    out["ratio"] = {"predicted": round(pred_ratio, 4), "band": [round(pred_ratio * (1 - rel), 3), round(pred_ratio * (1 + rel), 3)]}
    if current_measured:
        r = measured / current_measured
        lo, hi = out["ratio"]["band"]
        out["ratio"].update(measured=round(r, 4), verdict="held" if lo <= r <= hi else "killed")
    out["lever"] = "not decided" if current_measured is None else ("alive" if out["beats_current"] else "dead")
    if setting != SETTING:  # the absolute band was fitted under SETTING: here the ratio is the model's test
        out["absolute_verdict"] = out.pop("verdict")
        out["verdict"] = out["ratio"].get("verdict", "not measured")
    out["summary"] = (f"{p['layout']} at {_users(p['scenario']['batch'])} under setting {setting}: {measured} ms, the "
                      f"current layout {current_measured} ms on the same engine: lever {out['lever']}; model "
                      + (f"(ratio {out['ratio'].get('measured')} vs predicted {out['ratio']['predicted']}) "
                         if setting != SETTING else f"(predicted {p['predicted']} ms) ") + out["verdict"])
    return out


def prediction_from_id(pid: str, predicted: float | None = None) -> dict | None:
    """The prediction layout_finding needs, rebuilt from its id (KB_PREFIX + "<layout key>/decode-<users>u-100k") and its
    predicted value: an operator job's prediction carries only the id, scenario name, band and value."""
    import re as _re
    m = _re.fullmatch(_re.escape(KB_PREFIX) + r"([\w-]+)/decode-(\d+)u-100k", str(pid or ""))
    lay = next((x for x in LAYOUTS if m and x.key == m.group(1)), None)
    if lay is None:
        return None
    return {"id": pid, "layout": lay.name, "engine_layout": lay.engine_layout(), "predicted": predicted,
            "scenario": {"kind": "decode", "batch": int(m.group(2)), "prompt_tokens": 100_000}, "current": lay.current}


def layout_finding(pred: dict, measured: float, verdict: str, run: str, tag: str, role: str, sha: str, gpu: str,
                   count: int, setting: str | None = None, ratio: float | None = None,
                   current_step_ms: float | None = None, date: str | None = None, stream: str = "plan"):
    """The KB finding for one measured layout step, under its prediction's id, in the shape measured_steps reads: written
    by the plan phase's own A/B (orchestrator.layout_ab) and by an operator job with such a prediction
    (serve_operator_jobs), so the next plan uses it and nothing tests it again."""
    import time as _time

    from arc import kb
    setting = setting or SETTING
    return kb.Finding(
        id=pred["id"], kind="measurement",
        claim=(f"{pred['layout']} on {count}x {gpu}: decode step {measured} ms at {pred['scenario']['batch']} users, "
               f"{pred['scenario']['prompt_tokens']:,}-token prompts, setting {setting} (profile p50, run {run}, {tag}); "
               f"predicted {pred['predicted']} ms under {SETTING}: {verdict}"
               + (f"; {ratio} of the current layout's step on the same engine" if ratio else "")),
        scope={"family": "deepseek_v41", "hardware": gpu, "engine": "resin", "regime": "decode"},
        evidence=[{"kind": "ledger", "run": run, "stream": stream, "sha": sha}],
        date=date or _time.strftime("%Y-%m-%d"), confidence="high", measured_by=f"run {run} (layout A/B)",
        topics=["decode", "parallelism", "collectives"],
        structured={"layout_step": {"step_ms": measured, "run": run, "verdict": verdict, "predicted": pred["predicted"],
                                    "layout": pred["engine_layout"], "tag": tag, "role": role, "setting": setting,
                                    "ratio_to_current": ratio, "current_step_ms": current_step_ms}})


def check_prediction(pred: dict, measured: float) -> dict:
    """A prediction against a measurement: held (inside its band) or killed."""
    lo, hi = pred["band"]
    held = lo <= measured <= hi
    return {"id": pred["id"], "predicted": pred["predicted"], "measured": measured, "verdict": "held" if held else "killed",
            "error_pct": round((measured / pred["predicted"] - 1) * 100, 1) if pred["predicted"] else None}


def check_accounting(acc: dict, cal: dict | None = None, layout: str = "cp4-ep4", probe: dict | None = None) -> list:
    """A comm accounting (the shape of comm_accounting_B-1.json: {scenario: {"scenario": {...}, "acc": {...}}}) against
    the frozen fit: per scenario and collective kind, predicted vs measured calls, transfer and skew."""
    cal = cal or calibrate()
    probe = probe if probe is not None else probe_tables()
    lay = next(x for x in LAYOUTS if x.key == layout)
    out = []
    for k, v in acc.items():
        sc, a = v.get("scenario") or {}, v.get("acc") or {}
        if sc.get("kind") != "decode" or not a:
            continue
        coll = collectives(lay, int(sc["batch"]), cal, probe)
        for kind in ("all_reduce", "all_to_all"):
            meas = [c for c in (a.get("collectives") or {}).values() if c.get("kind") == kind]
            mine = [c for c in coll if c["kind"] == kind.replace("_", "-")]
            if not meas and not mine:
                continue
            out.append({"scenario": k, "users": sc["batch"], "kind": kind,
                        "calls_per_step": {"predicted": sum(c["count"] for c in mine),
                                           "measured": round(sum(c.get("calls_per_step") or 0 for c in meas), 3)},
                        "transfer_ms": {"predicted": round(sum(c["ms_per_step"] for c in mine), 4),
                                        "measured": round(sum(c.get("transfer_ms") or 0 for c in meas), 4)},
                        "skew_ms": {"measured": round(sum(c.get("skew_ms") or 0 for c in meas), 4)}})
    return out


# ---- the report ------------------------------------------------------------------------------------------------------
def report(fix: dict | None = None, probe: dict | None = None, measured: dict | None = None) -> dict:
    fix = fix or fixture()
    probe = probe if probe is not None else probe_tables()
    cal = calibrate(fix, probe)
    r = rank(fix, probe, cal=cal, measured=measured)
    return {"schema": SCHEMA, "model": "deepseek-ai/DeepSeek-V4.1-Flash", "machine": "4x H200 (one NVLink domain)",
            "probe": {"basis": probe.get("basis") or ("measured" if probe.get("table") else "prior"),
                      "finding": probe.get("finding"), **({"ask": probe["ask"]} if probe.get("ask") else {})},
            "calibration": cal, **r, "assumptions": [
                "overlap: none (B-1 measured at most 0.0003 ms a step of the all-reduce hidden on any rank; the engine "
                "has no two-batch overlap)",
                f"skew = sigma x experts' time; sigma {cal['sigma']} measured (B-1, 1 and 32 users); the same for every "
                f"layout that shards whole experts (same routing); expert TP keeps only the residual "
                f"({RESIDUAL_SKEW_SHARE:.0%} of it: the share of B-1's skew not in the expert GEMMs)",
                "DP layouts: contexts equal across copies (the busiest copy has ceil(users / copies)); a real mix of "
                "context lengths adds attention imbalance",
                "FlashInfer's all-to-all (DP layouts): latency taken as the NCCL all-reduce's fitted in-graph latency, "
                "bandwidth as the NCCL all-to-all probe's: neither is measured",
                f"max batch {MAX_BATCH} per attention copy (frozen-1203): above {MAX_BATCH} users a DP layout decodes "
                "more users at once (`at_load`)",
                "the experts' time grows with the share of experts the step's rows touch (uniform routing); every other "
                "kernel group linearly with its copy's users; fitted at 1 and 32 users",
                "prefill is not in the decode ranking: the same-commit A/B measured one 100k prompt 1.8x slower per "
                "step on DP4 (253 vs 141 ms) and four at once 1.9x faster (282 vs 538 ms)"]}


def markdown(d: dict) -> str:
    c = d["calibration"]
    L = ["# Communication cost per layout, calibrated, and DeepSeek's layouts ranked", "",
         "Built by `arc/planner/comm_model.py` (`python -m arc.planner.comm_model`). Model per collective call: latency + "
         "bus bytes / bus bandwidth; overlap none (measured); skew = sigma x the experts' time (measured routing "
         "imbalance). All numbers: `runs/analysis/comm_model.json`.", "",
         "## Calibration against profile B-1 (CP4 x EP4, frozen-1203, every rank)", "",
         f"Prior (before the fit): {c['prior']['latency_us']} us + bytes / {c['prior']['gbs']:.0f} GB/s "
         f"({c['prior']['basis']}). Fitted: {c['fitted']['latency_us']} us + bytes / {c['fitted']['gbs']:.0f} GB/s "
         f"({c['fitted']['basis']}). Sigma (skew / experts' time): {c['sigma']}.", "",
         "| scenario | users, context | calls/step pred / meas | bytes per call (engine) / (accounting assumed) | "
         "transfer us/call: meas / prior / fitted | bus GB/s with engine bytes / accounting bytes | skew ms meas / pred | "
         "hidden ms meas / assumed |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in c["rows"]:
        L.append(f"| {r['scenario']}{' (fit)' if r['used_for_fit'] else ''} | {r['users']}, {r['context']:,} | "
                 f"{r['calls_per_step']['predicted']} / {r['calls_per_step']['measured']} | "
                 f"{r['bytes_per_call']['predicted_target']:,.0f} / {r['bytes_per_call']['accounting_assumed']:,.0f} | "
                 f"{r['transfer_us_per_call']['measured']} / {r['transfer_us_per_call']['prior']} / "
                 f"{r['transfer_us_per_call']['fitted']} | {r['bus_gbs']['with_engine_bytes']} / "
                 f"{r['bus_gbs']['with_accounting_bytes']} | {r['skew_ms']['measured']} / {r['skew_ms']['predicted']} | "
                 f"{r['hidden_ms']['measured']} / {r['hidden_ms']['assumed']} |")
    L += ["", c["note"], "", "## Checks on steps the fit did not use", "",
          "| what | predicted ms | measured ms | error | source |", "| --- | --- | --- | --- | --- |"]
    for s in d["checks"]["steps"]:
        L.append(f"| {s['what']} | {s['predicted_ms']} | {s['measured_ms']} | {s['error_pct']}% | {s['source']} |")
    ab = d["checks"]["ab"]
    L += ["", f"{ab['what']}: measured DP4 / CP4 step ratio {ab['ratio_dp4_over_cp4']} (1 and 4 users); predicted "
              f"{ab['predicted_ratio']}. Source: {ab['source']}.", "",
          "## The layouts ranked by predicted decode step (100k context, equal decode batch)", "",
          "| load (users) | batch | " + " | ".join(lay.name for lay in LAYOUTS) + " |",
          "| --- | --- | " + " | ".join("---" for _ in LAYOUTS) + " |"]
    for t in d["ranking"]:
        by = {r["layout"]: r for r in t["rows"]}
        cells = []
        for lay in LAYOUTS:
            r = by[lay.key]
            more = (f"; {r['at_load']['batch']} users: {r['at_load']['step_ms']:.1f}"
                    f"{' (extrapolated)' if r['at_load']['extrapolated'] else ''}" if r["at_load"] else "")
            cells.append(f"#{r['rank']} {r['step_ms']:.1f} ms{more}")
        L.append(f"| {t['load']} | {t['decode_batch']} | " + " | ".join(cells) + " |")
    L += ["", "Engine: " + "; ".join(f"{lay.name}: {'runs' if engine_runs(lay)['can'] else engine_runs(lay)['why']}"
                                    for lay in LAYOUTS) + ".", "",
          "## Predictions with kill conditions (the app tests them with the profile phase on each layout)", "",
          f"Band: {d['band_basis']}.", "", "| id | predicted | kill if | test | claim |", "| --- | --- | --- | --- | --- |"]
    for p in d["predictions"]:
        L.append(f"| {p['id']} | {p['predicted']} | {p['kill_if']} | {p['test']} | {p.get('claim', '')} |")
    L += ["", "## The loop: the run measures the decisive prediction itself", "",
          "The plan phase writes this ranking into the run's `artifacts/parallelism.json` and records `layouts_ranked`. "
          "Its profile phase then runs a layout A/B before its own jobs (`orchestrator.layout_ab`), if the ranking has a "
          "layout that meets all of these:",
          "",
          "- the engine runs it;",
          "- it is predicted to beat the best known step at the same users (the current layout's, or any measured one) "
          "by more than its band (`decisive`).",
          "",
          "The A/B is two profile jobs on one engine:",
          "",
          "1. the prediction's decode scenario on the candidate layout;",
          "2. the same scenario on the current layout.",
          "",
          "The run records the A/B's verdict as `layout_verdict`: the prediction held or was killed, and the candidate "
          "was faster than the current layout on the same engine or not.",
          "",
          "Each measured step goes to the KB under its prediction's id. The next plan ranks with the measured number "
          "(`basis: measured`), and a tested prediction is not tested again.", "",
          "**The setting is checked first** (`named_settings.refusal`). A setting gated on one split (frozen-1203: "
          "CP4 x EP4) refuses the candidate.",
          "",
          "- Then both arms run under the model's default setting, on the same tree, and the ratio decides. For DP4 / "
          "CP4 the predicted ratio is 0.544, band 0.435..0.653.",
          "- The lever is dead if the candidate is not faster.",
          "- A ratio outside the band means the model is wrong, not that the lever is dead.",
          "- If no setting runs the candidate, the verdict is `not measured` with the refusal, and a split-specific "
          "setting with its own gate is proposed (`layout_setting_proposed`).", "",
          "**Operator jobs with these prediction ids** (POST /v1/runs/{id}/jobs, `jobs/operator_job_done`) count as "
          "tested in their run. Their measurements go to the KB through the same builder, `layout_finding`.", "",
          "## Assumptions", ""] + [f"- {a}" for a in d["assumptions"]]
    return "\n".join(L) + "\n"


def main(argv: list[str]) -> int:
    if argv[:1] == ["check"] and len(argv) > 1:
        print(json.dumps(check_accounting(json.loads(Path(argv[1]).read_text())), indent=1))
        return 0
    d = report()
    out = ROOT / "runs" / "analysis" / "comm_model.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    (ROOT / "docs" / "comm_model.md").write_text(markdown(d))
    print(f"{len(d['predictions'])} predictions -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
