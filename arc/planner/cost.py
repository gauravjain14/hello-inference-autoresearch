"""First-principles cost model: memory, decode and prefill time, and the closed-loop operating point.

Every term is a roofline (bytes over bandwidth, FLOPs over peak) scaled by an efficiency factor that `calibrate.py` fits
to published measurements. The factors live in `Coeffs`; nothing else in this module is tuned.

Decode step on one engine with B sequences (each verifying `draft + 1` tokens):
  weights   dense weights every step + the routed experts the step's tokens touch, per GPU, over HBM bandwidth
  KV        each GPU's sequences' KV reads, over HBM bandwidth
  compute   2 x active params x tokens + attention FLOPs, per GPU, over peak
  comm      TP all-reduces or EP all-to-alls per layer: bytes over link bandwidth + a per-collective latency
  overhead  fixed per step (scheduling, launches, sampling, drafting)
  step = max(weights + KV, compute) + comm + overhead;  time per output token = step / acceptance length.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from arc.planner.config import Config, Side
from arc.planner.hardware import Accelerator
from arc.planner.model import BYTES, ModelSpec
from arc.planner.steps import entry_bytes
from arc.planner.workload import Workload

GMU = 0.92  # fraction of HBM an engine plans to use (weights + KV + reserve)


@dataclass
class Coeffs:
    # achieved / peak HBM bandwidth per architecture, streaming weights in a format its tensor cores support
    bw_eff: dict = field(default_factory=lambda: {"hopper": 0.8, "blackwell": 0.8, "cdna3": 0.7, "cdna4": 0.7})
    # weights in a format the architecture has no tensor-core support for (FP4 on Hopper and CDNA3) are dequantized
    # inside the GEMM: the fit gives how many times longer their reads take than native ones
    emulated_x: dict = field(default_factory=lambda: {"hopper": 1.0, "cdna3": 1.0})
    flops_eff_decode: float = 0.35  # small-M decode GEMMs
    prefill_eff: dict = field(default_factory=lambda: {"hopper": 0.3, "blackwell": 0.4, "cdna3": 0.25, "cdna4": 0.3})
    link_eff: float = 0.70  # achieved / peak link bandwidth
    coll_latency_us: float = 12.0  # per collective, inside the scale-up domain
    scaleout_latency_x: float = 4.0  # per-collective latency multiplier across the scale-out network
    step_overhead_ms: float = 1.0  # fixed per decode step
    framework_x: dict = field(default_factory=dict)  # per-engine multiplier on step overhead (fitted)
    prefill_fw_x: dict = field(default_factory=dict)  # per-engine multiplier on prefill time (fitted)
    ep_imbalance: float = 1.25  # busiest EP rank's expert reads / mean, at small batch
    ttft_fixed_s: float = 0.25  # tokenization, scheduling, first-token step
    tpot_p90_x: float = 1.10  # p90 / mean time per output token, with no prefill interference
    tpot_p90_busy: float = 1.0  # extra p90 spread per unit of prefill busy fraction (decode steps that wait on prefill)
    fallback_attn_x: float = 1.0  # multiplier on fallback (non-native) attention FLOPs
    ttft_p90_x: float = 1.40  # p90 / mean time to first token
    mem_reserve_frac: float = 0.08  # activations, graphs, workspaces (fraction of HBM)
    mem_reserve_x: dict = field(default_factory=dict)  # per-engine multiplier on the reserve (fitted from KV usage)
    thrash_exp: float = 4.0  # LRU on a cyclic closed loop: hit falls as (resident / sessions) ** thrash_exp

    def bw(self, hw: Accelerator) -> float:
        return hw.hbm_tbs * 1e12 * self.bw_eff.get(hw.arch, 0.6)

    def weight_bw(self, hw: Accelerator, dtype: str, dequant: str = "fallback") -> float:
        """Effective bandwidth for streaming weights stored as `dtype`: slower where the architecture has no tensor
        cores for the format and no tuned dequantizing kernel serves it."""
        slow = not native(dtype, hw) and dequant != "mature"
        return self.bw(hw) / (self.emulated_x.get(hw.arch, 1.0) if slow else 1.0)

    def mfu(self, hw: Accelerator) -> float:
        return self.prefill_eff.get(hw.arch, 0.3)

    def reserve(self, framework: str | None) -> float:
        return self.mem_reserve_frac * self.mem_reserve_x.get(_framework_family(framework), 1.0)

    def overhead_ms(self, framework: str | None) -> float:
        return self.step_overhead_ms * self.framework_x.get(_framework_family(framework), 1.0)


def native(dtype: str, hw: Accelerator) -> bool:
    """Whether the architecture's tensor cores take this weight format directly (else it is dequantized first)."""
    key = "fp4" if dtype in ("fp4", "mxfp4", "nvfp4") else dtype
    return key in ("bf16", "fp16", "fp32") or key in hw.tflops


def _framework_family(fw: str | None) -> str:
    fw = (fw or "").lower()
    for k in ("tilert", "atom", "sglang", "vllm", "resin", "trt"):
        if k in fw:
            return ("dynamo-" if "dynamo" in fw else "") + k
    return fw or "default"


# ---- memory ----------------------------------------------------------------------------------------------------
@dataclass
class Memory:
    weights_gb: float  # per GPU (the busiest GPU's share)
    kv_gb: float  # per GPU, left for KV
    kv_seqs_at_ctx: int  # sequences of `ctx` tokens the whole side can hold in HBM
    host_seqs_at_ctx: int  # more sequences a host KV tier can hold
    fits: bool
    why: str


def _embed_bytes(m: ModelSpec) -> float:
    return m.vocab * m.hidden * BYTES.get(m.precision.get("embeddings", "bf16"), 2.0)


def weights_per_gpu(m: ModelSpec, side: Side, cfg: Config) -> float:
    """Resident weight bytes on one GPU of an engine."""
    g = side.tp
    dense = m.dense_bytes if side.dp_attention else m.dense_bytes / g  # DP-attention replicates attention + dense
    routed = m.routed_bytes / g  # EP or expert TP: either way the experts are split over the engine
    tables = 0.0 if cfg.host_tables else m.host_bytes / g
    return dense + routed + tables


def tables_fit_in_hbm(m: ModelSpec, hw: Accelerator, side: Side, c: Coeffs, framework: str | None = None) -> bool:
    """Whether host-resident-capable tables (V4.1's Engram) can stay in HBM and still leave room for KV."""
    if not m.host_bytes:
        return True
    w = (m.dense_bytes if side.dp_attention else m.dense_bytes / side.tp) + (m.routed_bytes + m.host_bytes) / side.tp
    return w < hw.hbm_gb * 1e9 * (GMU - c.reserve(framework)) * 0.85


def kv_split(m: ModelSpec, side: Side) -> int:
    """How many ways one sequence's KV is split inside an engine (1 = each sequence's KV lives on one GPU, or a full copy
    on every GPU)."""
    if side.dp_attention or side.cp > 1 or m.attention.replicated_under_tp:
        return 1
    return side.tp


def session_bytes(m: ModelSpec, ctx: int, cfg: Config) -> float:
    """Memory one conversation keeps: its KV rows, plus the sliding-window rows of one whole chunk for every saved
    point. Bigger chunks and more saved points cost memory (fitted engine formula, arc/planner/steps.py)."""
    if not m.attention.kv_fixed_per_seq:
        return m.kv_bytes(ctx)
    points = math.ceil(ctx / cfg.checkpoint) + 1 if cfg.checkpoint else 1
    size = entry_bytes(cfg.chunk) / entry_bytes(2048)
    return points * m.attention.kv_fixed_per_seq * size + ctx * m.attention.kv_bytes_per_token


def memory(m: ModelSpec, hw: Accelerator, side: Side, cfg: Config, ctx: int, c: Coeffs,
           framework: str | None = None) -> Memory:
    w = weights_per_gpu(m, side, cfg)
    usable = hw.hbm_gb * 1e9 * (GMU - c.reserve(framework))
    kv = usable - w
    seq = session_bytes(m, ctx, cfg)
    if side.dp_attention:  # each GPU holds whole sequences of its own requests
        seqs_engine = side.cache_copies * int(max(0.0, kv) // seq)
    elif kv_split(m, side) > 1:  # KV heads split across the engine: each GPU holds 1/tp of every sequence
        seqs_engine = int(max(0.0, kv) // (seq / side.tp))
    else:  # one KV head under TP: every GPU holds every sequence (replicated)
        seqs_engine = int(max(0.0, kv) // seq)
    host = int(hw.host_gb * 1e9 * side.tp * 0.8 // seq) if cfg.host_kv else 0
    fits = kv > 0 and seqs_engine >= 1
    why = (f"{w / 1e9:.0f} GB weights per GPU leave {kv / 1e9:.0f} GB for KV: "
           f"{seqs_engine * side.engines} sequences at {ctx // 1000}k tokens" if fits else
           f"{w / 1e9:.0f} GB of weights per GPU exceed {usable / 1e9:.0f} GB usable on {hw.name}")
    return Memory(weights_gb=w / 1e9, kv_gb=max(0.0, kv) / 1e9, kv_seqs_at_ctx=seqs_engine * side.engines,
                  host_seqs_at_ctx=host * side.engines, fits=fits, why=why)


# ---- decode ----------------------------------------------------------------------------------------------------
@dataclass
class Step:
    weights_ms: float
    kv_ms: float
    compute_ms: float
    comm_ms: float
    overhead_ms: float
    total_ms: float
    binding: str

    def parts(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items() if k.endswith("_ms") and k != "total_ms"}


def touched_experts(m: ModelSpec, tokens: float) -> float:
    """Expected distinct routed experts one MoE layer touches when `tokens` tokens each pick `active` of them."""
    e, k = m.moe.experts, m.moe.active
    return e * (1.0 - (1.0 - k / e) ** max(1.0, tokens))


def _link(hw: Accelerator, gpus: int, c: Coeffs) -> tuple[float, float]:
    """(bytes/s, latency s) for collectives spanning `gpus` GPUs."""
    if gpus <= hw.domain:
        return hw.scaleup_gbs * 1e9 * c.link_eff, c.coll_latency_us * 1e-6
    return hw.scaleout_gbs * 1e9 * c.link_eff, c.coll_latency_us * 1e-6 * c.scaleout_latency_x


def attn_flops_per_ctx(m: ModelSpec, hw: Accelerator, c: Coeffs) -> float:
    """Attention FLOPs per query token per context token on this architecture (native kernel, or the fallback)."""
    a = m.attention
    if a.native_archs is None or hw.arch in a.native_archs:
        return a.flops_per_query_per_ctx
    return a.fallback_flops_per_query_per_ctx * c.fallback_attn_x


def gemm_dtype(m: ModelSpec, hw: Accelerator) -> str:
    """The dtype decode/prefill GEMMs run at: the checkpoint's activation precision (FP8 for FP8 checkpoints)."""
    return "fp8" if m.precision.get("dense") == "fp8" else "bf16"


def decode_step(m: ModelSpec, hw: Accelerator, side: Side, cfg: Config, batch: float, ctx: int, c: Coeffs,
                framework: str | None = None) -> Step:
    """One decode step of one engine holding `batch` decoding sequences at `ctx` tokens of context."""
    g = side.tp
    verify = (m.drafter.draft_tokens + 1) if m.drafter else 1
    tokens = max(1.0, batch) * verify
    bw = c.bw(hw)
    bw_dense = c.weight_bw(hw, m.precision.get("dense", "bf16"), m.dequant)
    bw_experts = c.weight_bw(hw, m.precision.get("experts", "bf16"), m.dequant)

    dense = (m.dense_bytes - _embed_bytes(m)) * (1.0 if side.dp_attention else 1.0 / g)
    experts = 0.0
    if m.moe:
        per_layer = touched_experts(m, tokens) * m.moe.expert_bytes / g
        imbalance = c.ep_imbalance if side.ep > 1 else 1.0
        experts = per_layer * m.moe.layers * imbalance
    seqs_gpu = max(1.0, batch) / g if (side.dp_attention or kv_split(m, side) > 1) else max(1.0, batch)
    kv_read = seqs_gpu * (m.attention.read_fixed_per_seq + ctx * m.attention.read_bytes_per_token)
    if kv_split(m, side) > 1 and not side.dp_attention:
        kv_read = max(1.0, batch) * (m.attention.read_fixed_per_seq + ctx * m.attention.read_bytes_per_token) / g

    if cfg.afd and m.moe:  # attention side and FFN side run concurrently on different GPUs (ping-pong micro-batches)
        a, f = cfg.afd.attn_gpus, cfg.afd.ffn_gpus
        attn_ms = ((m.dense_bytes - _embed_bytes(m)) / bw_dense + max(1.0, batch) / a *
                   (m.attention.read_fixed_per_seq + ctx * m.attention.read_bytes_per_token) / bw) * 1e3
        ffn_ms = touched_experts(m, tokens) * m.moe.expert_bytes * m.moe.layers / f / bw_experts * 1e3
        weights_ms, kv_ms = max(attn_ms, ffn_ms), 0.0
        link_bps, lat = _link(hw, a + f, c)
        comm_ms = (2 * m.moe.layers * (tokens / a) * m.hidden * 2 / link_bps + 2 * m.moe.layers * lat) * 1e3 * 0.5
    else:
        weights_ms = (dense / bw_dense + experts / bw_experts) * 1e3
        kv_ms = kv_read / bw * 1e3
        comm_ms = _comm_ms(m, hw, side, tokens, c)

    flops = 2 * m.active_params * tokens + tokens * (m.attention.flops_per_query_fixed +
                                                     ctx * attn_flops_per_ctx(m, hw, c))
    gpus = (cfg.afd.attn_gpus + cfg.afd.ffn_gpus) if cfg.afd else g
    compute_ms = flops / gpus / (hw.peak(gemm_dtype(m, hw)) * 1e12 * c.flops_eff_decode) * 1e3
    overhead = c.overhead_ms(framework)
    total = max(weights_ms + kv_ms, compute_ms) + comm_ms + overhead
    parts = {"weight reads": weights_ms, "KV reads": kv_ms, "compute": compute_ms, "communication": comm_ms,
             "fixed overhead": overhead}
    if weights_ms + kv_ms >= compute_ms:
        parts["compute"] = 0.0
    binding = max(parts, key=parts.get)
    return Step(weights_ms, kv_ms, compute_ms, comm_ms, overhead, total, binding)


def _comm_ms(m: ModelSpec, hw: Accelerator, side: Side, tokens: float, c: Coeffs) -> float:
    g = side.tp
    if g == 1:
        return 0.0
    link_bps, lat = _link(hw, g, c)
    t = 0.0
    layers = m.n_layers
    if not side.dp_attention:  # attention + dense TP: two all-reduces of the hidden state per layer
        size = tokens * m.hidden * 2.0
        t += layers * 2 * (2 * (g - 1) / g * size / link_bps + lat)
    if m.moe and side.ep > 1:  # dispatch (FP8) + combine (BF16) of each token's `active` expert inputs
        per_gpu_tokens = tokens / g if side.dp_attention else tokens
        size = per_gpu_tokens * m.moe.active * m.hidden * 3.0 * (side.ep - 1) / side.ep
        t += m.moe.layers * (size / link_bps + 2 * lat)
    elif m.moe and side.dp_attention:  # DP attention with sharded experts: gather + scatter around each MoE layer
        size = tokens * m.hidden * 2.0
        t += m.moe.layers * (2 * (g - 1) / g * size / link_bps + 2 * lat)
    return t * 1e3


# ---- prefill ---------------------------------------------------------------------------------------------------
def prefill_s(m: ModelSpec, hw: Accelerator, side: Side, new_tokens: float, ctx: int, c: Coeffs,
              framework: str | None = None) -> float:
    """Time for one engine to prefill `new_tokens` tokens that attend to a `ctx`-token context."""
    flops = 2 * m.active_params * new_tokens + new_tokens * (m.attention.flops_per_query_fixed +
                                                             ctx * attn_flops_per_ctx(m, hw, c))
    compute = flops / side.tp / (hw.peak(gemm_dtype(m, hw)) * 1e12 * c.mfu(hw))
    # at least one pass over the weights the chunk touches (MoE: nearly all experts for long chunks)
    w = m.dense_bytes / side.tp + (touched_experts(m, new_tokens) * m.moe.expert_bytes * m.moe.layers / side.tp
                                   if m.moe else 0.0)
    t = max(compute, w / c.bw(hw)) + _comm_ms(m, hw, side, new_tokens, c) / 1e3
    return t * c.prefill_fw_x.get(_framework_family(framework), 1.0)


def moe_flops_share(m: ModelSpec) -> float:
    """Part of one token's work that the experts do (they are spread over every GPU; the rest is not)."""
    if not m.moe or not m.active_params:
        return 0.0
    per_expert = m.moe.expert_bytes / BYTES.get(m.precision.get("experts", "bf16"), 2.0)
    return min(0.9, m.moe.active * m.moe.layers * per_expert / m.active_params)


def request_prefill_s(m: ModelSpec, hw: Accelerator, side: Side, new_tokens: float, ctx: int, c: Coeffs,
                      framework: str | None = None) -> float:
    """Time ONE prompt takes when nothing else runs. `prefill_s` is the engine's capacity (every GPU busy with its own
    prompt); one prompt alone only has the GPUs its layout gives it, and the others wait. The experts are the exception:
    they are spread over all the GPUs anyway."""
    full = prefill_s(m, hw, side, new_tokens, ctx, c, framework)
    if not side.dp_attention or side.request_gpus >= side.tp:
        return full
    moe = moe_flops_share(m)
    return full * (moe + (1.0 - moe) * side.tp / side.request_gpus)


# ---- the closed-loop operating point ---------------------------------------------------------------------------
@dataclass
class Point:
    conc: int
    batch: float  # decoding sequences per decode engine
    tpot_ms: float  # mean time per output token
    intvty_p90: float  # tokens/s per user at p90
    ttft_s: float  # mean
    ttft_p90_s: float
    e2el_s: float
    qps: float
    tput_per_gpu: float  # input + output tokens/s per GPU (as InferenceX counts)
    output_per_gpu: float
    usd_per_mtok: float  # per million tokens processed (input + output)
    usd_per_mtok_out: float  # per million output tokens
    step: Step
    prefill_busy: float  # fraction of decode-engine time spent prefilling (co-located), or of prefill engines (PD)
    kv_ok: bool  # every session's context stays resident (HBM, or HBM + host tier)
    note: str = ""


def operating_point(m: ModelSpec, hw: Accelerator, cfg: Config, w: Workload, conc: int, c: Coeffs,
                    framework: str | None = None, shape=None) -> Point:
    s = shape or w.at(conc)
    ctx = int(s.isl + s.osl / 2)
    dec = cfg.decode
    mem = memory(m, hw, dec, cfg, ctx, c, framework)
    resident = mem.kv_seqs_at_ctx + mem.host_seqs_at_ctx
    kv_ok = conc <= resident
    # once sessions outnumber resident prefixes, LRU evicts the prefix needed next: the hit rate falls off a cliff
    hit = s.prefix_hit if kv_ok else s.prefix_hit * (max(0.0, resident) / conc) ** c.thrash_exp
    new_tokens = s.isl * (1.0 - hit)
    host_reload_s = 0.0
    if cfg.host_kv and conc > mem.kv_seqs_at_ctx:  # idle sessions' prefixes come back from host DRAM each turn
        host_reload_s = m.kv_bytes(ctx) / (hw.host_link_gbs * 1e9 * c.link_eff)
    pre_side = cfg.prefill or dec
    t_pre = prefill_s(m, hw, pre_side, new_tokens, ctx, c, framework)
    t_one = request_prefill_s(m, hw, pre_side, new_tokens, ctx, c, framework)
    acceptance = m.drafter.acceptance if m.drafter else 1.0

    batch = conc / dec.engines
    # initial guess: decoding the output at the starting batch (a fixed workload has no think time to start from)
    e2el = s.think_s + s.osl * decode_step(m, hw, dec, cfg, batch, ctx, c, framework).total_ms / 1e3 / acceptance
    for _ in range(40):  # fixed point: the decode batch is the sessions currently decoding
        step = decode_step(m, hw, dec, cfg, batch, ctx, c, framework)
        tpot = step.total_ms / 1e3 / acceptance
        qps = conc / (s.think_s + e2el)
        if cfg.prefill:
            busy = min(0.95, qps * t_pre / cfg.prefill.engines)
            wait = busy / (2 * (1 - busy)) * t_pre
            transfer = m.kv_bytes(ctx) / (_link(hw, cfg.gpus, c)[0])
            ttft = c.ttft_fixed_s + t_one + wait + transfer + host_reload_s
        else:
            busy = min(0.95, qps * t_pre / dec.engines)
            tpot = tpot / (1.0 - busy)  # prefill steals decode-engine time
            wait = busy / (2 * (1 - busy)) * t_pre + step.total_ms / 1e3 / 2
            ttft = c.ttft_fixed_s + t_one + wait + host_reload_s
        new_e2el = ttft + s.osl * tpot
        active = min(1.0, (s.osl * tpot) / (s.think_s + new_e2el))
        new_batch = max(1.0, conc / dec.engines * active)
        if abs(new_batch - batch) < 1e-3 and abs(new_e2el - e2el) < 1e-4:
            break
        batch, e2el = 0.5 * (batch + new_batch), 0.5 * (e2el + new_e2el)
    qps = conc / (s.think_s + e2el)
    pre_engines = cfg.prefill.engines if cfg.prefill else dec.engines
    qps_cap = 0.95 * pre_engines / max(t_pre, 1e-9)  # prefill capacity: beyond it, requests queue without bound
    overloaded = qps > qps_cap
    if overloaded:
        qps = qps_cap
        ttft = max(ttft, (conc - qps * s.think_s) / qps - s.osl * tpot)  # Little's law on the queue
        e2el = ttft + s.osl * tpot
    total_tps = qps * (s.isl + s.osl)
    out_tps = qps * s.osl
    usd_h = hw.usd_per_h * cfg.gpus
    note = "" if kv_ok else (f"KV holds {resident} of {conc} sessions at {ctx // 1000}k: the prefix cache thrashes "
                             f"(hit {hit:.2f})")
    if overloaded:
        note = (note + "; " if note else "") + "prefill-bound: requests queue"
    p90_x = c.tpot_p90_x + c.tpot_p90_busy * busy
    return Point(conc=conc, batch=batch, tpot_ms=tpot * 1e3, intvty_p90=1.0 / (tpot * p90_x), ttft_s=ttft,
                 ttft_p90_s=ttft * c.ttft_p90_x, e2el_s=e2el, qps=qps, tput_per_gpu=total_tps / cfg.gpus,
                 output_per_gpu=out_tps / cfg.gpus, usd_per_mtok=usd_h / (total_tps * 3600 / 1e6),
                 usd_per_mtok_out=usd_h / (out_tps * 3600 / 1e6), step=step, prefill_busy=busy, kv_ok=kv_ok, note=note)


SESSIONS_PER_GPU = (4, 8, 16, 32, 64, 128, 192, 256)


def concurrency_grid(w: Workload, gpus: int) -> list:
    """The workload's own levels, plus levels that scale with the deployment (sessions per GPU), so a 72-GPU rack is
    evaluated at the load it is built for."""
    return sorted(set(w.concurrency) | {gpus * s for s in SESSIONS_PER_GPU if gpus * s <= 20_000})


def curve(m: ModelSpec, hw: Accelerator, cfg: Config, w: Workload, c: Coeffs, framework: str | None = None) -> list:
    """The deployment's predicted points over its concurrency grid (stops once TTFT passes 60 s)."""
    pts = []
    for conc in concurrency_grid(w, cfg.gpus):
        p = operating_point(m, hw, cfg, w, conc, c, framework)
        pts.append(p)
        if p.ttft_s > 60:
            break
    return pts
