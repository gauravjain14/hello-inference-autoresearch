"""What the planner needs to know about a model, parsed from its Hugging Face config.

The cost model reads weights and KV per decode step and does FLOPs per token, so a ModelSpec carries:
  - weight bytes by group: routed experts (read only when routed to), dense weights (read every step), and tables a
    deployment may keep in host memory (DeepSeek-V4.1's Engram)
  - active parameters per token (for FLOPs)
  - attention: KV bytes stored per context token, bytes a decode step reads, attention FLOPs per query
  - the speculative decoder the checkpoint ships (fixed by policy: the model's best existing drafter)

Weight bytes come from the checkpoint's safetensors sizes when given; the split between groups comes from the config's
dimensions and per-group precision (quantization_config).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"

# bytes per parameter of each storage format; block-scaled formats include their scale bytes
BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0 + 1 / 1024, "mxfp4": 0.5 + 1 / 32, "fp4": 0.5 + 1 / 32,
         "nvfp4": 0.5 + 1 / 16}
# safetensors dtype -> bytes per stored element, and the storage format a group mostly stored in it is (U8 holds
# packed 4-bit values in the FP4 checkpoints of modelopt and gpt-oss)
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "U8": 1, "I8": 1,
               "I16": 2, "I32": 4, "I64": 8, "U16": 2, "U32": 4, "U64": 8, "BOOL": 1}
DTYPE_FORMAT = {"U8": "fp4", "I8": "fp4", "F8_E4M3": "fp8", "F8_E5M2": "fp8", "BF16": "bf16", "F16": "fp16",
                "F32": "fp32"}


@dataclass(frozen=True)
class Attention:
    kind: str  # "gqa", "mha", "mla", "swa+full", "compressed-sparse"
    kv_bytes_per_token: float  # stored KV per context token, all layers (long-context rate)
    kv_fixed_per_seq: float  # per-sequence state that does not grow with context (sliding windows, compressors)
    read_bytes_per_token: float  # KV bytes one decode step reads per context token of a sequence
    read_fixed_per_seq: float  # KV bytes one decode step reads per sequence regardless of context
    flops_per_query_per_ctx: float  # attention FLOPs per query token per context token, all layers
    flops_per_query_fixed: float  # attention FLOPs per query token that do not grow with context
    replicated_under_tp: bool  # one KV head (MLA-style): tensor parallelism replicates the KV, it cannot split it
    source: str
    native_archs: tuple | None = None  # architectures with native kernels for this attention (None: all)
    fallback_flops_per_query_per_ctx: float = 0.0  # elsewhere: engines attend densely over the stored (compressed) KV


@dataclass(frozen=True)
class MoE:
    experts: int  # routed experts per MoE layer
    active: int  # routed experts per token
    shared: int  # shared experts every token uses
    layers: int  # MoE layers
    expert_bytes: float  # one routed expert in one layer, as stored


@dataclass(frozen=True)
class Drafter:
    method: str  # "mtp", "dspark", "eagle3", ...
    draft_tokens: int  # tokens proposed per step; a decode step verifies draft_tokens + 1 per sequence
    acceptance: float  # mean tokens emitted per decode step (AL)
    source: str


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    n_layers: int
    hidden: int
    vocab: int
    n_heads: int
    max_context: int
    attention: Attention
    moe: MoE | None
    dense_bytes: float  # weights every decode step reads (attention, shared experts, norms, LM head)
    routed_bytes: float  # all routed experts (moe.experts x moe.layers x moe.expert_bytes, drafter experts included)
    host_bytes: float  # weights a deployment may keep in host memory instead of HBM (0 if none)
    active_params: float  # parameters a token's forward pass multiplies by (FLOPs = 2 x this)
    drafter: Drafter | None
    precision: dict = field(default_factory=dict)  # tensor group -> storage format, as in the checkpoint
    weights_source: str = "config"  # "checkpoint": byte sizes and formats read from the safetensors headers
    notes: tuple = ()
    # On an architecture without tensor cores for a weight format (FP4 on Hopper, CDNA3), engines dequantize in the
    # GEMM. "mature": a tuned dequantizing kernel serves this model family's format (gpt-oss MXFP4: vLLM's Marlin
    # path); "fallback": none does, and the fitted penalty (cost.Coeffs.emulated_x) applies. From the knowledge base.
    dequant: str = "fallback"
    # the model's features as knowledge-base findings are matched on them (arc/kb/registry.py: feature_tags, without
    # the deployment's GPU count)
    kb_tags: tuple = ()

    @property
    def weight_bytes(self) -> float:
        return self.dense_bytes + self.routed_bytes + self.host_bytes

    @property
    def is_moe(self) -> bool:
        return self.moe is not None

    def kv_bytes(self, ctx: int) -> float:
        """Stored KV of one sequence at `ctx` tokens."""
        return self.attention.kv_fixed_per_seq + ctx * self.attention.kv_bytes_per_token


# ---- parsing ------------------------------------------------------------------------------------------------------
def _text(cfg: dict) -> dict:
    return cfg.get("text_config") or cfg.get("language_config") or cfg


def _precision(cfg: dict) -> dict:
    """Storage format per tensor group, from quantization_config (the checkpoint's own recipe, nothing added)."""
    q = cfg.get("quantization_config") or _text(cfg).get("quantization_config") or {}
    base = str(_text(cfg).get("torch_dtype") or cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16")
    base = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(base, "bf16")
    method = str(q.get("quant_method", "")).lower()
    if method == "mxfp4":  # gpt-oss: experts in MXFP4, everything in modules_to_not_convert stays BF16
        return {"experts": "mxfp4", "dense": base, "embeddings": base}
    if method == "fp8":  # DeepSeek: block-scaled FP8 dense weights; experts may be stored narrower
        experts = "fp4" if str(q.get("expert_dtype", "")).lower() in ("fp4", "mxfp4") else "fp8"
        return {"experts": experts, "dense": "fp8", "embeddings": "bf16"}
    if method == "modelopt":  # NVIDIA ModelOpt: NVFP4 or FP8 linear layers (Inkling-2); embeddings stay in the base
        algo = str(q.get("quant_algo", "")).upper()
        fmt = "nvfp4" if "FP4" in algo else "fp8" if "FP8" in algo else base
        return {"experts": fmt, "dense": base, "embeddings": base}
    return {"experts": base, "dense": base, "embeddings": base}


def checkpoint_groups(files_metadata: dict) -> dict:
    """Bytes and dominant storage format per tensor group (experts, dense, embeddings), from the safetensors headers:
    the checkpoint's own record of every tensor's dtype and size, not the config's recipe."""
    by: dict[str, dict[str, int]] = {"experts": {}, "dense": {}, "embeddings": {}}
    for fm in files_metadata.values():
        for name, ti in (getattr(fm, "tensors", None) or {}).items():
            dt = str(getattr(ti, "dtype", "")).upper()
            n = int(getattr(ti, "parameter_count", 0) or 0)
            grp = ("experts" if ".experts." in name and "shared" not in name
                   else "embeddings" if ("embed" in name or "lm_head" in name or name.endswith("wte.weight"))
                   else "dense")
            by[grp][dt] = by[grp].get(dt, 0) + n * DTYPE_BYTES.get(dt, 2)
    out = {}
    for grp, d in by.items():
        total = sum(d.values())
        top = max(d, key=d.get) if d else None
        out[grp] = {"bytes": total, "dtypes": d, "format": DTYPE_FORMAT.get(top or "", "bf16") if top else None}
    return out


def _attention_params(t: dict, heads: int, kvh: int, hd: int, hidden: int) -> float:
    """Attention weights of one layer (query, key/value, output projections), from the config's dimensions."""
    if t.get("q_lora_rank"):  # low-rank query path (DeepSeek MLA and V4.1)
        q = hidden * t["q_lora_rank"] + t["q_lora_rank"] * heads * hd
    else:
        q = hidden * heads * hd
    kv = hidden * ((t.get("kv_lora_rank") or 0) + (t.get("qk_rope_head_dim") or 0)) if t.get("kv_lora_rank") \
        else 2 * hidden * kvh * hd
    if t.get("o_lora_rank"):  # grouped low-rank output projection (V4.1)
        o = heads * hd * t["o_lora_rank"] / max(1, t.get("o_groups") or 1) + t["o_lora_rank"] * hidden
    else:
        o = heads * hd * hidden
    return q + kv + o


def _attention(t: dict, family: str, n_layers: int, heads: int, kvh: int, hd: int) -> Attention:
    if family == "deepseek_v41":
        # Lane A's measured layout (docs/hopper_port_scope.md 3.3): FP8 528-B sliding-window rows in every layer, plus
        # compressed FP4 rows and indexer keys; 1,584 B per context token at long context, 113.5 MB per sequence of
        # window + compressor ring buffers (prefill chunk 2048). Attention is sparse: each query attends its window
        # and the indexer's top-k compressed entries, after the indexer scores every compressed key.
        index_layers = len(t.get("index_source_layer_ids") or [])
        idx_heads, idx_dim, top_k = t.get("index_n_heads", 32), t.get("index_head_dim", 128), t.get("index_topk", 512)
        window = t.get("sliding_window", 128)
        return Attention(
            kind="compressed-sparse", kv_bytes_per_token=1584.0, kv_fixed_per_seq=113.5e6,
            read_bytes_per_token=1584.0, read_fixed_per_seq=n_layers * window * 528.0,
            flops_per_query_per_ctx=2.0 * idx_heads * idx_dim * index_layers / 2,  # indexer over C2-compressed keys
            flops_per_query_fixed=4.0 * heads * hd * (window + top_k) * n_layers,
            replicated_under_tp=True, source="lane A's measured V4.1 cache layout",
            # FlashMLA's V4.1 sparse kernels are SM100-only (docs/hopper_port_scope.md): other architectures attend
            # over every compressed entry; the compressed layers keep about one entry per 4 tokens
            native_archs=("blackwell",),
            fallback_flops_per_query_per_ctx=4.0 * heads * hd * sum(1 for r in (t.get("compress_ratios") or [])
                                                                     [:n_layers] if r) / 4)
    dt = 2.0  # BF16 KV, the checkpoint default
    if t.get("kv_lora_rank"):  # MLA: one latent row per token per layer, shared by every head
        row = (t["kv_lora_rank"] + (t.get("qk_rope_head_dim") or 64)) * dt
        return Attention(kind="mla", kv_bytes_per_token=n_layers * row, kv_fixed_per_seq=0.0,
                         read_bytes_per_token=n_layers * row, read_fixed_per_seq=0.0,
                         flops_per_query_per_ctx=4.0 * heads * (t["kv_lora_rank"] + (t.get("qk_rope_head_dim") or 64))
                         * n_layers, flops_per_query_fixed=0.0, replicated_under_tp=True, source="config (MLA)")
    if t.get("local_layer_ids") is not None:  # Inkling 2: local layers keep a window; a loop runs some layers again
        local, win = set(t["local_layer_ids"]), int(t.get("sliding_window_size") or 0)
        loop = t.get("loop_config") or {}
        visits = [i for i in range(n_layers) if not loop or i < loop["core_start"] or i >= loop["core_end"]] \
            + [i for _ in range(loop.get("num_passes", 1)) for i in range(loop.get("core_start", 0), loop.get("core_end", 0))]
        full = sum(1 for i in visits if i not in local)  # every visit keeps its own cache (resin/models/inkling2/config.py)
        swa = len(visits) - full
        row = 2 * kvh * hd * 2.0
        return Attention(kind="swa+full", kv_bytes_per_token=full * row, kv_fixed_per_seq=swa * win * row,
                         read_bytes_per_token=full * row, read_fixed_per_seq=swa * win * row,
                         flops_per_query_per_ctx=4.0 * heads * hd * full, flops_per_query_fixed=4.0 * heads * hd * win * swa,
                         replicated_under_tp=kvh == 1,
                         source=f"config: {full} global-layer visits keep every token, {swa} local visits keep {win}")
    types = t.get("layer_types") or []
    window = int(t.get("sliding_window") or 0)
    full = sum(1 for x in types if "full" in x or x in ("attention", "global")) if types else n_layers
    swa = sum(1 for x in types if "sliding" in x) if types else 0
    row = 2 * kvh * hd * dt
    return Attention(kind="swa+full" if swa else ("mha" if kvh == heads else "gqa"),
                     kv_bytes_per_token=full * row, kv_fixed_per_seq=swa * window * row,
                     read_bytes_per_token=full * row, read_fixed_per_seq=swa * window * row,
                     flops_per_query_per_ctx=4.0 * heads * hd * full, flops_per_query_fixed=4.0 * heads * hd * window * swa,
                     replicated_under_tp=kvh == 1, source="config")


def _drafter(t: dict, family: str) -> Drafter | None:
    if t.get("dspark_block_size"):  # DeepSeek-V4.1 ships DSpark; AL from InferenceX's golden agentic distribution
        return Drafter(method="dspark", draft_tokens=int(t["dspark_block_size"]), acceptance=3.51,
                       source="InferenceX golden_al_distribution, DSpark5, thinking on (PLAN.md baselines)")
    if t.get("num_nextn_predict_layers"):
        return Drafter(method="mtp", draft_tokens=int(t["num_nextn_predict_layers"]), acceptance=2.0,
                       source="assumed: MTP head, acceptance not measured")
    return None


def from_config(name: str, cfg: dict, weights_bytes: float | None = None, groups: dict | None = None) -> ModelSpec:
    """A ModelSpec from a Hugging Face config dict (and the checkpoint's safetensors bytes, when known). `groups`
    (checkpoint_groups: bytes and formats from the safetensors headers) overrides the config's recipe: weights the
    checkpoint stores are what the plan sizes."""
    t = _text(cfg)
    family = str(cfg.get("model_type") or t.get("model_type") or "?").removesuffix("_text")
    n_layers = int(t["num_hidden_layers"])
    hidden = int(t["hidden_size"])
    heads = int(t.get("num_attention_heads") or 1)
    kvh = int(t.get("num_key_value_heads") or heads)
    hd = int(t.get("head_dim") or hidden // heads)
    vocab = int(t.get("vocab_size") or 0)
    prec = dict(_precision(cfg))
    if groups:
        for grp in ("experts", "dense", "embeddings"):
            if (groups.get(grp) or {}).get("format"):
                prec[grp] = groups[grp]["format"]
    e_bytes, d_bytes = BYTES[prec["experts"]], BYTES[prec["dense"]]

    n_exp = t.get("num_local_experts") or t.get("n_routed_experts") or t.get("num_experts")
    moe = None
    routed_params = 0.0
    active_ffn = 0.0
    if n_exp:
        inter = int(t.get("moe_intermediate_size") or t.get("intermediate_size"))
        expert_params = 3 * hidden * inter  # gated FFN: gate, up, down
        first_dense = int(t.get("first_k_dense_replace") or 0)
        moe_layers = n_layers - first_dense
        shared = int(t.get("n_shared_experts") or t.get("num_shared_experts") or 0)
        k = int(t.get("num_experts_per_tok") or t.get("num_experts_per_token") or t.get("experts_per_token") or t.get("moe_top_k") or 2)
        moe = MoE(experts=int(n_exp), active=k, shared=shared, layers=moe_layers, expert_bytes=expert_params * e_bytes)
        routed_params = int(n_exp) * moe_layers * expert_params
        drafter_experts = (t.get("dspark_n_routed_experts") or 0) * (t.get("num_nextn_predict_layers") or 0)
        routed_params += drafter_experts * expert_params
        active_ffn = moe_layers * (k + shared) * expert_params + first_dense * 3 * hidden * int(t.get("intermediate_size") or inter)
    else:
        active_ffn = n_layers * 3 * hidden * int(t["intermediate_size"])
    attn_params = n_layers * _attention_params(t, heads, kvh, hd, hidden)
    active_params = attn_params + active_ffn + vocab * hidden  # LM head; the embedding lookup is not a GEMM

    host = 0.0
    notes = []
    if t.get("engram_num_embeddings"):  # V4.1's Engram tables: FP8 rows + UE8M0 scales, read by lookup, not GEMM
        host = sum(t["engram_num_embeddings"]) * (int(t.get("engram_head_dim") or 256) + 8)
        notes.append(f"Engram tables ({host / 1e9:.1f} GB) can live in host memory (lane A's Hopper port does)")
    routed_bytes = routed_params * e_bytes
    source = "config"
    if groups and (groups.get("experts") or {}).get("bytes") and moe:
        routed_bytes = float(groups["experts"]["bytes"])  # what the checkpoint stores, scales included
        moe = MoE(experts=moe.experts, active=moe.active, shared=moe.shared, layers=moe.layers,
                  expert_bytes=routed_bytes / max(1.0, routed_params / (3 * hidden * int(
                      t.get("moe_intermediate_size") or t.get("intermediate_size")))))
        weights_bytes = weights_bytes or sum(float((groups.get(g) or {}).get("bytes") or 0) for g in groups)
        source = "checkpoint"
    elif weights_bytes and routed_bytes > 0.95 * weights_bytes:
        # the config's recipe can't be right: the experts alone would outweigh the whole checkpoint. Size them from
        # what the checkpoint holds, leaving the dense part its config-sized share (at most half)
        dense_est = (attn_params + vocab * hidden) * d_bytes
        routed_bytes = max(0.0, weights_bytes - min(dense_est, 0.5 * weights_bytes) - host)
        per = routed_bytes / max(1.0, routed_params)
        prec["experts"] = "fp4" if per < 0.8 else "fp8" if per < 1.5 else prec["experts"]
        if moe:
            moe = MoE(experts=moe.experts, active=moe.active, shared=moe.shared, layers=moe.layers,
                      expert_bytes=moe.expert_bytes * per / e_bytes)
        source = "checkpoint size"
    if weights_bytes:
        dense_bytes = max(0.0, weights_bytes - routed_bytes - host)
    else:
        dense_bytes = (attn_params + (active_ffn - (moe.active * moe.layers * moe.expert_bytes / e_bytes if moe else 0))) \
            * d_bytes + 2 * vocab * hidden * BYTES[prec["embeddings"]]
    return ModelSpec(
        name=name, family=family, n_layers=n_layers, hidden=hidden, vocab=vocab, n_heads=heads,
        max_context=int(t.get("max_position_embeddings") or 0), attention=_attention(t, family, n_layers, heads, kvh, hd),
        moe=moe, dense_bytes=dense_bytes, routed_bytes=routed_bytes, host_bytes=host, active_params=active_params,
        drafter=_drafter(t, family), precision=prec, notes=tuple(notes), dequant=_dequant(family),
        weights_source=source, kb_tags=_kb_tags(cfg))


def _kb_tags(cfg: dict) -> tuple:
    from arc.kb import registry
    return tuple(registry.feature_tags(registry.model_features(cfg)) or ())


def _dequant(family: str) -> str:
    """This family's dequant maturity: "mature" when the knowledge base holds a family-wide `dequant: mature`
    finding for it, else "fallback"."""
    from arc import kb
    mature = [f for f in kb.query(family=family) if f.scope.get("family") == family and "arch" not in f.scope
              and f.structured.get("dequant") == "mature"]
    return "mature" if mature else "fallback"


def from_fixture(name: str) -> ModelSpec:
    f = json.loads((FIXTURES / f"{name}.json").read_text())
    return from_config(f["repo"], f["config"], f.get("weights_bytes"), f.get("groups"))


def from_hub(repo: str, revision: str | None = None) -> ModelSpec:
    """Read config.json and the safetensors sizes from Hugging Face, anonymously."""
    from huggingface_hub import HfApi, hf_hub_download

    cfg = json.load(open(hf_hub_download(repo, "config.json", revision=revision, token=False)))
    info = HfApi().model_info(repo, revision=revision, files_metadata=True, token=False)
    st = [(s.rfilename, s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")]
    top = [x for x in st if "/" not in x[0]] or st  # skip duplicate weight sets in subfolders (original/, metal/)
    groups = None
    try:  # the checkpoint's own dtypes and sizes per tensor (header reads only)
        from huggingface_hub import get_safetensors_metadata
        meta = get_safetensors_metadata(repo, revision=revision, token=False)
        names = {f for f, _ in top}
        groups = checkpoint_groups({f: fm for f, fm in meta.files_metadata.items() if f in names or not names})
    except Exception:  # noqa: BLE001 - no headers (a gated repo, a non-safetensors checkpoint): the size guard holds
        groups = None
    return from_config(repo, cfg, sum(sz for _, sz in top) or None, groups)


def load(repo: str, revision: str | None = None) -> ModelSpec:
    """A bundled fixture when one matches (offline, tests), else Hugging Face."""
    name = repo.split("/")[-1]
    if (FIXTURES / f"{name}.json").exists() and revision is None:
        return from_fixture(name)
    return from_hub(repo, revision)
