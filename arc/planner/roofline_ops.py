"""Per-operation FLOPs and bytes of Inkling-2-Mini's profiled steps on 1x H200, calculated from the model's shapes, set
beside each operation's measured time: intensity, achieved TFLOP/s and the share of the roof at that intensity.

The shapes are the planner's (arc/planner/model.py, fixtures Inkling-2-Mini.json and inkling_weights.json, the same inputs
as roofline_inkling.py). A step runs layers 6 to 17 three times (loop_config), so a decode step makes 48 layer visits:
8 global-attention visits (layers 5, 11, 17, 23), 40 local ones (window 1,024), 48 expert visits. The target verifies
K + 1 = 8 rows per user; the drafter (mtp_config: 3 layers, layer 1 global, 0 and 2 local) drafts a block of 8 rows
(block_size) in one pass.

FLOPs (each multiply-add is 2):
  attention         QK and PV: 4 x head_dim per (query row, query head, key): visits x rows x 24 heads x keys x 512
  experts           2 x routes x params of one expert: visits x rows x 8 routes x 2 x 7,962,624
  dense GEMMs       2 x rows x params: the layer's non-expert weights (BF16, 2 bytes a parameter), so rows x bytes
  drafter           2 x its rows x its params (BF16): rows x its bytes
  vocabulary heads  2 x vocab x hidden x rows, for the target's rows and the drafter's
  glue              about 0 (norms, residuals, routing, sampling: elementwise)
Bytes: weights as stored (BF16; experts FP4 with scales), the experts a step touches (measured distinct experts per visit
where measured, roofline_inkling.distinct_experts), and the KV cache each attention reads (bf16, K and V, 8 KV heads of
128). Activations are not counted. No byte here is measured: the profile has no DRAM counters (the ncu job D-ncusm-1
was interrupted), so bytes are calculated and said so."""
from __future__ import annotations

import json

from arc.planner import roofline as R
from arc.planner import roofline_inkling as RI

HEADS, HEAD_DIM, KV_HEADS, WINDOW = 24, 128, 8, 1024
KV_TOKEN = 2 * KV_HEADS * HEAD_DIM * 2  # K and V, bf16: bytes per token per attention layer
GLOBAL_VISITS, LOCAL_VISITS, LAYER_VISITS = 8, 40, 48


def _drafter() -> dict:
    cfg = json.loads((R.FIX / "Inkling-2-Mini.json").read_text())["config"]["mtp_config"]
    local = len(cfg.get("local_layer_ids") or [])
    return {"rows": int(cfg["block_size"]), "global": int(cfg["num_hidden_layers"]) - local, "local": local}


def _attn_flops(visits: float, rows: float, keys: float) -> float:
    return visits * rows * HEADS * keys * 4 * HEAD_DIM


def _op(name: str, flops: float | None, flops_how: str, nbytes: float | None, bytes_how: str, precision: str,
        site: str | None) -> dict:
    return {"op": name, "site": site, "precision": precision,
            "flops": None if flops is None else round(flops), "flops_label": "calculated", "flops_how": flops_how,
            "bytes": None if nbytes is None else round(nbytes), "bytes_label": "calculated", "bytes_how": bytes_how}


def decode_ops(users: int, context: int) -> list[dict]:
    """The operations of one decode step: `users` users at `context` tokens each, 8 verify rows a user."""
    m = RI.Model()
    rows = (RI.K + 1) * users
    d = _drafter()
    drows = d["rows"] * users
    near = min(context, WINDOW)
    n_e, n_how = RI.distinct_experts(rows, context)
    experts_b = sum(m.runs[i] * n_e * m.layers[i]["experts"] / RI.EXPERTS for i in range(len(m.layers)))
    dense_b = sum(m.runs[i] * m.layers[i]["dense"] for i in range(len(m.layers)))
    eparams = m.layers[0]["expert_params"]
    head = m.other["unembed"]
    return [
        _op("attention, global (target)", _attn_flops(GLOBAL_VISITS, rows, context),
            f"{GLOBAL_VISITS} visits x {rows} rows x {HEADS} heads x {context:,} keys x 4 x {HEAD_DIM}",
            GLOBAL_VISITS * users * context * KV_TOKEN, f"KV: {GLOBAL_VISITS} visits x {users} users x {context:,} tokens x {KV_TOKEN} B",
            "bf16", "attention, global (target)"),
        _op("attention, local (target)", _attn_flops(LOCAL_VISITS, rows, near),
            f"{LOCAL_VISITS} visits x {rows} rows x {HEADS} heads x {near:,} keys (window) x 4 x {HEAD_DIM}",
            LOCAL_VISITS * users * near * KV_TOKEN, f"KV: {LOCAL_VISITS} visits x {users} users x {near:,} tokens x {KV_TOKEN} B",
            "bf16", "attention, local (target)"),
        _op("attention, drafter", _attn_flops(d["global"], drows, context) + _attn_flops(d["local"], drows, near),
            f"{drows} rows (block {d['rows']}) x {HEADS} heads x ({d['global']} x {context:,} + {d['local']} x {near:,} keys) x 4 x {HEAD_DIM}",
            users * (d["global"] * context + d["local"] * near) * KV_TOKEN,
            f"KV: {users} users x ({d['global']} x {context:,} + {d['local']} x {near:,} tokens) x {KV_TOKEN} B", "bf16", "attention, drafter"),
        _op("experts", LAYER_VISITS * rows * RI.TOPK * 2 * eparams,
            f"{LAYER_VISITS} visits x {rows} rows x {RI.TOPK} routes x 2 x {eparams:,} params",
            experts_b, f"{LAYER_VISITS} visits x {n_e:.1f} distinct experts ({n_how}) x the layer's expert bytes / {RI.EXPERTS}",
            "fp8", "experts (Humming)"),
        _op("dense GEMMs (target)", rows * dense_b, f"2 x {rows} rows x the {LAYER_VISITS} visits' non-expert params (BF16: rows x bytes)",
            dense_b, f"the {LAYER_VISITS} visits' non-expert weights, {dense_b / 1e9:.3f} GB", "bf16", "dense GEMMs (target)"),
        _op("drafter", drows * m.other["mtp"], f"2 x {drows} rows x its params (BF16: rows x {m.other['mtp']:,} bytes)",
            m.other["mtp"], "the drafter's weights", "bf16", "drafter"),
        _op("vocabulary heads", 2 * RI.VOCAB * RI.HIDDEN * (rows + drows),
            f"2 x {RI.VOCAB:,} x {RI.HIDDEN} x ({rows} target + {drows} drafter rows)",
            2 * head, "the vocabulary matrix read twice (target, drafter)", "bf16", "vocabulary heads (2 full-vocab GEMMs)"),
        *[_op(s, 0.0, "about 0: elementwise", None, "not calculated (activations)", "bf16", s)
          for s in ("loop, residual, conv and norms (target)", "expert routing and activation",
                    "attention prologue (bias projection, norms)", "verification, sampling and bookkeeping")],
    ]


def prefill_ops(chunk: int, offset: int) -> list[dict]:
    """The operations of one prompt chunk of `chunk` tokens after `offset` tokens already in the cache. The drafter's
    work on a prompt is not counted (not known from the shapes)."""
    m = RI.Model()
    keys_global = chunk * offset + chunk * (chunk + 1) / 2  # causal: each token attends to everything before it
    keys_local = sum(min(offset + i + 1, WINDOW) for i in range(chunk))
    dense_b = sum(m.runs[i] * m.layers[i]["dense"] for i in range(len(m.layers)))
    n_e, n_how = RI.distinct_experts(chunk, None)
    experts_b = sum(m.runs[i] * n_e * m.layers[i]["experts"] / RI.EXPERTS for i in range(len(m.layers)))
    eparams = m.layers[0]["expert_params"]
    return [
        _op("attention, global (target)", GLOBAL_VISITS * HEADS * keys_global * 4 * HEAD_DIM,
            f"{GLOBAL_VISITS} visits x {HEADS} heads x {keys_global:,.0f} (query, key) pairs x 4 x {HEAD_DIM}",
            GLOBAL_VISITS * (offset + chunk) * KV_TOKEN, f"KV: {GLOBAL_VISITS} visits x {offset + chunk:,} tokens x {KV_TOKEN} B",
            "bf16", None),
        _op("attention, local (target)", LOCAL_VISITS * HEADS * keys_local * 4 * HEAD_DIM,
            f"{LOCAL_VISITS} visits x {HEADS} heads x {keys_local:,} (query, key) pairs x 4 x {HEAD_DIM}",
            LOCAL_VISITS * min(offset + chunk, WINDOW + chunk) * KV_TOKEN, "KV of the window and the chunk", "bf16", None),
        _op("experts", LAYER_VISITS * chunk * RI.TOPK * 2 * eparams,
            f"{LAYER_VISITS} visits x {chunk:,} rows x {RI.TOPK} routes x 2 x {eparams:,} params",
            experts_b, f"{LAYER_VISITS} visits x {n_e:.1f} distinct experts ({n_how})", "fp8", None),
        _op("dense GEMMs (target)", chunk * dense_b, f"2 x {chunk:,} rows x the non-expert params (BF16)", dense_b,
            "the non-expert weights", "bf16", None),
        _op("vocabulary head", 2 * RI.VOCAB * RI.HIDDEN, "2 x vocab x hidden, the last token only", m.other["unembed"],
            "the vocabulary matrix", "bf16", None),
    ]


def roof_tflops(hw: dict, precision: str, intensity: float | None) -> float | None:
    """The roof at this intensity: the lower of the precision's peak and intensity x the HBM read rate."""
    peak = R._rate(hw, f"{precision}_tflops")
    bw = R._rate(hw, R.MEMORY_RATE)
    if peak is None or bw is None or intensity is None:
        return None
    return min(peak / 1e12, intensity * bw / 1e12)


def with_time(op: dict, ms: float | None, ms_source: str | None, hw: dict) -> dict:
    """An operation with its measured time: intensity, achieved TFLOP/s, the roof there and the share of it."""
    f, b = op.get("flops"), op.get("bytes")
    inten = f / b if f and b else None
    ach = f / (ms / 1e3) / 1e12 if f is not None and ms else None
    roof = roof_tflops(hw, op["precision"], inten)
    return {**op, "ms": ms, "ms_label": "measured" if ms is not None else "not measured", "ms_source": ms_source,
            "intensity_flop_per_byte": None if inten is None else round(inten, 2),
            "achieved_tflops": None if ach is None else round(ach, 3), "roof_tflops": None if roof is None else round(roof, 2),
            "pct_of_roof": None if ach is None or not roof else round(100 * ach / roof, 1),
            # above 100% cannot happen: the profile's site holds less work than calculated (some of it ran under another
            # site), or the op reads fewer bytes than its weights (not all of them every step)
            "above_roof": bool(ach and roof and ach > roof)}


def total(ops: list[dict], k: str) -> float | None:
    v = [o[k] for o in ops if o.get(k) is not None]
    return float(sum(v)) if v else None



# ---- DeepSeek-V4.1-Flash on 4x H200, CP4 + EP4 (frozen-1203), one GPU (rank 0) ------------------------------------
# The planner's shapes (roofline.Model, model.py's compressed-sparse attention): 40 target layers and 3 drafter (MTP)
# layers; a decode step verifies 6 rows a user and drafts 5 (roofline.ASSUMPTIONS). Under CP4 every GPU holds every row:
# it runs every dense projection for all rows and attends over its quarter of each context; under EP4 it runs the
# routes that land on its 96 of the 384 experts (a quarter, expected).
DS_LAYERS, DS_MTP, DS_ROUTES, DS_MTP_ROUTES, DS_EXPERTS, DS_MTP_EXPERTS, DS_HIDDEN = 40, 3, 6, 3, 384, 128, 5120


def ds_decode_ops(users: int, context: int, cp: int = 4, ep: int = 4) -> list[dict]:
    """The operations of one DeepSeek decode step on one GPU, `users` users at `context` tokens each. Each op names the
    profile sites (decode_sites_*.json) its measured time is the sum of."""
    from arc.planner import model as PM
    m = R.Model()
    a = PM.from_fixture("DeepSeek-V4.1-Flash").attention
    rows, drafts = 6 * users, 5 * users
    f = m.flops_per_row()
    proj = f["attn"] + f["shared"]  # attention projections and the shared expert, 2 x params a row
    dense_b = sum(m.dense_full) + m.dense_mtp
    n_e = R.distinct(rows * DS_ROUTES, DS_EXPERTS)
    n_d = R.distinct(drafts * DS_MTP_ROUTES, DS_MTP_EXPERTS)
    experts_b = (DS_LAYERS * n_e * m.expert_bytes + DS_MTP * n_d * m.mtp_expert_bytes) / ep
    kv_b = users * (a.read_bytes_per_token * context / cp + a.read_fixed_per_seq)
    net = DS_LAYERS * 2 * (ep - 1) / ep * rows * R.HIDDEN_BYTES + DS_MTP * 2 * (ep - 1) / ep * drafts * R.HIDDEN_BYTES
    ops = [
        _op("dense projections", DS_LAYERS * rows * proj + DS_MTP * drafts * proj,
            f"({DS_LAYERS} layers x {rows} rows + {DS_MTP} drafter layers x {drafts} rows) x 2 x (attention projections + shared expert) params",
            dense_b, "every layer's non-expert weights as stored (attention, shared expert, router, hyper-connections, norms), each GPU "
                     "reads them all under CP", "fp8", ["dense projections, FP8 GEMM (block32)",
                                                        "dense projections, per-step weight dequant + BF16 GEMM"]),
        _op("attention (sparse: top-k and window)", rows * a.flops_per_query_fixed,
            f"{rows} rows x {a.flops_per_query_fixed:,.0f} (4 x 64 heads x 512 x (128 window + 512 top-k) x 40 layers); not divided "
            "by CP (assumed: each GPU attends its own selection)",
            kv_b, f"the step's KV read: {users} users x (1,584 B x {context:,} tokens / CP {cp} + the windows); the planner does not "
                  "split it between the indexer and the attention", "bf16", ["attention (k1 main + combine)"]),
        _op("indexer", rows * a.flops_per_query_per_ctx * context / cp,
            f"{rows} rows x {a.flops_per_query_per_ctx:,.0f} x {context:,} tokens / CP {cp} (32 index heads x 128 over C2-compressed keys, 8 layers)",
            None, "in the attention's KV read", "fp8", ["indexer (mqa logits, mask, top-k)"]),
        {**_op("experts", (DS_LAYERS * rows * DS_ROUTES + DS_MTP * drafts * DS_MTP_ROUTES) * 2 * m.expert_params / ep,
               f"({DS_LAYERS} x {rows} rows x {DS_ROUTES} routes + {DS_MTP} x {drafts} draft rows x {DS_MTP_ROUTES}) x 2 x {m.expert_params:,} params / EP {ep}",
               experts_b, f"uniform-routing upper bound ({n_e:.1f} of 384 a layer, {n_d:.1f} of 128 a drafter layer) x their bytes / EP {ep}; skewed real text touches fewer distinct experts",
               "fp8", ["experts (Humming)"]), "uniform_routing_bound": True},
        _op("router", (DS_LAYERS * rows * DS_EXPERTS + DS_MTP * drafts * DS_MTP_EXPERTS) * 2 * DS_HIDDEN,
            f"2 x {DS_HIDDEN} x ({DS_LAYERS} x {rows} rows x 384 + {DS_MTP} x {drafts} x 128) experts scored",
            None, "in the dense weights", "bf16", ["router + routing bookkeeping"]),
        _op("vocabulary head", (rows + drafts) * f["head"], f"2 x 129,280 x 5,120 x ({rows} + {drafts} draft rows)",
            m.head, "the vocabulary matrix", "bf16", None),
        {**_op("all-reduce (experts' partial sums)", 0.0, "no arithmetic", None,
               f"over NVLink, not HBM: {net / 1e6:.2f} MB sent per GPU ({DS_LAYERS} + {DS_MTP} layers x 2 x 3/4 x rows x 10,240 B)",
               "bf16", ["all-reduce + broadcast (NCCL)"]), "net_bytes": round(net)},
        *[_op(s, 0.0, "about 0: elementwise or small", None, "not calculated (activations)", "bf16", [s])
          for s in ("hyper-connections", "norms, KV writes, rope", "sampling and token choice", "other small kernels")],
    ]
    return ops


def ds_prefill_ops(chunk: int, context: int, cp: int = 4, ep: int = 4) -> list[dict]:
    """The operations of one DeepSeek prompt chunk (`chunk` tokens at `context` history) on one GPU under CP x EP.
    Bounded replay runs layers 0..20 on all `chunk` tokens and layers 21..39 on the last 140 rows (roofline.FULL_LAYERS)."""
    from arc.planner import model as PM
    m = R.Model()
    a = PM.from_fixture("DeepSeek-V4.1-Flash").attention
    f = m.flops_per_row()
    proj = f["attn"] + f["shared"]
    local_chunk = chunk / cp
    tail = R.TAIL_ROWS / cp
    full_l, tail_l = R.FULL_LAYERS, DS_LAYERS - R.FULL_LAYERS
    dense_b = sum(m.dense_full)
    n_e_full = R.distinct(chunk * DS_ROUTES, DS_EXPERTS)
    n_e_tail = R.distinct(R.TAIL_ROWS * DS_ROUTES, DS_EXPERTS)
    experts_b = (full_l * n_e_full + tail_l * n_e_tail) * m.expert_bytes / ep
    kv_b = a.read_bytes_per_token * max(context, chunk) + a.read_fixed_per_seq
    return [
        _op("dense projections", (full_l * local_chunk + tail_l * tail) * proj,
            f"({full_l} full layers x {local_chunk:.0f} rows + {tail_l} tail layers x {tail:.0f} rows) x 2 x (attn + shared) params",
            dense_b, "40 layers' non-expert weights read once per chunk", "fp8", None),
        _op("experts", (full_l * chunk + tail_l * R.TAIL_ROWS) * DS_ROUTES * 2 * m.expert_params / ep,
            f"({full_l} x {chunk:,} + {tail_l} x {R.TAIL_ROWS}) rows x {DS_ROUTES} routes x 2 x {m.expert_params:,} params / EP {ep}",
            experts_b, f"distinct experts across {full_l} full + {tail_l} tail layers / EP {ep}", "fp8", None),
        _op("attention (sparse: top-k and window)", (full_l * local_chunk + tail_l * tail) * (a.flops_per_query_fixed / DS_LAYERS),
            f"sparse attention over 128 window + 512 top-k keys per query row ({cp}-way CP)",
            kv_b, f"KV history read for {max(context, chunk):,} tokens", "bf16", None),
        _op("indexer", local_chunk * a.flops_per_query_per_ctx * max(context, chunk),
            f"{local_chunk:.0f} rows x index FLOPs over {max(context, chunk):,} keys",
            None, "in the KV read", "fp8", None),
    ]
