#!/usr/bin/env python3
"""Build app/src/data/kernelBenchmarks.json for the public Benchmarks page.

Every number on the page comes from saved full-mode result files listed in BENCHMARKS
below (one file per agent per task). Latencies, checks, reference timings and scores are
copied unchanged. Speed of light (floor_ms) and per-resource hardware floors (memory,
compute, interconnect) are recomputed at full precision from each task's opmodel.py with
the evaluator's H200 constants, so all agents share one roofline per input shape.

Run metadata (elapsed time, budget, eval trajectory) is extracted directly from the saved
run logs (status.json, summary.jsonl, history.jsonl, done.json), and solution stack/LOC
metrics are extracted directly from each agent's saved solution source files.

Usage:
  /home/gaurav/anaconda3/bin/python -I scripts/export_kernel_benchmarks.py [--root ~/Work/Compilers]
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HOME = Path.home()
APP_DATA = Path(__file__).resolve().parent.parent / "app" / "src" / "data" / "kernelBenchmarks.json"
SUITE = "inference-and-kernels-bench/h200"
REPO_URL = "https://github.com/gauravjain14/inference-and-kernels-bench"
AGENT_SOLUTION_DIR = {
    "neon": "neon",
    "astra": "gpt-6p3-astra",
    "ds41f": "deepseek-v4.1-flash-1214",
}

# Evaluator constants (h200/benchmarks/eval_h200.py).
H200 = {
    "hbm_tbs": 4.36, "bf16_tflops": 777.7, "fp8_tflops": 1417.0, "fp32_tflops": 67.0,
    "nvlink_tbs": 0.45, "nvlink_lat_us": 10.0,
}

AGENTS = [
    {"id": "neon", "name": "Neon"},
    {"id": "astra", "name": "GPT-6.3 Astra"},
    {"id": "ds41f", "name": "DeepSeek V4.1 Flash"},
]

AGENT_PROFILES = {
    "neon": {
        "style": "Pure Hopper SM90a CUDA C++",
        "tagline": "Writes deep custom WGMMA, TMA, persistent mega-kernels, and P2P NVLink engines from scratch.",
        "strength": "Sweeps all bandwidth-bound MoE & recurrent decode kernels plus sparse MLA prefill (up to 67% of H200 HBM peak, 639 TF TC).",
        "bottleneck": "Loses ultra-low-latency 4× H200 decode and FP4 indexer to Astra's graphed NVSwitch multicast and striped top-k.",
    },
    "astra": {
        "style": "Triton + Embedded CUDA + Graphs",
        "tagline": "Pairs compact Triton kernels with surgical PTX/CUDA, PDL, CUDA Graphs, and NVSwitch multicast.",
        "strength": "Wins the 4× H200 full decoder layer (1.49× faster at decode b=1 via graphed multimem_all_reduce_), FP4 indexer (1.77× on CED), and decode MLA.",
        "bottleneck": "Leaves HBM bandwidth on the table in pure-Triton GDN decode (30% SoL) and large-batch MoE routing/GEMM.",
    },
    "ds41f": {
        "style": "CUDA C++ + Triton Hybrid",
        "tagline": "Combines direct-launch Triton WGMMA with custom CUDA top-k, MMA GEMMs, and segmented CUDA Graphs.",
        "strength": "Wins QSA block-sparse prefill (4/5 shapes, 1.24× faster at 36K context) and large-batch MXFP4 MoE (b=64) while staying within 1.1% of Neon on 4× H200.",
        "bottleneck": "Stopped itself early on all 9/9 tasks (17–44 min of 60 min budgets, 0 timeouts) and used NCCL outside graphs on 4× H200.",
    },
}

# Shape labels -------------------------------------------------------------------------

def kfmt(n: int) -> str:
    """64 -> '64', 16384 -> '16K', 102400 -> '100K', 34813 -> '34,813'."""
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return f"{n:,}"


def label_qsa(name, a):
    return f"{a['n_queries']:,} new tokens · {kfmt(a['context'])} cached"


def label_prefill_moe(name, a):
    return f"{a['tokens']:,} tokens · {a['routing']} routing"


def label_decode_moe(name, a):
    parts = name.split("_")
    batch = int(parts[1][1:])
    if parts[0] == "verify":
        return f"Verify · batch {batch} · {int(parts[2][1:])} draft tokens"
    return f"Decode · batch {batch}"


def label_gdn(name, a):
    return f"Decode · batch {a['rows']}"


def label_mla_prefill(name, a):
    s = f"{a['q']:,}-token chunk · {kfmt(a['ctx'])} context"
    return s + (" · C2 layer" if a.get("ratio", 1) == 2 else "")


def label_indexer(name, a):
    mode = {"source": "C1 candidate source", "ced": "CED candidate consumer"}.get(a.get("mode"), "dense C2 layer")
    return f"{a['next_n']:,} tokens · {kfmt(a['ctx'])} context · {mode}"


def label_mla_decode(name, a):
    kind = "Verify" if a["q"] > 1 else "Decode"
    s = f"{kind} · batch {a['batch']} · {kfmt(a['ctx'])} context"
    return s + (" · C2 layer" if a.get("ratio", 1) == 2 else "")


def label_mxfp4(name, a):
    layout = "EP4" if name.startswith("decode") else "ETP4"
    return f"{a['tokens']:,} tokens · {layout}"


def label_layer(name, a):
    rows, nn, ctx = a["rows"], a["next_n"], a["ctx"]
    if nn == rows and rows > 64:
        idx = "CED index" if a["ced"] else "dense index"
        return f"Prefill · {rows:,}-token chunk · {kfmt(ctx)} context · {idx}"
    batch = rows // nn
    if nn > 1:
        return f"Verify · batch {batch} · {nn} tokens each · {kfmt(ctx)} context"
    return f"Decode · batch {batch} · {kfmt(ctx)} context"


# Visual op pipeline block diagrams (grounded in each task's PROMPT.md + reference.py) --

DIAGRAMS = {
    "qwen4/prefill_qsa_attention": {
        "plain_english": "Compresses every 4 cached KV tokens into one block key, scores all blocks to pick the top 512 per query, and runs block-sparse attention with a fused sigmoid output gate.",
        "why_hard": "Short multi-turn continuations (Q=64..256 at 36K context) starve SMs on HBM page gathers, while 36K prefill stresses FP32 top-512 scoring and sparse BF16 Tensor Core math.",
        "short_flow": "4-tok Pool → Top-512 Indexer → Block-Sparse GQA → Sigmoid Gate",
        "inputs": [
            {"name": "Q & Gate", "shape": "[N, 16, 256]", "dtype": "BF16"},
            {"name": "KV Pages", "shape": "Paged 2 KV heads", "dtype": "BF16"},
        ],
        "stages": [
            {"id": "pool", "name": "Block-Key Pool & RoPE", "op": "4-tok mean → RMSNorm → partial NeoX RoPE", "dtype": "FP32 → BF16", "resource": "memory"},
            {"id": "index", "name": "4-Head Top-512 Indexer", "op": "Q_idx·K_blk^T → ReLU → causal top-512 blocks", "dtype": "BF16 → FP32", "resource": "compute", "bottleneck": True},
            {"id": "attn", "name": "Block-Sparse GQA", "op": "16Q/2KV (D=256) over top-512 blocks + tail", "dtype": "BF16 / FP32", "resource": "compute", "bottleneck": True},
            {"id": "gate", "name": "Sigmoid Gate Epilogue", "op": "Attend output ⊙ σ(gate) in BF16", "dtype": "BF16", "resource": "fusion"},
        ],
        "output": {"name": "Attn Out", "shape": "[N, 4096]", "dtype": "BF16"},
    },
    "qwen4/prefill_fp8_moe": {
        "plain_english": "Routes every prompt token to 8 of 256 FP8 experts plus a dense shared expert, executes grouped FP8 SwiGLU MLPs, and combines the weighted outputs.",
        "why_hard": "Skewed expert loads at small chunks (256–1K tokens) bottleneck on HBM weight streaming and route scatter, while 36K prefill switches to FP8 Tensor Core compute.",
        "short_flow": "Router + Shared MLP → Dynamic FP8 Quant → 256-Expert SwiGLU → Combine",
        "inputs": [
            {"name": "Hidden", "shape": "[T, 2048]", "dtype": "BF16"},
            {"name": "256 Experts", "shape": "W13 / W2 block-128", "dtype": "FP8 E4M3"},
        ],
        "stages": [
            {"id": "route", "name": "Router & Shared Expert", "op": "Top-8 softmax + shared SwiGLU gate branch", "dtype": "BF16 / FP32", "resource": "memory"},
            {"id": "quant", "name": "Token Scatter & FP8 Quant", "op": "Group tokens by expert + block-128 E4M3 quant", "dtype": "BF16 → FP8", "resource": "fusion"},
            {"id": "gemm1", "name": "Grouped W13 + SwiGLU", "op": "256 experts FP8 GEMM → SiLU(gate)·up → FP8", "dtype": "FP8 → FP32", "resource": "compute", "bottleneck": True},
            {"id": "gemm2", "name": "Grouped W2 + Reduce", "op": "FP8 down-proj → weighted sum + shared branch", "dtype": "FP8 → BF16", "resource": "memory", "bottleneck": True},
        ],
        "output": {"name": "MoE Out", "shape": "[T, 2048]", "dtype": "BF16"},
    },
    "qwen4/decode_fp8_moe": {
        "plain_english": "Runs the 256-expert FP8 MoE block for just 1 to 24 active decode or speculative-verify tokens, where almost every active expert sees only 1–2 tokens.",
        "why_hard": "Pure HBM bandwidth + launch-latency regime: loading scattered FP8 expert weights for tiny M requires fusing routing, shared expert, and both GEMMs into minimal launches.",
        "short_flow": "Router + Shared → Scattered FP8 W13 + SwiGLU → FP8 W2 + Combine",
        "inputs": [
            {"name": "Hidden", "shape": "[1..24, 2048]", "dtype": "BF16"},
            {"name": "256 Experts", "shape": "W13 / W2 block-128", "dtype": "FP8 E4M3"},
        ],
        "stages": [
            {"id": "route", "name": "Router & Shared Branch", "op": "Top-8 routing + shared expert projections", "dtype": "BF16 / FP32", "resource": "fusion"},
            {"id": "w13", "name": "Tiny-M FP8 W13 + SwiGLU", "op": "Stream active expert weights → SiLU·up → FP8", "dtype": "FP8 (HBM)", "resource": "memory", "bottleneck": True},
            {"id": "w2", "name": "Tiny-M FP8 W2 + Sum", "op": "Stream W2 weights → weighted combine + shared", "dtype": "FP8 → BF16", "resource": "memory", "bottleneck": True},
        ],
        "output": {"name": "MoE Out", "shape": "[T, 2048]", "dtype": "BF16"},
    },
    "qwen4/decode_gdn_recurrent": {
        "plain_english": "Updates Qwen4's linear-attention recurrent state (depthwise conv1d + 32×128×128 FP32 Gated DeltaNet state update + RMSNorm gate + output projection) for 1–16 decode tokens.",
        "why_hard": "Moving 2 MB of FP32 recurrent state per sequence across HBM dominates runtime (~16–31 µs floor), so any unfused intermediate write or extra kernel launch immediately cuts SoL in half.",
        "short_flow": "QKVZ Proj → Conv1d + SiLU → 32×128×128 FP32 Delta State → NormGate + Out",
        "inputs": [
            {"name": "Hidden", "shape": "[B, 2048]", "dtype": "BF16"},
            {"name": "Conv & State", "shape": "Conv4 + [B,32,128,128]", "dtype": "BF16 / FP32"},
        ],
        "stages": [
            {"id": "proj", "name": "Input Proj + Conv1d", "op": "QKVZ + α/β projections, 4-tap conv1d + SiLU", "dtype": "BF16 / FP32", "resource": "memory"},
            {"id": "delta", "name": "Recurrent State Update", "op": "Decay S, compute S·k, delta write S += k⊗(v-Sk)", "dtype": "FP32 State", "resource": "memory", "bottleneck": True},
            {"id": "out", "name": "Query Readout & O-Proj", "op": "Readout y = S·q → gated RMSNorm → O-proj", "dtype": "FP32 → BF16", "resource": "fusion"},
        ],
        "output": {"name": "Out + States", "shape": "Packed Y + Conv + S", "dtype": "BF16 / FP32"},
    },
    "deepseek/prefill_sparse_mla": {
        "plain_english": "Computes DeepSeek-V4.1's 64-head Multi-Head Latent Attention (D=512) during prefill by reading top-k selected tokens directly from compressed FP8 and FP4 paged KV caches.",
        "why_hard": "Materializing dequantized KV rows explodes HBM traffic; fast kernels deduplicate touched physical pages or dequantize on the fly straight into Hopper WGMMA tiles.",
        "short_flow": "Q-RoPE → Native FP8/FP4 Page Dequant → Sparse MLA QK^T/PV → Inv-RoPE",
        "inputs": [
            {"name": "Q Latent", "shape": "[Q, 64, 512]", "dtype": "BF16"},
            {"name": "Sparse KV", "shape": "Win FP8 + Ext FP4 pages", "dtype": "FP8 / FP4"},
        ],
        "stages": [
            {"id": "qrope", "name": "Query RoPE", "op": "Apply rotary embedding to 64 heads (D=512)", "dtype": "BF16 / FP32", "resource": "fusion"},
            {"id": "deq", "name": "Paged FP8/FP4 Unpack", "op": "Gather & dequant sparse Win (FP8) + Ext (FP4) rows", "dtype": "FP8/FP4 → BF16", "resource": "memory"},
            {"id": "mla", "name": "64-Head WGMMA MLA", "op": "Online FP32 softmax + sink + PV accumulation", "dtype": "BF16 / FP32", "resource": "compute", "bottleneck": True},
            {"id": "inv", "name": "Inverse RoPE Epilogue", "op": "Round to BF16 + inverse rotary projection", "dtype": "BF16", "resource": "fusion"},
        ],
        "output": {"name": "MLA Out", "shape": "[Q, 64, 512]", "dtype": "BF16"},
    },
    "deepseek/prefill_fp4_indexer": {
        "plain_english": "Scores up to 128K cached FP4 index keys per query across 32 heads (using dense scan or CED candidate inheritance) and selects the exact causal top-k indices for sparse MLA.",
        "why_hard": "Compute-bound on scoring 128K keys × 2048 queries, yet massive FP32 score buffers and slow top-k reductions waste most of the runtime unless streaming local top-k is fused in-register.",
        "short_flow": "Q/K FP4 Quant → 32-Head Indexer Score (Dense/CED) → Streaming Top-K",
        "inputs": [
            {"name": "Q_idx & Weights", "shape": "[T, 32, 128]", "dtype": "BF16"},
            {"name": "K_idx Cache", "shape": "64K–128K paged keys", "dtype": "FP4 E2M1"},
        ],
        "stages": [
            {"id": "qprep", "name": "Q RoPE + FP4 Fake-Quant", "op": "RoPE + BF16/FP4 quant boundary on indexer Q", "dtype": "BF16 / FP4", "resource": "fusion"},
            {"id": "score", "name": "32-Head ReLU Scoring", "op": "∑ w_h · ReLU(q_h·k^T) across dense or CED keys", "dtype": "FP4/FP8 → FP32", "resource": "compute", "bottleneck": True},
            {"id": "topk", "name": "Streaming Causal Top-K", "op": "Stripe-local winners → exact global top-k merge", "dtype": "FP32 → Int32", "resource": "compute", "bottleneck": True},
        ],
        "output": {"name": "Top-K Indices", "shape": "[T, K] (+ CED)", "dtype": "Int32"},
    },
    "deepseek/decode_sparse_mla": {
        "plain_english": "Runs DeepSeek-V4.1's 64-head sparse MLA during token generation and 6-token DSpark speculative verification across 32K–100K context compressed in FP8/FP4 pages.",
        "why_hard": "Tiny total work (1–21 µs hardware floor!) makes CTA scheduling, split-KV reduction, and kernel launch overhead dominate; achieving >15% SoL requires aggressive SM parallelization.",
        "short_flow": "Q-RoPE → Split-KV FP8/FP4 Dequant → Online Softmax MLA → Merge + Inv-RoPE",
        "inputs": [
            {"name": "Q Latent", "shape": "[B·q, 64, 512]", "dtype": "BF16"},
            {"name": "Paged KV", "shape": "32K–100K Win FP8 / Ext FP4", "dtype": "FP8 / FP4"},
        ],
        "stages": [
            {"id": "unpack", "name": "Strided FP8/FP4 Gather", "op": "Read selected physical KV slots (window + ext)", "dtype": "FP8 / FP4", "resource": "memory"},
            {"id": "split", "name": "Split-KV WGMMA Attention", "op": "Partition top-k across SMs for 64H×512D QK/PV", "dtype": "BF16 / FP32", "resource": "compute", "bottleneck": True},
            {"id": "merge", "name": "LogSumExp Merge + Inv-RoPE", "op": "Combine KV splits + sink logit + inverse RoPE", "dtype": "FP32 → BF16", "resource": "fusion"},
        ],
        "output": {"name": "MLA Out", "shape": "[B·q, 64, 512]", "dtype": "BF16"},
    },
    "deepseek/decode_mxfp4_moe": {
        "plain_english": "Executes DeepSeek-V4.1's routed MoE layer on one GPU rank (96 local experts in EP4 or 384 sharded experts in ETP4) multiplying MXFP8 activations against packed 4-bit MXFP4 weights.",
        "why_hard": "Streaming up to 1.8 GB/layer of packed MXFP4 weights + E8M0 block-32 scales across HBM is heavily memory-bound, requiring on-the-fly 4-bit unpack into FP8/BF16 Tensor Cores.",
        "short_flow": "Route Group → MXFP8 Quant → MXFP4 W13 + SwiGLU → MXFP4 W2 + Combine",
        "inputs": [
            {"name": "Hidden & Routes", "shape": "[6..1536, 4096] top-8", "dtype": "BF16"},
            {"name": "MXFP4 Experts", "shape": "96 EP4 / 384 ETP4", "dtype": "MXFP4 + E8M0"},
        ],
        "stages": [
            {"id": "book", "name": "Local Expert Grouping", "op": "Filter routes for local rank + MXFP8 block-32 quant", "dtype": "BF16 → MXFP8", "resource": "fusion"},
            {"id": "w13", "name": "MXFP4 W13 + SwiGLU", "op": "Unpack 4-bit E2M1 + block-32 scale → SiLU·up → MXFP8", "dtype": "MXFP4 (HBM)", "resource": "memory", "bottleneck": True},
            {"id": "w2", "name": "MXFP4 W2 + Weighted Sum", "op": "Unpack W2 → FP32 accumulate × routing weights", "dtype": "MXFP4 → BF16", "resource": "memory", "bottleneck": True},
        ],
        "output": {"name": "Rank Partial", "shape": "[T, 4096]", "dtype": "BF16"},
    },
    "deepseektp4/full_decoder_layer": {
        "plain_english": "Runs a complete DeepSeek-V4.1-Flash decoder layer end-to-end across 4× H200 GPUs: Hyper-Connections, FP4 Indexer, TP4 Sparse MLA, NVLink All-Reduce, EP4 MXFP4 MoE + TP4 Shared Expert, and final All-Reduce.",
        "why_hard": "Must minimize BOTH single-token launch + 4-GPU NVLink sync latency (20 µs floor at b=1) AND 2048-token prefill compute across 15+ distinct operator stages with bit-tight FP64 accuracy.",
        "short_flow": "HC Norm → FP4 Indexer + TP4 MLA → NVLink AR → EP4 MXFP4 MoE + Shared → NVLink AR",
        "inputs": [
            {"name": "HC State", "shape": "[T, 4, 4096] × 4 GPUs", "dtype": "BF16"},
            {"name": "Paged KV + Experts", "shape": "16H TP4 + 96E EP4 / GPU", "dtype": "FP8 / MXFP4"},
        ],
        "stages": [
            {"id": "hc1", "name": "HC Collapse + Q-LoRA", "op": "Hyper-Connection mix → RMSNorm → FP8 Q proj", "dtype": "BF16 / FP8", "resource": "fusion", "shard": "Replicated"},
            {"id": "attn", "name": "FP4 Indexer + Sparse MLA", "op": "Dense/CED top-k + 16-head MLA + W_o proj", "dtype": "FP4 / FP8", "resource": "compute", "shard": "TP4", "bottleneck": True},
            {"id": "ar1", "name": "NVLink All-Reduce #1", "op": "4-GPU TP4 sum + HC residual expand + norm", "dtype": "4× NVLink", "resource": "interconnect", "shard": "4× H200", "bottleneck": True},
            {"id": "moe", "name": "EP4 MXFP4 MoE + Shared", "op": "96 local MXFP4 experts + TP4 shared expert", "dtype": "MXFP4 / FP8", "resource": "memory", "shard": "EP4 + TP4", "bottleneck": True},
            {"id": "ar2", "name": "NVLink All-Reduce #2", "op": "4-GPU EP4+TP4 sum + final HC state update", "dtype": "4× NVLink", "resource": "interconnect", "shard": "4× H200", "bottleneck": True},
        ],
        "output": {"name": "Updated HC State", "shape": "[T, 4, 4096] identical × 4", "dtype": "BF16"},
    },
}

# Verified per-(benchmark, agent) engineering analysis grounded in actual source files & logs --

AGENT_ANALYSIS = {
    "qwen4/prefill_qsa_attention": {
        "neon": {
            "approach": "Pure SM90a CUDA C++ pipeline (2,555 LOC) with custom WGMMA indexer, radix top-512, and FA3-style WGMMA attention.",
            "built": [
                "Separate fused CUDA kernels for block-key pooling, WGMMA indexer scoring, 6-occupancy radix top-512, and union builder (gq8/gq16).",
                "FA3-style 384-thread WGMMA sparse attention (`qsa_attn_wgmma_gq16_fa3_kernel`) + split-KV reduce-gate epilogue.",
            ],
            "strengths": [
                "Fastest on tiny continuation `cont_64_ctx16k` (89 µs vs DS41F 91 µs, Astra 125 µs) due to zero Python/Triton launch overhead.",
                "Tight FP64 accuracy margin (max err 1.44× vs 25× limit).",
            ],
            "bottlenecks": [
                "Trails DS41F by 1.24× on compute-bound `prefill_36k_ctx0` (7.51 ms / 179 TF vs 6.08 ms / 221 TF).",
                "Timed out at 60 min (19 evals, 9 valid), leaving 36K WGMMA scheduling unoptimized.",
            ],
        },
        "astra": {
            "approach": "Self-contained 662-LOC pure-Triton implementation breaking QSA into 12 specialized Triton stages.",
            "built": [
                "Pure Triton kernels for 4-token pooling (`_pool`), block scoring (`_sheet`), partitioned selection (`_partition`/`_select`), and union attention (`_union_attn`).",
                "Uses inline PTX BF16 rounding boundaries to satisfy strict FP64 precision ratios.",
            ],
            "strengths": [
                "Cleanest, smallest implementation (662 LOC, zero CUDA boilerplate) with tightest FP64 max error (1.25×).",
                "Competitive on medium 4K prefill (`prefill_4k_ctx4k`: 0.712 ms, within 8% of leader).",
            ],
            "bottlenecks": [
                "Slowest on all 5 shapes; pure-Triton multi-kernel launch overhead costs 1.41× at `cont_64_ctx16k` (125 µs vs 89 µs).",
                "Lowest 36K compute throughput (8.23 ms / 22% SoL) due to Triton top-512 partitioning overhead.",
            ],
        },
        "ds41f": {
            "approach": "Hybrid direct-launch Triton WGMMA attention + custom CUDA C++ histogram top-512 and union/gate kernels (933 LOC).",
            "built": [
                "Caches compiled Triton kernels for fast direct launch (eliminating Python dispatch overhead) across `block_keys`, `indexer_scores_v4`, and `attention_kernel`.",
                "Offloads irregular selection to custom CUDA (`topk_kernel` linear-quantized histogram + exact float-bit refinement, `union_prep_kernel`, `reduce_gate_kernel`).",
            ],
            "strengths": [
                "Wins 4 of 5 shapes and overall #1 (93.7×), beating Neon by 1.24× on `prefill_36k_ctx0` (6.08 ms, 221 TF, 30% SoL).",
                "Fastest on `cont_256_ctx36k` (153 µs, 1.13× faster than Neon) via low-overhead CUDA top-512 + union prep.",
            ],
            "bottlenecks": [
                "Still only 10–30% of H200 SoL (short continuations remain launch/gather-bound at 0.43–0.60 TB/s).",
                "Stopped early at 41.9 min / 60 min (10 evals); higher FP64 max error ratio (6.65×, still well inside 25× limit).",
            ],
        },
    },
    "qwen4/prefill_fp8_moe": {
        "neon": {
            "approach": "2,428-LOC Hopper SM90a CUDA C++ MoE engine with Ping-Pong WGMMA, async TMA stores, and fused router/shared SwiGLU.",
            "built": [
                "Fuses router softmax, top-8 histogram, and shared-expert SwiGLU (`fused_router_shared_swiglu_hist_kernel`) plus `REDG.F32x4` L2 route reduction.",
                "Streams quantized tokens through SMEM (`quant_scatter_smem_v4_kernel`) into Ping-Pong FP8 WGMMA with async TMA stores.",
            ],
            "strengths": [
                "Sweeps 4 of 4 shapes (#1 at 2.39×, 47.5% SoL): hits 2.48 TB/s HBM (57% SoL) at `cont_256_skew` (1.26× faster than Astra).",
                "Sustains 639 TFLOP/s (52% SoL) on compute-bound `prefill_36k` (3.33 ms vs Astra 3.85 ms and DS41F 4.37 ms).",
            ],
            "bottlenecks": [
                "Dips to 32% SoL on `prefill_4k_skew` where skewed expert tile wave-quantization under-fills SMs.",
                "Still ~2× below H200's 1,417 TF FP8 peak at 36K due to block-128 scale promotion and scatter overhead.",
            ],
        },
        "astra": {
            "approach": "Ultra-compact 314-LOC Triton + embedded CUDA routing/scatter kernel with deterministic route placement.",
            "built": [
                "5 tiny embedded CUDA kernels (`prepare`, `histo`, `offsets`, `layout`, `scatter`) feed Triton TMA grouped GEMMs (`_up`, `_down`, `_sum`).",
                "Uses deterministic route placement and sorted activations for coalesced expert tile loads.",
            ],
            "strengths": [
                "Achieves 41.7% SoL (553 TFLOP/s at 36K, 2.11 TB/s at `cont_1024`) in just 314 lines of code — within 3% of Neon on `cont_1024`.",
                "Finished optimization in 9.6 min (28 attempts) with exact 1.00× FP64 error ratio.",
            ],
            "bottlenecks": [
                "Trails Neon by 1.26× on skewed small-chunk `cont_256_skew` (0.408 ms vs 0.323 ms) where separate prepare/scatter passes add latency.",
                "15% slower on compute-bound `prefill_36k` (553 vs 639 TF) without Ping-Pong WGMMA.",
            ],
        },
        "ds41f": {
            "approach": "750-LOC custom CUDA C++ WGMMA implementation (`moe_kernels.cu`) with `cp.async` pipelining.",
            "built": [
                "Hand-written CUDA scan/scatter (`scan_kernel`, `scatter_kernel`) and custom WGMMA FP8 expert GEMMs.",
                "Avoided Triton entirely in favor of direct ctypes-invoked `moe_kernels.cu`.",
            ],
            "strengths": [
                "Passes all FP64 checks at exact 1.00× ratio with clean standalone CUDA code.",
                "Reaches 487 TFLOP/s (39% SoL) on 36K prefill despite minimal iteration count.",
            ],
            "bottlenecks": [
                "Stopped after just 17.1 min of its 60 min budget (only 4 evals) — leaving 71% of its compute budget unused!",
                "Unfused routing/quantization + lower WGMMA occupancy leave it 1.64× behind Neon on `cont_256_skew` (1.51 vs 2.48 TB/s).",
            ],
        },
    },
    "qwen4/decode_fp8_moe": {
        "neon": {
            "approach": "1,986-LOC persistent Hopper SM90 CUDA mega-kernel fusing routing, shared expert, and both FP8 routed GEMMs.",
            "built": [
                "Single-launch persistent mega-kernel (`v7`) using `mma.sync` PTX with dynamic work stealing: spare & early-finishing CTAs pull `sh_down_w` tiles hidden behind `w13` reads.",
                "Eliminates inter-stage global memory roundtrips and multi-kernel launch latency across T=1..24.",
            ],
            "strengths": [
                "Sweeps all 7/7 shapes (#1 at 28.14×, 47.1% SoL); crushes `decode_b1` at 31 µs (1.35× faster than Astra, 1.42× faster than DS41F).",
                "Saturates 2.91 TB/s HBM (67% of H200's 4.36 TB/s ceiling!) at `verify_b8_k2` — the highest HBM efficiency in the entire suite.",
            ],
            "bottlenecks": [
                "At `decode_b1` (7 µs HBM floor), fixed mega-kernel startup + synchronization still holds SoL to 24% (31 µs).",
                "Advantage narrows at largest batch `verify_b16_k3` (248 µs vs DS41F 249 µs) once weight streaming saturates HBM.",
            ],
        },
        "astra": {
            "approach": "522-LOC hybrid Triton + embedded CUDA grouping live routes by expert with PDL (`griddepcontrol`) overlap.",
            "built": [
                "Groups active routes by expert (`group_ids`/`grouped`) so each weight tile is reused across tokens hitting the same expert.",
                "Combines `cp.async`, `mma.sync` PTX, and Hopper Programmatic Dependent Launch (PDL) to overlap stage launches.",
            ],
            "strengths": [
                "Beats DS41F on tiny batches (`decode_b1` 41 µs vs 44 µs; `verify_b1_k2` 60 µs vs 63 µs) via PDL launch overlap.",
                "Reaches 2.60 TB/s (60% SoL) at `verify_b16_k2` in a quarter of Neon's code size.",
            ],
            "bottlenecks": [
                "Multi-kernel launch sequence (`project`/`route`/`quant`/`grouped`/`finish`) still trails Neon's persistent mega-kernel by 1.17–1.35× across small batches.",
                "Trails both Neon and DS41F at largest verify shapes (`verify_b16_k3`: 277 µs vs 248–249 µs).",
            ],
        },
        "ds41f": {
            "approach": "1,197-LOC custom CUDA C++ (`moe_kernels.cu`) with `mma.sync`, shared-staged coalesced loads, and CUDA Graph replay.",
            "built": [
                "Shared-staged coalesced FP8 decode kernels (`v3`) using `cp.async` and `mma.sync` PTX.",
                "Captures per-shape CUDA Graphs in `kernel.py` to amortize multi-kernel dispatch.",
            ],
            "strengths": [
                "Virtually ties Neon on largest shapes: `verify_b16_k3` 249 µs vs 248 µs (2.85 TB/s, 65% SoL) and `verify_b16_k2` 229 µs vs 223 µs (64% SoL).",
                "Used 44.2 min / 60 min (21 evals, 18 valid) — one of DS41F's most thoroughly iterated tasks.",
            ],
            "bottlenecks": [
                "Graph replay + separate routing/quant stages still lag Neon's persistent mega-kernel by 1.42× at `decode_b1` (44 µs vs 31 µs).",
                "Mid-batch shapes (`decode_b8`–`b16`) sit 18–21% behind Neon on HBM bandwidth.",
            ],
        },
    },
    "qwen4/decode_gdn_recurrent": {
        "neon": {
            "approach": "1,205-LOC native PyTorch C++/CUDA SM90 extension fusing GDN projections, conv1d, FP32 state recurrence, and gated RMSNorm.",
            "built": [
                "Split-compiled native C++/CUDA extension (`cuda_ops.py`) using `mma.sync` for QKVZ/output GEMVs and vectorized FP32 state streaming.",
                "Packs output, updated conv state, and updated 32×128×128 FP32 state in place without redundant HBM copies.",
            ],
            "strengths": [
                "Sweeps all 3/3 shapes (#1 at 15.64×, 46.5% SoL): 40 µs at `decode_b1` (1.50× faster than DS41F, 1.73× faster than Astra).",
                "Sustains 2.18 TB/s HBM (50% of H200 peak) at `decode_b16` (63 µs vs 81 µs DS41F, 93 µs Astra).",
            ],
            "bottlenecks": [
                "Still half of H200's 4.36 TB/s ceiling (1.81–2.18 TB/s) due to serial dependencies between input projections, conv1d, state update, and O-proj.",
                "Only 5 of 18 evals passed correctness during the 53 min run (high sensitivity to FP32 state rounding).",
            ],
        },
        "astra": {
            "approach": "337-LOC pure-Triton kernel packing updated conv and recurrent states directly at their final buffer offsets.",
            "built": [
                "Modular Triton kernels (`_prepare`, `_state`, `_norm`, `_mm`, `_correct`) with inline PTX BF16 rounding for strict numerical fidelity.",
                "Eliminates output concatenation copies by writing `Y`, `conv`, and `S` directly into final packed offsets.",
            ],
            "strengths": [
                "Best numerical precision on the task (worst FP64 mean error 0.68× vs Neon 1.64× and DS41F 1.57×).",
                "Compact 337-LOC pure Triton solution requiring zero custom CUDA compilation.",
            ],
            "bottlenecks": [
                "Slowest on all 3 shapes (9.80×, 29.7% SoL): 69 µs at `decode_b1` (1.05 TB/s) and 93 µs at `decode_b16` (1.48 TB/s).",
                "Multiple Triton kernel launches + lower register/HBM streaming efficiency on 32×128×128 FP32 state vs hand-tuned CUDA.",
            ],
        },
        "ds41f": {
            "approach": "684-LOC fused Hopper CUDA C++ (`kernels.cu`) with `wmma`/`cp.async` staging and direct packed-buffer writes.",
            "built": [
                "3 fused CUDA kernels (`__launch_bounds__(512, 2)` and `(1024, 1)`) streaming conv and FP32 state with `cp_async_16_cg`.",
                "Writes directly into `PACKED = 550,912` offsets (`Y_OFF`, `C_OFF`, `S_OFF`) to avoid post-kernel copies.",
            ],
            "strengths": [
                "Clear #2 across all 3 shapes (12.04×, 34.0% SoL), beating Astra by 1.15–1.17× via native CUDA fusion.",
                "Clean 6/8 valid evals with steady progression across quick and full checks.",
            ],
            "bottlenecks": [
                "Exited early after just 27.5 min / 60 min (8 evals), never optimizing GEMV/state overlap further.",
                "Trails Neon by 1.29–1.50× (1.21–1.69 TB/s vs Neon's 1.81–2.18 TB/s).",
            ],
        },
    },
    "deepseek/prefill_sparse_mla": {
        "neon": {
            "approach": "1,541-LOC Hopper SM90a WGMMA CUDA C++ engine (`v7`) with unique-row KV deduplication and PDL overlap.",
            "built": [
                "Marks and deduplicates unique touched physical KV rows (`mark_touched_kernel` + `dequant_touched_kernel`) before attention, avoiding repeated FP4/FP8 unpacking across queries sharing pages.",
                "Runs pure-BF16 `cp.async` Hopper WGMMA attention with PDL launch overlap and an on-the-fly fallback path.",
            ],
            "strengths": [
                "Sweeps all 5/5 shapes (#1 at 79.64×, 37.2% SoL), beating Astra by 1.06–1.09× on every context from 8K to 114K.",
                "Sustains 296–311 TFLOP/s BF16 Tensor Core throughput (38–40% SoL) consistently even at 114K context.",
            ],
            "bottlenecks": [
                "Dips to 31% SoL on shorter `prefill_512_c1_64k` (240 TF) where touched-row mark/dequant setup amortizes over fewer queries.",
                "Still ~2.5× below H200's 777.7 TF BF16 ceiling due to indirect page-table gathers and online FP32 softmax/inv-RoPE work.",
            ],
        },
        "astra": {
            "approach": "303-LOC compact CUDA + Triton hybrid unpacking KV rows in physical page order with WGMMA and PDL.",
            "built": [
                "Unpacks compressed FP8/FP4 pages in physical page order to maximize HBM coalescing before WGMMA attention.",
                "Uses `griddepcontrol` PDL barriers to overlap unpack with Hopper WGMMA compute.",
            ],
            "strengths": [
                "Solid #2 across all 5 shapes (73.42×, 34.6% SoL; 275–286 TF at Q=2048) in only 303 LOC.",
                "Stays within 6–9% of Neon across all context lengths (8K–114K) with flat latency scaling.",
            ],
            "bottlenecks": [
                "Slightly lower WGMMA tensor-core utilization than Neon (275–286 TF vs 296–311 TF) on 2048-token chunks.",
                "Small-chunk `prefill_512_c1_64k` drops to 28% SoL (0.194 ms vs Neon 0.179 ms).",
            ],
        },
        "ds41f": {
            "approach": "912-LOC custom Hopper WGMMA CUDA C++ (`mla_attn.cu`, 4 warpgroups per CTA) + persistent dequant-table cache.",
            "built": [
                "One 512-thread CTA (4 warpgroups) per query row: each warpgroup owns 128 output dims (PV) and 16 key columns (QK).",
                "Fast CUDA dequantizers for native FP8 (E4M3 + UE8M0/32) and FP4 (packed E2M1 + E4M3/16) cache rows.",
            ],
            "strengths": [
                "Reaches 32.4% SoL (258–265 TF) immediately on its very first working CUDA implementation.",
                "Zero correctness failures across every evaluation attempted (4/4 ok).",
            ],
            "bottlenecks": [
                "Stopped after just 30.5 min / 60 min and only 4 total evals (1 optimization step after baseline!), never tuning occupancy or deduplication.",
                "Trails Neon by 12–18% across all 5 shapes (0.65–0.67 ms vs 0.55–0.58 ms at Q=2048).",
            ],
        },
    },
    "deepseek/prefill_fp4_indexer": {
        "neon": {
            "approach": "1,702-LOC Hopper SM90a 2-warpgroup FP8 WGMMA CUDA C++ kernel with warp-shuffle bitonic top-k and split-KV.",
            "built": [
                "Unpacks FP4 keys to FP8 for 2-warpgroup Hopper WGMMA scoring with `cp.async` pipelining.",
                "Pairs split-KV scoring with custom warp-shuffle bitonic top-k and CED block pre-unpack.",
            ],
            "strengths": [
                "Solid 208 TFLOP/s on dense `prefill_2048_c2_64k` (17% SoL) with tight FP64 precision.",
                "Pure CUDA C++ implementation with zero Triton compile latency.",
            ],
            "bottlenecks": [
                "3rd place overall (35.77×, 12.0% SoL): trails Astra by 1.69–1.77× on CED shapes (`2.41 ms` vs `1.27–1.33 ms`, only 9% SoL) and 1.59× on `source_64k` (`6.81 ms` vs `4.29 ms`).",
                "High bitonic top-k + CED block pre-unpack overhead underutilizes Tensor Cores (114–159 TF on CED/source); hit 60 min timeout after only 9 evals.",
            ],
        },
        "astra": {
            "approach": "545-LOC Triton + embedded CUDA striped physical-key scorer (`stripe`/`score8`/`dense2`) keeping only local winners in flight.",
            "built": [
                "Scores keys in physical-page stripes (`stripe`/`score8`/`dense2` with WGMMA + `mma.sync`), discarding losing keys immediately instead of materializing full score rows.",
                "Specializes CED candidate mapping (`_map`) cleanly without expensive redundant pre-unpack passes.",
            ],
            "strengths": [
                "Dominates all 5/5 shapes (#1 at 57.82×, 19.4% SoL): 1.77× faster than runner-up on `prefill_2048_ced_64k` (1.27 ms vs 2.24 ms) and 1.69× faster at 128K CED!",
                "Reaches 298 TFLOP/s (24% SoL) on `prefill_2048_c2_64k` — 1.43× higher Tensor Core throughput than Neon.",
            ],
            "bottlenecks": [
                "Still 17–24% of H200's compute ceiling across all 5 shapes because ReLU + 32-head weighted sum + exact top-k selection throttle raw MMA issue rate.",
                "Margin narrows to 1.02× on `prefill_2048_source_64k` (4.29 ms vs DS41F 4.36 ms).",
            ],
        },
        "ds41f": {
            "approach": "975-LOC custom CUDA C++ (`k2kernels.cu`) with fused streaming top-k, `mma.sync`, and split-KV merge.",
            "built": [
                "Dedicated CUDA kernels for prologue RoPE/FP4 quant, key unpack (`k2_unpack_kernel`), dense scoring (`k2_dense_kernel`), split merge, and CED (`k2_ced_kernel` + `k2_block_select_kernel`).",
                "Iterated 14 evals (42.3 min) climbing steadily from 15.7× → 41.75×.",
            ],
            "strengths": [
                "Strong #2 overall (41.75× vs Neon 35.77×), beating Neon on all 5/5 shapes and virtually tying Astra on `prefill_2048_source_64k` (4.36 ms vs 4.29 ms, 248 vs 252 TF!).",
                "Clean 1.18× advantage over Neon on `prefill_2048_c2_64k` (2.24 ms vs 2.60 ms).",
            ],
            "bottlenecks": [
                "Trails Astra by 1.69–1.77× on CED shapes (`2.24 ms` vs `1.27–1.33 ms`, only 10% SoL / 122 TF) due to `k2_ced_kernel` gathering overhead.",
                "Exited at 42.3 min / 60 min without upgrading `mma.sync` to Hopper WGMMA.",
            ],
        },
    },
    "deepseek/decode_sparse_mla": {
        "neon": {
            "approach": "1,212-LOC Hopper SM90a WGMMA Stream-K Sparse MLA CUDA C++ kernel (`sparse_mla_sm90.cu`).",
            "built": [
                "Stream-K Hopper WGMMA kernel distributing 64-head × 512-dim sparse MLA tiles across all 132 SMs with PDL overlap.",
                "Reuses persistent workspace buffers (`_WS_CACHE`) for zero-allocation split reduction.",
            ],
            "strengths": [
                "Clear #2 overall (35.62×, 8.4% SoL), crushing DS41F by 1.6–1.9× on multi-user verify (`verify_b32`: 115 µs / 141 TF vs DS41F 221 µs / 73 TF).",
                "Virtually matches Astra at batch-32 verify (`verify_b32_c2_100k`: 115 µs vs 114 µs, 18% SoL).",
            ],
            "bottlenecks": [
                "Loses tiny-batch `verify_b1_c1_32k` by 1.59× (49 µs vs Astra 30 µs) and `decode_b16_q1` by 1.21× (50 µs vs 42 µs) due to higher Stream-K setup/reduction latency.",
                "Hit 60 min timeout (14 evals); single-user decode stays at 1–3% SoL because floor is only 0.7–1.6 µs.",
            ],
        },
        "astra": {
            "approach": "454-LOC hybrid CUDA + Triton kernel (`attend`/`merge`/`mark`/`unpack`) operating directly on native strided cache pages with PDL.",
            "built": [
                "Dedicated CUDA WGMMA `attend` + `merge` kernels overlapped with page `mark`/`unpack` via `griddepcontrol` PDL barriers.",
                "Eliminates excess synchronization overhead at small batch sizes (B=1..16).",
            ],
            "strengths": [
                "Sweeps all 5/5 shapes (#1 at 40.22×, 9.8% SoL): 30 µs at `verify_b1_c1_32k` (1.59× faster than Neon, 1.55× faster than DS41F).",
                "Sustains highest Tensor Core throughput on `verify_b32_c1_100k` (144 TF, 19% SoL) in just 454 LOC (finished in 4.9 min!).",
            ],
            "bottlenecks": [
                "Tiny-batch shapes (`verify_b1`, `decode_b16_q1`) still sit at 2–4% SoL because 1–2 µs hardware floors are dwarfed by GPU launch + wave-tail latency.",
                "Margin over Neon shrinks to 1–3% at batch 32 (`verify_b32`: 112–114 µs vs 115 µs).",
            ],
        },
        "ds41f": {
            "approach": "746-LOC pure-Triton Hopper WGMMA kernel (`triton_impl.py`) with fused Q-RoPE, on-the-fly FP8/FP4 dequant, and split-KV.",
            "built": [
                "Fuses Q-RoPE, on-the-fly FP8/FP4 cache dequant, online FP32 softmax + sink, FP32 PV accumulation, and inverse RoPE in Triton.",
                "Uses FP16 operands for Q/K/V/P (exact for dequantized FP4/FP8 values) with split-KV + combine kernels.",
            ],
            "strengths": [
                "Cleanest pure-Triton implementation with zero custom CUDA C++; slightly edges Neon on `verify_b1_c1_32k` (47 µs vs 49 µs).",
                "10/10 valid evals with exact 1.00× FP64 mean error ratio.",
            ],
            "bottlenecks": [
                "Trails Astra & Neon by ~1.9× on batch-32 verify (`221–222 µs` / 73 TF vs `112–115 µs` / 141–144 TF) because Triton's on-the-fly dequant + split-KV stalls WGMMA pipelines.",
                "Exited early at 31.4 min / 60 min without moving hot WGMMA loops to CUDA C++.",
            ],
        },
    },
    "deepseek/decode_mxfp4_moe": {
        "neon": {
            "approach": "1,141-LOC Hopper SM90a FP8 WGMMA CUDA C++ kernel (`v7`) with 4-op FP4→FP8 unpack, 3-stage `cp.async`, and hoisted E8M0 scales.",
            "built": [
                "Unpacks packed MXFP4 weights into FP8 WGMMA operands in 4 bitwise ops, hoisting 32-bit E8M0 scale loads ahead of `cp.async.wait<0>`.",
                "Uses 3-stage SMEM pipeline with max shared-memory carveout and a fused prologue kernel.",
            ],
            "strengths": [
                "Overall #1 (715.89×, 33.8% SoL) winning 4/8 shapes across mid-batch EP4 & ETP4 (`decode_b1_t24`, `b8_t192`, `b32_t768`, `etp_b8_t192`).",
                "Peaks at 2.23 TB/s HBM (51% SoL) on `decode_b8_t192` — beating Astra by 1.07× and DS41F by 1.48×.",
            ],
            "bottlenecks": [
                "Loses ultra-tiny `etp_c1_t6` by 1.23× to Astra (158 µs vs 129 µs) where WGMMA prologue/tile setup exceeds weight-load work.",
                "Slightly edged out by DS41F on largest batch `decode_b64_t1536` (1.54 ms vs 1.48 ms, 102 vs 106 TF).",
            ],
        },
        "astra": {
            "approach": "263-LOC surgical Triton + embedded CUDA `mma.sync` grouped kernel operating directly on native packed MXFP4 quartets.",
            "built": [
                "Interleaves 4-byte MXFP4 quartets inside each MX group for warp-level `mma.sync` unpack (`grouped`), paired with minimal Triton booking/quant/SwiGLU/sum.",
                "Smallest solution in the entire benchmark suite (263 LOC total).",
            ],
            "strengths": [
                "Wins all 3 smallest shapes (`etp_c1_t6` 129 µs — **1.23× faster** than Neon!; `decode_c1_t6` 143 µs; `etp_b1_t24` 306 µs) via near-zero launch/setup latency.",
                "Remarkable precision (worst FP64 mean err 0.00×, max err 0.04×) and close #2 overall (709.5× vs 715.9×) in 9.4 min.",
            ],
            "bottlenecks": [
                "Degrades sharply at large batch `decode_b64_t1536` (2.17 ms / 19% SoL / 72 TF vs DS41F 1.48 ms & Neon 1.54 ms — 1.46× slower) where `mma.sync` falls behind WGMMA/split-K.",
                "Trails Neon on mid-batch EP4 (`decode_b8_t192`: 0.781 ms vs 0.728 ms).",
            ],
        },
        "ds41f": {
            "approach": "1,059-LOC custom CUDA C++ (`moe_cuda.cu`) using BF16 `mma.sync.m16n8k16` with fused GEMM1+SwiGLU+MXFP8 requant and split-K.",
            "built": [
                "Fuses GEMM1 + SwiGLU + block-32 MXFP8 re-quantization and GEMM2 + coalesced FP32 weighted combine in pure CUDA `mma.sync`.",
                "Adds split-K parallelization to keep all 132 SMs busy on large batches.",
            ],
            "strengths": [
                "Wins largest shape `decode_b64_t1536` outright (1.48 ms, 106 TF, 1.25 TB/s, 29% SoL) — beating Neon by 1.04× and Astra by 1.46×!",
                "Competitive at `decode_b32_t768` (1.23 ms vs Neon 1.20 ms) with lowest `max_abs_vs_ref` (0.26 vs 1.69).",
            ],
            "bottlenecks": [
                "3rd overall (581.1×, 26.6% SoL): trails by 1.38–1.55× on small/mid batches (`etp_c1_t6` 200 µs vs 129 µs; `decode_b8_t192` 1.08 ms vs 0.73 ms).",
                "Unpacking MXFP4 to BF16 `mma.sync` instead of FP8 WGMMA caps small/mid-batch bandwidth (0.80–1.51 TB/s); stopped early at 38.1 min / 60 min (8 evals).",
            ],
        },
    },
    "deepseektp4/full_decoder_layer": {
        "neon": {
            "approach": "12,170-LOC pure SM90a CUDA C++ single-dispatch engine (`cuda_ops.cu` + 6 `.cuh` modules) with custom NVLink P2P AllReduce & persistent arena.",
            "built": [
                "Dedicated CUDA modules for every stage (`fp8_gemm.cuh`, `hc_norm.cuh`, `indexer.cuh`, `sparse_mla.cuh`, `moe_fp4.cuh`, `wgmma_ops.cuh`) dispatched via one C++ ABI call.",
                "Custom 4-GPU NVLink P2P one-shot/two-shot AllReduce fused with HC expand (`p2p_ar_hc_expand_m1_kernel`) and specialized `m=1` GEMVs.",
            ],
            "strengths": [
                "Wins BOTH prefill shapes (`prefill_512_dense_16k` 1.40 ms, 1.07× faster; `prefill_2048_ced_100k` 3.14 ms / 239 TF, 1.04× faster) via raw Hopper WGMMA throughput.",
                "Sustained 76-eval optimization climb over 4.4 h from 1.0× → 146.13× with zero NCCL dependency on decode.",
            ],
            "bottlenecks": [
                "Loses all 4 decode/verify shapes to Astra (`decode_b1_32k` 251 µs vs 169 µs — **1.49× slower**; `decode_b64_100k` 853 µs vs 728 µs).",
                "Single-dispatch host C++ launches + custom P2P rings still pay higher per-step latency than Astra's CUDA-graphed NVSwitch hardware multicast (`multimem_all_reduce_`).",
            ],
        },
        "astra": {
            "approach": "1,681-LOC Triton + CUDA (`layer_ops.cu`) engine capturing the ENTIRE 4-GPU layer — including NVSwitch hardware multicast — inside `torch.cuda.CUDAGraph`.",
            "built": [
                "Uses Hopper symmetric-memory NVSwitch hardware multicast (`torch.ops.symm_mem.multimem_all_reduce_`) directly inside a single CUDA Graph replay.",
                "Pairs 3-pass CUDA radix top-k (`layer_ops.cu`, deterministic across ranks) and custom `mma.sync` MoE/dense kernels with Triton MLA/HC/quant stages.",
            ],
            "strengths": [
                "Dominant #1 overall (171.16×, 23.2% SoL) sweeping all 4 decode/verify shapes: `decode_b1_32k` **169 µs** (**1.49× faster** than Neon!), `decode_b8_64k` 315 µs (1.20×), `decode_b64_100k` 728 µs (1.77 TB/s, 41% SoL).",
                "1.17× faster than Neon and 1.18× faster than DS41F overall in 7× fewer lines of code (1,681 vs 12,170 LOC).",
            ],
            "bottlenecks": [
                "Trails Neon by 4–7% on large prefill (`prefill_512`: 1.50 ms vs 1.40 ms; `prefill_2048`: 3.25 ms vs 3.14 ms) where Triton/mma.sync GEMM compute trails Neon's WGMMA.",
                "Still 12% SoL at `decode_b1_32k` (169 µs vs 20 µs optimistic floor) due to skewed EP4 expert stragglers across the 4 GPUs.",
            ],
        },
        "ds41f": {
            "approach": "3,145-LOC Triton + CUDA (`ops.py` + `cuda_ext.cu`) capturing 3 CUDA Graph segments (`g1`, `g2`, `g3`) stitched around NCCL `dist.all_reduce`.",
            "built": [
                "Captures pre-AR, mid-layer, and post-AR compute into 3 separate CUDA Graphs to minimize Triton dispatch overhead.",
                "Uses custom CUDA `topk_cols_kernel`, `map_cols_kernel`, and `route_prep_kernel` alongside Triton FP8/FP4 GEMMs and MLA.",
            ],
            "strengths": [
                "Remarkably close to Neon (144.50× vs 146.13× — within 1.1%!), even beating Neon on `decode_b8_64k` (379 µs vs 409 µs, 1.08× faster!).",
                "Achieved 144.5× in just 133.6 min / 180 min and only 13 evals (vs Neon's 266 min / 76 evals).",
            ],
            "bottlenecks": [
                "Breaking CUDA Graph capture twice to call standard NCCL `dist.all_reduce` caps `decode_b1_32k` at 258 µs (1.53× behind Astra's graphed NVSwitch multicast).",
                "Stopped 46 min early (26% budget unused) without switching NCCL AllReduce to NVLink symmetric-memory multicast.",
            ],
        },
    },
}


# The benchmarks -----------------------------------------------------------------------

NEON_DEC12 = "benchmarks/_runs/20261211-2008"
NEON_DEC13 = "benchmarks/_runs/20261213-1140"
DS41F_RUN = "benchmarks/_runs/20261217-1519-ds41f-dsh"
ASTRA_RUN = "benchmarks/astra6p3/astra_runs"
ASTRA = f"{SUITE}/solutions/gpt-6p3-astra"
DS41F = f"{SUITE}/solutions/deepseek-v4.1-flash-1214"
OLD_EVAL = ("GPT-6.3 Astra's run used an earlier copy of the evaluator, which does not wait for the GPU to go idle "
            "before each timed run. That can hide part of the launch time and make short kernels look faster; "
            "the size of the effect was not measured.")
STANDALONE_EVAL = ("GPT-6.3 Astra's run used its own standalone evaluator, with the same inputs, shapes, reference code "
                   "and operation counts as the suite.")
DS41F_NOTE = ("DeepSeek V4.1 Flash 1214 ran through DeepSeek Harness (@deepseek-ai/dsh) on an isolated Modal H200 "
              "using the exact same evaluator timing harness (eval_h200.py) as Neon.")


def single(fam, n, slug, notes=(OLD_EVAL, DS41F_NOTE), neon_file="final_full.json", **kw):
    return dict(
        id=f"{fam}/{slug}",
        results={
            "neon": f"{NEON_DEC12}/{fam}/{n:02d}_{fam}__{slug}/results/{neon_file}",
            "astra": f"{ASTRA}/{fam}/{slug}/full.json",
            "ds41f": f"{DS41F}/{fam}/{slug}/full.json",
        },
        run_dirs={
            "neon": f"{NEON_DEC12}/{fam}/{n:02d}_{fam}__{slug}",
            "ds41f": f"{DS41F_RUN}/{fam}/{n:02d}_{fam}__{slug}",
            "astra": f"{ASTRA_RUN}/{fam}/{slug}",
        },
        budgets={"neon": 3600, "ds41f": 3600},
        notes=list(notes),
        **kw,
    )


BENCHMARKS = [
    single("qwen4", 1, "prefill_qsa_attention", model="qwen4", phase="Prefill", gpus="1× H200",
           title="Sparse attention", notes=(STANDALONE_EVAL, DS41F_NOTE),
           blurb="Block-sparse attention for prompt processing: each new token attends to its top 512 blocks of earlier tokens.",
           label=label_qsa),
    single("qwen4", 2, "prefill_fp8_moe", model="qwen4", phase="Prefill", gpus="1× H200",
           title="FP8 mixture of experts",
           blurb="The expert layer for prompt processing: 256 FP8 experts, 8 chosen per token, plus a shared expert.",
           label=label_prefill_moe),
    single("qwen4", 3, "decode_fp8_moe", model="qwen4", phase="Decode", gpus="1× H200",
           title="FP8 mixture of experts",
           blurb="The same expert layer while generating: only 1 to 64 rows per step, so it is bound by memory bandwidth.",
           label=label_decode_moe),
    single("qwen4", 4, "decode_gdn_recurrent", model="qwen4", phase="Decode", gpus="1× H200",
           title="Gated DeltaNet layer",
           blurb="The linear-attention layer while generating: updates a 32×128×128 FP32 state per sequence each step.",
           label=label_gdn),
    single("deepseek", 1, "prefill_sparse_mla", model="deepseek", phase="Prefill", gpus="1 of 4× H200",
           title="Sparse MLA attention",
           blurb="Multi-head latent attention for prompt processing, read straight from FP8 and FP4 compressed KV pages.",
           label=label_mla_prefill),
    single("deepseek", 2, "prefill_fp4_indexer", model="deepseek", phase="Prefill", gpus="1 of 4× H200",
           title="FP4 lightning indexer",
           blurb="Scores every earlier token in FP4 and keeps the top-k for sparse attention, at 64K to 128K context.",
           label=label_indexer),
    single("deepseek", 3, "decode_sparse_mla", model="deepseek", phase="Decode", gpus="1 of 4× H200",
           title="Sparse MLA attention",
           blurb="Latent attention while generating and verifying draft tokens, at 32K to 100K context.",
           label=label_mla_decode),
    single("deepseek", 4, "decode_mxfp4_moe", model="deepseek", phase="Decode", gpus="1 of 4× H200",
           title="MXFP4 mixture of experts", neon_file="latest.json",
           notes=(OLD_EVAL, DS41F_NOTE,
                  "Neon's result is its last full run (Dec 12, 08:06 UTC), of the code published as its solution. "
                  "An earlier full run of a different version (07:59 UTC) scored 680.5×."),
           blurb="The routed expert layer while generating: MXFP4 weights and MXFP8 activations, 384 experts split across 4 GPUs by expert (EP4) or within each expert (ETP4).",
           label=label_mxfp4),
    dict(
        id="deepseektp4/full_decoder_layer", model="deepseek", phase="Prefill and decode", gpus="4× H200",
        title="Full decoder layer",
        blurb="A complete DeepSeek V4.1 Flash layer running on four GPUs: indexer and sparse attention split by heads (TP4), "
              "384 MXFP4 experts split by expert (EP4), a sharded shared expert, and the all-reduces between them.",
        label=label_layer,
        results={
            "neon": f"{NEON_DEC13}/deepseektp4/01_deepseektp4__full_decoder_layer/results/final_full.json",
            "astra": f"{ASTRA}/deepseektp4/full_decoder_layer/full.json",
            "ds41f": f"{DS41F}/deepseektp4/full_decoder_layer/full.json",
        },
        run_dirs={
            "neon": f"{NEON_DEC13}/deepseektp4/01_deepseektp4__full_decoder_layer",
            "ds41f": f"{DS41F_RUN}/deepseektp4/01_deepseektp4__full_decoder_layer",
            "astra": f"{ASTRA_RUN}/deepseektp4/full_decoder_layer",
        },
        budgets={"neon": 16200, "ds41f": 10800},
        repeats={"astra": f"{ASTRA}/deepseektp4/full_decoder_layer/repeats.json"},
        rerun={"astra": ".gemini/antigravity-cli/brain/5cfb48ea-4b5d-4d69-b1e6-53562befc84b/scratch/verify_astra_full_decoder/latest.json"},
        notes=[
            "All three runs used the same timing code, unchanged since December 12.",
            DS41F_NOTE,
            "The speed-of-light model assumes each GPU holds the average number of routed experts. Real routing is uneven "
            "and the slowest GPU sets each run's time, so at small batch sizes the floor is optimistic.",
        ],
    ),
]

MODELS = {
    "qwen4": {"name": "Qwen4 35B-A3B", "detail": "FP8"},
    "deepseek": {"name": "DeepSeek V4.1 Flash", "detail": "MXFP4 experts · FP8 attention"},
}


# Helpers ------------------------------------------------------------------------------

def load_module(path: Path, name: str):
    dirs = [str(path.parent), str(path.parent.parent)]
    for m in ("inputs", "reference", "v41fmt", "k2fmt"):
        sys.modules.pop(m, None)
    sys.path[:0] = dirs
    try:
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        del sys.path[: len(dirs)]
    return mod


def hardware_model(opmodel, args) -> tuple[float, str, dict]:
    """Compute exact speed-of-light floor (ms), limiting bound, and full roofline anatomy."""
    mb = opmodel.min_bytes(**args)
    fl = opmodel.flops(**args)
    read_b = float(mb.get("read", 0))
    write_b = float(mb.get("write", 0))
    total_b = read_b + write_b
    bf16_f = float(fl.get("tc_bf16", 0))
    fp8_f = float(fl.get("tc_fp8", 0))
    fp32_f = float(fl.get("fp32", 0))
    tc_f = bf16_f + fp8_f
    total_f = tc_f + fp32_f

    mem_s = total_b / (H200["hbm_tbs"] * 1e12)
    comp_s = (
        bf16_f / (H200["bf16_tflops"] * 1e12)
        + fp8_f / (H200["fp8_tflops"] * 1e12)
        + fp32_f / (H200["fp32_tflops"] * 1e12)
    )
    cb, co = float(mb.get("comm_bytes", 0)), int(mb.get("comm_ops", 0))
    comm_s = (cb / (H200["nvlink_tbs"] * 1e12) + co * H200["nvlink_lat_us"] * 1e-6) if (cb > 0 or co > 0) else 0.0
    t = max(mem_s, comp_s, comm_s)
    bound = "memory" if t == mem_s else "compute" if t == comp_s else "interconnect"

    tc_comp_s = bf16_f / (H200["bf16_tflops"] * 1e12) + fp8_f / (H200["fp8_tflops"] * 1e12)
    eff_tc_peak = (tc_f / (tc_comp_s * 1e12)) if tc_comp_s > 0 else 0.0
    eff_all_peak = (total_f / (comp_s * 1e12)) if comp_s > 0 else 0.0
    ai = (total_f / total_b) if total_b > 0 else 0.0
    tc_ai = (tc_f / total_b) if total_b > 0 else 0.0
    ridge_ai = (eff_all_peak / H200["hbm_tbs"]) if eff_all_peak > 0 else 0.0

    hw = {
        "read_mb": round(read_b / 1e6, 3),
        "write_mb": round(write_b / 1e6, 3),
        "total_mb": round(total_b / 1e6, 3),
        "comm_mb": round(cb / 1e6, 3),
        "comm_ops": co,
        "tc_bf16_gflop": round(bf16_f / 1e9, 3),
        "tc_fp8_gflop": round(fp8_f / 1e9, 3),
        "fp32_gflop": round(fp32_f / 1e9, 3),
        "tc_gflop": round(tc_f / 1e9, 3),
        "total_gflop": round(total_f / 1e9, 3),
        "arith_intensity": round(ai, 2),
        "tc_arith_intensity": round(tc_ai, 2),
        "ridge_ai": round(ridge_ai, 1),
        "eff_tc_peak_tflops": round(eff_tc_peak, 1),
        "eff_all_peak_tflops": round(eff_all_peak, 1),
        "mem_floor_ms": round(mem_s * 1e3, 5),
        "comp_floor_ms": round(comp_s * 1e3, 5),
        "comm_floor_ms": round(comm_s * 1e3, 5),
    }
    return t * 1e3, bound, hw


def wgeo(pairs):
    w = sum(wt for _, wt in pairs)
    return math.exp(sum(wt * math.log(v) for v, wt in pairs) / w)


def lead(ms: dict[str, float]):
    order = sorted(ms, key=ms.get)
    best, nxt = ms[order[0]], ms[order[1]]
    return (None, 1.0) if best == nxt else (order[0], nxt / best)


def date_of(ts: str | None) -> str | None:
    return ts[:10] if ts else None


def parse_toml(text: str) -> dict:
    try:
        import tomllib
        return tomllib.loads(text)
    except ImportError:
        pass
    data: dict = {}
    cur = data
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            cur = data.setdefault(sec, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            try:
                cur[k] = json.loads(v)
            except Exception:
                try:
                    cur[k] = ast.literal_eval(v)
                except Exception:
                    cur[k] = v.strip('"')
    return data


def _clean_md_inline(text: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def inspect_solution_stack(root: Path, task_id: str, agent_id: str, run_dir_rel: str | None) -> dict:
    """Extract verified file list, LOC, and GPU tech primitives from each solution's actual code."""
    sfolder = AGENT_SOLUTION_DIR.get(agent_id)
    sol_dir = (root / SUITE / "solutions" / sfolder / task_id) if sfolder else None
    if (not sol_dir or not sol_dir.exists()) and run_dir_rel:
        ws = root / run_dir_rel / "workspace"
        if ws.exists():
            sol_dir = ws
    if not sol_dir or not sol_dir.exists():
        return {"loc": 0, "files": [], "stack": []}

    ignore = {"inputs.py", "reference.py", "shapes.py", "opmodel.py", "v41fmt.py", "k2fmt.py", "routing.py"}
    files = sorted(
        p for p in sol_dir.iterdir()
        if p.is_file() and p.suffix in (".py", ".cu", ".cuh") and p.name not in ignore and not p.name.startswith(".")
    )
    text = "\n".join(f.read_text(errors="ignore") for f in files)
    low = text.lower()
    stack: list[str] = []
    if any(f.suffix in (".cu", ".cuh") for f in files) or "__global__" in text:
        stack.append("CUDA C++")
    if "@triton.jit" in text:
        stack.append("Triton")
    if "wgmma" in low:
        stack.append("WGMMA")
    if "mma.sync" in low:
        stack.append("mma.sync PTX")
    if "cp.async.bulk" in low or "make_tensor_descriptor" in low or "tensordescriptor" in low or "cutensormap" in low:
        stack.append("TMA")
    elif "cp.async" in low:
        stack.append("cp.async")
    if "griddepcontrol" in low:
        stack.append("PDL")
    if "cudagraph" in low or "cuda_graph" in low:
        stack.append("CUDA Graphs")
    if "multimem_all_reduce" in low:
        stack.append("NVSwitch Multicast")
    elif "p2p_allreduce" in low or "p2p_ar_" in low:
        stack.append("Custom NVLink P2P")
    elif "dist.all_reduce" in low:
        stack.append("NCCL AllReduce")
    if "persistent" in low and ("mega" in low or "arena" in low or "work" in low):
        stack.append("Persistent")
    if any(k in low for k in ("split_k", "splitk", "split_kv", "stream_k", "streamk")):
        stack.append("Split-K/KV")

    return {
        "loc": sum(len(f.read_text(errors="ignore").splitlines()) for f in files),
        "files": [f.name for f in files],
        "stack": stack,
    }


def load_run_meta(root: Path, task_id: str, agent_id: str, run_dir_rel: str | None, budget_s: int | None) -> dict | None:
    """Extract verified wall-clock duration, budget, eval count, and score trajectory from saved logs."""
    if not run_dir_rel:
        return None
    rdir = root / run_dir_rel
    if not rdir.exists():
        return None

    if agent_id == "astra":
        dj = rdir / "done.json"
        if not dj.exists():
            return None
        d = json.loads(dj.read_text())
        att_dir = rdir / "attempts"
        attempts = len([x for x in (att_dir if att_dir.exists() else rdir).iterdir() if x.is_dir()])
        return {
            "elapsed_s": round(float(d["elapsed"]), 1) if d.get("elapsed") is not None else None,
            "budget_s": None,
            "evals": attempts if attempts > 0 else None,
            "ok_evals": None,
            "timed_out": False,
            "stopped_early_pct": None,
            "trajectory": [],
        }

    # Neon & DS41F: read parent status.json / summary.jsonl + task results/history.jsonl
    elapsed_s = None
    timed_out = None
    parent = rdir.parent
    for fname in ("status.json", "summary.jsonl"):
        p = parent / fname
        if not p.exists():
            continue
        if fname.endswith(".json"):
            st = json.loads(p.read_text())
            for item in st.get("completed", []):
                if isinstance(item, dict) and item.get("task") == task_id:
                    elapsed_s = item.get("elapsed_s")
                    timed_out = item.get("timed_out")
        else:
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("task") == task_id:
                    if elapsed_s is None and d.get("elapsed_s") is not None:
                        elapsed_s = d.get("elapsed_s")
                    if timed_out is None and d.get("timed_out") is not None:
                        timed_out = d.get("timed_out")

    hist_p = rdir / "results/history.jsonl"
    evals = 0
    ok_evals = 0
    traj = []
    if hist_p.exists():
        for idx, line in enumerate(hist_p.read_text().splitlines(), 1):
            if not line.strip():
                continue
            evals += 1
            d = json.loads(line)
            sc = d.get("geomean_speedup")
            if d.get("ok") and sc is not None:
                ok_evals += 1
                traj.append({"i": idx, "mode": d.get("mode", "quick"), "score": round(float(sc), 3)})

    stopped_early_pct = None
    if elapsed_s is not None and budget_s and not timed_out:
        unused = max(0.0, 1.0 - float(elapsed_s) / float(budget_s))
        if unused >= 0.08:
            stopped_early_pct = round(100.0 * unused, 1)

    return {
        "elapsed_s": round(float(elapsed_s), 1) if elapsed_s is not None else None,
        "budget_s": budget_s,
        "evals": evals or None,
        "ok_evals": ok_evals or None,
        "timed_out": timed_out,
        "stopped_early_pct": stopped_early_pct,
        "trajectory": traj,
    }


def extract_spec(root: Path, task_id: str, present_agents: list[str], nearby_count: int) -> dict:
    task_dir = root / SUITE / "benchmarks" / task_id
    prompt_md = (task_dir / "PROMPT.md").read_text().strip()
    reference_py = (task_dir / "reference.py").read_text().strip()
    toml = parse_toml((task_dir / "task.toml").read_text())

    m_entry = re.search(r"^\s*-\s*\*\*Entry Point:\*\*\s*`([^`]+)`", prompt_md, re.M)
    if m_entry:
        entry = m_entry.group(1)
    else:
        m_sig = re.search(r"def\s+kernel_fn\([^)]*\)(?:\s*->\s*[^:\n]+)?", prompt_md)
        if not m_sig:
            m_sig = re.search(r"def\s+reference\([^)]*\)(?:\s*->\s*[^:\n]+)?", reference_py)
        entry = f"kernel.py:{m_sig.group(0)}" if m_sig else f"kernel.py:{toml.get('entry', 'kernel_fn')}"

    m_ov = re.search(r"##\s+(?:Problem Overview|Objective)\s*\n+(.+?)(?:\n\n|\n##|\Z)", prompt_md, re.S)
    overview = _clean_md_inline(m_ov.group(1)) if m_ov else ""

    m_why = re.search(r"\*\*Why this kernel matters:\*\*\s*(.+?)(?:\n\n|\n##|\Z)", prompt_md, re.S)
    if m_why:
        why = _clean_md_inline(m_why.group(1))
    else:
        m_hw = re.search(r"##\s+Hardware & Distributed Layout\s*\n+(.+?)(?:\n---|\n##|\Z)", prompt_md, re.S)
        why = _clean_md_inline(re.sub(r"^\s*-\s*", "", m_hw.group(1), flags=re.M)) if m_hw else ""

    tol_raw = toml.get("tolerance", {})
    tolerance = {
        k: tol_raw[k]
        for k in ("atol", "rtol", "mean_err_ratio", "max_err_ratio")
        if k in tol_raw
    }
    rules = toml.get("rules", {})
    precision = str(rules.get("precision", "")).strip()
    forbidden = rules.get("forbidden_patterns") or []
    cuda_graph_safe = any("synchronize" in str(p) or "item" in str(p) for p in forbidden)
    reps = toml.get("bench", {}).get("reps")

    preferred_order = ["PROMPT.md", "reference.py", "shapes.py", "opmodel.py", "inputs.py", "task.toml"]
    extra_files = sorted(
        p.name for p in task_dir.iterdir()
        if p.is_file() and p.name not in preferred_order and p.name != "kernel.py" and not p.name.startswith(".")
    )
    files = [
        {"name": fname, "url": f"{REPO_URL}/blob/main/h200/benchmarks/{task_id}/{fname}"}
        for fname in [f for f in preferred_order if (task_dir / f).is_file()] + extra_files
    ]

    solutions = {}
    for g in present_agents:
        sfolder = AGENT_SOLUTION_DIR.get(g)
        if not sfolder:
            continue
        sol_dir = root / SUITE / "solutions" / sfolder / task_id
        if sol_dir.is_dir():
            code_files = sorted(
                p.name for p in sol_dir.iterdir()
                if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".md") and not p.name.startswith(".")
            )
            solutions[g] = {
                "url": f"{REPO_URL}/tree/main/h200/solutions/{sfolder}/{task_id}",
                "files": [
                    {"name": fn, "url": f"{REPO_URL}/blob/main/h200/solutions/{sfolder}/{task_id}/{fn}"}
                    for fn in code_files
                ],
            }

    return {
        "entry": entry,
        "arch": str(toml.get("arch", "sm_90")),
        "overview": overview,
        "why": why,
        "precision": precision,
        "tolerance": tolerance,
        "reps": reps,
        "nearby_shapes": nearby_count,
        "cuda_graph_safe": cuda_graph_safe,
        "repo_url": f"{REPO_URL}/tree/main/h200/benchmarks/{task_id}",
        "files": files,
        "solutions": solutions,
        "prompt_md": prompt_md,
        "reference_py": reference_py,
    }


# Main ---------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HOME / "Work/Compilers")
    ap.add_argument("--home", type=Path, default=HOME, help="base for the re-run paths")
    ap.add_argument("--out", type=Path, default=APP_DATA)
    a = ap.parse_args()
    ids = [g["id"] for g in AGENTS]

    out_benchmarks = []
    for t in BENCHMARKS:
        fam, slug = t["id"].split("/")
        task_dir = a.root / SUITE / "benchmarks" / t["id"]
        shapes_mod = load_module(task_dir / "shapes.py", f"shapes_{fam}_{slug}")
        shapes = shapes_mod.SCORED
        nearby_count = len(getattr(shapes_mod, "NEARBY", []))
        opmodel = load_module(task_dir / "opmodel.py", f"opmodel_{fam}_{slug}")
        present = [g for g in ids if g in t["results"]]
        res = {g: json.loads((a.root / t["results"][g]).read_text()) for g in present}
        spec = extract_spec(a.root, t["id"], present, nearby_count)

        for g, r in res.items():
            assert r["ok"] and r["mode"] == "full" and r["task"] == t["id"], (g, t["id"])
            assert all(c["ok"] for c in r["checks"]), (g, t["id"])
            assert [c["name"] for c in r["checks"]] == [c["name"] for c in res[present[0]]["checks"]], (g, t["id"])
            assert [s["name"] for s in shapes] == [b["name"] for b in r["benchmarks"]], (g, t["id"])

        rows = []
        for i, sh in enumerate(shapes):
            fl, bound, hw = hardware_model(opmodel, sh["args"])
            per = {}
            for g in present:
                b = res[g]["benchmarks"][i]
                assert b["weight"] == sh["weight"], (g, t["id"], sh["name"])
                ms = b["candidate_ms"]
                # Always expose apples-to-apples HBM TB/s and TC TFLOP/s using the unified opmodel if omitted
                eff_hbm = b.get("achieved_hbm_tbs")
                if eff_hbm is None and hw["total_mb"] > 0:
                    eff_hbm = round((hw["total_mb"] * 1e6) / (ms * 1e-3) / 1e12, 3)
                eff_tf = b.get("achieved_tc_tflops")
                if eff_tf is None and hw["tc_gflop"] > 0:
                    eff_tf = round((hw["tc_gflop"] * 1e9) / (ms * 1e-3) / 1e12, 2)
                eff_all_tf = round((hw["total_gflop"] * 1e9) / (ms * 1e-3) / 1e12, 2) if hw["total_gflop"] > 0 else 0.0
                hbm_pct = round(100.0 * eff_hbm / H200["hbm_tbs"], 1) if eff_hbm is not None else 0.0
                tc_pct = round(100.0 * eff_tf / hw["eff_tc_peak_tflops"], 1) if (eff_tf is not None and hw["eff_tc_peak_tflops"] > 0) else 0.0
                per[g] = {
                    "ms": ms, "min_ms": b.get("candidate_min_ms"), "ref_ms": b["baseline_ms"],
                    "speedup": round(b["baseline_ms"] / ms, 3),
                    "sol": 100 * fl / ms,
                    "saved_floor_ms": b["floor_ms"], "saved_sol": b["sol_pct"],
                    "hbm_tbs": b.get("achieved_hbm_tbs"), "tflops": b.get("achieved_tc_tflops"),
                    "eff_hbm_tbs": eff_hbm, "hbm_pct": hbm_pct,
                    "eff_tflops": eff_tf, "eff_all_tflops": eff_all_tf, "tc_pct": tc_pct,
                }
            if "neon" in per:
                assert abs(round(fl, 4) - per["neon"]["saved_floor_ms"]) < 1e-4, (t["id"], sh["name"], fl)
            who, by = lead({g: per[g]["ms"] for g in present})
            rows.append({
                "name": sh["name"], "label": t["label"](sh["name"], sh["args"]), "weight": sh["weight"],
                "floor_ms": fl, "bound": bound, "hw": hw, "results": per, "fastest": who, "by": by,
            })

        def agent_summary(g):
            r = res[g]
            mean_ratios = [c["mean_err_ratio"] for c in r["checks"] if c.get("mean_err_ratio") is not None]
            max_ratios = [c["max_err_ratio"] for c in r["checks"] if c.get("max_err_ratio") is not None]
            max_abs = [c["max_abs_vs_ref"] for c in r["checks"] if c.get("max_abs_vs_ref") is not None]
            tol = spec["tolerance"]
            code_meta = inspect_solution_stack(a.root, t["id"], g, t.get("run_dirs", {}).get(g))
            run_meta = load_run_meta(a.root, t["id"], g, t.get("run_dirs", {}).get(g), t.get("budgets", {}).get(g))
            notes_g = AGENT_ANALYSIS.get(t["id"], {}).get(g, {})

            peak_hbm = max((x["results"][g]["eff_hbm_tbs"] or 0.0) for x in rows)
            peak_tf = max((x["results"][g]["eff_tflops"] or 0.0) for x in rows)
            peak_sol = max(x["results"][g]["sol"] for x in rows)

            # Best relative shape (min ratio of my_ms / fastest_other_ms) & worst lag shape
            best_row = min(rows, key=lambda x: x["results"][g]["ms"] / min(x["results"][o]["ms"] for o in present if o != g))
            best_other_ms = min(best_row["results"][o]["ms"] for o in present if o != g)
            worst_row = max(rows, key=lambda x: x["results"][g]["ms"] / min(x["results"][o]["ms"] for o in present))
            worst_lead_ms = min(worst_row["results"][o]["ms"] for o in present)

            return {
                "sol": wgeo([(x["results"][g]["sol"], x["weight"]) for x in rows]),
                "ms_geo": wgeo([(x["results"][g]["ms"], x["weight"]) for x in rows]),
                "score": r["geomean_speedup"],
                "wins": sum(x["fastest"] == g for x in rows),
                "checks_passed": sum(c["ok"] for c in r["checks"]),
                "measured": date_of(r.get("timestamp")),
                "source": t["results"][g],
                "floor_recomputed": any(abs(x["results"][g]["saved_floor_ms"] - round(x["floor_ms"], 4)) > 1e-4 for x in rows),
                "peak_hbm_tbs": round(peak_hbm, 2),
                "peak_hbm_pct": round(100.0 * peak_hbm / H200["hbm_tbs"], 1),
                "peak_tflops": round(peak_tf, 1),
                "peak_sol": round(peak_sol, 1),
                "precision": {
                    "worst_mean_ratio": round(max(mean_ratios), 2) if mean_ratios else None,
                    "worst_max_ratio": round(max(max_ratios), 2) if max_ratios else None,
                    "worst_max_abs": round(max(max_abs), 4) if max_abs else None,
                    "mean_limit": tol.get("mean_err_ratio"),
                    "max_limit": tol.get("max_err_ratio"),
                },
                "analysis": {
                    "loc": code_meta["loc"],
                    "files": code_meta["files"],
                    "stack": code_meta["stack"],
                    "run": run_meta,
                    "approach": notes_g.get("approach", ""),
                    "built": notes_g.get("built", []),
                    "strengths": notes_g.get("strengths", []),
                    "bottlenecks": notes_g.get("bottlenecks", []),
                    "best_shape": {
                        "name": best_row["name"],
                        "label": best_row["label"],
                        "ms": best_row["results"][g]["ms"],
                        "sol": round(best_row["results"][g]["sol"], 1),
                        "vs_other": round(best_other_ms / best_row["results"][g]["ms"], 2),
                    },
                    "weakest_shape": {
                        "name": worst_row["name"],
                        "label": worst_row["label"],
                        "ms": worst_row["results"][g]["ms"],
                        "sol": round(worst_row["results"][g]["sol"], 1),
                        "vs_leader": round(worst_row["results"][g]["ms"] / worst_lead_ms, 2),
                    },
                },
            }

        agents = {g: agent_summary(g) for g in present}
        who, by = lead({g: agents[g]["ms_geo"] for g in present})

        extra = {}
        for g, rel in t.get("repeats", {}).items():
            if g not in res:
                continue
            reps = json.loads((a.root / rel).read_text())
            scores = sorted([res[g]["geomean_speedup"]] + [r["geomean_speedup"] for r in reps])
            extra.setdefault(g, {})["repeats"] = {"runs": len(scores), "min": scores[0], "max": scores[-1], "source": rel}
        for g, rel in t.get("rerun", {}).items():
            if g not in res:
                continue
            rr = json.loads((a.home / rel).read_text())
            assert rr["ok"] and rr["mode"] == "full" and rr["task"] == t["id"] and all(c["ok"] for c in rr["checks"])
            diffs = [abs(b["candidate_ms"] / x["results"][g]["ms"] - 1) for b, x in zip(rr["benchmarks"], rows)]
            extra.setdefault(g, {})["rerun"] = {
                "date": date_of(rr["timestamp"]), "score": rr["geomean_speedup"],
                "max_latency_diff_pct": 100 * max(diffs),
                "ms_geo": wgeo([(b["candidate_ms"], x["weight"]) for b, x in zip(rr["benchmarks"], rows)]),
                "ms": [b["candidate_ms"] for b in rr["benchmarks"]],
            }
        for g, e in extra.items():
            agents[g].update(e)

        # Dominant bottleneck summary for overview badges
        bounds = [x["bound"] for x in rows]
        if t["id"].startswith("deepseektp4/"):
            dom_bound = "multi-gpu"
        elif all(x == "memory" for x in bounds):
            dom_bound = "memory"
        elif all(x == "compute" for x in bounds):
            dom_bound = "compute"
        else:
            dom_bound = "mixed"

        out_benchmarks.append({
            "id": t["id"], "model": t["model"], "phase": t["phase"], "gpus": t["gpus"],
            "title": t["title"], "blurb": t["blurb"], "checks": len(res[present[0]]["checks"]),
            "dominant_bound": dom_bound,
            "diagram": DIAGRAMS[t["id"]],
            "spec": spec,
            "agents": agents, "fastest": who, "by": by, "notes": t.get("notes", []),
            "shapes": rows,
        })

    out = {
        "hardware": "NVIDIA H200",
        "repo": REPO_URL,
        "rates": H200,
        "agents": AGENTS,
        "agent_profiles": AGENT_PROFILES,
        "models": MODELS,
        "benchmarks": out_benchmarks,
    }
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    n_shapes = sum(len(k["shapes"]) for k in out_benchmarks)
    print(f"wrote {a.out} ({len(out_benchmarks)} benchmarks, {n_shapes} shapes)")
    for k in out_benchmarks:
        s = "  ".join(f"{g} sol {k['agents'][g]['sol']:5.1f}% score {k['agents'][g]['score']:8.3f} wins {k['agents'][g]['wins']}"
                      for g in ids if g in k["agents"])
        print(f"  {k['id']:32s} fastest {k['fastest']} by {k['by']:.4f}  {s}")
    for g in ids:
        mine = [k for k in out_benchmarks if g in k["agents"]]
        geo_sol = math.exp(sum(math.log(k["agents"][g]["sol"]) for k in mine) / len(mine))
        geo_score = math.exp(sum(math.log(k["agents"][g]["score"]) for k in mine) / len(mine))
        print(f"  {g} ({len(mine)}/{len(out_benchmarks)}): geomean sol {geo_sol:.2f}%  geomean score {geo_score:.2f}  "
              f"benchmarks won {sum(k['fastest'] == g for k in mine)}  "
              f"shapes won {sum(x['fastest'] == g for k in mine for x in k['shapes'])}")


if __name__ == "__main__":
    main()
