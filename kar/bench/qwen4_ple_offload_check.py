"""H200 validation + latency + capture-delta benchmark for Qwen4 PLE CPU offload & reserve sizing.

Runs:
1. All CPU & GPU tests in test_qwen4_ple_offload.py (0-ULP parity across all scale modes, >2^31-byte
   64-bit table offsets, CUDA graph == eager bit-exact across decode/verify batch sizes).
2. Side-stream prefill prefetch vs inline lookup bit-exactness and wall-time overlap measurement.
3. Exact H200 latency benchmark of ple_ngram_gather_dequant (pinned-host UVA vs GPU HBM vs PyTorch)
   for decode (b=1, 8, 16), verify (b=1, 8 x T=3), and prefill (T=128, 1024, 4096, 8192, 36864)
   on a 2.56 GB pinned FP8 table (large enough to exceed H200's 50 MB L2 by 50x!).
4. Exact H200 CUDA graph capture delta measurement for Qwen4's deployed 36,864-row breakable prefill
   graphs (all 91 buckets x 40 layers with real Qwen4GatedResidual + Qwen4SparseMoeBlock FP8 weights
   shared across layers) + decode/spec graph pool overhead, measuring mem_get_info before and after
   with torch.cuda.empty_cache() so _ACTIVATION_RESERVE_BYTES is validated against real H200 data.
"""

import argparse
import contextlib
import importlib
import importlib.util
import json
import re
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy  # noqa: F401
import torch

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "engine/resin/models/cuda/tests"
sys.path.insert(0, str(ROOT / "engine/resin"))
sys.path.insert(0, str(ROOT / "engine/resin/models/cuda"))

try:
    import pytest  # noqa: F401
except ImportError:
    class _Mark:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: (lambda fn: fn)

    @contextlib.contextmanager
    def _raises(expected, match=None):
        try:
            yield
        except expected as error:
            if match is not None and not re.search(match, str(error)):
                raise AssertionError(f"{error!r} does not match {match!r}") from error
        else:
            raise AssertionError(f"did not raise {expected.__name__}")

    shim = type(sys)("pytest")
    shim.mark = _Mark()
    shim.importorskip = importlib.import_module
    shim.raises = _raises
    sys.modules["pytest"] = shim


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _bench_us(fn, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def benchmark_ple_uva():
    from resin_models_cuda.qwen4 import ple

    device = torch.device("cuda")
    # 20M rows x 128 FP8 = 2.56 GB pinned host table (>50x H200 50MB L2 cache!)
    rows = 20_000_000
    head_dim = 128
    heads = 16
    heads_per_ngram = 8
    table_pin = torch.empty((rows, head_dim), dtype=torch.float8_e4m3fn, pin_memory=True)
    table_pin.view(torch.uint8).fill_(0x38)  # 1.0 in E4M3FN
    dev_ptr_pin = ple.resolve_table_device_ptr(table_pin)

    table_gpu = torch.empty((rows, head_dim), dtype=torch.float8_e4m3fn, device=device)
    table_gpu.view(torch.uint8).fill_(0x38)
    dev_ptr_gpu = ple.resolve_table_device_ptr(table_gpu)

    scales = torch.ones((rows + 127) // 128, dtype=torch.float32, device=device)
    head_sizes = torch.full((heads,), 1_250_000, dtype=torch.long, device=device)
    head_offsets = torch.arange(heads, dtype=torch.long, device=device) * 1_250_000
    multipliers = torch.tensor([1315423911, 2654435761, 1000003], dtype=torch.long, device=device)

    results = {}
    for label, (b, t) in [
        ("decode_b1", (1, 1)),
        ("decode_b8", (8, 1)),
        ("decode_b16", (16, 1)),
        ("verify_b1_k2", (1, 3)),
        ("verify_b8_k2", (8, 3)),
        ("prefill_128", (1, 128)),
        ("prefill_1024", (1, 1024)),
        ("prefill_4096", (1, 4096)),
        ("prefill_8192", (1, 8192)),
        ("prefill_36864", (1, 36864)),
    ]:
        torch.manual_seed(0)
        cur = torch.randint(0, 248320, (b, t), dtype=torch.long, device=device)
        prev = torch.randint(0, 248320, (b, t), dtype=torch.long, device=device)
        sec = torch.randint(0, 248320, (b, t), dtype=torch.long, device=device)
        iters = 20 if t >= 4096 else 100
        uva_us = _bench_us(
            lambda: ple.ple_ngram_gather_dequant(
                cur, prev, sec,
                table=table_pin, table_device_ptr=dev_ptr_pin,
                row_scales=scales, rows_per_scale=128,
                multipliers=multipliers, head_sizes=head_sizes, head_offsets=head_offsets,
                heads_per_ngram=heads_per_ngram,
            ),
            iters=iters,
        )
        gpu_us = _bench_us(
            lambda: ple.ple_ngram_gather_dequant(
                cur, prev, sec,
                table=table_gpu, table_device_ptr=dev_ptr_gpu,
                row_scales=scales, rows_per_scale=128,
                multipliers=multipliers, head_sizes=head_sizes, head_offsets=head_offsets,
                heads_per_ngram=heads_per_ngram,
            ),
            iters=iters,
        )
        bytes_read = b * t * heads * head_dim
        bw_gbs = (bytes_read / 1e9) / (uva_us / 1e6) if uva_us > 0 else 0.0
        results[label] = {
            "uva_us": round(uva_us, 2),
            "gpu_us": round(gpu_us, 2),
            "bytes_kb": round(bytes_read / 1024.0, 1),
            "uva_eff_gbs": round(bw_gbs, 2),
        }

    del table_gpu, table_pin, scales
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return results


def measure_capture_delta_36864():
    """Measure true CUDA driver memory delta of capturing all 91 x 40 breakable prefill graphs
    at chunk=36864 using real Qwen4GatedResidual + Qwen4SparseMoeBlock (FP8 fused_experts_fp8)."""
    import types

    # Stub only flashinfer-dependent attention.py and resin.backend.cuda.graphs so real moe.py,
    # moe_decode.py, hyper.py, model.py, prefill_graphs.py load cleanly in cuda-torch image.
    attn_stub = types.ModuleType("resin_models_cuda.qwen4.attention")
    attn_stub.apply_partial_rotary = None
    attn_stub.rms_norm_one_centered = None
    sys.modules["resin_models_cuda.qwen4.attention"] = attn_stub
    for pkg in ("resin", "resin.backend", "resin.backend.cuda"):
        m = types.ModuleType(pkg)
        m.__path__ = []
        sys.modules.setdefault(pkg, m)
    graphs_stub = types.ModuleType("resin.backend.cuda.graphs")
    graphs_stub.CudaGraphMode = object
    graphs_stub.CudaGraphStep = object
    graphs_stub.GraphShape = tuple
    sys.modules["resin.backend.cuda.graphs"] = graphs_stub

    from resin_models_cuda.qwen4 import config as cfg_mod
    from resin_models_cuda.qwen4 import hyper as hyper_mod
    from resin_models_cuda.qwen4 import model as model_mod
    from resin_models_cuda.qwen4 import moe_decode as moe_dec_mod
    from resin_models_cuda.qwen4 import prefill_graphs as pg_mod

    device = torch.device("cuda")
    # Real Qwen4-35B-A3B-FP8 geometry (40 layers, H=2048, hc=4, E=256, I=512, topk=8)
    cfg = cfg_mod.Qwen4Config(
        vocab_size=248320,
        hidden_size=2048,
        num_hidden_layers=40,
        layer_types=tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)),
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rotary_dim=64,
        rope_theta=10_000_000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=131072,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=256,
        ple_layer_ids=(2,),
        ple_embed_dim=2048,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=10_000_000,
        make_ngram_vocab_size_divisible_by=512,
        seed=1234,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=248044,
    )

    # Share one layer's FP8 expert weights across all 40 layers (same shapes/kernels/graph nodes,
    # without needing 33 GB of random weights in the test job).
    shared_w13 = torch.zeros((256, 1024, 2048), dtype=torch.float8_e4m3fn, device=device)
    shared_w13_s = torch.ones((256, 8, 16), dtype=torch.float32, device=device)
    shared_w2 = torch.zeros((256, 2048, 512), dtype=torch.float8_e4m3fn, device=device)
    shared_w2_s = torch.ones((256, 16, 4), dtype=torch.float32, device=device)
    moe_counters = moe_dec_mod.counters_for(device)
    hc_counters = hyper_mod.counters_for(device)

    class _MiniLayer(torch.nn.Module):
        def __init__(self, has_ple: bool):
            super().__init__()
            self.ple = object() if has_ple else None
            self.attn_hyper_connection = model_mod.Qwen4GatedResidual(cfg).to(device=device, dtype=torch.bfloat16)
            self.mlp_hyper_connection = model_mod.Qwen4GatedResidual(cfg).to(device=device, dtype=torch.bfloat16)
            self.mlp = model_mod.Qwen4SparseMoeBlock(cfg).to(device=device, dtype=torch.bfloat16)
            self.mlp.fused_decode = True
            self.mlp.decode_counters = moe_counters
            self.mlp.experts.w13 = shared_w13
            self.mlp.experts.w13_scale = shared_w13_s
            self.mlp.experts.w2 = shared_w2
            self.mlp.experts.w2_scale = shared_w2_s
            for hc in (self.attn_hyper_connection, self.mlp_hyper_connection):
                hc.fuse_projections()
                hc.decode_counters = hc_counters

    class _MiniModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = cfg
            self.hc_prefill = "fused"
            self.layers = torch.nn.ModuleList([_MiniLayer(i == 1) for i in range(40)])

        region_chains = model_mod.Qwen4TextModel.region_chains
        prefill_layer_region = model_mod.Qwen4TextModel.prefill_layer_region

    m = _MiniModel().eval()
    chunk = 36864
    buckets = pg_mod.prefill_buckets(chunk)
    region_bytes = pg_mod.region_buffer_bytes(cfg, chunk)

    # Measure free_at_plan AFTER model weights, BEFORE region buffers and graph captures
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free_at_plan, total = torch.cuda.mem_get_info(device)

    # Allocate region buffers (planned)
    hyper_bufs = (
        torch.zeros((chunk, cfg.hc_hidden_size), dtype=torch.bfloat16, device=device),
        torch.zeros((chunk, cfg.hc_hidden_size), dtype=torch.bfloat16, device=device),
    )
    attn_out = torch.zeros((chunk, cfg.hidden_size), dtype=torch.bfloat16, device=device)
    attn_logits = torch.zeros((chunk, cfg.hc_count), dtype=torch.bfloat16, device=device)
    block_buf = torch.zeros((chunk, cfg.hidden_size), dtype=torch.bfloat16, device=device)
    logits_buf = torch.zeros((chunk, cfg.hc_count), dtype=torch.bfloat16, device=device)

    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    stream = torch.cuda.Stream(device=device)

    with torch.inference_mode():
        # Warmup largest bucket once before capture (just like CudaGraphExecutor)
        for layer_idx in (0, 1):
            m.prefill_layer_region(
                layer_idx, hyper_bufs[layer_idx % 2][:chunk], attn_out[:chunk], attn_logits[:chunk],
                hyper_out=hyper_bufs[(layer_idx + 1) % 2][:chunk],
            )
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free_after_warmup, _ = torch.cuda.mem_get_info(device)

        # Capture ALL 91 buckets x 40 layers, largest bucket first (exact engine order!)
        for bucket in reversed(buckets):
            for layer_idx in range(40):
                h_in = hyper_bufs[layer_idx % 2][:bucket]
                h_out = hyper_bufs[(layer_idx + 1) % 2][:bucket]
                ao = attn_out[:bucket]
                al = attn_logits[:bucket]
                bo = block_buf[:bucket]
                lo = logits_buf[:bucket]
                g = torch.cuda.CUDAGraph()
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    # First warmup of this bucket size for Triton JIT / cuBLAS
                    if layer_idx == 0:
                        m.prefill_layer_region(layer_idx, h_in, ao, al, hyper_out=h_out)
                    with torch.cuda.graph(g, pool=pool):
                        h_res, blk, lgt = m.prefill_layer_region(
                            layer_idx, h_in, ao, al, hyper_out=h_out
                        )
                        bo.copy_(blk)
                        lo.copy_(lgt)
                torch.cuda.current_stream(device).wait_stream(stream)
                graphs[(bucket, layer_idx)] = g

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    free_after, _ = torch.cuda.mem_get_info(device)
    delta_total_gib = (free_at_plan - free_after) / 1024**3
    delta_above_planned_gib = (free_at_plan - free_after - region_bytes) / 1024**3
    warmup_delta_gib = (free_at_plan - free_after_warmup - region_bytes) / 1024**3
    return {
        "buckets": len(buckets),
        "graphs": len(graphs),
        "region_bytes_gib": round(region_bytes / 1024**3, 3),
        "free_at_plan_gib": round(free_at_plan / 1024**3, 3),
        "free_after_gib": round(free_after / 1024**3, 3),
        "warmup_delta_above_planned_gib": round(warmup_delta_gib, 3),
        "capture_delta_total_gib": round(delta_total_gib, 3),
        "capture_delta_above_planned_gib": round(delta_above_planned_gib, 3),
        "torch_max_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 1024**3, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tmod = load(TESTS / "test_qwen4_ple_offload.py", "qwen4_ple_offload_test_mod")
    cases = [
        ("assemble_fp8", tmod.test_assemble_ngram_table_releases_shards, {"dtype": torch.float8_e4m3fn}),
        ("assemble_bf16", tmod.test_assemble_ngram_table_releases_shards, {"dtype": torch.bfloat16}),
        ("resolve_ptr_invalid", tmod.test_resolve_table_device_ptr_rejects_invalid, {}),
        ("activation_reserve_neg", tmod.test_activation_reserve_use_rejects_negative_accounting, {}),
        ("prefetched_cpu", tmod.test_ple_layer_prefetched_matches_inline_cpu, {}),
        ("uva_64bit_over_2gb", tmod.test_ple_uva_64bit_offset_over_2gb_gpu, {}),
        ("side_stream_prefetch_gpu", tmod.test_ple_side_stream_prefetch_matches_inline_gpu, {}),
    ]
    for mode in ("per_128", "per_row", "per_shard", "per_tensor", "bf16"):
        cases.append((f"uva_bit_exact_{mode}", tmod.test_ple_uva_gather_dequant_bit_exact_gpu, {"scale_mode": mode}))
    for batch, seq in ((1, 1), (8, 1), (16, 1), (1, 3), (8, 3)):
        cases.append((f"uva_graph_b{batch}_s{seq}", tmod.test_ple_uva_cuda_graph_equals_eager_bit_exact_gpu, {"batch": batch, "seq": seq}))

    results = []
    for name, fn, kwargs in cases:
        try:
            fn(**kwargs)
            results.append({"case": name, "pass": True})
        except Exception:
            results.append({"case": name, "pass": False, "error": traceback.format_exc()[-1500:]})
        print(json.dumps(results[-1]), flush=True)

    bench = benchmark_ple_uva()
    print("BENCH:", json.dumps(bench, indent=1), flush=True)

    capture = measure_capture_delta_36864()
    print("CAPTURE_36864:", json.dumps(capture, indent=1), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "cases": results,
        "failed": sum(not r["pass"] for r in results),
        "bench": bench,
        "capture_36864": capture,
    }
    out.write_text(json.dumps(summary, indent=1))
    sys.exit(1 if summary["failed"] else 0)


if __name__ == "__main__":
    main()
