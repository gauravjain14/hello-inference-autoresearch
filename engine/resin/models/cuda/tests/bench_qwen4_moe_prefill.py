"""Verify, sanitize, and benchmark Qwen4 Hopper SM90 TMA+WGMMA prefill FP8 MoE on H200.

Usage:
    python bench_qwen4_moe_prefill.py --mode full --out results/moe_prefill.json
    python bench_qwen4_moe_prefill.py --mode breakdown --out results/breakdown.json
    compute-sanitizer --tool memcheck --error-exitcode 1 python bench_qwen4_moe_prefill.py --mode sanitizer
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
_QWEN4 = _HERE.parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


moe = _load("qwen4_moe_for_prefill_bench", _QWEN4 / "moe.py")
moe_prefill = _load("qwen4_moe_prefill_under_test", _QWEN4 / "moe_prefill.py")

HIDDEN, EXPERTS, INTER, TOPK, GROUP = 2048, 256, 512, 8, 128


def make_inputs(seed: int, rows: int, skew: str = "uniform", zero_tail: int = 0, device: str = "cuda"):
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(shape, generator=g, device=device) * std

    def fp8(*shape):
        return randn(*shape, std=64.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    def scale(*shape):
        return torch.rand(shape, generator=g, device=device) * 1.5e-4 + 2.5e-4

    q, _ = torch.linalg.qr(randn(HIDDEN, EXPERTS).double())
    if skew == "hot":
        hot = torch.arange(4, device=device)[None, :].expand(rows, 4)
        other = 4 + torch.rand(rows, EXPERTS - 4, generator=g, device=device).argsort(-1)[:, :4]
        chosen = torch.cat((hot, other), dim=-1)
    else:
        chosen = torch.rand(rows, EXPERTS, generator=g, device=device).argsort(-1)[:, :TOPK]

    logits = (randn(rows, EXPERTS, std=0.3) - 1.0).clamp(max=-0.5).double()
    logits.scatter_(1, chosen, 1.0 + torch.rand(rows, TOPK, generator=g, device=device).double())
    hidden = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    for start in range(0, rows, 4096):
        end = min(rows, start + 4096)
        noise = randn(end - start, HIDDEN).double()
        hidden[start:end] = (logits[start:end] @ q.T + noise - (noise @ q) @ q.T).bfloat16()
    if zero_tail > 0:
        hidden[rows - zero_tail :].zero_()

    sh_gate_w = randn(INTER, HIDDEN, std=0.022).bfloat16().contiguous()
    sh_up_w = randn(INTER, HIDDEN, std=0.022).bfloat16().contiguous()
    sh_gate_up_w = torch.cat((sh_gate_w, sh_up_w), dim=0).contiguous()
    return (
        hidden.contiguous(),
        q.T.contiguous().bfloat16(),
        randn(1, HIDDEN, std=0.022).bfloat16().contiguous(),
        sh_gate_w,
        sh_up_w,
        sh_gate_up_w,
        randn(HIDDEN, INTER, std=0.044).bfloat16().contiguous(),
        fp8(EXPERTS, 2 * INTER, HIDDEN).contiguous(),
        scale(EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP).contiguous(),
        fp8(EXPERTS, HIDDEN, INTER).contiguous(),
        scale(EXPERTS, HIDDEN // GROUP, INTER // GROUP).contiguous(),
    )


def baseline_moe(hidden, gate_w, shared_gate_w, sh_gate_w, sh_up_w, _sh_gu, sh_down_w, w13, w13_s, w2, w2_s):
    shared = torch.sigmoid(F.linear(hidden, shared_gate_w)) * F.linear(
        F.silu(F.linear(hidden, sh_gate_w)) * F.linear(hidden, sh_up_w), sh_down_w
    )
    probs = torch.softmax(F.linear(hidden, gate_w), dim=-1, dtype=torch.float32)
    weights, ids = torch.topk(probs, TOPK, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    return moe.fused_experts_fp8(hidden, w13, w13_s, w2, w2_s, weights, ids, shared)


def inspect_kernel_resources() -> dict:
    rt = moe_prefill._RUNTIME
    fns = rt._ensure()
    drv = rt._driver
    names = [
        "router_topk",
        "quant_shswiglu",
        "align_hist",
        "align_scan",
        "align_scatter",
        "w13_bm64",
        "w13_bm128",
        "w2_bm64",
        "w2_bm128",
        "combine",
    ]
    info = {}
    for name in names:
        fn = fns[name]
        regs = moe_prefill._cu_check(
            drv, drv.cuFuncGetAttribute(drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn)
        )
        local_bytes = moe_prefill._cu_check(
            drv, drv.cuFuncGetAttribute(drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn)
        )
        shared_bytes = moe_prefill._cu_check(
            drv, drv.cuFuncGetAttribute(drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn)
        )
        info[name] = {"regs": int(regs), "local_bytes": int(local_bytes), "static_smem": int(shared_bytes)}
    return info


def check_accuracy(rows: int, skew: str = "uniform", zero_tail: int = 0, seed: int = 0) -> dict:
    inp = make_inputs(seed, rows, skew=skew, zero_tail=zero_tail)
    hidden, gate_w, sg_w, sh_g, sh_u, sh_gu, sh_d, w13, w13_s, w2, w2_s = inp
    want = baseline_moe(*inp)
    got = moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=False)
    got_pdl = moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=True)
    torch.cuda.synchronize()
    diff = (got.float() - want.float()).abs()
    pdl_exact = bool(torch.equal(got, got_pdl))
    zero_ok = True
    if zero_tail > 0:
        zero_ok = int(torch.count_nonzero(got[rows - zero_tail :])) == 0
    return {
        "rows": rows,
        "skew": skew,
        "zero_tail": zero_tail,
        "finite": bool(torch.isfinite(got.float()).all()),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "pdl_exact": pdl_exact,
        "zero_tail_exact": zero_ok,
    }


def check_graph_parity(rows: int, zero_tail: int = 0) -> dict:
    inp0 = make_inputs(10 + rows, rows, zero_tail=zero_tail)
    inp1 = make_inputs(20 + rows, rows, zero_tail=zero_tail)
    hidden, gate_w, sg_w, _, _, sh_gu, sh_d, w13, w13_s, w2, w2_s = inp0
    fresh_hidden = inp1[0]
    results = {}
    for pdl in (False, True):
        x = hidden.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            before = moe_prefill.moe_prefill(x, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=pdl)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = moe_prefill.moe_prefill(x, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=pdl)
        x.copy_(fresh_hidden)
        graph.replay()
        torch.cuda.synchronize()
        eager = moe_prefill.moe_prefill(x, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=pdl)
        torch.cuda.synchronize()
        changed = not torch.equal(before, eager)
        exact = bool(torch.equal(captured, eager))
        results[f"pdl_{int(pdl)}"] = {"exact": exact, "changed": changed}
        del graph
    return {"rows": rows, "zero_tail": zero_tail, **results}


def bench_time(fn, warmup: int = 5, reps: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps  # ms


def run_benchmark(rows: int) -> dict:
    inp = make_inputs(42, rows)
    hidden, gate_w, sg_w, sh_g, sh_u, sh_gu, sh_d, w13, w13_s, w2, w2_s = inp
    reps = 10 if rows >= 16384 else 25
    base_ms = bench_time(lambda: baseline_moe(*inp), warmup=3, reps=reps)
    fused_ms = bench_time(
        lambda: moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=False),
        warmup=5,
        reps=reps,
    )
    fused_pdl_ms = bench_time(
        lambda: moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=True),
        warmup=5,
        reps=reps,
    )
    fp8_flops = 2 * rows * TOPK * (2 * INTER * HIDDEN + HIDDEN * INTER)
    bf16_flops = 2 * rows * (EXPERTS + 1 + 3 * INTER) * HIDDEN
    return {
        "rows": rows,
        "baseline_ms": round(base_ms, 4),
        "fused_ms": round(fused_ms, 4),
        "fused_pdl_ms": round(fused_pdl_ms, 4),
        "speedup": round(base_ms / fused_pdl_ms, 3),
        "effective_total_tflops": round((fp8_flops + bf16_flops) / (fused_pdl_ms * 1e9), 1),
    }


def stage_breakdown(rows: int, include_graph: bool = True) -> dict:
    import ctypes
    import struct

    inp = make_inputs(42, rows)
    hidden, gate_w, sg_w, sh_g, sh_u, sh_gu, sh_d, w13, w13_s, w2, w2_s = inp
    rt = moe_prefill._RUNTIME
    fns = rt._ensure()
    device = hidden.device
    sm_count = rt._sm_count[device.index or 0]
    stream = torch.cuda.current_stream(device).cuda_stream
    routes = rows * TOPK
    bm = moe_prefill.select_block_m(rows)
    bm_shift = 7 if bm == moe_prefill.BM_LARGE else 6
    capacity = ((routes + EXPERTS * (bm - 1) + bm - 1) // bm) * bm
    max_blocks = capacity // bm
    bf16, fp8, f32, i32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.int32

    xq = torch.empty((rows, HIDDEN), dtype=fp8, device=device)
    xs = torch.empty((rows, HIDDEN // GROUP), dtype=f32, device=device)
    topk_ids = torch.empty((rows, TOPK), dtype=i32, device=device)
    topk_w = torch.empty((rows, TOPK), dtype=f32, device=device)
    sh_act = torch.empty((rows, INTER), dtype=bf16, device=device)
    sh_gate_sig = torch.empty((rows,), dtype=bf16, device=device)
    warp_hist = torch.empty((moe_prefill.ALIGN_TOTAL_WARPS, EXPERTS), dtype=i32, device=device)
    expert_start = torch.empty((EXPERTS,), dtype=i32, device=device)
    sorted_ids = torch.empty((capacity,), dtype=i32, device=device)
    inv_perm = torch.empty((routes,), dtype=i32, device=device)
    topk_w_sorted = torch.empty((capacity,), dtype=f32, device=device)
    expert_ids = torch.empty((max_blocks,), dtype=i32, device=device)
    padded_rows = torch.empty((1,), dtype=i32, device=device)
    aq = torch.empty((capacity, INTER), dtype=fp8, device=device)
    aq_scale = torch.empty((capacity, INTER // GROUP), dtype=f32, device=device)
    down_sorted = torch.empty((capacity, HIDDEN), dtype=bf16, device=device)
    out = torch.empty((rows, HIDDEN), dtype=bf16, device=device)

    router_logits = F.linear(hidden, gate_w)
    sh_gate_up = F.linear(hidden, sh_gu)
    sh_down = F.linear(sh_act, sh_d)

    rt_buf = ctypes.create_string_buffer(struct.pack(
        "<QQQii", router_logits.data_ptr(), topk_ids.data_ptr(), topk_w.data_ptr(), rows, 0
    ))
    qs_buf = ctypes.create_string_buffer(struct.pack(
        "<QQQQQQQii",
        hidden.data_ptr(), sg_w.data_ptr(), sh_gate_up.data_ptr(),
        xq.data_ptr(), xs.data_ptr(), sh_act.data_ptr(), sh_gate_sig.data_ptr(), rows, 0,
    ))
    al_buf = ctypes.create_string_buffer(struct.pack(
        "<QQQQQQQQQiiii",
        topk_ids.data_ptr(), topk_w.data_ptr(), warp_hist.data_ptr(), expert_start.data_ptr(),
        sorted_ids.data_ptr(), inv_perm.data_ptr(), topk_w_sorted.data_ptr(),
        expert_ids.data_ptr(), padded_rows.data_ptr(), routes, bm_shift, 0, 0,
    ))
    desc_w13 = rt.make_tma_desc(w13.data_ptr(), (HIDDEN, 2 * INTER, EXPERTS), (HIDDEN, 2 * INTER * HIDDEN), (128, 128, 1))
    desc_aq = rt.make_tma_desc(aq.data_ptr(), (INTER, capacity), (INTER,), (128, 64))
    desc_w2 = rt.make_tma_desc(w2.data_ptr(), (INTER, HIDDEN, EXPERTS), (INTER, HIDDEN * INTER), (128, 128, 1))
    desc_down = rt.make_tma_desc(down_sorted.data_ptr(), (HIDDEN * 2, capacity), (HIDDEN * 2,), (128, 64))
    w13_buf = ctypes.create_string_buffer(struct.pack(
        "<QQQQQQQii",
        xq.data_ptr(), xs.data_ptr(), w13_s.data_ptr(),
        sorted_ids.data_ptr(), expert_ids.data_ptr(), padded_rows.data_ptr(), aq_scale.data_ptr(), routes, 0,
    ))
    w2_buf = ctypes.create_string_buffer(struct.pack(
        "<QQQQQii",
        aq_scale.data_ptr(), w2_s.data_ptr(),
        expert_ids.data_ptr(), padded_rows.data_ptr(), topk_w_sorted.data_ptr(), routes, 0,
    ))
    comb_buf = ctypes.create_string_buffer(struct.pack(
        "<QQQQQii", down_sorted.data_ptr(), inv_perm.data_ptr(), sh_down.data_ptr(), sh_gate_sig.data_ptr(), out.data_ptr(), rows, 0,
    ))
    rt_args = (ctypes.c_void_p * 1)(ctypes.addressof(rt_buf))
    qs_args = (ctypes.c_void_p * 1)(ctypes.addressof(qs_buf))
    al_args = (ctypes.c_void_p * 1)(ctypes.addressof(al_buf))
    w13_args = (ctypes.c_void_p * 3)(desc_w13.getPtr(), desc_aq.getPtr(), ctypes.addressof(w13_buf))
    w2_args = (ctypes.c_void_p * 4)(desc_aq.getPtr(), desc_w2.getPtr(), desc_down.getPtr(), ctypes.addressof(w2_buf))
    comb_args = (ctypes.c_void_p * 1)(ctypes.addressof(comb_buf))
    is_large = bm == moe_prefill.BM_LARGE
    w13_fn = fns["w13_bm128"] if is_large else fns["w13_bm64"]
    w13_smem = moe_prefill._W13_BM128_SMEM_BYTES if is_large else moe_prefill._W13_BM64_SMEM_BYTES
    w13_grid = min(sm_count, max_blocks * 4)
    w2_fn = fns["w2_bm128"] if is_large else fns["w2_bm64"]
    w2_smem = moe_prefill._W2_BM128_SMEM_BYTES if is_large else moe_prefill._W2_BM64_SMEM_BYTES
    w2_grid = min(sm_count, max_blocks * 8)

    rt._launch(fns["router_topk"], (rows + 7) // 8, 256, 0, stream, rt_args, False)
    rt._launch(fns["quant_shswiglu"], rows, 256, 0, stream, qs_args, False)
    rt._launch(fns["align_hist"], moe_prefill.NUM_ALIGN_CTAS, 128, 0, stream, al_args, False)
    rt._launch(fns["align_scan"], 1, 1024, 0, stream, al_args, False)
    rt._launch(fns["align_scatter"], moe_prefill.NUM_ALIGN_CTAS, 128, 0, stream, al_args, False)
    rt._launch(w13_fn, w13_grid, 384, w13_smem, stream, w13_args, False)
    rt._launch(w2_fn, w2_grid, 384, w2_smem, stream, w2_args, False)
    rt._launch(fns["combine"], rows, 256, 0, stream, comb_args, False)
    torch.cuda.synchronize()

    reps = 15 if rows >= 16384 else 40
    t_dense_in = bench_time(lambda: (F.linear(hidden, gate_w), F.linear(hidden, sh_gu)), warmup=3, reps=reps)
    t_rt = bench_time(lambda: rt._launch(fns["router_topk"], (rows + 7) // 8, 256, 0, stream, rt_args, False), warmup=3, reps=reps)
    t_qs = bench_time(lambda: rt._launch(fns["quant_shswiglu"], rows, 256, 0, stream, qs_args, False), warmup=3, reps=reps)
    t_sh_down = bench_time(lambda: F.linear(sh_act, sh_d), warmup=3, reps=reps)
    t_align = bench_time(
        lambda: (
            rt._launch(fns["align_hist"], moe_prefill.NUM_ALIGN_CTAS, 128, 0, stream, al_args, False),
            rt._launch(fns["align_scan"], 1, 1024, 0, stream, al_args, False),
            rt._launch(fns["align_scatter"], moe_prefill.NUM_ALIGN_CTAS, 128, 0, stream, al_args, False),
        ),
        warmup=3, reps=reps,
    )
    t_w13 = bench_time(lambda: rt._launch(w13_fn, w13_grid, 384, w13_smem, stream, w13_args, False), warmup=3, reps=reps)
    t_w2 = bench_time(lambda: rt._launch(w2_fn, w2_grid, 384, w2_smem, stream, w2_args, False), warmup=3, reps=reps)
    t_comb = bench_time(lambda: rt._launch(fns["combine"], rows, 256, 0, stream, comb_args, False), warmup=3, reps=reps)

    t_graph = 0.0
    if include_graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=True)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=True)
        t_graph = bench_time(lambda: g.replay(), warmup=3, reps=reps)
        del g

    w13_flops = 2 * routes * (2 * INTER) * HIDDEN
    w2_flops = 2 * routes * HIDDEN * INTER
    return {
        "rows": rows,
        "bm": bm,
        "padded_rows": int(padded_rows[0]),
        "dense_in_ms": round(t_dense_in, 4),
        "router_topk_ms": round(t_rt, 4),
        "quant_shswiglu_ms": round(t_qs, 4),
        "sh_down_ms": round(t_sh_down, 4),
        "align_3k_ms": round(t_align, 4),
        "w13_ms": round(t_w13, 4),
        "w13_tflops": round(w13_flops / (t_w13 * 1e9), 1),
        "w2_ms": round(t_w2, 4),
        "w2_tflops": round(w2_flops / (t_w2 * 1e9), 1),
        "combine_ms": round(t_comb, 4),
        "sum_ms": round(t_dense_in + t_rt + t_qs + t_sh_down + t_align + t_w13 + t_w2 + t_comb, 4),
        "graph_pdl_ms": round(t_graph, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "sanitizer", "breakdown", "profile-one"), default="full")
    parser.add_argument("--out", default="results/moe_prefill.json")
    args = parser.parse_args()

    if args.mode == "profile-one":
        inp = make_inputs(42, 36864)
        hidden, gate_w, sg_w, _, _, sh_gu, sh_d, w13, w13_s, w2, w2_s = inp
        moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=False)
        torch.cuda.synchronize()
        moe_prefill.moe_prefill(hidden, gate_w, sg_w, sh_gu, sh_d, w13, w13_s, w2, w2_s, pdl=False)
        torch.cuda.synchronize()
        return 0
    if args.mode == "breakdown":
        rep = {"breakdown": [stage_breakdown(r) for r in (256, 2048, 4096, 8192, 36864)]}
        print(json.dumps(rep, indent=2), flush=True)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2))
        return 0

    report: dict = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "resources": inspect_kernel_resources(),
    }

    if args.mode == "sanitizer":
        acc_cases = [
            (1, "uniform", 0),
            (65, "uniform", 0),
            (256, "uniform", 0),
            (2176, "uniform", 113),
            (2048, "hot", 0),
            (8192, "hot", 0),
        ]
        report["accuracy"] = [check_accuracy(r, s, zt, seed=i) for i, (r, s, zt) in enumerate(acc_cases)]
        report["graphs"] = [check_graph_parity(r, zt) for r, zt in ((1, 0), (65, 0), (256, 0), (2176, 113), (8192, 0))]
    else:
        acc_cases = [
            (1, "uniform", 0),
            (17, "uniform", 0),
            (65, "uniform", 0),
            (256, "uniform", 0),
            (300, "uniform", 0),
            (2048, "uniform", 0),
            (2176, "uniform", 113),
            (2048, "hot", 0),
            (4096, "uniform", 0),
            (8192, "uniform", 0),
            (8192, "hot", 0),
            (36864, "uniform", 0),
        ]
        report["accuracy"] = [check_accuracy(r, s, zt, seed=i) for i, (r, s, zt) in enumerate(acc_cases)]
        report["graphs"] = [
            check_graph_parity(r, zt)
            for r, zt in ((1, 0), (64, 0), (128, 0), (256, 0), (1024, 0), (2176, 113), (4096, 0), (8192, 0), (36864, 0))
        ]
        report["bench"] = [run_benchmark(r) for r in (256, 2048, 4096, 8192, 36864)]

    ok = all(
        c["finite"] and c["max_abs_diff"] < 0.02 and c["pdl_exact"] and c["zero_tail_exact"]
        for c in report["accuracy"]
    ) and all(
        g["pdl_0"]["exact"] and g["pdl_0"]["changed"] and g["pdl_1"]["exact"] and g["pdl_1"]["changed"]
        for g in report["graphs"]
    )
    report["pass"] = ok
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
