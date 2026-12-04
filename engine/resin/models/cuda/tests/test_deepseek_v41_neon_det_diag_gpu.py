"""Fast 4xH200 determinism diagnostic for every Neon TP4+EP4 kernel at exact batch=32 (160 draft / 192 verify rows)."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_det(name: str, fn, *, n_eager: int = 5, n_replay: int = 5) -> dict:
    """Exactly mimic graphs.py: 3 eager warmups on side stream, capture on side stream, replay, check torch.equal."""
    ref = fn()
    torch.cuda.synchronize()
    eager_eq = True
    eager_max_diff = 0.0
    for _ in range(n_eager):
        cur = fn()
        torch.cuda.synchronize()
        if not torch.equal(cur, ref):
            eager_eq = False
            eager_max_diff = max(eager_max_diff, float((cur.float() - ref.float()).abs().max()))

    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.inference_mode():
        for _ in range(3):
            expected = fn().clone()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    with torch.cuda.graph(graph, stream=side), torch.inference_mode():
        cap = fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph_eq = True
    graph_max_diff = 0.0
    replay_self_eq = True
    first_replay = None
    for _ in range(n_replay):
        with torch.inference_mode():
            cap.fill_(float("nan"))
        with torch.cuda.stream(side):
            graph.replay()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        if first_replay is None:
            first_replay = cap.clone()
        elif not torch.equal(cap, first_replay):
            replay_self_eq = False
        if not torch.equal(cap, expected):
            graph_eq = False
            graph_max_diff = max(graph_max_diff, float((cap.float() - expected.float()).abs().max()))

    rec = {
        "name": name,
        "eager_eq": eager_eq,
        "eager_max_diff": round(eager_max_diff, 6),
        "graph_eq": graph_eq,
        "graph_max_diff": round(graph_max_diff, 6),
        "replay_self_eq": replay_self_eq,
    }
    if rep := os.environ.get("ARC_OPTEST_REPORT"):
        with open(rep, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    print("DET_DIAG", json.dumps(rec), flush=True)
    return rec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_single_gpu_tp4_shapes_determinism(monkeypatch):
    """Test every single-GPU kernel used in draft (160 rows) and verify (192 rows) under exact TP4 shapes."""
    for k, v in {
        "ARC_HOPPER_MOE": "vllm",
        "ARC_HOPPER_MOE_DETERMINISTIC": "1",
        "ARC_HOPPER_FP8_GEMM": "native",
        "RESIN_M_FP8_HUMMING": "1",
        "RESIN_M_FP8_HUMMING_INVARIANT": "0",
        "RESIN_M_FP8_HUMMING_ORDERED": "1",
        "RESIN_M_FP8_HUMMING_MAX_ROWS": "512",
        "RESIN_M_FP8_HUMMING_MIN_NK": "10000000",
        "RESIN_M_HC_TF32": "1",
        "RESIN_M_ROUTER_TC": "1",
        "RESIN_M_FUSED_ALIGN": "1",
        "RESIN_M_MOE_ORDERED": "1",
        "RESIN_M_MOE_REDUCE_BF16": "1",
        "ARC_K1_PLAN": "rows",
    }.items():
        monkeypatch.setenv(k, v)

    from resin_models_cuda.deepseek_v41 import lane_m, vllm_moe
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    lane_m.flag.cache_clear()
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(123)
    results = []

    # 1. _HummingDense on exact TP4 shapes at M=160 (draft) and M=192 (verify)
    for m, n, k_dim in [(160, 8192, 1280), (160, 5120, 2048), (192, 8192, 1280), (192, 5120, 2048)]:
        w = (torch.randn(n, k_dim, device=device, generator=g) * 0.1).clamp(-1, 1).to(torch.float8_e4m3fn)
        s = torch.full((n // 32, k_dim // 32), 126, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        x = torch.randn(m, k_dim, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        gemm = k3.Fp8Block32Gemm(w, s)
        results.append(_check_det(f"humming_dense_{m}x{n}x{k_dim}", lambda gemm=gemm, x=x: gemm(x)))

    # 2. VllmHummingExperts on EXACT MTP (128 exp, 32 local, topk=3, M=160) & Main (384 exp, 96 local, topk=6, M=192)
    for label, m, n_exp, local, topk in [
        ("moe_mtp_160_fused_align", 160, 128, 32, 3),
        ("moe_main_192_fused_align", 192, 384, 96, 6),
    ]:
        inter, hidden = 2304, 5120
        w13 = torch.randint(0, 256, (local, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=g).view(torch.float4_e2m1fn_x2)
        s13 = torch.full((local, 2 * inter, hidden // 32), 125, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        w2 = torch.randint(0, 256, (local, hidden, inter // 2), dtype=torch.uint8, device=device, generator=g).view(torch.float4_e2m1fn_x2)
        s2 = torch.full((local, hidden, inter // 32), 125, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        exp = vllm_moe.VllmHummingExperts(w13, s13, w2, s2, start=0, num_experts=n_exp, swiglu_limit=7.0, deterministic=True)
        h = torch.randn(m, hidden, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        idx = torch.randint(0, n_exp, (m, topk), dtype=torch.int32, device=device, generator=g)
        wts = torch.softmax(torch.randn(m, topk, dtype=torch.float32, device=device, generator=g), dim=-1)
        results.append(_check_det(label, lambda exp=exp, h=h, idx=idx, wts=wts: exp(h, idx, wts, out_dtype=torch.bfloat16)))
        # Also test with RESIN_M_FUSED_ALIGN=0
        monkeypatch.setenv("RESIN_M_FUSED_ALIGN", "0")
        lane_m.flag.cache_clear()
        results.append(_check_det(label.replace("fused_align", "std_align"), lambda exp=exp, h=h, idx=idx, wts=wts: exp(h, idx, wts, out_dtype=torch.bfloat16)))
        monkeypatch.setenv("RESIN_M_FUSED_ALIGN", "1")
        lane_m.flag.cache_clear()

    # 3. K1 H=16 draft (EXT=2, M=160) & verify (EXT=1, M=192)
    pages = 16
    win = torch.empty((pages, 128, 1, 528), dtype=torch.uint8, device=device)
    win[..., :512] = (torch.randn((pages, 128, 1, 512), device=device, generator=g) * 0.5).clamp(-4, 4).to(torch.float8_e4m3fn).view(torch.uint8)
    win[..., 512:] = 126
    ext_fp8 = win.clone()
    cs = torch.randn(256, 64, dtype=torch.float32, device=device, generator=g) * 0.5
    sink = torch.randn(16, dtype=torch.float32, device=device, generator=g) * 0.1
    q160 = torch.randn(160, 16, 512, dtype=torch.bfloat16, device=device, generator=g) * 0.2
    pos160 = torch.randint(0, 256, (160,), dtype=torch.int32, device=device, generator=g)
    widx160 = torch.randint(0, pages * 128, (160, 128), dtype=torch.int32, device=device, generator=g)
    didx160 = torch.randint(0, pages * 128, (160, 5), dtype=torch.int32, device=device, generator=g)
    old_mode = k1.PLAN_MODE
    k1.PLAN_MODE = "rows"
    try:
        results.append(_check_det("k1_h16_draft_160", lambda: k1.kernel_fn(q160, pos160, cs, win, widx160, ext_fp8, didx160, sink, 512 ** -0.5)))
    finally:
        k1.PLAN_MODE = old_mode

    # 4. Also test Fp8Block32Gemm (non-humming) on wq_a+wkv (1792x5120) & shared w13 (1152x5120) & wo_a (2x1024x4096) at M=160
    for m, grp, n, k_dim in [(160, 1, 1792, 5120), (160, 1, 1152, 5120), (160, 1, 5120, 576), (160, 2, 1024, 4096)]:
        w = (torch.randn(grp, n, k_dim, device=device, generator=g) * 0.1).clamp(-1, 1).to(torch.float8_e4m3fn)
        s = torch.full((grp, n // 32, k_dim // 32), 126, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        x = torch.randn(m, grp, k_dim, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        if grp == 1:
            w, s, x = w[0], s[0], x[:, 0]
        gemm = k3.Fp8Block32Gemm(w, s)
        results.append(_check_det(f"block32_{m}x{grp}x{n}x{k_dim}", lambda gemm=gemm, x=x: gemm(x)))

    bad = [r for r in results if not (r["eager_eq"] and r["graph_eq"] and r["replay_self_eq"])]
    assert not bad, f"Non-deterministic single-GPU kernels: {bad}"


def _mnnvl_multi_worker(rank: int, rendezvous: str, out_dir: str) -> None:
    os.environ["RESIN_M_NVLINK_ALLREDUCE"] = "auto"
    from resin import Parallelism
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41 import nvlink_allreduce

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(minutes=5), device_id=device)
    groups = ParallelGroups.create(Parallelism(world_size=4, attn_tp=4, ep=4))
    red = nvlink_allreduce.get_reducer(groups.attn_tp.handle, device=device, dtype=torch.bfloat16, hidden_dim=5120, rank_group=groups.attn_tp)
    assert red is not None

    g = torch.Generator(device=device).manual_seed(999 + rank)
    xs = [torch.randn(160, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.05 for _ in range(12)]

    def run_chain():
        acc = red(xs[0])
        for t in xs[1:]:
            acc = red((acc * 0.25 + t).contiguous())
        return acc

    rec = _check_det(f"mnnvl_chain12_160_r{rank}", run_chain, n_eager=3, n_replay=5)
    if rank == 0:
        Path(out_dir, "mnnvl.json").write_text(json.dumps({"backend": red.backend, **rec}))
    nvlink_allreduce._CACHE.clear()
    torch.cuda.synchronize()
    dist.barrier()
    groups.close()
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_mnnvl_chain_160_determinism(tmp_path):
    """Test 12 chained FlashInferAllReduce (mnnvl) calls inside 1 CUDA graph at rows=160 on 4 GPUs."""
    mp.spawn(_mnnvl_multi_worker, args=(f"file://{tmp_path}/rv", str(tmp_path)), nprocs=4, join=True)
    rec = json.loads((tmp_path / "mnnvl.json").read_text())
    assert rec["eager_eq"] and rec["graph_eq"] and rec["replay_self_eq"], f"MNNVL chain non-deterministic: {rec}"
