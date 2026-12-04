"""Targeted 4xH200 determinism diagnostic #2: test remaining TP4+EP4 batch=32 suspects AND exact 4-GPU batch=32
draft -> verify -> commit CUDA graph replay loop (mimicking graphs.py 3 warmups + capture + replay)."""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _report(rec: dict) -> None:
    if rep := os.environ.get("ARC_OPTEST_REPORT"):
        with open(rep, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    print("DET_DIAG2", json.dumps(rec), flush=True)


def _check_det(name: str, fn, *, n_replay: int = 5) -> dict:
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
    max_diff = 0.0
    self_eq = True
    first = None
    for _ in range(n_replay):
        with torch.inference_mode():
            cap.fill_(float("nan") if cap.is_floating_point() else -999)
        with torch.cuda.stream(side):
            graph.replay()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        if first is None:
            first = cap.clone()
        elif not torch.equal(cap, first):
            self_eq = False
        if not torch.equal(cap, expected):
            graph_eq = False
            max_diff = max(max_diff, float((cap.float() - expected.float()).abs().max()))
    rec = {"name": name, "graph_eq": graph_eq, "self_eq": self_eq, "max_diff": round(max_diff, 6)}
    _report(rec)
    return rec


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_remaining_single_gpu_kernels(monkeypatch):
    """Test the remaining single-GPU shapes/kernels not covered in diag #1."""
    for k, v in {
        "ARC_HOPPER_FP8_GEMM": "native",
        "RESIN_M_FP8_HUMMING": "1",
        "RESIN_M_FP8_HUMMING_INVARIANT": "0",
        "RESIN_M_FP8_HUMMING_ORDERED": "1",
        "RESIN_M_FP8_HUMMING_MAX_ROWS": "512",
        "RESIN_M_FP8_HUMMING_MIN_NK": "10000000",
        "RESIN_M_HC_TF32": "1",
        "RESIN_M_ROUTER_TC": "1",
    }.items():
        monkeypatch.setenv(k, v)

    import deep_gemm
    from resin_models_cuda.deepseek_v41 import lane_m, router
    from resin_models_cuda.deepseek_v41.sm90 import k3_fp8_gemm as k3

    lane_m.flag.cache_clear()
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(77)
    results = []

    # 1. Remaining _HummingDense shapes (merged wq_b+indexer 12288x1280, mtp main_proj 5120x15360, engram 25600x6144)
    for m, n, k_dim in [(192, 12288, 1280), (192, 5120, 15360), (192, 25600, 6144), (160, 12288, 1280)]:
        w = (torch.randn(n, k_dim, device=device, generator=g) * 0.1).clamp(-1, 1).to(torch.float8_e4m3fn)
        s = torch.full((n // 32, k_dim // 32), 126, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
        x = torch.randn(m, k_dim, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        gemm = k3.Fp8Block32Gemm(w, s)
        results.append(_check_det(f"humming_dense_{m}x{n}x{k_dim}", lambda gemm=gemm, x=x: gemm(x)))

    # 2. RESIN_M_ROUTER_TC=1 (torch.mm -> FP32) at M=160 (128 exp) and M=192 (384 exp)
    for m, exp in [(160, 128), (192, 384)]:
        h = torch.randn(m, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        w = torch.randn(exp, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.1
        b = torch.randn(exp, dtype=torch.float32, device=device, generator=g) * 0.1
        results.append(_check_det(
            f"router_tc_{m}x{exp}",
            lambda h=h, w=w, b=b: router.route(h, w, b, topk=6 if exp == 384 else 3, temperature=1.0, route_scale=1.0, normalize=True)[0],
        ))

    # 3. RESIN_M_HC_TF32=1 (hc_transition) at M=160 and M=192
    for m in (160, 192):
        out = torch.randn(m, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        res = torch.randn(m, 4, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.2
        post = torch.randn(m, 4, dtype=torch.float32, device=device, generator=g) * 0.2
        comb = torch.randn(m, 4, 4, dtype=torch.float32, device=device, generator=g) * 0.2
        pre = torch.randn(m, 4, dtype=torch.float32, device=device, generator=g) * 0.2
        fn_w = torch.randn(24, 20480, dtype=torch.float32, device=device, generator=g) * 0.05
        sc = torch.ones(3, dtype=torch.float32, device=device)
        bs = torch.zeros(24, dtype=torch.float32, device=device)
        nw = torch.ones(5120, dtype=torch.bfloat16, device=device)
        results.append(_check_det(
            f"hc_tf32_{m}",
            lambda out=out, res=res, post=post, comb=comb, pre=pre, fn_w=fn_w, sc=sc, bs=bs, nw=nw:
                lane_m.hc_transition(out, res, post, comb, pre, fn_w, sc, bs, nw, norm_eps=1e-6, hc_eps=1e-6, iters=4)[0],
        ))

    # 4. PreparedVocabHead deep_gemm.bf16_gemm_nt (160x32320x5120 -> FP32)
    hx = torch.randn(160, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.2
    hw = torch.randn(32320, 5120, dtype=torch.bfloat16, device=device, generator=g) * 0.05
    def _vocab():
        o = torch.empty(160, 32320, dtype=torch.float32, device=device)
        deep_gemm.bf16_gemm_nt(hx, hw, o)
        return o
    results.append(_check_det("vocab_head_160x32320", _vocab))

    bad = [r for r in results if not (r["graph_eq"] and r["self_eq"])]
    assert not bad, f"Non-deterministic kernels: {bad}"


def _b32_worker(rank: int, rendezvous: str, state_path: str, out_dir: str) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ.update(
        ARC_HOPPER_MOE="vllm",
        ARC_HOPPER_MOE_DETERMINISTIC="1",
        ARC_HOPPER_INDEXER="vllm",
        ARC_HOPPER_FP8_GEMM="native",
        RESIN_STACK_PREFILL_HC="1",
        RESIN_STACK_CP_MOE_REDUCE="1",
        RESIN_M_FP8_HUMMING="1",
        RESIN_M_FP8_HUMMING_INVARIANT="0",
        RESIN_M_FP8_HUMMING_ORDERED="1",
        RESIN_M_FP8_HUMMING_MAX_ROWS="512",
        RESIN_M_FP8_HUMMING_MIN_NK="10000000",
        RESIN_M_HC_TF32="1",
        RESIN_M_ROUTER_TC="1",
        RESIN_M_FUSED_ALIGN="1",
        RESIN_M_SHARED_K_LOGITS="1",
        RESIN_M_MASK_TO_LENGTH="1",
        RESIN_M_SOURCE_TO_LENGTH="1",
        RESIN_M_MOE_ORDERED="1",
        RESIN_M_MOE_REDUCE_BF16="1",
        RESIN_M_NVLINK_ALLREDUCE="auto",
        ARC_K1_PLAN="rows",
    )
    from resin import Parallelism
    from resin.backend.cuda.parallel import TensorParallelContext
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41 import lane_m, nvlink_allreduce
    from resin_models_cuda.deepseek_v41.model import Transformer
    from test_deepseek_v41_tp4_gpu import _build_cache, _load_sharded_state, _tiny_v41_args

    lane_m.flag.cache_clear()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(minutes=5), device_id=device)
    groups = ParallelGroups.create(Parallelism(world_size=4, attn_tp=4, ep=4))
    tp = TensorParallelContext.from_group(groups.attn_tp)
    args = _tiny_v41_args()
    full_sd = torch.load(state_path, map_location="cpu", weights_only=True)

    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Transformer(args, tensor_parallel=tp, parallel_groups=groups).to(device)
    finally:
        torch.set_default_dtype(prev)
    _load_sharded_state(model, full_sd, rank, 4)
    model.prepare_weights(tp.sum, vllm_moe=True, vllm_moe_deterministic=True)

    cache = _build_cache(args, device, batch=32, ctx=256)
    token_ids = torch.zeros((32, 1), dtype=torch.long, device=device)
    positions = torch.ones((32,), dtype=torch.long, device=device)

    # Mimic exact cuda.py _new_dspark_graph_step (draft -> verify -> commit) with overlap stream ON!
    def step_fn():
        drafts = model.draft(token_ids, positions, cache=cache, block_size=5)
        verify_ids = torch.cat((token_ids, drafts), dim=1)
        v_logits, v_hidden = model.forward_verify(verify_ids, positions, 64, cache=cache)
        model.commit_dspark_main_block(v_hidden, positions, cache=cache)
        return torch.cat((drafts, v_logits.argmax(-1)), dim=1)

    rec_on = _check_det(f"tp4_b32_full_overlap_on_r{rank}", step_fn, n_replay=3)

    # Also test with decode_overlap_stream disabled!
    for blk in (*model.layers, *model.mtp):
        blk.ffn.decode_overlap_stream = None
    rec_off = _check_det(f"tp4_b32_full_overlap_off_r{rank}", step_fn, n_replay=3)

    if rank == 0:
        Path(out_dir, "b32.json").write_text(json.dumps({"overlap_on": rec_on, "overlap_off": rec_off}))

    del model
    nvlink_allreduce._CACHE.clear()
    torch.cuda.synchronize()
    dist.barrier()
    groups.close()
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_tp4_b32_dspark_graph_replay(tmp_path):
    """Exact 4-GPU batch=32 draft -> verify -> commit graph replay check with overlap stream ON vs OFF."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_deepseek_v41_tp4_gpu import _init_deterministic_state, _tiny_v41_args

    sd = _init_deterministic_state(_tiny_v41_args())
    sp = tmp_path / "sd.pt"
    torch.save(sd, sp)
    mp.spawn(_b32_worker, args=(f"file://{tmp_path}/rv", str(sp), str(tmp_path)), nprocs=4, join=True)
    res = json.loads((tmp_path / "b32.json").read_text())
    assert res["overlap_on"]["graph_eq"] and res["overlap_off"]["graph_eq"], f"b32 replay mismatch: {res}"
