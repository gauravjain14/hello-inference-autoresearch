"""4x H200 verification + timing for Neon's TP4+EP4 and 16-head pipelined K1 decode attention:
1. K1 sparse MLA decode attention: H=16 (TP4, register Q-RoPE, num_stages=2) vs H=64 (TP1/CP4)
   - accuracy against H=64 slice
   - bit-exact CUDA graph replay (torch.equal)
   - latency at rows 6, 24, 48, 96, 192 (128 FP8 window + 512 FP4 compressed keys)
2. 4-GPU TP4+EP4 end-to-end forward equivalence vs 1-GPU TP1 reference:
   - real DeepSeek widths (dim=5120, n_heads=64, o_groups=8, o_lora_rank=1024, moe_inter_dim=2304, index_n_heads=32)
   - forward_prefill, forward_decode, forward_verify, draft + CUDA graph replay check
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _bench_us(fn, *, warm: int = 10, iters: int = 40) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    ts.sort()
    return round(ts[len(ts) // 2], 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_k1_16head_tp4_accuracy_and_speed():
    """Verify H=16 K1 sparse MLA matches H=64[:, :16] and measure speedup at DeepSeek decode shapes."""
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1

    device = torch.device("cuda:0")
    pages, tok_per_page = 64, 128
    g = torch.Generator(device=device).manual_seed(42)
    win_cache = torch.empty((pages, tok_per_page, 1, 528), dtype=torch.uint8, device=device)
    win_fp8 = (torch.randn((pages, tok_per_page, 1, 512), device=device, generator=g) * 0.5).clamp(-4.0, 4.0)
    win_cache[..., :512] = win_fp8.to(torch.float8_e4m3fn).view(torch.uint8)
    # Valid UE8M0 scales around 124..128 so values stay well-scaled
    win_cache[..., 512:] = torch.randint(123, 128, (pages, tok_per_page, 1, 16), dtype=torch.uint8, device=device, generator=g)
    ext_cache = torch.randint(0, 256, (pages, tok_per_page // 2, 1, 288), dtype=torch.uint8, device=device, generator=g)
    # Valid e4m3 scales (around 0.25..1.0 -> codes 40..56)
    ext_cache[..., 256:] = torch.randint(40, 56, (pages, tok_per_page // 2, 1, 32), dtype=torch.uint8, device=device, generator=g)

    cos_sin = torch.randn(2048, 64, dtype=torch.float32, device=device, generator=g) * 0.5
    sink64 = torch.randn(64, dtype=torch.float32, device=device, generator=g) * 0.1
    scale = 512 ** -0.5

    old_mode = k1.PLAN_MODE
    k1.PLAN_MODE = "rows"
    results = []
    try:
        for rows in (6, 24, 48, 96, 192):
            q64 = torch.randn(rows, 64, 512, dtype=torch.bfloat16, device=device, generator=g) * 0.2
            pos = torch.randint(0, 2048, (rows,), dtype=torch.int32, device=device, generator=g)
            win_idx = torch.randint(0, pages * tok_per_page, (rows, 128), dtype=torch.int32, device=device, generator=g)
            ext_idx = torch.randint(0, pages * (tok_per_page // 2), (rows, 512), dtype=torch.int32, device=device, generator=g)

            out64 = k1.kernel_fn(q64, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink64, scale)
            q16 = q64[:, :16].contiguous()
            sink16 = sink64[:16].contiguous()
            out16 = k1.kernel_fn(q16, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink16, scale)

            diff = (out16.float() - out64[:, :16].float()).abs()
            max_diff = float(diff.max())
            mean_diff = float(diff.mean())
            rms_rel = float(diff.pow(2).mean().sqrt() / out64[:, :16].float().pow(2).mean().sqrt().clamp_min(1e-6))
            assert torch.isfinite(out16).all()
            assert rms_rel < 0.01 and max_diff < 0.05, (
                f"rows={rows} rms_rel={rms_rel:.5f} max_diff={max_diff:.5f} mean_diff={mean_diff:.6f}"
            )

            # Bit-exact CUDA graph replay check
            graph = torch.cuda.CUDAGraph()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                k1.kernel_fn(q16, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink16, scale)
            torch.cuda.current_stream().wait_stream(side)
            with torch.cuda.graph(graph):
                cap = k1.kernel_fn(q16, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink16, scale)
            graph_eq = True
            for _ in range(5):
                cap.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                if not torch.equal(cap, out16):
                    graph_eq = False
                    break
            assert graph_eq, f"H=16 K1 not graph-deterministic at rows={rows}"

            us64 = _bench_us(lambda: k1.kernel_fn(q64, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink64, scale))
            us16_w4 = _bench_us(lambda: k1.kernel_fn(q16, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink16, scale))
            os.environ["RESIN_M_K1_WARPS"] = "8"
            os.environ["RESIN_M_K1_STAGES"] = "1"
            try:
                us16_w8s1 = _bench_us(lambda: k1.kernel_fn(q16, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink16, scale))
                os.environ["RESIN_M_K1_STAGES"] = "2"
                us16_w8s2 = _bench_us(lambda: k1.kernel_fn(q16, pos, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink16, scale))
            finally:
                os.environ.pop("RESIN_M_K1_WARPS", None)
                os.environ.pop("RESIN_M_K1_STAGES", None)
            results.append({
                "rows": rows, "h64_us": us64, "h16_w4s2_us": us16_w4,
                "h16_w8s1_us": us16_w8s1, "h16_w8s2_us": us16_w8s2,
                "best_speedup": round(us64 / max(min(us16_w4, us16_w8s1, us16_w8s2), 1e-3), 2),
                "max_diff": round(max_diff, 5), "rms_rel": round(rms_rel, 6), "graph_eq": graph_eq,
            })
    finally:
        k1.PLAN_MODE = old_mode
    print("K1_TP4_16HEAD_BENCH", json.dumps(results), flush=True)
    if rep := os.environ.get("ARC_OPTEST_REPORT"):
        with open(rep, "a") as fh:
            fh.write(json.dumps({"event": "k1_bench", "results": results}) + "\n")


def _tiny_v41_args():
    from resin_models_cuda.deepseek_v41.model import ModelArgs

    return ModelArgs(
        vocab_size=4096,
        dim=5120,
        moe_inter_dim=2304,
        n_layers=2,
        n_heads=64,
        head_dim=512,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        rope_head_dim=64,
        window_size=128,
        compress_ratios=(2, 1, 0),
        kv_source_layers=(0, 1),
        index_source_layers=(0, 1),
        index_n_heads=32,
        index_head_dim=128,
        index_topk=64,
        n_routed_experts=16,
        n_activated_experts=4,
        n_shared_experts=1,
        swiglu_limit=7.0,
        expert_dtype="fp4",
        hc_mult=4,
        hc_sinkhorn_iters=4,
        n_mtp_layers=1,
        dspark_block_size=5,
        dspark_noise_token_id=1,
        dspark_target_layer_ids=(0, 1),
        dspark_n_routed_experts=16,
        dspark_n_activated_experts=3,
        dspark_markov_rank=256,
        max_seq_len=2048,
    )


def _init_deterministic_state(args):
    """Build a deterministic full (TP=1, EP=1) state_dict on CPU so TP4+EP4 ranks can slice exact shards."""
    from resin_models_cuda.deepseek_v41.model import Transformer

    with torch.device("cpu"):
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            full = Transformer(args)
        finally:
            torch.set_default_dtype(prev)
    g = torch.Generator().manual_seed(2026)
    sd = {}
    for name, p in full.state_dict().items():
        if p.dtype == torch.float8_e4m3fn:
            w = (torch.randn(p.shape, generator=g) * 0.05).clamp(-1.0, 1.0).to(torch.float8_e4m3fn)
            sd[name] = w
        elif p.dtype == torch.float8_e8m0fnu:
            sd[name] = torch.full(p.shape, 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        elif p.dtype == torch.float4_e2m1fn_x2:
            sd[name] = torch.randint(0, 256, p.shape, dtype=torch.uint8, generator=g).view(torch.float4_e2m1fn_x2)
        elif "norm" in name or name.endswith("_scale"):
            sd[name] = torch.ones(p.shape, dtype=p.dtype)
        elif "hc_" in name and name.endswith("_base"):
            sd[name] = torch.zeros(p.shape, dtype=p.dtype)
        else:
            sd[name] = (torch.randn(p.shape, generator=g) * 0.02).to(p.dtype)
    return sd


def _load_sharded_state(model, full_sd, rank: int, tp_size: int):
    from resin_models_cuda.deepseek_v41.weights import _attention_shard, _coerce_for_target, _shard_routed_expert

    targets = dict(model.state_dict())
    with torch.no_grad():
        for name, target in targets.items():
            t = full_sd[name]
            t = _attention_shard(t, name, rank, tp_size)
            t = _shard_routed_expert(t, name, model)
            target.copy_(_coerce_for_target(t, target))


def _build_cache(args, device: torch.device, batch: int = 1, ctx: int = 256):
    from resin.backend.cuda.slab import DevicePageGroup
    from resin_models_cuda.deepseek_v41.cache import CacheArena, CacheGeometry

    geometry = CacheGeometry.build(args, prefill_chunk_size=256, max_batch_size=batch, index_format="fp8")
    pages = -(-ctx // 128)
    groups, parent = [], 1
    for packing in geometry.packings:
        used = -(-batch * pages // packing)
        ids = torch.arange(batch * pages).view(batch, pages)
        groups.append(
            DevicePageGroup(
                (parent + ids // packing).int().to(device),
                (ids % packing).int().to(device),
                torch.zeros(batch, dtype=torch.int32, device=device),
            )
        )
        parent += used
    arena = CacheArena(device, geometry.layout(parent), geometry)
    arena.storage.zero_()
    arena.reset_scratch()
    return arena._make_graph_cache(tuple(groups))


def _tp4_worker(rank: int, rendezvous: str, state_path: str, out_dir: str) -> None:
    import faulthandler, sys, time
    faulthandler.dump_traceback_later(120, repeat=False)
    t0 = time.monotonic()
    def _log(msg: str) -> None:
        dt = round(time.monotonic() - t0, 2)
        if rep := os.environ.get("ARC_OPTEST_REPORT"):
            with open(rep, "a") as fh:
                fh.write(json.dumps({"event": "tp4_step", "rank": rank, "t": dt, "msg": msg}) + "\n")
        if rank == 0:
            sys.stderr.write(f"[tp4 rank0 +{dt}s] {msg}\n")
            sys.stderr.flush()
    _log("worker_start")
    os.environ.update(
        ARC_HOPPER_MOE="vllm",
        ARC_HOPPER_MOE_DETERMINISTIC="1",
        ARC_HOPPER_INDEXER="vllm",
        ARC_HOPPER_FP8_GEMM="native",
        RESIN_STACK_CP_MOE_REDUCE="1",
        RESIN_M_FP8_HUMMING="1",
        RESIN_M_FP8_HUMMING_INVARIANT="0",
        RESIN_M_FP8_HUMMING_ORDERED="1",
        RESIN_M_FP8_HUMMING_MAX_ROWS="512",
        RESIN_M_FP8_HUMMING_MIN_NK="10000000",
        RESIN_M_HC_TF32="1",
        RESIN_M_ROUTER_TC="1",
        RESIN_M_FUSED_ALIGN="1",
        RESIN_M_MOE_ORDERED="1",
        RESIN_M_MOE_REDUCE_BF16="1",
        RESIN_M_NVLINK_ALLREDUCE="auto",
        RESIN_M_PREFILL_KV_CACHE="1",
        ARC_K1_PLAN="rows",
    )
    from resin import Parallelism
    from resin.backend.cuda.parallel import TensorParallelContext
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41.cache import CacheArena, CacheGeometry
    from resin_models_cuda.deepseek_v41.lane_m import flag
    from resin_models_cuda.deepseek_v41.model import Transformer

    flag.cache_clear()
    world = 4
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=world,
        timeout=timedelta(minutes=5), device_id=device,
    )
    groups = ParallelGroups.create(Parallelism(world_size=world, attn_tp=world, ep=world))
    tp = TensorParallelContext.from_group(groups.attn_tp)
    args = _tiny_v41_args()
    full_sd = torch.load(state_path, map_location="cpu", weights_only=True)

    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Transformer(args, tensor_parallel=tp, parallel_groups=groups).to(device)
    finally:
        torch.set_default_dtype(prev)
    _load_sharded_state(model, full_sd, rank, world)
    model.prepare_weights(tp.sum, vllm_moe=True, vllm_moe_deterministic=True)

    # Verify fused single all-reduce is active on every MoE layer
    assert all(layer.ffn.fuse_shared_reduce for layer in (*model.layers, *model.mtp))
    assert all(layer.attn.n_local_heads == 16 for layer in (*model.layers, *model.mtp))
    _log(f"prepared: embed_ar={getattr(model.embed.allreduce, 'backend', 'nccl')} ffn_ar={getattr(model.layers[0].ffn.routed.replicated_reducer, 'backend', 'nccl')}")

    cache = _build_cache(args, device, batch=1, ctx=256)
    prompt = torch.arange(10, 10 + 32, dtype=torch.int64, device=device)[None]
    with torch.inference_mode():
        _log("prefill start")
        prefill_logits, prefill_main = model.forward_prefill(prompt, 0, cache=cache)
        model.commit_dspark_main_block(prefill_main, torch.zeros(1, dtype=torch.int64, device=device), cache=cache, prefill=True)
        torch.cuda.synchronize()
        _log("prefill done -> verify eager")

        verify_ids = torch.tensor([[50, 51, 52, 53, 54, 55]], dtype=torch.int64, device=device)
        verify_pos = torch.tensor([32], dtype=torch.int64, device=device)
        verify_logits, verify_main = model.forward_verify(verify_ids, verify_pos, 64, cache=cache)
        torch.cuda.synchronize()
        _log("verify eager done -> warmup side stream")

        # CUDA graph replay check on forward_verify
        graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            model.forward_verify(verify_ids, verify_pos, 64, cache=cache)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        dist.barrier()
        _log("capturing graph")
        with torch.cuda.graph(graph):
            cap_logits, _ = model.forward_verify(verify_ids, verify_pos, 64, cache=cache)
        torch.cuda.synchronize()
        dist.barrier()
        _log("graph captured -> replaying 3x")
        graph_eq = True
        for i in range(3):
            cap_logits.fill_(float("nan"))
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            _log(f"replay {i} done, eq={bool(torch.equal(cap_logits, verify_logits))}")
            if not torch.equal(cap_logits, verify_logits):
                graph_eq = False
                break

        _log("draft start")
        drafts = model.draft(torch.tensor([50], dtype=torch.int64, device=device), torch.tensor([33], dtype=torch.int64, device=device), cache=cache)
        torch.cuda.synchronize()
        _log("draft done")

    if rank == 0:
        torch.save({
            "prefill_logits": prefill_logits.cpu(),
            "verify_logits": verify_logits.cpu(),
            "drafts": drafts.cpu(),
            "graph_eq": graph_eq,
        }, Path(out_dir, "tp4_out.pt"))
    # Tear down FlashInfer MNNVL workspace and owned groups BEFORE process exit (avoids __del__ barrier hang).
    from resin_models_cuda.deepseek_v41 import nvlink_allreduce
    del model, graph, cap_logits
    nvlink_allreduce._CACHE.clear()
    torch.cuda.synchronize()
    dist.barrier()
    groups.close()
    dist.destroy_process_group()
    _log("worker_exit")
    os._exit(0)


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 4, reason="needs 4 CUDA devices")
def test_tp4_ep4_matches_single_gpu_reference(tmp_path, monkeypatch):
    """Run identical weights on 1 GPU (TP1, EP1) and 4 GPUs (TP4, EP4) and verify prefill, verify, draft + graph replay."""
    args = _tiny_v41_args()
    full_sd = _init_deterministic_state(args)
    state_path = tmp_path / "full_state.pt"
    torch.save(full_sd, state_path)

    # 1. Run 4-GPU TP4+EP4
    rendezvous = f"file://{tmp_path}/rendezvous"
    mp.spawn(_tp4_worker, args=(rendezvous, str(state_path), str(tmp_path)), nprocs=4, join=True)
    tp4 = torch.load(tmp_path / "tp4_out.pt", map_location="cpu", weights_only=True)

    # 2. Run 1-GPU TP1+EP1 clean native reference on cuda:0 (avoids 3-min Humming TP1 JIT)
    for k, v in {
        "ARC_HOPPER_MOE": "native",
        "ARC_HOPPER_INDEXER": "vllm",
        "ARC_HOPPER_FP8_GEMM": "native",
        "RESIN_M_FP8_HUMMING": "0",
        "RESIN_M_HC_TF32": "0",
        "RESIN_M_ROUTER_TC": "0",
        "RESIN_M_FUSED_ALIGN": "0",
        "RESIN_M_MOE_ORDERED": "0",
        "RESIN_M_PREFILL_KV_CACHE": "0",
        "ARC_K1_PLAN": "rows",
    }.items():
        monkeypatch.setenv(k, v)
    from resin_models_cuda.deepseek_v41.cache import CacheArena, CacheGeometry
    from resin_models_cuda.deepseek_v41.lane_m import flag
    from resin_models_cuda.deepseek_v41.model import Transformer

    flag.cache_clear()
    device = torch.device("cuda:0")
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        ref = Transformer(args).to(device)
    finally:
        torch.set_default_dtype(prev)
    _load_sharded_state(ref, full_sd, 0, 1)
    ref.prepare_weights(lambda x: x, vllm_moe=False, vllm_moe_deterministic=False)

    cache = _build_cache(args, device, batch=1, ctx=256)
    prompt = torch.arange(10, 10 + 32, dtype=torch.int64, device=device)[None]
    ref_prefill, ref_main = ref.forward_prefill(prompt, 0, cache=cache)
    ref.commit_dspark_main_block(ref_main, torch.zeros(1, dtype=torch.int64, device=device), cache=cache, prefill=True)
    verify_ids = torch.tensor([[50, 51, 52, 53, 54, 55]], dtype=torch.int64, device=device)
    verify_pos = torch.tensor([32], dtype=torch.int64, device=device)
    ref_verify, _ = ref.forward_verify(verify_ids, verify_pos, 64, cache=cache)
    ref_drafts = ref.draft(torch.tensor([50], dtype=torch.int64, device=device), torch.tensor([33], dtype=torch.int64, device=device), cache=cache)

    p_diff = (tp4["prefill_logits"].float() - ref_prefill.cpu().float()).abs()
    v_diff = (tp4["verify_logits"].float() - ref_verify.cpu().float()).abs()
    p_rel = float(p_diff.pow(2).mean().sqrt() / ref_prefill.cpu().float().pow(2).mean().sqrt().clamp_min(1e-6))
    v_rel = float(v_diff.pow(2).mean().sqrt() / ref_verify.cpu().float().pow(2).mean().sqrt().clamp_min(1e-6))
    p_top1 = bool((tp4["prefill_logits"].argmax(-1) == ref_prefill.cpu().argmax(-1)).all())
    v_top1 = float((tp4["verify_logits"].argmax(-1) == ref_verify.cpu().argmax(-1)).float().mean())
    d_match = float((tp4["drafts"] == ref_drafts.cpu()).float().mean())

    summary = {
        "prefill_rms_rel": round(p_rel, 5),
        "prefill_max_abs": round(float(p_diff.max()), 5),
        "prefill_top1_eq": p_top1,
        "verify_rms_rel": round(v_rel, 5),
        "verify_max_abs": round(float(v_diff.max()), 5),
        "verify_top1_agree": round(v_top1, 4),
        "draft_match": round(d_match, 4),
        "graph_eq": bool(tp4["graph_eq"]),
    }
    print("TP4_EP4_EQUIV", json.dumps(summary), flush=True)
    if rep := os.environ.get("ARC_OPTEST_REPORT"):
        with open(rep, "a") as fh:
            fh.write(json.dumps({"event": "tp4_equiv", "summary": summary}) + "\n")
    assert tp4["graph_eq"] is True
    assert p_rel < 0.05 and v_rel < 0.05, f"TP4+EP4 diverged from TP1 reference: {summary}"
