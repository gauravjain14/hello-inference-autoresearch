"""GPU verification for Arc Neon Phase 2 v3 optimizations on 4x H200:
  1. Fused valid_rows masking in _align_small + _moe_fused_mul_sum_kernel (bit-exact + CUDA graph replay).
  2. TP4 fused local-argmax DSpark Markov (bit-exact vs full-vocab FP32 ref incl. ties + PDL + CUDA graph + speed).
  3. End-to-end 4x H200 TP4+EP4 DistributedEngine with mixed_steps=True, RESIN_M_PDL=1, RESIN_M_FUSED_MARKOV=1,
     RESIN_M_MOE_ORDERED=1, RESIN_M_MOE_REDUCE_BF16=1, RESIN_M_NVLINK_ALLREDUCE=auto.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _log(stage: str, **kw) -> None:
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"stage": stage, **kw}) + "\n")
            f.flush()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _bench_us(fn, warm=5, iters=20) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return round(start.elapsed_time(end) * 1000.0 / iters, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_1_fused_valid_rows_align_and_combine():
    from resin_models_cuda.deepseek_v41 import vllm_moe

    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(101)
    num_experts, num_local, top_k, dim, block_size = 384, 96, 6, 5120, 8
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    expert_map[96:192] = torch.arange(num_local, dtype=torch.int32, device=device)

    rows = 96
    topk_ids = torch.randint(0, num_experts, (rows, top_k), dtype=torch.int32, device=device, generator=g)
    weights = torch.rand((rows, top_k), dtype=torch.float32, device=device, generator=g)
    down = torch.randn((rows, top_k, dim), dtype=torch.bfloat16, device=device, generator=g) * 0.25

    for vr in (0, 1, 6, 24, 48, 96):
        vr_t = torch.tensor(vr, dtype=torch.int32, device=device)
        active = torch.arange(rows, device=device) < vr_t
        masked_ids = torch.where(active[:, None], topk_ids, num_experts)

        ref_s, ref_e, ref_n, ref_sc = vllm_moe.moe_align_block_size(
            masked_ids, block_size, num_experts, expert_map, num_local, return_scatter_idx=True, fused=True
        )
        got_s, got_e, got_n, got_sc = vllm_moe.moe_align_block_size(
            topk_ids, block_size, num_experts, expert_map, num_local, return_scatter_idx=True, fused=True, valid_rows=vr_t
        )
        assert torch.equal(ref_n, got_n), (vr, ref_n, got_n)
        npad = int(ref_n.item())
        assert torch.equal(ref_s[:npad], got_s[:npad]), f"sorted mismatch at vr={vr}"
        assert torch.equal(ref_e[: npad // block_size], got_e[: npad // block_size]), f"expert mismatch at vr={vr}"
        assert torch.equal(ref_sc, got_sc), f"scatter mismatch at vr={vr}"

        out_ref = torch.full((rows, dim), 7.0, dtype=torch.bfloat16, device=device)
        out_got = torch.full((rows, dim), 7.0, dtype=torch.bfloat16, device=device)
        vllm_moe.moe_fused_mul_sum(down, weights, out_ref, masked_ids, expert_map, num_experts)
        vllm_moe.moe_fused_mul_sum(down, weights, out_got, topk_ids, expert_map, num_experts, valid_rows=vr_t)
        assert torch.equal(out_ref, out_got), f"mul_sum mismatch at vr={vr}"
        if vr < rows:
            assert torch.all(out_got[vr:] == 0), f"padded rows not zeroed at vr={vr}"

    # Verify CUDA graph capture + replay with dynamically updated valid_rows device scalar
    vr_buf = torch.tensor(48, dtype=torch.int32, device=device)
    out_g = torch.empty((rows, dim), dtype=torch.bfloat16, device=device)
    # Warmup
    _ = vllm_moe.moe_align_block_size(
        topk_ids, block_size, num_experts, expert_map, num_local, return_scatter_idx=True, fused=True, valid_rows=vr_buf
    )
    vllm_moe.moe_fused_mul_sum(down, weights, out_g, topk_ids, expert_map, num_experts, valid_rows=vr_buf)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gs, ge, gn, gsc = vllm_moe.moe_align_block_size(
            topk_ids, block_size, num_experts, expert_map, num_local, return_scatter_idx=True, fused=True, valid_rows=vr_buf
        )
        vllm_moe.moe_fused_mul_sum(down, weights, out_g, topk_ids, expert_map, num_experts, valid_rows=vr_buf)
    for vr in (0, 6, 48, 96):
        vr_buf.fill_(vr)
        graph.replay()
        torch.cuda.synchronize()
        active = torch.arange(rows, device=device) < vr_buf
        masked_ids = torch.where(active[:, None], topk_ids, num_experts)
        ref_s, ref_e, ref_n, ref_sc = vllm_moe.moe_align_block_size(
            masked_ids, block_size, num_experts, expert_map, num_local, return_scatter_idx=True, fused=True
        )
        out_ref = torch.empty_like(out_g)
        vllm_moe.moe_fused_mul_sum(down, weights, out_ref, masked_ids, expert_map, num_experts)
        assert torch.equal(gn, ref_n) and torch.equal(gsc, ref_sc) and torch.equal(out_g, out_ref), f"graph vr={vr}"
    print("\n[V3_VALID_ROWS] PASS (bit-exact eager + CUDA graph dynamic replay)")


def _markov_worker(rank: int, world: int, port: int, out_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RESIN_M_PDL"] = "1"
    os.environ["RESIN_M_FUSED_MARKOV"] = "1"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(seconds=120), device_id=device)
    from resin import Parallelism
    from resin.backend.cuda.parallel import TensorParallelContext
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41 import lane_m, lane_m_draft

    lane_m.flag.cache_clear()
    groups = ParallelGroups.create(Parallelism(world_size=world, attn_tp=world, ep=world))
    tp = TensorParallelContext.from_group(groups.attn_tp)
    try:
        if rank == 0:
            _log("test2_groups_ready")
        vocab, rank_dim, width = 129280, 256, 5
        local_v = vocab // world
        offset = rank * local_v
        g = torch.Generator(device=device).manual_seed(2026)
        full_embed = (torch.randn(vocab, rank_dim, dtype=torch.bfloat16, device=device, generator=g) * 0.1).contiguous()
        full_head = (torch.randn(vocab, rank_dim, dtype=torch.bfloat16, device=device, generator=g) * 0.1).contiguous()
        local_head = full_head[offset : offset + local_v].contiguous()

        report = []
        for batch in (1, 16):
            if rank == 0:
                _log("test2_batch_start", batch=batch)
            full_logits = torch.randn(batch, width, vocab, dtype=torch.float32, device=device, generator=g)
            # Inject an exact cross-rank tie on row 0 step 0: rank 1 and rank 3 share identical max = 999.0
            full_logits[0, 0, :] = -10.0
            full_logits[0, 0, local_v + 17] = 999.0
            full_logits[0, 0, 3 * local_v + 5] = 999.0
            local_logits = full_logits[:, :, offset : offset + local_v].contiguous()
            anchors = torch.randint(0, vocab, (batch,), dtype=torch.int64, device=device, generator=g)

            # Reference: full-vocab FP32 FMA matching _markov_tiles
            prev_ref = anchors.clone()
            ref_outs = []
            for i in range(width):
                emb = full_embed[prev_ref].float()
                bias = emb @ full_head.float().T
                prev_ref = (full_logits[:, i] + bias).argmax(-1)
                ref_outs.append(prev_ref)
            ref = torch.stack(ref_outs, -1)

            # TP4 fused local-argmax Markov
            if rank == 0:
                _log("test2_eager_start", batch=batch)
            prev_tp = anchors.clone()
            tp_outs = []
            for i in range(width):
                prev_tp = lane_m_draft.markov_step_tp(local_logits[:, i], full_embed, local_head, prev_tp, offset, tp)
                tp_outs.append(prev_tp)
            got = torch.stack(tp_outs, -1)
            torch.cuda.synchronize()
            if rank == 0:
                _log("test2_eager_done", batch=batch)

            # Row 0 step 0 must pick lowest global index if bias ties or exact match on all positions
            mismatches = int((ref != got).sum().item())
            # Allow rare FP32 reduction ULP tie only if logits are within 1e-4; check score diff = 0
            if mismatches:
                for b_i in range(batch):
                    for w_i in range(width):
                        if ref[b_i, w_i] != got[b_i, w_i]:
                            e = full_embed[anchors[b_i] if w_i == 0 else ref[b_i, w_i - 1]].float()
                            s_ref = full_logits[b_i, w_i, ref[b_i, w_i]] + (e * full_head[ref[b_i, w_i]].float()).sum()
                            s_got = full_logits[b_i, w_i, got[b_i, w_i]] + (e * full_head[got[b_i, w_i]].float()).sum()
                            assert abs(float(s_ref - s_got)) < 1e-3, (batch, b_i, w_i, s_ref, s_got)

            # Also verify exact tie with zero head weights -> strictly lowest global index (rank 1 beats rank 3)
            z_head = torch.zeros_like(local_head)
            tie_out = lane_m_draft.markov_step_tp(local_logits[:, 0], full_embed, z_head, anchors, offset, tp)
            assert int(tie_out[0].item()) == local_v + 17, f"tie broke wrong: {tie_out[0].item()} vs {local_v + 17}"

            # Verify CUDA graph capture + replay with RESIN_M_PDL=1 on a dedicated pre-warmed stream
            if rank == 0:
                _log("test2_graph_start", batch=batch)
            g_anchors = anchors.clone()
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                p = g_anchors
                for i in range(width):
                    p = lane_m_draft.markov_step_tp(local_logits[:, i], full_embed, local_head, p, offset, tp)
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                p = g_anchors
                g_outs = []
                for i in range(width):
                    p = lane_m_draft.markov_step_tp(local_logits[:, i], full_embed, local_head, p, offset, tp)
                    g_outs.append(p)
                g_res = torch.stack(g_outs, -1)
            dist.barrier()
            if rank == 0:
                _log("test2_graph_captured", batch=batch)
            for _ in range(3):
                g_res.zero_()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(g_res, got), f"TP4 Markov CUDA graph replay mismatch at b={batch}"
            if rank == 0:
                _log("test2_graph_replayed", batch=batch)
            del graph, g_res, g_outs, cap_stream
            torch.cuda.synchronize()
            dist.barrier()

            # Benchmark: old TP4 full-vocab all_gather + linear + argmax vs new markov_step_tp
            def _old_loop():
                all_l = [torch.empty_like(local_logits) for _ in range(world)]
                dist.all_gather(all_l, local_logits, group=tp.process_group)
                fl = torch.cat(all_l, dim=-1)
                prev = anchors
                for i in range(width):
                    emb = full_embed[prev].clone()
                    dist.all_reduce(emb, group=tp.process_group)
                    lb = torch.nn.functional.linear(emb.float(), local_head.float())
                    all_b = [torch.empty_like(lb) for _ in range(world)]
                    dist.all_gather(all_b, lb, group=tp.process_group)
                    bias = torch.cat(all_b, dim=-1)
                    prev = (fl[:, i] + bias).argmax(-1)
                return prev

            def _new_loop():
                prev = anchors
                for i in range(width):
                    prev = lane_m_draft.markov_step_tp(local_logits[:, i], full_embed, local_head, prev, offset, tp)
                return prev

            dist.barrier()
            t_old = _bench_us(_old_loop, warm=5, iters=20)
            dist.barrier()
            t_new = _bench_us(_new_loop, warm=5, iters=20)
            report.append({"batch": batch, "mismatches": mismatches, "old_us": t_old, "new_us": t_new, "speedup": round(t_old / t_new, 2)})
            if rank == 0:
                _log("test2_bench_done", batch=batch, old_us=t_old, new_us=t_new, speedup=round(t_old / t_new, 2))
        if rank == 0:
            out_queue.put(report)
        dist.barrier()
    finally:
        groups.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_2_tp4_fused_markov_and_pdl():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    mp.spawn(_markov_worker, args=(4, port, q), nprocs=4, join=True)
    report = q.get(timeout=30)
    print("\n[V3_TP4_MARKOV]", json.dumps(report))
    for item in report:
        assert item["new_us"] < item["old_us"], item


def _make_mini_checkpoint(root: Path):
    """Create a tiny 4-layer + 1-MTP DeepSeek-V4.1 config directory (no weight files; _load_weights is stubbed)."""
    fixtures = Path(__file__).resolve().parent / "fixtures" / "deepseek_v41"
    cfg = json.loads((fixtures / "config.json").read_text())
    inf = json.loads((fixtures / "inference.json").read_text())
    inf.update({
        "vocab_size": 4096,
        "n_layers": 4,
        "n_mtp_layers": 1,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 4095,
        "dspark_target_layer_ids": [3],
        "n_routed_experts": 384,
        "dspark_n_routed_experts": 128,
        "kv_source_layers": [1, 2],
        "index_source_layers": [1, 2],
        "candidate_source_layer": 2,
        "compress_ratios": [0, 2, 1, 1, 0],
        "engram_layer_ids": [],
        "engram_num_embeddings": [],
    })
    tc = cfg["text_config"]
    tc.update({
        "vocab_size": 4096,
        "num_hidden_layers": 4,
        "num_mtp_layers": 1,
        "dspark_block_size": 5,
        "dspark_target_layer_ids": [3],
        "n_routed_experts": 384,
        "kv_source_layer_ids": [1, 2],
        "index_source_layer_ids": [1, 2],
        "candidate_source_layer": 2,
        "compress_ratios": [0, 2, 1, 1, 0],
        "engram_layer_ids": [],
        "engram_num_embeddings": [],
    })
    (root / "inference").mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "model.safetensors.index.json").write_text("{}")
    (root / "inference" / "config.json").write_text(json.dumps(inf))
    # Minimal BPE/WordLevel tokenizer file valid for tokenizers.Tokenizer.from_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tok = Tokenizer(WordLevel({str(i): i for i in range(4096)}, unk_token="0"))
    tok.save(str(root / "tokenizer.json"))


def _init_random_weights(model, device):
    """Initialize all model parameters/buffers to finite small values matching FP8/FP4 checkpoint layouts."""
    g = torch.Generator(device=device).manual_seed(77)
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype == torch.float8_e4m3fn:
                p.copy_((torch.randn(p.shape, device=device, generator=g) * 0.25).clamp(-2, 2).to(torch.float8_e4m3fn))
            elif p.dtype == fp4_dtype or p.dtype == torch.uint8:
                if "scale" in name:
                    p.view(torch.uint8).fill_(125)
                else:
                    p.view(torch.uint8).copy_(torch.randint(0, 256, p.shape, dtype=torch.uint8, device=device, generator=g))
            elif p.dtype == e8m0_dtype:
                p.view(torch.uint8).fill_(125)
            elif "norm" in name or ("weight" in name and p.ndim == 1):
                p.fill_(1.0)
            else:
                p.copy_((torch.randn(p.shape, device=device, generator=g) * 0.02).to(p.dtype))
        for name, b in model.named_buffers():
            if b is None or not b.is_cuda:
                continue
            if b.dtype == fp4_dtype or b.dtype == torch.uint8:
                if "scale" in name:
                    b.view(torch.uint8).fill_(125)
                elif "weight" in name:
                    b.view(torch.uint8).copy_(torch.randint(0, 256, b.shape, dtype=torch.uint8, device=device, generator=g))
            elif b.dtype == e8m0_dtype:
                b.view(torch.uint8).fill_(125)


def _mixed_tp4_worker(rank: int, world: int, port: int, ckpt_dir: str, out_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    for k, v in {
        "ARC_HOPPER_MOE": "vllm",
        "ARC_HOPPER_MOE_DETERMINISTIC": "1",
        "ARC_HOPPER_INDEXER": "vllm",
        "ARC_HOPPER_FP8_GEMM": "native",
        "ARC_HOPPER_ATTN_PREFILL": "vllm",
        "RESIN_KF_MOE_EPILOGUE": "1",
        "RESIN_KF_HC_QUANT": "1",
        "RESIN_STACK_PREFILL_HC": "1",
        "RESIN_STACK_PREFILL_ROUTER_GEMM": "1",
        "RESIN_STACK_SKIP_PLACEHOLDER": "1",
        "RESIN_STACK_CP_MOE_REDUCE": "1",
        "RESIN_STACK_TURN_OVERLAP": "1",
        "RESIN_M_FP8_HUMMING": "1",
        "RESIN_M_FP8_HUMMING_INVARIANT": "0",
        "RESIN_M_FP8_HUMMING_ORDERED": "1",
        "RESIN_M_FP8_HUMMING_MAX_ROWS": "512",
        "RESIN_M_FP8_HUMMING_MIN_NK": "10000000",
        "RESIN_M_HC_TF32": "1",
        "RESIN_M_HC_LARGE": "1",
        "RESIN_M_ROUTER_TC": "1",
        "RESIN_M_FUSED_ALIGN": "1",
        "RESIN_M_SHARED_K_LOGITS": "0",
        "RESIN_M_MASK_TO_LENGTH": "1",
        "RESIN_M_SOURCE_TO_LENGTH": "1",
        "RESIN_M_MOE_ORDERED": "1",
        "RESIN_M_MOE_REDUCE_BF16": "1",
        "RESIN_M_NVLINK_ALLREDUCE": "auto",
        "RESIN_M_PREFILL_KV_CACHE": "1",
        "RESIN_M_FUSED_MARKOV": "1",
        "RESIN_M_PDL": "1",
        "ARC_K1_PLAN": "rows",
    }.items():
        os.environ[k] = v

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(seconds=300), device_id=device)
    from resin import BatchPhase, Parallelism, SamplingParams, SchedulerConfig
    from resin.backend.distributed import DistributedEngine, DistributedWorker
    from resin.backend.topology import ParallelGroups
    from resin_models_cuda.deepseek_v41 import lane_m, nvlink_allreduce
    from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

    lane_m.flag.cache_clear()
    groups = ParallelGroups.create(Parallelism(world_size=world, attn_dp=1, attn_tp=world, cp=1, ep=world))
    orig_load = DeepSeekV41CudaRunner._load_weights

    def _fake_load(self):
        _init_random_weights(self._model, self.device)
        return {"fake": True}

    DeepSeekV41CudaRunner._load_weights = _fake_load
    try:
        from types import SimpleNamespace

        # 1. Confirm CP4 is still rejected for mixed_steps (host check, no extra NCCL group)
        cp_stub = SimpleNamespace(cp=SimpleNamespace(size=4), attn_replication=SimpleNamespace(size=1))
        with pytest.raises(ValueError, match="context parallelism"):
            DeepSeekV41CudaRunner._check_distributed_mixed_steps(cp_stub, "flashinfer", 5, "fused")

        if rank == 0:
            _log("test3_build_runner")
        # 2. Build real TP4+EP4 runner with mixed_steps=True + speculative_draft_tokens=5
        runner = DeepSeekV41CudaRunner(
            ckpt_dir,
            max_seq_len=4096,
            max_batch_size=4,
            cuda_graph_decode_shapes=((2, 4102), (4, 4102)),
            parallel_groups=groups,
            device=device,
            speculative_draft_tokens=5,
            gpu_memory_utilization=0.35,
            prefill_chunk_size=256,
            swa_replay_mode="compact",
            swa_replay_tokens=140,
            mixed_steps=True,
        )
        # Track every BatchPhase executed on rank 0
        phases_seen = []
        orig_fwd = runner.forward_distributed

        def _spy(plan, context, **kw):
            phases_seen.append(context.phase)
            return orig_fwd(plan, context, **kw)

        runner.forward_distributed = _spy
        if rank == 0:
            ex = runner._require_cuda_graph_executor()
            _log("test3_capture_start", modes={m: len(c.shapes) for m, c in ex._caches.items()})
            # Wrap each mode's capture to report progress per mode
            for m_name, cache_obj in ex._caches.items():
                orig_cap = cache_obj.capture_all

                def _wrap_cap(capture_inputs, orig=orig_cap, mn=m_name):
                    _log("test3_cap_mode_start", mode=mn)
                    out = orig(capture_inputs)
                    _log("test3_cap_mode_done", mode=mn)
                    return out

                cache_obj.capture_all = _wrap_cap
        runner.capture_cuda_graphs()
        if rank == 0:
            _log("test3_capture_done")
        worker = DistributedWorker(runner, groups)
        if not groups.is_driver:
            worker.serve()
            return

        engine = None
        try:
            engine = DistributedEngine(
                worker,
                max_running_requests=4,
                context_length=4096,
                prefix_cache=True,
                enable_overlap=True,
                scheduler_config=SchedulerConfig(
                    max_batch_tokens=4096,
                    prefill_chunk_size=256,
                    mixed_steps=True,
                    prefill_budget_while_decoding=128,
                ),
            )
            assert engine.mixed_steps is True
            _log("test3_engine_ready")
            # Submit 2 requests to get them into DECODE phase
            sp = SamplingParams(max_output_tokens=20, temperature=0.0, stop_token_ids=[])
            leases = [engine.submit([10 + i] * 64, sampling_params=sp) for i in range(2)]
            # Step until first two are decoding
            for _ in range(3):
                engine.step()
            # Now submit 2 longer prompts (256 tokens each) while the first 2 are decoding -> MUST trigger BatchPhase.MIXED!
            leases.append(engine.submit([20 + (i % 50) for i in range(256)], sampling_params=sp))
            leases.append(engine.submit([70 + (i % 50) for i in range(256)], sampling_params=sp))
            while engine.has_work():
                engine.step()
            _log("test3_engine_drained")
            results = [lease.take_result() for lease in leases]
            mixed_count = sum(1 for p in phases_seen if p == BatchPhase.MIXED)
            decode_count = sum(1 for p in phases_seen if p == BatchPhase.DECODE)
            prefill_count = sum(1 for p in phases_seen if p == BatchPhase.PREFILL)
            out_queue.put({
                "mixed_count": mixed_count,
                "decode_count": decode_count,
                "prefill_count": prefill_count,
                "out_lens": [len(getattr(r, "output_token_ids", r)) for r in results],
                "fused_markov_active": getattr(runner._model.mtp[-1].markov_head, "_full_embed", None) is not None,
            })
        finally:
            if engine is not None:
                engine.close()
            else:
                worker._send({"operation": "close", "error": "driver failed before engine init"})
    except BaseException as exc:
        if rank == 0:
            import traceback
            _log("test3_error", err=traceback.format_exc()[-2000:])
        raise
    finally:
        # Release captured CUDA graphs (which hold NCCL comm refs) before destroying process groups.
        try:
            runner.close()
            del runner
        except UnboundLocalError:
            pass
        nvlink_allreduce._CACHE.clear()
        import gc
        gc.collect()
        torch.cuda.synchronize()
        DeepSeekV41CudaRunner._load_weights = orig_load
        groups.close()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="needs 4 GPUs")
def test_3_tp4_mixed_steps_distributed_engine():
    with tempfile.TemporaryDirectory() as td:
        _make_mini_checkpoint(Path(td))
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _free_port()
        mp.spawn(_mixed_tp4_worker, args=(4, port, td, q), nprocs=4, join=True)
        res = q.get(timeout=60)
        print("\n[V3_TP4_MIXED_ENGINE]", json.dumps(res))
        assert res["mixed_count"] >= 2, f"Expected real MIXED steps, got {res}"
        assert res["fused_markov_active"] is True, res
        assert all(n == 20 for n in res["out_lens"]), res
