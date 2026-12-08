"""Run Qwen4 shifted MTP QSA, packed 288 KiB FlashInfer, zero-JIT, and spec-batch bench on H200."""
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
    shim.fixture = lambda fn: fn
    shim.importorskip = importlib.import_module
    shim.raises = _raises
    sys.modules["pytest"] = shim


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_resin_shim():
    import enum
    import types
    from dataclasses import dataclass
    from types import SimpleNamespace

    class _Family(enum.Enum):
        HISTORY = 0
        STATE = 1

    class _Retention(enum.Enum):
        FULL = 0
        WINDOW = 1

    @dataclass(frozen=True)
    class _GroupLayout:
        block_tokens: int
        blocks_per_slab: int
        family: _Family = _Family.HISTORY
        retention: _Retention = _Retention.FULL
        window_resident_block_count: int | None = None

    @dataclass(frozen=True)
    class _CacheLayout:
        parent_capacity: int
        groups: list[_GroupLayout]
        decode_write_extra_tokens: int = 0

    def _mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    def _pkg(name):
        return _mod(name, __path__=[])

    fakes = {
        "resin": _mod(
            "resin",
            CacheGroupFamily=_Family,
            CacheGroupLayout=_GroupLayout,
            CacheLayout=_CacheLayout,
            CacheRetention=_Retention,
            __path__=[],
        ),
        "resin.backend": _pkg("resin.backend"),
        "resin.backend.cuda": _pkg("resin.backend.cuda"),
        "resin.backend.plans": _mod("p", PagedCachePlan=object),
        "resin.backend.resources": _mod(
            "r", CachePoolBinding=lambda layout, resource="": SimpleNamespace(layout=layout)
        ),
        "resin.models": _pkg("resin.models"),
        "resin.models.qwen3_5": _pkg("resin.models.qwen3_5"),
        "resin.models.qwen3_5.config": _mod("c", Qwen35Config=object),
        "resin_models_cuda": _pkg("resin_models_cuda"),
        "resin_models_cuda.qwen3_5": _pkg("resin_models_cuda.qwen3_5"),
        "resin_models_cuda.qwen4": _pkg("resin_models_cuda.qwen4"),
    }
    sys.modules.update(fakes)
    resin_root = ROOT / "engine/resin/resin"
    cuda_root = ROOT / "engine/resin/models/cuda/resin_models_cuda"
    for name, path in (
        ("resin.backend.cache_storage", resin_root / "backend/cache_storage.py"),
        ("resin.backend.cuda.slab", resin_root / "backend/cuda/slab.py"),
        ("resin_models_cuda.qwen3_5.cache", cuda_root / "qwen3_5/cache.py"),
        ("resin_models_cuda.qwen3_5.attention", cuda_root / "qwen3_5/attention.py"),
        ("resin_models_cuda.qwen4.config", cuda_root / "qwen4/config.py"),
        ("resin_models_cuda.qwen4.packing", cuda_root / "qwen4/packing.py"),
        ("resin_models_cuda.qwen4.cache", cuda_root / "qwen4/cache.py"),
        ("resin_models_cuda.qwen4.pdl", cuda_root / "qwen4/pdl.py"),
        ("resin_models_cuda.qwen4.qsa_decode", cuda_root / "qwen4/qsa_decode.py"),
        ("resin_models_cuda.qwen4.qsa_scores", cuda_root / "qwen4/qsa_scores.py"),
        ("resin_models_cuda.qwen4.moe", cuda_root / "qwen4/moe.py"),
        ("resin_models_cuda.qwen4.moe_decode", cuda_root / "qwen4/moe_decode.py"),
    ):
        load(path, name)


def test_packed_mtp_flashinfer():
    """Verify packed 288 KiB MTP_GROUP layout (224 blocks/slab) and FlashInfer prefill if available."""
    from resin_models_cuda.qwen4.cache import (
        MTP_GROUP,
        Qwen4CacheArena,
        Qwen4CacheGeometry,
    )
    from resin_models_cuda.qwen4.config import Qwen4Config

    cfg = Qwen4Config(
        vocab_size=128,
        hidden_size=2048,
        num_hidden_layers=40,
        layer_types=tuple(
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
        ),
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rotary_dim=64,
        rope_theta=1000000.0,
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
        ple_layer_ids=(1,),
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=128,
        seed=1234,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=0,
    )
    geom = Qwen4CacheGeometry.from_config(cfg, include_mtp=True)
    assert geom.mtp_block_bytes == 288 * 1024, f"got {geom.mtp_block_bytes}"
    assert geom.mtp_blocks_per_slab == 224, f"got {geom.mtp_blocks_per_slab}"
    assert geom.slab_bytes == 64512 * 1024, f"got {geom.slab_bytes}"

    arena = Qwen4CacheArena("cuda", geom.layout(2), geom, max_batch_size=2)
    cache = arena.graph_cache(batch_size=1, sequence_capacity=512)
    cache.groups[MTP_GROUP].slab_ids.fill_(1)
    cache.groups[MTP_GROUP].slotnums.copy_(torch.tensor([[5, 19, 103, 0]], dtype=torch.int32, device="cuda"))
    cache.groups[MTP_GROUP].first_blocks.zero_()

    g = torch.Generator(device="cuda").manual_seed(42)
    seq_len = 300
    q = torch.randn((1, seq_len, 16, 256), dtype=torch.bfloat16, device="cuda", generator=g)
    k = torch.randn((1, seq_len, 2, 256), dtype=torch.bfloat16, device="cuda", generator=g)
    v = torch.randn((1, seq_len, 2, 256), dtype=torch.bfloat16, device="cuda", generator=g)
    idx_k = torch.randn((1, seq_len, 128), dtype=torch.bfloat16, device="cuda", generator=g)
    p0, o0 = cache.kv_page_locations(MTP_GROUP, 0, torch.tensor([[0]], device="cuda"))
    mtp_k, mtp_v = cache.kv_tensors(MTP_GROUP)
    mtp_k[p0, o0] = 1e4
    mtp_v[p0, o0] = 1e4
    phys = torch.arange(1, seq_len + 1, device="cuda")[None]
    pages, offs = cache.kv_page_locations(MTP_GROUP, 0, phys)
    mtp_k[pages, offs] = k
    mtp_v[pages, offs] = v
    idx_locs = cache.index_key_rows(0, phys, group=MTP_GROUP)
    cache.index_rows[idx_locs] = idx_k
    assert torch.equal(mtp_k[pages, offs], k)
    assert torch.equal(mtp_v[pages, offs], v)
    assert torch.equal(cache.index_rows[idx_locs], idx_k)

    info = {"mtp_blocks_per_slab": geom.mtp_blocks_per_slab, "stride0": mtp_k.stride(0)}
    try:
        import flashinfer  # noqa: F401
        from resin_models_cuda.qwen3_5.attention import PagedAttentionRuntime
    except ImportError:
        info["flashinfer_installed"] = False
        return info

    info["flashinfer_installed"] = True
    rt = PagedAttentionRuntime(
        torch.device("cuda"),
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        workspace_bytes=128 * 1024 * 1024,
    )
    prepared = rt.prepare(
        cache.mtp_view(),
        group_index=MTP_GROUP,
        layer_count=1,
        sequence_lengths=torch.tensor([seq_len + 1], dtype=torch.long, device="cuda"),
        tokens=seq_len,
        softmax_scale=256**-0.5,
        query_lengths=(seq_len,),
    )
    got = prepared.run(q, 0).float()

    qf = q[0].transpose(0, 1).float()
    kf = k[0].repeat_interleave(8, dim=1).transpose(0, 1).float()
    vf = v[0].repeat_interleave(8, dim=1).transpose(0, 1).float()
    mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device="cuda"), diagonal=1)
    attn = torch.softmax(torch.matmul(qf, kf.transpose(-1, -2)) * (256**-0.5) + mask, dim=-1)
    ref = torch.matmul(attn, vf).transpose(0, 1)[None]
    err = (got - ref).abs().max().item()
    assert err < 2e-2, f"FlashInfer packed MTP mismatch: max err {err}"
    info["flashinfer_max_err"] = round(err, 5)
    return info


def test_zero_jit_recompiles():
    """Verify 0 Triton JIT recompilations across varied prompt/decode shapes after 1 warmup."""
    from resin_models_cuda.qwen4 import moe, qsa_decode, qsa_scores

    device = torch.device("cuda")
    # 1. Warm up qsa_decode (prompt force_splits=1 + decode pdl=True all SPLITS_POW2)
    packed = torch.zeros(4 * 147456, dtype=torch.bfloat16, device=device)
    stride = (147456, 2 * 256, 256, 1)
    keys = torch.as_strided(packed, (4, 128, 2, 256), stride, storage_offset=0)
    vals = torch.as_strided(packed, (4, 128, 2, 256), stride, storage_offset=128 * 2 * 256)
    u1 = torch.zeros((1, 512), dtype=torch.long, device=device)
    q1 = torch.randn((1, 16, 256), dtype=torch.bfloat16, device=device)
    q3 = torch.randn((3, 16, 256), dtype=torch.bfloat16, device=device)
    sel1 = torch.zeros((1, 1), dtype=torch.long, device=device)
    sel3 = torch.zeros((3, 1), dtype=torch.long, device=device)
    p1 = torch.tensor([3], dtype=torch.long, device=device)
    p3 = torch.tensor([3, 3, 3], dtype=torch.long, device=device)
    # Warmup
    qsa_decode.qsa_decode(q3, q3, keys, vals, u1, 0, sel3, p3, scale=256**-0.5, block=4, pdl=False, shift=1, force_splits=1)
    qsa_decode.qsa_decode(q1, q1, keys, vals, u1, 0, sel1, p1, scale=256**-0.5, block=4, pdl=True, shift=1)
    for s in (1, 2, 4, 8, 16, 32, 64, 128):
        qsa_decode.qsa_decode(q3, q3, keys, vals, u1, 0, sel3, p3, scale=256**-0.5, block=4, pdl=True, shift=1, force_splits=s)
    torch.cuda.synchronize()

    timings = {}
    # Prompt tails (previously triggered 500-1200 ms compiles!)
    for rows, top in ((26, 512), (39, 512), (54, 512), (62, 512), (140, 512), (203, 512), (877, 512), (1024, 512)):
        q = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device=device)
        sel = torch.zeros((rows, top), dtype=torch.long, device=device)
        pos = torch.full((rows,), 400, dtype=torch.long, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        qsa_decode.qsa_decode(q, q, keys, vals, u1, 0, sel, pos, scale=256**-0.5, block=4, pdl=False, shift=1, force_splits=1)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        timings[f"qsa_prompt_r{rows}_t{top}"] = round(ms, 3)
        assert ms < 25.0, f"JIT stall in qsa_prompt r={rows}: {ms:.1f} ms"

    # Eager _initialize_drafts varied top (previously 500 ms per unique top!)
    for rows, top in ((1, 101), (1, 102), (1, 250), (1, 512), (2, 101), (5, 512), (8, 512)):
        q = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device=device)
        u = torch.zeros((rows, 512), dtype=torch.long, device=device)
        sel = torch.zeros((rows, top), dtype=torch.long, device=device)
        pos = torch.full((rows,), top * 4 + 2, dtype=torch.long, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        qsa_decode.qsa_decode(q, q, keys, vals, u, 0, sel, pos, scale=256**-0.5, block=4, pdl=True, shift=1)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        timings[f"qsa_decode_r{rows}_t{top}"] = round(ms, 3)
        assert ms < 25.0, f"JIT stall in qsa_decode r={rows} top={top}: {ms:.1f} ms"

    # 2. block_scores varied num_blocks (previously 650 ms on %16 != 0!)
    idx_rows = torch.zeros((1024, 128), dtype=torch.bfloat16, device=device)
    nw = torch.zeros((128,), dtype=torch.bfloat16, device=device)
    iq = torch.randn((1, 4, 128), dtype=torch.bfloat16, device=device)
    pr = torch.zeros((1, 1024), dtype=torch.long, device=device)
    c1 = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
    qsa_scores.block_scores(idx_rows, pr, 0, iq, p1, nw, 1e-6, c1, c1, 4, shift=1)
    torch.cuda.synchronize()
    for nb in (101, 102, 12271, 25584):
        c = torch.zeros((nb, 64), dtype=torch.bfloat16, device=device)
        pos = torch.tensor([nb * 4 - 1], dtype=torch.long, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        qsa_scores.block_scores(idx_rows, pr, 0, iq, pos, nw, 1e-6, c, c, 4, shift=1)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        timings[f"block_scores_nb{nb}"] = round(ms, 3)
        assert ms < 25.0, f"JIT stall in block_scores nb={nb}: {ms:.1f} ms"

    # 3. moe.py fused_experts_fp8 varied odd/even T (previously 1500 ms on odd T!)
    w13 = torch.zeros((256, 1024, 2048), dtype=torch.float8_e4m3fn, device=device)
    w13s = torch.ones((256, 8, 16), dtype=torch.float32, device=device)
    w2 = torch.zeros((256, 2048, 512), dtype=torch.float8_e4m3fn, device=device)
    w2s = torch.ones((256, 16, 4), dtype=torch.float32, device=device)
    # Warm up both tile sizes (routes <= 1024 -> T=64, routes > 1024 -> T=256)
    for t_warm in (64, 256):
        h = torch.randn((t_warm, 2048), dtype=torch.bfloat16, device=device)
        tw = torch.full((t_warm, 8), 0.125, dtype=torch.float32, device=device)
        ti = torch.randint(0, 256, (t_warm, 8), device=device)
        moe.fused_experts_fp8(h, w13, w13s, w2, w2s, tw, ti, h)
    torch.cuda.synchronize()
    for t_val in (18, 24, 36, 48, 203, 1164, 2102, 2925):
        h = torch.randn((t_val, 2048), dtype=torch.bfloat16, device=device)
        tw = torch.full((t_val, 8), 0.125, dtype=torch.float32, device=device)
        ti = torch.randint(0, 256, (t_val, 8), device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        moe.fused_experts_fp8(h, w13, w13s, w2, w2s, tw, ti, h)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        timings[f"moe_T{t_val}"] = round(ms, 3)
        assert ms < 50.0, f"JIT stall in moe T={t_val}: {ms:.1f} ms"
    return timings


def bench_moe_spec_batch():
    """Compare per-layer MoE latency across verify sizes M = B*(k+1) for B=1..16 (k=2)."""
    from resin_models_cuda.qwen4 import moe, moe_decode

    device = torch.device("cuda")
    gate_w = torch.randn((256, 2048), dtype=torch.bfloat16, device=device) * 0.02
    sg_w = torch.randn((1, 2048), dtype=torch.bfloat16, device=device) * 0.02
    s_gate = torch.randn((512, 2048), dtype=torch.bfloat16, device=device) * 0.02
    s_up = torch.randn((512, 2048), dtype=torch.bfloat16, device=device) * 0.02
    s_down = torch.randn((2048, 512), dtype=torch.bfloat16, device=device) * 0.02
    w13 = torch.randn((256, 1024, 2048), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    w13s = torch.ones((256, 8, 16), dtype=torch.float32, device=device) * 0.01
    w2 = torch.randn((256, 2048, 512), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    w2s = torch.ones((256, 16, 4), dtype=torch.float32, device=device) * 0.01
    counters = moe_decode.counters_for(device)

    def bench(fn, iters=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters

    results = {}
    for m in (1, 3, 6, 8, 9, 12, 15, 16, 18, 21, 24, 32, 36, 48):
        x = torch.randn((m, 2048), dtype=torch.bfloat16, device=device)
        if m <= moe_decode.MAX_DECODE_ROWS:
            us_fused = bench(lambda: moe_decode.moe_decode(
                x, gate_w, sg_w, s_gate, s_up, s_down, w13, w13s, w2, w2s, counters=counters, pdl=True
            )) * 1000
        else:
            us_fused = None
        def run_ref():
            sh = torch.sigmoid(torch.nn.functional.linear(x, sg_w)) * torch.nn.functional.linear(
                torch.nn.functional.silu(torch.nn.functional.linear(x, s_gate))
                * torch.nn.functional.linear(x, s_up),
                s_down,
            )
            probs = torch.softmax(torch.nn.functional.linear(x, gate_w), dim=-1, dtype=torch.float32)
            tw, ti = torch.topk(probs, 8, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            return moe.fused_experts_fp8(x, w13, w13s, w2, w2s, tw, ti, sh)
        us_ref = bench(run_ref) * 1000
        results[f"M={m}"] = {
            "moe_decode_us": None if us_fused is None else round(us_fused, 1),
            "fused_experts_us": round(us_ref, 1),
            "40_layers_active_ms": round(40 * (us_fused if us_fused is not None else us_ref) / 1000, 3),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    _install_resin_shim()
    qsa_decode_test = load(TESTS / "test_qwen4_qsa_decode.py", "qwen4_qsa_decode_test")
    qsa_scores_test = load(TESTS / "test_qwen4_qsa_scores.py", "qwen4_qsa_scores_test")
    spec_state_test = load(TESTS / "test_qwen4_spec_state.py", "qwen4_spec_state_test")

    cases = []
    for shift in (0, 1):
        for seed in (0, 1):
            for row in range(len(qsa_decode_test.POSITIONS)):
                cases.append((
                    f"qsa_decode shift={shift} seed={seed} pos={qsa_decode_test.POSITIONS[row]}",
                    qsa_decode_test.test_split_decode_matches_gathered_attention,
                    {"row": row, "seed": seed, "shift": shift},
                ))
        cases.append((
            f"qsa_decode_graph_eq_eager shift={shift}",
            qsa_decode_test.test_graph_replay_matches_eager,
            {"shift": shift},
        ))
        for rows in (1, 16):
            cases.append((
                f"qsa_scores_triton shift={shift} rows={rows}",
                qsa_scores_test.test_triton_matches_torch_at_model_geometry,
                {"rows": rows, "shift": shift},
            ))
        cases.append((
            f"spec_state_verify_scores shift={shift}",
            spec_state_test.test_verify_queries_score_their_own_rows_blocks,
            {"shift": shift},
        ))
    cases.append((
        "qsa_decode_shared_units_shift1",
        qsa_decode_test.test_split_decode_broadcasts_single_unit_row_with_shift,
        {},
    ))
    cases.append((
        "qsa_decode_packed_mtp_stride_shift1",
        qsa_decode_test.test_split_decode_packed_mtp_stride_with_shift,
        {},
    ))
    cases.append(("packed_mtp_flashinfer", test_packed_mtp_flashinfer, {}))
    cases.append(("zero_jit_recompiles", test_zero_jit_recompiles, {}))
    cases.append(("bench_moe_spec_batch", bench_moe_spec_batch, {}))
    moe_decode_test = load(TESTS / "test_qwen4_moe_decode.py", "qwen4_moe_decode_test")
    for m in (1, 16, 18, 21, 24, 32):
        cases.append((
            f"moe_decode_matches_ref_M{m}",
            moe_decode_test.test_matches_engine_reference_on_gpu,
            {"rows": m},
        ))
    for m in (16, 18, 24, 32):
        cases.append((
            f"moe_decode_pdl_graph_eq_eager_M{m}",
            moe_decode_test.test_decode_chain_graph_with_pdl_matches_eager,
            {"rows": m},
        ))

    results = []
    extras = {}
    for name, fn, kwargs in cases:
        try:
            ret = fn(**kwargs)
            entry = {"case": name, "pass": True}
            if isinstance(ret, dict):
                extras[name] = ret
            results.append(entry)
        except Exception:
            results.append({"case": name, "pass": False, "error": traceback.format_exc()[-1500:]})
        print(json.dumps(results[-1]), flush=True)
    if extras:
        print(json.dumps({"extras": extras}, indent=1), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cases": results, "extras": extras, "failed": sum(not r["pass"] for r in results)}, indent=1))
    sys.exit(1 if any(not r["pass"] for r in results) else 0)


if __name__ == "__main__":
    main()
