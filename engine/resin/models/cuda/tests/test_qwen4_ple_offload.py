"""CPU and GPU checks for Qwen4 PLE n-gram CPU offload (UVA pinned gather) and memory accounting.

CPU:
- ``RESIN_QWEN4_PLE_CPU_OFFLOAD`` switch validation (unset -> False, "0"/"1", unknown -> ValueError).
- ``assemble_ngram_table`` contiguous assembly for FP8 E4M3FN and BF16 shards, releasing
  transient shard references in place so they cannot linger in the CUDA caching allocator.
- ``resolve_table_device_ptr`` rejects empty, non-contiguous, or unpinned CPU tables.
- ``activation_reserve_use`` rejects large negative stale-cache accounting (e.g. -14.99 GiB).
- ``Qwen4PLELayer.forward(..., prefetched=...)`` matches inline lookup exactly.

GPU (H200):
- ``ple_ngram_gather_dequant`` against ``Qwen4NGramEmbedding.lookup`` reference: 0-ULP bit-exact
  across all ``_scale_grouping`` modes (rows_per_scale=1, 128, shard_rows, total_rows, and BF16=0),
  non-contiguous ``ngram_token_shifts`` slices, packed prefill, empty inputs, negative tokens,
  and >2^31-byte 64-bit table offsets (20M rows x 128 bytes = 2.56 GB pinned FP8 table).
- CUDA graph capture + replay == eager bit-for-bit (0-ULP) for decode [B, 1] and verify [B, 3].
- Side-stream prefill prefetch in ``Qwen4TextModel._prefill_fused`` == inline lookup bit-for-bit.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"


def _load_ple_module():
    pytest.importorskip("triton.language")
    spec = importlib.util.spec_from_file_location("qwen4_ple_under_test", _QWEN4 / "ple.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_prefill_graphs():
    names = ("resin", "resin.backend", "resin.backend.cuda", "resin.backend.cuda.graphs")
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    graphs = types.ModuleType(names[-1])
    graphs.CudaGraphMode = lambda shapes, build, capture_inputs: SimpleNamespace(
        shapes=tuple(shapes), build=build, capture_inputs=capture_inputs
    )
    graphs.CudaGraphStep = lambda inputs, output, launch: SimpleNamespace(
        inputs=inputs, output=output, launch=launch
    )
    graphs.GraphShape = tuple
    shells = {name: types.ModuleType(name) for name in names[:-1]}
    sys.modules.update({**shells, names[-1]: graphs})
    try:
        spec = importlib.util.spec_from_file_location(
            "qwen4_prefill_graphs_ple_test", _QWEN4 / "prefill_graphs.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return module


def _load_qwen4_stack():
    """Load config, indexing, packing, ple, model, checkpoint without native resin imports."""
    pytest.importorskip("triton.language")
    saved = {
        name: mod
        for name, mod in sys.modules.items()
        if name.startswith("resin_models_cuda") or name.startswith("resin")
    }
    for name in list(saved):
        del sys.modules[name]
    try:
        for pkg, path in (
            ("resin", []),
            ("resin.backend", []),
            ("resin_models_cuda", [str(_MODELS / "resin_models_cuda")]),
            ("resin_models_cuda.qwen4", [str(_QWEN4)]),
        ):
            mod = types.ModuleType(pkg)
            mod.__path__ = path
            sys.modules[pkg] = mod
        loading = types.ModuleType("resin.backend.loading")
        loading.MODEL_FILES = ()
        loading.assign_model_tensor = None
        loading.read_config = None
        loading.resolve_hub_model = None
        sys.modules["resin.backend.loading"] = loading
        safetensors = types.ModuleType("resin.backend.safetensors")
        safetensors.SafetensorReader = None
        safetensors.indexed_tensor_files = None
        sys.modules["resin.backend.safetensors"] = safetensors
        resin_torch = types.ModuleType("resin.backend.torch")
        resin_torch.use_default_dtype = None
        sys.modules["resin.backend.torch"] = resin_torch
        attention = types.ModuleType("resin_models_cuda.qwen4.attention")
        attention.apply_partial_rotary = None
        attention.rms_norm_one_centered = lambda x, w, eps: (
            x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps) * (1.0 + w.float())
        ).to(x.dtype)
        sys.modules["resin_models_cuda.qwen4.attention"] = attention
        moe = types.ModuleType("resin_models_cuda.qwen4.moe")
        moe.fused_experts_fp8 = None
        sys.modules["resin_models_cuda.qwen4.moe"] = moe

        loaded = {}
        for name in ("config", "indexing", "packing", "pdl", "ple", "model", "checkpoint"):
            full = f"resin_models_cuda.qwen4.{name}"
            spec = importlib.util.spec_from_file_location(full, _QWEN4 / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
            loaded[name] = mod
        return loaded
    finally:
        for name in [
            n for n in sys.modules if n.startswith("resin_models_cuda") or n.startswith("resin")
        ]:
            del sys.modules[name]
        sys.modules.update(saved)


def _tiny_config(config_mod, *, vocab_size: int = 512, base: int = 1009, ple_embed_dim: int = 2048):
    return config_mod.Qwen4Config(
        vocab_size=vocab_size,
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=("linear_attention", "linear_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rotary_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=(2,),
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=base,
        make_ngram_vocab_size_divisible_by=512,
        seed=1234,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=vocab_size - 1,
    )


def test_ple_cpu_offload_env_switch(monkeypatch):
    ple = _load_ple_module()
    monkeypatch.delenv(ple.CPU_OFFLOAD_ENV, raising=False)
    assert ple.ple_cpu_offload() is False
    monkeypatch.setenv(ple.CPU_OFFLOAD_ENV, "0")
    assert ple.ple_cpu_offload() is False
    monkeypatch.setenv(ple.CPU_OFFLOAD_ENV, "1")
    assert ple.ple_cpu_offload() is True
    monkeypatch.setenv(ple.CPU_OFFLOAD_ENV, "true")
    with pytest.raises(ValueError, match=ple.CPU_OFFLOAD_ENV):
        ple.ple_cpu_offload()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_assemble_ngram_table_releases_shards(dtype):
    stack = _load_qwen4_stack()
    ckpt = stack["checkpoint"]
    torch.manual_seed(0)
    raw = [
        torch.randn(17, 128).to(dtype),
        torch.randn(31, 128).to(dtype),
        torch.randn(16, 128).to(dtype),
    ]
    expected = torch.cat(raw, dim=0)
    shards = {i: t.clone() for i, t in enumerate(raw)}
    table, shard_rows = ckpt.assemble_ngram_table(
        shards, target=torch.device("cpu"), cpu_offload=True
    )
    assert shard_rows == [17, 31, 16]
    assert table.device.type == "cpu"
    assert table.dtype == dtype
    assert table.is_contiguous()
    assert torch.equal(table.view(torch.uint8), expected.view(torch.uint8))
    # Shards dict must be cleared in place so no transient references linger past load.
    assert shards == {}

    with pytest.raises(ValueError, match="contiguous"):
        ckpt.assemble_ngram_table({0: raw[0], 2: raw[2]}, target=torch.device("cpu"), cpu_offload=True)
    with pytest.raises(ValueError, match="disagrees"):
        ckpt.assemble_ngram_table(
            {0: raw[0], 1: torch.zeros(4, 64, dtype=dtype)},
            target=torch.device("cpu"),
            cpu_offload=True,
        )


def test_resolve_table_device_ptr_rejects_invalid():
    ple = _load_ple_module()
    with pytest.raises(ValueError, match="empty"):
        ple.resolve_table_device_ptr(torch.empty(0, 128, dtype=torch.float8_e4m3fn))
    with pytest.raises(ValueError, match="contiguous"):
        ple.resolve_table_device_ptr(torch.zeros(4, 128, dtype=torch.bfloat16).t())
    with pytest.raises(RuntimeError, match="pinned"):
        ple.resolve_table_device_ptr(torch.zeros(4, 128, dtype=torch.float8_e4m3fn))


def test_activation_reserve_use_rejects_negative_accounting():
    pg = _load_prefill_graphs()
    gib = 1024**3
    # Valid positive usage passes.
    assert pg.activation_reserve_use(100 * gib, 35 * gib, 63 * gib, 4 * gib) == 2 * gib
    # Stale caching-allocator segments (the -14.99 GiB bug) must be rejected loudly.
    with pytest.raises(RuntimeError, match="negative"):
        pg.activation_reserve_use(65 * gib, 20 * gib, 60 * gib, 12 * gib)
    # Exceeding reserve still fails.
    with pytest.raises(RuntimeError, match="activation reserve"):
        pg.activation_reserve_use(100 * gib, 30 * gib, 63 * gib, 4 * gib)


def test_ple_layer_prefetched_matches_inline_cpu():
    stack = _load_qwen4_stack()
    cfg = _tiny_config(stack["config"], ple_embed_dim=128)
    layer = stack["model"].Qwen4PLELayer(cfg, ple_index=0).to(torch.bfloat16)
    emb = layer.ple_embedding
    torch.manual_seed(7)
    table = torch.randn(emb.padded_rows, emb.head_dim).to(torch.float8_e4m3fn)
    emb.set_table(table, device_ptr=0)
    emb.row_scales = torch.rand((emb.padded_rows + 127) // 128) * 0.5 + 0.1
    emb.rows_per_scale = 128

    packing = stack["packing"].PackedRows([(0, 5), (5, 9)], "cpu")
    token_ids = torch.randint(0, cfg.vocab_size, (1, 9))
    context = torch.randint(0, cfg.vocab_size, (2, 2))
    conv_state = torch.randn(2, cfg.hc_hidden_size, cfg.ple_conv_state_length, dtype=torch.bfloat16)
    hyper = torch.randn(1, 9, cfg.hc_hidden_size, dtype=torch.bfloat16)

    with torch.no_grad():
        # Reference inline lookup
        out_ref, hist_ref, state_ref = layer(hyper, token_ids, context, conv_state, packing)
        # Prefetched lookup (same inputs)
        cur, prev, sec, hist = packing.ngram_shifts(token_ids.long(), context, emb.eos)
        pre_emb = emb.lookup(cur, prev, sec)
        out_pre, hist_pre, state_pre = layer(
            hyper, token_ids, context, conv_state, packing, prefetched=(pre_emb, hist)
        )
    assert torch.equal(out_ref, out_pre)
    assert torch.equal(hist_ref, hist_pre)
    assert torch.equal(state_ref, state_pre)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UVA gather requires CUDA")
@pytest.mark.parametrize("scale_mode", ["per_128", "per_row", "per_shard", "per_tensor", "bf16"])
def test_ple_uva_gather_dequant_bit_exact_gpu(scale_mode):
    stack = _load_qwen4_stack()
    cfg = _tiny_config(stack["config"], vocab_size=248320, base=1009, ple_embed_dim=2048)
    device = torch.device("cuda")
    torch.manual_seed(42)

    emb_ref = stack["model"].Qwen4NGramEmbedding(cfg, ple_index=0).to(device)
    emb_uva = stack["model"].Qwen4NGramEmbedding(cfg, ple_index=0).to(device)
    rows = emb_ref.padded_rows
    head_dim = emb_ref.head_dim

    if scale_mode == "bf16":
        raw_table = torch.randn(rows, head_dim, dtype=torch.bfloat16)
        scales = torch.empty(0, dtype=torch.float32)
        per = 0
    else:
        raw_table = (torch.randn(rows, head_dim) * 3.0).to(torch.float8_e4m3fn)
        if scale_mode == "per_128":
            per = 128
            scales = torch.rand((rows + 127) // 128, dtype=torch.float32) * 0.25 + 0.01
        elif scale_mode == "per_row":
            per = 1
            scales = torch.rand(rows, dtype=torch.float32) * 0.25 + 0.01
        elif scale_mode == "per_shard":
            per = rows // 4
            scales = torch.rand(4, dtype=torch.float32) * 0.25 + 0.01
        else:
            per = rows
            scales = torch.tensor([0.137], dtype=torch.float32)

    emb_ref.set_table(raw_table.to(device))
    emb_ref.row_scales = scales.to(device)
    emb_ref.rows_per_scale = per

    pinned = torch.empty((rows, head_dim), dtype=raw_table.dtype, pin_memory=True)
    pinned.copy_(raw_table)
    emb_uva.set_table(pinned)
    emb_uva.row_scales = scales.to(device)
    emb_uva.rows_per_scale = per
    assert emb_uva.is_cpu_offloaded
    assert emb_uva.table_device_ptr == pinned.data_ptr()

    # Decode [B, 1] and verify [B, 3] (non-contiguous slices from ngram_token_shifts)
    for b, t in [(1, 1), (8, 1), (16, 1), (1, 3), (8, 3), (1, 128), (1, 4096), (2, 0)]:
        tok = torch.randint(0, cfg.vocab_size, (b, t), dtype=torch.long, device=device)
        ctx = torch.randint(0, cfg.vocab_size, (b, 2), dtype=torch.long, device=device)
        if t > 0:
            ctx[0] = cfg.eos_token_id
        got = emb_uva(tok, ctx)
        want = emb_ref(tok, ctx)
        assert got.shape == want.shape and got.dtype == torch.bfloat16 and got.is_contiguous()
        assert torch.equal(got, want), f"mismatch for scale_mode={scale_mode}, shape={(b, t)}"

    # Negative token edge case (floored remainder == torch.remainder)
    cur = torch.tensor([[-1, -17, 0, cfg.vocab_size - 1]], dtype=torch.long, device=device)
    prev = torch.tensor([[-5, 3, -99, 12]], dtype=torch.long, device=device)
    sec = torch.tensor([[7, -11, -3, -2]], dtype=torch.long, device=device)
    assert torch.equal(emb_uva.lookup(cur, prev, sec), emb_ref.lookup(cur, prev, sec))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="UVA 64-bit test requires CUDA")
def test_ple_uva_64bit_offset_over_2gb_gpu():
    """Verify 64-bit pointer arithmetic above 2^31 bytes (20M rows x 128 = 2.56 GB pinned FP8)."""
    stack = _load_qwen4_stack()
    ple = stack["ple"]
    device = torch.device("cuda")
    rows = 20_000_000
    head_dim = 128
    heads = 16
    heads_per_ngram = 8
    # Allocate 2.56 GB pinned FP8 table, populate sentinel rows near the end (> 2.4 GB offset).
    table = torch.zeros((rows, head_dim), dtype=torch.float8_e4m3fn, pin_memory=True)
    head_sizes = torch.full((heads,), 1_250_000, dtype=torch.long, device=device)
    head_offsets = torch.arange(heads, dtype=torch.long, device=device) * 1_250_000
    multipliers = torch.tensor([13, 37, 97], dtype=torch.long, device=device)
    cur = torch.tensor([[12345], [67890]], dtype=torch.long, device=device)
    prev = torch.tensor([[54321], [9876]], dtype=torch.long, device=device)
    sec = torch.tensor([[11111], [22222]], dtype=torch.long, device=device)

    bigram = torch.bitwise_xor(cur * multipliers[0], prev * multipliers[1])
    trigram = torch.bitwise_xor(bigram, sec * multipliers[2])
    mixed = torch.cat(
        (bigram.unsqueeze(-1).expand(-1, -1, heads_per_ngram),
         trigram.unsqueeze(-1).expand(-1, -1, heads_per_ngram)),
        dim=-1,
    )
    row_ids = (torch.remainder(mixed, head_sizes) + head_offsets).cpu()
    assert int(row_ids.max()) * head_dim > (1 << 31), "must exercise >2^31 byte offsets"

    torch.manual_seed(99)
    for r in row_ids.reshape(-1).tolist():
        table[r] = (torch.randn(head_dim) * 2.0).to(torch.float8_e4m3fn)
    scales = torch.rand((rows + 127) // 128, dtype=torch.float32, device=device) * 0.5 + 0.05

    dev_ptr = ple.resolve_table_device_ptr(table)
    got = ple.ple_ngram_gather_dequant(
        cur,
        prev,
        sec,
        table=table,
        table_device_ptr=dev_ptr,
        row_scales=scales,
        rows_per_scale=128,
        multipliers=multipliers,
        head_sizes=head_sizes,
        head_offsets=head_offsets,
        heads_per_ngram=heads_per_ngram,
    )
    want_fp8 = table[row_ids].to(device).float()
    want_scale = scales[row_ids.to(device) // 128].unsqueeze(-1)
    want = (want_fp8 * want_scale).to(torch.bfloat16).flatten(-2)
    assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require CUDA")
@pytest.mark.parametrize(("batch", "seq"), [(1, 1), (8, 1), (16, 1), (1, 3), (8, 3)])
def test_ple_uva_cuda_graph_equals_eager_bit_exact_gpu(batch, seq):
    stack = _load_qwen4_stack()
    cfg = _tiny_config(stack["config"], vocab_size=248320, base=1009, ple_embed_dim=2048)
    device = torch.device("cuda")
    torch.manual_seed(123)

    emb = stack["model"].Qwen4NGramEmbedding(cfg, ple_index=0).to(device)
    pinned = torch.empty((emb.padded_rows, emb.head_dim), dtype=torch.float8_e4m3fn, pin_memory=True)
    pinned.copy_((torch.randn(emb.padded_rows, emb.head_dim) * 2.0).to(torch.float8_e4m3fn))
    emb.set_table(pinned)
    emb.row_scales = (torch.rand((emb.padded_rows + 127) // 128, device=device) * 0.3 + 0.05).float()
    emb.rows_per_scale = 128

    static_tok = torch.randint(0, cfg.vocab_size, (batch, seq), dtype=torch.long, device=device)
    static_ctx = torch.randint(0, cfg.vocab_size, (batch, 2), dtype=torch.long, device=device)

    # Warmup
    with torch.inference_mode():
        warm = emb(static_tok, static_ctx)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = emb(static_tok, static_ctx)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(static_out, warm)

        # Replay 3 times with completely fresh inputs in-place
        for step in range(3):
            new_tok = torch.randint(0, cfg.vocab_size, (batch, seq), dtype=torch.long, device=device)
            new_ctx = torch.randint(0, cfg.vocab_size, (batch, 2), dtype=torch.long, device=device)
            static_tok.copy_(new_tok)
            static_ctx.copy_(new_ctx)
            graph.replay()
            eager_out = emb(new_tok, new_ctx)
            assert torch.equal(static_out, eager_out), f"graph != eager at {(batch, seq)} step {step}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Side-stream prefetch requires CUDA")
def test_ple_side_stream_prefetch_matches_inline_gpu():
    """Side-stream prefill prefetch overlapped with layer 0 must match inline lookup bit-for-bit."""
    stack = _load_qwen4_stack()
    cfg = _tiny_config(stack["config"], vocab_size=248320, base=1009, ple_embed_dim=2048)
    device = torch.device("cuda")
    torch.manual_seed(321)

    ple_layer = stack["model"].Qwen4PLELayer(cfg, ple_index=0).to(device=device, dtype=torch.bfloat16)
    emb = ple_layer.ple_embedding
    pinned = torch.empty((emb.padded_rows, emb.head_dim), dtype=torch.float8_e4m3fn, pin_memory=True)
    pinned.copy_((torch.randn(emb.padded_rows, emb.head_dim) * 2.0).to(torch.float8_e4m3fn))
    emb.set_table(pinned)
    emb.row_scales = (torch.rand((emb.padded_rows + 127) // 128, device=device) * 0.3 + 0.05).float()
    emb.rows_per_scale = 128

    model = stack["model"].Qwen4TextModel.__new__(stack["model"].Qwen4TextModel)
    torch.nn.Module.__init__(model)
    layer0 = torch.nn.Module()
    layer0.ple = None
    layer1 = torch.nn.Module()
    layer1.ple = ple_layer
    model.layers = torch.nn.ModuleList([layer0, layer1])

    packing = stack["packing"].PackedRows([(0, 137), (137, 512)], device)
    token_ids = torch.randint(0, cfg.vocab_size, (1, 512), dtype=torch.long, device=device)
    context = torch.randint(0, cfg.vocab_size, (2, 2), dtype=torch.long, device=device)
    conv_state = torch.randn(2, cfg.hc_hidden_size, cfg.ple_conv_state_length, dtype=torch.bfloat16, device=device)
    hyper = torch.randn(1, 512, cfg.hc_hidden_size, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():
        # Inline lookup
        out_ref, hist_ref, state_ref = ple_layer(hyper, token_ids, context, conv_state, packing)
        # Side-stream prefetch overlapped with dummy GPU work (simulating layer 0)
        prefetch = model._start_ple_prefetch(token_ids, (context, conv_state), packing)
        assert prefetch is not None and prefetch[0] == 1
        _ = torch.mm(
            torch.randn(512, 512, device=device, dtype=torch.bfloat16),
            torch.randn(512, 512, device=device, dtype=torch.bfloat16),
        )
        prefetched = model._finish_ple_prefetch(prefetch, device)
        out_pre, hist_pre, state_pre = ple_layer(
            hyper, token_ids, context, conv_state, packing, prefetched=prefetched
        )
        torch.cuda.synchronize()
    assert torch.equal(out_ref, out_pre)
    assert torch.equal(hist_ref, hist_pre)
    assert torch.equal(state_ref, state_pre)

