"""CPU 0-ULP parity tests for Qwen4 single-step interior prefill checkpoints.

Verifies that capturing an interior boundary state snapshot inside one prefill
forward (real ``Qwen4TextModel`` + ``Qwen4PLELayer`` + ``Qwen4GatedDeltaNet._run_chunk_gdn``
+ ``packing.PrefillCheckpoints`` / ``extract_conv_tails`` / ``extract_ngram_tails``)
produces bit-identical (0-ULP) resumed hidden, multi-stream target hidden, GDN
recurrent/conv states, and PLE n-gram/conv states compared to a cold run, for:
  1. Single-row prompt with boundary > state lengths (normal turn boundary, BF16 0-ULP).
  2. Single-row prompt with boundary < state lengths (left-padded conv & n-gram history, BF16 0-ULP).
  3. Multi-row packed batch: 0-ULP capture vs uncaptured packed forward (BF16), 0-ULP direct
     verification of ``extract_conv_tails`` / ``extract_ngram_tails`` / ``_run_chunk_gdn``
     against single-row prefixes, and tight FP32 end-to-end resume parity (``atol=1e-5``)
     plus 0-ULP int64 n-gram history across interior-only, unsplit, and interior+endpoint rows.
  4. Bounds validation in ``PrefillCheckpoints.from_rows``.
"""

from __future__ import annotations

import enum
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
_QWEN35 = _MODELS / "resin_models_cuda" / "qwen3_5"
_RESIN = _MODELS.parents[1] / "resin"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _reference_varlen_chunk_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential PyTorch GatedDeltaRule recurrence over packed varlen rows."""
    assert query.shape[0] == 1 and output_final_state
    num_rows = int(cu_seqlens.numel()) - 1
    hk = query.shape[2]
    hv = value.shape[2]
    repeat = hv // hk
    out = torch.empty_like(value)
    final_states = []
    for row in range(num_rows):
        s = int(cu_seqlens[row].item())
        e = int(cu_seqlens[row + 1].item())
        state = initial_state[row].float().clone()
        for t in range(s, e):
            q_t = query[0, t].float()
            k_t = key[0, t].float()
            if use_qk_l2norm_in_kernel:
                q_t = F.normalize(q_t, p=2, dim=-1, eps=1e-6)
                k_t = F.normalize(k_t, p=2, dim=-1, eps=1e-6)
            if repeat > 1:
                q_t = q_t.repeat_interleave(repeat, dim=0)
                k_t = k_t.repeat_interleave(repeat, dim=0)
            v_t = value[0, t].float()
            decay = g[0, t].float().exp()[:, None, None]
            b_t = beta[0, t].float()[:, None]
            state = state * decay
            kv_mem = (state * k_t[:, :, None]).sum(dim=1)
            delta = (v_t - kv_mem) * b_t
            state = state + k_t[:, :, None] * delta[:, None, :]
            out[0, t] = (state * q_t[:, :, None]).sum(dim=1).to(value.dtype)
        final_states.append(state)
    return out, torch.stack(final_states, dim=0)


@pytest.fixture
def qwen4_modules(monkeypatch):
    def _mod(name: str, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    def _pkg(name: str):
        return _mod(name, __path__=[])

    fakes = {
        "fla": _pkg("fla"),
        "fla.ops": _pkg("fla.ops"),
        "fla.ops.gated_delta_rule": _mod(
            "fla.ops.gated_delta_rule",
            chunk_gated_delta_rule=_reference_varlen_chunk_gdn,
        ),
        "resin_models_cuda": _pkg("resin_models_cuda"),
        "resin_models_cuda.qwen4": _pkg("resin_models_cuda.qwen4"),
        "resin_models_cuda.qwen4.conv_prefill": _mod("resin_models_cuda.qwen4.conv_prefill"),
        "resin_models_cuda.qwen4.norms": _mod("resin_models_cuda.qwen4.norms"),
        "resin_models_cuda.qwen4.attention": _mod(
            "resin_models_cuda.qwen4.attention",
            apply_partial_rotary=None,
            rms_norm_one_centered=None,
        ),
        "resin_models_cuda.qwen4.gdn_fused": _mod(
            "resin_models_cuda.qwen4.gdn_fused",
            counters_for=lambda device: None,
        ),
        "resin_models_cuda.qwen4.hyper": _mod(
            "resin_models_cuda.qwen4.hyper",
            apply_pending=None,
            hyper_decode=None,
            pad_projection=lambda w: (w, False),
            prefill_mode=lambda: "reference",
            counters_for=lambda device: None,
        ),
        "resin_models_cuda.qwen4.moe": _mod(
            "resin_models_cuda.qwen4.moe",
            fused_experts_fp8=lambda flat, w13, w13s, w2, w2s, weights, ids, shared: shared,
        ),
        "resin_models_cuda.qwen4.moe_decode": _mod(
            "resin_models_cuda.qwen4.moe_decode",
            MAX_DECODE_ROWS=64,
            TOPK=8,
            block_operands=None,
            counters_for=lambda device: None,
            decode_mode=lambda: "reference",
            moe_decode=None,
        ),
        "resin_models_cuda.qwen4.ple": _mod(
            "resin_models_cuda.qwen4.ple",
            ple_decode_fused=None,
            ple_decode_ngram_lookup=None,
            ple_ngram_gather_dequant=None,
            resolve_table_device_ptr=lambda table: 0,
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)

    config_mod = _load("resin_models_cuda.qwen4.config", _QWEN4 / "config.py")
    indexing_mod = _load("resin_models_cuda.qwen4.indexing", _QWEN4 / "indexing.py")
    pdl_mod = _load("resin_models_cuda.qwen4.pdl", _QWEN4 / "pdl.py")
    packing_mod = _load("resin_models_cuda.qwen4.packing", _QWEN4 / "packing.py")
    model_mod = _load("resin_models_cuda.qwen4.model", _QWEN4 / "model.py")
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.config", config_mod)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.indexing", indexing_mod)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.pdl", pdl_mod)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.packing", packing_mod)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.model", model_mod)
    return config_mod, packing_mod, model_mod


def _tiny_linear_config(config_mod):
    return config_mod.Qwen4Config(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=("linear_attention", "linear_attention"),
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        rotary_dim=8,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=(2,),
        ple_embed_dim=8,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        seed=42,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=0,
    )


def _build_tiny_model(config_mod, model_mod, *, dtype: torch.dtype = torch.bfloat16):
    torch.manual_seed(1234)
    cfg = _tiny_linear_config(config_mod)
    model = model_mod.Qwen4TextModel(cfg)
    model.hc_prefill = "reference"
    model.eval()
    dim = cfg.rotary_dim
    model.inv_freq = 1.0 / (
        cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(0.25)
        model.to(dtype)
        for layer in model.layers:
            layer.mlp.fused_decode = False
            if layer.ple is not None:
                emb = layer.ple.ple_embedding
                emb.set_table(
                    (torch.randn((emb.padded_rows, emb.head_dim)) * 0.25).to(dtype)
                )
                if dtype != torch.bfloat16:
                    orig_lookup = emb.lookup
                    emb.lookup = lambda c, p, s, _orig=orig_lookup, _dt=dtype: _orig(c, p, s).to(_dt)
    return cfg, model


def _zero_states(cfg, batch: int, *, dtype: torch.dtype = torch.bfloat16):
    recurrent = torch.zeros(
        batch,
        cfg.linear_layer_count,
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
        dtype=torch.float32,
    )
    conv = torch.zeros(
        batch,
        cfg.linear_layer_count,
        cfg.linear_conv_dim,
        cfg.linear_conv_kernel_dim - 1,
        dtype=dtype,
    )
    ngram = torch.full((batch, cfg.ngram_size - 1), cfg.eos_token_id, dtype=torch.long)
    ple_conv = torch.zeros(
        batch,
        cfg.hc_hidden_size,
        cfg.ple_conv_state_length,
        dtype=dtype,
    )
    return recurrent, conv, (ngram, ple_conv)


@pytest.mark.parametrize(
    ("turn1_len", "boundary", "turn2_len"),
    [
        (18, 12, 25),  # boundary > PLE conv state length (9) & GDN conv state (3)
        (10, 4, 15),   # boundary < PLE conv state length (9): tests left-pad history stitching
        (6, 1, 11),    # boundary < ngram_context (2) and GDN conv (3): extreme short prefix
    ],
)
@torch.no_grad()
def test_single_row_interior_checkpoint_resume_is_zero_ulp(
    qwen4_modules, turn1_len: int, boundary: int, turn2_len: int
):
    config_mod, packing_mod, model_mod = qwen4_modules
    cfg, model = _build_tiny_model(config_mod, model_mod, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(77 + boundary)
    tokens_full = torch.randint(1, cfg.vocab_size, (turn2_len,), generator=gen, dtype=torch.long)
    pos_full = torch.arange(turn2_len, dtype=torch.long)

    # Cold reference over [0..turn2_len).
    rec0, conv0, ple0 = _zero_states(cfg, 1, dtype=torch.bfloat16)
    pack_cold = packing_mod.PackedRows([(0, turn2_len)], torch.device("cpu"))
    cold_hidden, cold_rec, cold_conv, cold_ple, cold_multi = model(
        tokens_full[None],
        pos_full[None],
        cache=None,
        attention=None,
        recurrent_states=rec0,
        convolution_states=conv0,
        ple_states=ple0,
        packing=pack_cold,
    )

    # Single-step prefill of [0..turn1_len) with interior checkpoint at `boundary`.
    tokens_t1 = tokens_full[:turn1_len]
    pos_t1 = pos_full[:turn1_len]
    pack_t1 = packing_mod.PackedRows([(0, turn1_len)], torch.device("cpu"))
    cp_plan = packing_mod.PrefillCheckpoints.from_rows(pack_t1, [(0, boundary)])
    capture = packing_mod.PrefillCheckpointCapture.for_plan(cp_plan)
    rec1, conv1, ple1 = _zero_states(cfg, 1, dtype=torch.bfloat16)
    t1_hidden, _, _, _, t1_multi = model(
        tokens_t1[None],
        pos_t1[None],
        cache=None,
        attention=None,
        recurrent_states=rec1,
        convolution_states=conv1,
        ple_states=ple1,
        packing=pack_t1,
        checkpoint_capture=capture,
    )
    # Turn 1's own outputs must remain bit-identical to the cold prefix [0..turn1_len).
    assert torch.equal(t1_hidden, cold_hidden[:, :turn1_len])
    assert torch.equal(t1_multi, cold_multi[:, :turn1_len])
    assert capture.ple is not None and capture.multi is not None
    assert torch.equal(capture.multi[0], cold_multi[0, boundary - 1])

    # Resume from interior snapshot at `boundary` through `turn2_len`.
    snap_rec = torch.stack(capture.recurrent_layers, dim=1)
    snap_conv = torch.stack(capture.conv_layers, dim=1)
    snap_ple = capture.ple
    tokens_t2 = tokens_full[boundary:]
    pos_t2 = pos_full[boundary:]
    pack_t2 = packing_mod.PackedRows([(0, turn2_len - boundary)], torch.device("cpu"))
    res_hidden, res_rec, res_conv, res_ple, res_multi = model(
        tokens_t2[None],
        pos_t2[None],
        cache=None,
        attention=None,
        recurrent_states=snap_rec,
        convolution_states=snap_conv,
        ple_states=snap_ple,
        packing=pack_t2,
    )

    assert torch.equal(res_hidden, cold_hidden[:, boundary:])
    assert torch.equal(res_multi, cold_multi[:, boundary:])
    assert torch.equal(res_rec, cold_rec)
    assert torch.equal(res_conv, cold_conv)
    assert torch.equal(res_ple[0], cold_ple[0])
    assert torch.equal(res_ple[1], cold_ple[1])


@torch.no_grad()
def test_multi_row_primitives_are_zero_ulp(qwen4_modules):
    """Exact 0-ULP checks of multi-row extract_conv_tails, extract_ngram_tails, and _run_chunk_gdn."""
    _, packing_mod, model_mod = qwen4_modules
    gen = torch.Generator().manual_seed(321)
    # 3 packed rows: row 0 len 13 (split at 10 >= 9), row 1 len 5 (unsplit), row 2 len 10 (split at 6 < 9).
    packing = packing_mod.PackedRows([(0, 13), (13, 18), (18, 28)], torch.device("cpu"))
    cp_plan = packing_mod.PrefillCheckpoints.from_rows(packing, [(0, 10), (2, 6)])

    # 1. extract_conv_tails across both off >= S (row 0) and off < S (row 2).
    tokens = torch.randn((28, 6), generator=gen, dtype=torch.float32)
    init_conv = torch.randn((3, 6, 9), generator=gen, dtype=torch.float32)
    got_conv = packing_mod.extract_conv_tails(tokens, init_conv, packing, cp_plan)
    want_row0 = tokens[1:10].transpose(0, 1)
    want_row2 = torch.cat((init_conv[2, :, 6:], tokens[18:24].transpose(0, 1)), dim=-1)
    assert torch.equal(got_conv[0], want_row0)
    assert torch.equal(got_conv[1], want_row2)

    # 2. extract_ngram_tails across both off >= 2 and off == 1 (< 2).
    cp_short = packing_mod.PrefillCheckpoints.from_rows(packing, [(0, 10), (2, 1)])
    tok_ids = torch.arange(100, 128, dtype=torch.long)[None]
    init_ng = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.long)
    got_ng = packing_mod.extract_ngram_tails(tok_ids, init_ng, packing, cp_short)
    assert got_ng.tolist() == [[108, 109], [6, 118]]

    # 3. _run_chunk_gdn multi-row split matches unsplit run AND single-row prefixes at 0-ULP.
    q = torch.randn((1, 28, 2, 8), generator=gen, dtype=torch.float32)
    k = torch.randn((1, 28, 2, 8), generator=gen, dtype=torch.float32)
    v = torch.randn((1, 28, 2, 8), generator=gen, dtype=torch.float32)
    g = -torch.rand((1, 28, 2), generator=gen, dtype=torch.float32)
    beta = torch.rand((1, 28, 2), generator=gen, dtype=torch.float32)
    init_rec = torch.randn((3, 2, 8, 8), generator=gen, dtype=torch.float32)

    plain_core, plain_state = model_mod.Qwen4GatedDeltaNet._run_chunk_gdn(
        _reference_varlen_chunk_gdn, q, k, v, g, beta, init_rec, packing, None
    )
    capture = packing_mod.PrefillCheckpointCapture.for_plan(cp_plan)
    split_core, split_state = model_mod.Qwen4GatedDeltaNet._run_chunk_gdn(
        _reference_varlen_chunk_gdn, q, k, v, g, beta, init_rec, packing, capture
    )
    assert torch.equal(split_core, plain_core)
    assert torch.equal(split_state, plain_state)

    # Captured interior states match running each split row's prefix [start:mid) directly.
    for snap_idx, (row, off) in enumerate(((0, 10), (2, 6))):
        s = packing.starts[row]
        cu = torch.tensor([0, off], dtype=torch.long)
        _, ref_snap = _reference_varlen_chunk_gdn(
            q[:, s : s + off],
            k[:, s : s + off],
            v[:, s : s + off],
            g=g[:, s : s + off],
            beta=beta[:, s : s + off],
            initial_state=init_rec[row : row + 1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
        )
        assert torch.equal(capture.recurrent_layers[0][snap_idx], ref_snap[0])


@torch.no_grad()
def test_multi_row_packed_batch_end_to_end_parity(qwen4_modules):
    """End-to-end 3-row packed batch: 0-ULP capture vs plain (BF16) and tight resume vs cold (FP32)."""
    config_mod, packing_mod, model_mod = qwen4_modules

    # Part A: BF16 packed capture vs uncaptured packed forward (identical M -> 0-ULP).
    cfg_bf, model_bf = _build_tiny_model(config_mod, model_mod, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(909)
    full_seqs = [
        torch.randint(1, cfg_bf.vocab_size, (18,), generator=gen, dtype=torch.long),
        torch.randint(1, cfg_bf.vocab_size, (5,), generator=gen, dtype=torch.long),
        torch.randint(1, cfg_bf.vocab_size, (15,), generator=gen, dtype=torch.long),
    ]
    t1_lens = [13, 5, 10]
    boundaries = {0: 10, 2: 6}
    rows, pos_parts, tok_parts = [], [], []
    cursor = 0
    for seq, length in zip(full_seqs, t1_lens, strict=True):
        rows.append((cursor, cursor + length))
        tok_parts.append(seq[:length])
        pos_parts.append(torch.arange(length, dtype=torch.long))
        cursor += length
    pack_t1 = packing_mod.PackedRows(rows, torch.device("cpu"))
    packed_toks = torch.cat(tok_parts)[None]
    packed_pos = torch.cat(pos_parts)[None]
    cp_plan = packing_mod.PrefillCheckpoints.from_rows(pack_t1, list(boundaries.items()))
    cap_bf = packing_mod.PrefillCheckpointCapture.for_plan(cp_plan)

    r1, c1, p1 = _zero_states(cfg_bf, 3, dtype=torch.bfloat16)
    t1_h, t1_r, t1_c, t1_p, t1_m = model_bf(
        packed_toks, packed_pos, cache=None, attention=None,
        recurrent_states=r1, convolution_states=c1, ple_states=p1,
        packing=pack_t1, checkpoint_capture=cap_bf,
    )
    rp, cp, pp = _zero_states(cfg_bf, 3, dtype=torch.bfloat16)
    pl_h, pl_r, pl_c, pl_p, pl_m = model_bf(
        packed_toks, packed_pos, cache=None, attention=None,
        recurrent_states=rp, convolution_states=cp, ple_states=pp,
        packing=pack_t1,
    )
    assert torch.equal(t1_h, pl_h)
    assert torch.equal(t1_m, pl_m)
    assert torch.equal(t1_r, pl_r)
    assert torch.equal(t1_c, pl_c)
    assert torch.equal(t1_p[0], pl_p[0])
    assert torch.equal(t1_p[1], pl_p[1])

    # Part B: FP32 end-to-end resume from multi-row capture vs cold single-row run (atol=1e-5,
    # accounting only for CPU BLAS M-tiling order; any off-by-one boundary error is O(1e-1)).
    cfg, model = _build_tiny_model(config_mod, model_mod, dtype=torch.float32)
    cap = packing_mod.PrefillCheckpointCapture.for_plan(cp_plan)
    r32, c32, p32 = _zero_states(cfg, 3, dtype=torch.float32)
    _, end_rec_all, end_conv_all, end_ple_all, _ = model(
        packed_toks, packed_pos, cache=None, attention=None,
        recurrent_states=r32, convolution_states=c32, ple_states=p32,
        packing=pack_t1, checkpoint_capture=cap,
    )
    snap_rec_all = torch.stack(cap.recurrent_layers, dim=1)
    snap_conv_all = torch.stack(cap.conv_layers, dim=1)
    snap_ngram_all, snap_ple_conv_all = cap.ple
    assert cap.multi is not None

    for snap_idx, row_idx in enumerate(cp_plan.rows):
        b = boundaries[row_idx]
        seq = full_seqs[row_idx]
        r0, c0, p0 = _zero_states(cfg, 1, dtype=torch.float32)
        cold_h, cold_r, cold_c, cold_p, cold_m = model(
            seq[None], torch.arange(len(seq), dtype=torch.long)[None],
            cache=None, attention=None, recurrent_states=r0, convolution_states=c0, ple_states=p0,
            packing=packing_mod.PackedRows([(0, len(seq))], torch.device("cpu")),
        )
        res_h, res_r, res_c, res_p, res_m = model(
            seq[b:][None], torch.arange(b, len(seq), dtype=torch.long)[None],
            cache=None, attention=None,
            recurrent_states=snap_rec_all[snap_idx : snap_idx + 1],
            convolution_states=snap_conv_all[snap_idx : snap_idx + 1],
            ple_states=(snap_ngram_all[snap_idx : snap_idx + 1], snap_ple_conv_all[snap_idx : snap_idx + 1]),
            packing=packing_mod.PackedRows([(0, len(seq) - b)], torch.device("cpu")),
        )
        assert torch.equal(res_p[0], cold_p[0])
        torch.testing.assert_close(res_h, cold_h[:, b:], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(res_m, cold_m[:, b:], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(res_r, cold_r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(res_c, cold_c, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(res_p[1], cold_p[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(cap.multi[snap_idx], cold_m[0, b - 1], rtol=1e-5, atol=1e-5)

    # Row 2 endpoint state (at 10) also resumes [10..15) cleanly.
    seq2 = full_seqs[2]
    r0, c0, p0 = _zero_states(cfg, 1, dtype=torch.float32)
    cold2_h, cold2_r, cold2_c, cold2_p, cold2_m = model(
        seq2[None], torch.arange(len(seq2), dtype=torch.long)[None],
        cache=None, attention=None, recurrent_states=r0, convolution_states=c0, ple_states=p0,
        packing=packing_mod.PackedRows([(0, len(seq2))], torch.device("cpu")),
    )
    end_h, end_r, end_c, end_p, end_m = model(
        seq2[10:][None], torch.arange(10, len(seq2), dtype=torch.long)[None],
        cache=None, attention=None,
        recurrent_states=end_rec_all[2:3],
        convolution_states=end_conv_all[2:3],
        ple_states=(end_ple_all[0][2:3], end_ple_all[1][2:3]),
        packing=packing_mod.PackedRows([(0, len(seq2) - 10)], torch.device("cpu")),
    )
    assert torch.equal(end_p[0], cold2_p[0])
    torch.testing.assert_close(end_h, cold2_h[:, 10:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(end_m, cold2_m[:, 10:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(end_r, cold2_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(end_c, cold2_c, rtol=1e-5, atol=1e-5)


def test_prefill_checkpoints_bounds_and_layout(qwen4_modules):
    _, packing_mod, _ = qwen4_modules
    packing = packing_mod.PackedRows([(0, 200), (200, 456)], torch.device("cpu"))
    cp_plan = packing_mod.PrefillCheckpoints.from_rows(packing, [(0, 128), (1, 128)])
    capture = packing_mod.PrefillCheckpointCapture.for_plan(cp_plan)
    assert capture.plan.rows == (0, 1)
    assert capture.plan.local_offsets == (128, 128)
    assert capture.plan.packed_ends == (128, 328)
    assert capture.plan.last_tokens.tolist() == [127, 327]
    with pytest.raises(ValueError, match="strictly inside"):
        packing_mod.PrefillCheckpoints.from_rows(packing, [(0, 200)])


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


@pytest.fixture
def cuda_arena_modules(monkeypatch):
    """Load real ``qwen4/cache.py`` and ``qwen4/cuda.py`` on CPU with recording ``copy_state``."""
    copy_calls: list[dict] = []

    def _fake_copy_state(storage, addresses, *, candidates=None, ends=None):
        copy_calls.append(
            {
                "addresses": addresses.clone(),
                "candidates": None if candidates is None else candidates.clone(),
                "ends": None if ends is None else ends.clone(),
            }
        )
        flags = []
        for idx in range(addresses.shape[0]):
            src_slab, src_slot, dst_slab, dst_slot = [int(v) for v in addresses[idx].tolist()]
            copied = True
            if candidates is not None and ends is not None:
                row, prefix = [int(v) for v in candidates[idx].tolist()]
                copied = int(ends[row].item()) == prefix
            if copied:
                storage[dst_slab, dst_slot].copy_(storage[src_slab, src_slot])
            flags.append(copied)
        return torch.tensor(flags, dtype=torch.bool, device=storage.device)

    def _mod(name: str, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    def _pkg(name: str):
        return _mod(name, __path__=[])

    class _DummyBase:
        pass

    fakes = {
        "resin": _mod(
            "resin",
            BatchPhase=SimpleNamespace(PREFILL=0, DECODE=1, MIXED=2),
            RunnerConfig=object,
            CacheGroupFamily=_Family,
            CacheGroupLayout=_GroupLayout,
            CacheLayout=_CacheLayout,
            CacheRetention=_Retention,
            __path__=[],
        ),
        "resin.backend": _pkg("resin.backend"),
        "resin.backend.capacity": _mod("resin.backend.capacity", plan_cache_capacity=None),
        "resin.backend.plans": _mod("resin.backend.plans", PagedCachePlan=object),
        "resin.backend.resources": _mod(
            "resin.backend.resources",
            CachePoolBinding=lambda layout, resource="": SimpleNamespace(layout=layout),
        ),
        "resin.backend.speculative": _mod("resin.backend.speculative", SpeculativeStats=object),
        "resin.backend.cuda": _pkg("resin.backend.cuda"),
        "resin.backend.cuda.completion": _mod(
            "resin.backend.cuda.completion", CudaContinuation=object, DeviceAcceptance=object
        ),
        "resin.backend.cuda.graphs": _mod(
            "resin.backend.cuda.graphs",
            CudaGraphMode=object,
            CudaGraphStep=object,
            GraphShape=object,
            resolve_decode_graph_shapes=None,
        ),
        "resin.backend.cuda.runner": _mod(
            "resin.backend.cuda.runner",
            CudaRunner=_DummyBase,
            capture_sampling_inputs=None,
            graph_sample=None,
            pad_sampling_inputs=None,
        ),
        "resin.backend.cuda.scoring": _mod(
            "resin.backend.cuda.scoring",
            format_output=None,
            prompt_scores=None,
            score_completion=None,
        ),
        "resin.backend.cuda.staging": _mod("resin.backend.cuda.staging", TensorStager=object),
        "resin.backend.cuda.state_triton": _mod(
            "resin.backend.cuda.state_triton", copy_state=_fake_copy_state
        ),
        "resin.models": _pkg("resin.models"),
        "resin.models.qwen3_5": _pkg("resin.models.qwen3_5"),
        "resin.models.qwen3_5.config": _mod("resin.models.qwen3_5.config", Qwen35Config=object),
        "resin_models_cuda": _pkg("resin_models_cuda"),
        "resin_models_cuda.qwen3_5": _pkg("resin_models_cuda.qwen3_5"),
        "resin_models_cuda.qwen3_5.attention": _mod(
            "resin_models_cuda.qwen3_5.attention", PagedAttentionRuntime=object
        ),
        "resin_models_cuda.qwen3_5.cuda": _mod(
            "resin_models_cuda.qwen3_5.cuda",
            Qwen3_5CudaRunner=_DummyBase,
            _Completion=object,
            _Feedback=object,
        ),
        "resin_models_cuda.qwen4": _pkg("resin_models_cuda.qwen4"),
        "resin_models_cuda.qwen4.attention": _mod(
            "resin_models_cuda.qwen4.attention",
            QsaGeometry=object,
            QsaPromptPart=object,
            QsaPromptRun=object,
            QsaShiftedPromptRun=object,
            QsaSparseRun=object,
            eager_decode_wrapper=None,
            graph_buffers=None,
            sigmoid_gate=None,
        ),
        "resin_models_cuda.qwen4.checkpoint": _mod(
            "resin_models_cuda.qwen4.checkpoint",
            DEFAULT_MODEL="qwen4",
            load_model=None,
            resolve_model_path=None,
        ),
        "resin_models_cuda.qwen4.conv_prefill": _mod(
            "resin_models_cuda.qwen4.conv_prefill", warmup_conv_prefill=None
        ),
        "resin_models_cuda.qwen4.prefill_graphs": _mod(
            "resin_models_cuda.qwen4.prefill_graphs",
            PrefillLayerGraphs=object,
            activation_reserve_use=None,
            region_buffer_bytes=None,
        ),
        "resin_models_cuda.qwen4.qsa_decode": _mod(
            "resin_models_cuda.qwen4.qsa_decode",
            decode_mode=lambda: "split",
            split_max_rows=lambda: None,
        ),
        "resin_models_cuda.qwen4.qsa_prefill": _mod(
            "resin_models_cuda.qwen4.qsa_prefill",
            prefill_mode=lambda: "fused",
            warmup_qsa_prefill=None,
            warmup_topk_radix=None,
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)

    real = (
        ("resin.backend.cache_storage", _RESIN / "backend" / "cache_storage.py"),
        ("resin.backend.cuda.slab", _RESIN / "backend" / "cuda" / "slab.py"),
        ("resin_models_cuda.qwen3_5.cache", _QWEN35 / "cache.py"),
        ("resin_models_cuda.qwen4.config", _QWEN4 / "config.py"),
        ("resin_models_cuda.qwen4.indexing", _QWEN4 / "indexing.py"),
        ("resin_models_cuda.qwen4.pdl", _QWEN4 / "pdl.py"),
        ("resin_models_cuda.qwen4.packing", _QWEN4 / "packing.py"),
        ("resin_models_cuda.qwen4.cache", _QWEN4 / "cache.py"),
        ("resin_models_cuda.qwen4.cuda", _QWEN4 / "cuda.py"),
    )
    loaded = {}
    for name, path in real:
        mod = _load(name, path)
        monkeypatch.setitem(sys.modules, name, mod)
        loaded[name] = mod
    return (
        loaded["resin_models_cuda.qwen4.config"],
        loaded["resin_models_cuda.qwen4.packing"],
        loaded["resin_models_cuda.qwen4.cache"],
        loaded["resin_models_cuda.qwen4.cuda"],
        copy_calls,
    )


def _tiny_arena_config(config_mod):
    return config_mod.Qwen4Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=3,
        layer_types=("linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=(1,),
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        seed=1234,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=0,
    )


@pytest.mark.parametrize("persist_mtp", [False, True])
def test_cuda_runner_store_interior_checkpoints_into_real_arena(
    cuda_arena_modules, persist_mtp: bool
):
    """_plan_interior_checkpoints + _store_interior_checkpoints write real Qwen4CacheArena
    state buffers in place, including zeroing recycled target_hidden_states when persist_mtp=False."""
    config_mod, packing_mod, cache_mod, cuda_mod, _ = cuda_arena_modules
    cfg = _tiny_arena_config(config_mod)
    geom = cache_mod.Qwen4CacheGeometry.from_config(cfg, include_mtp=persist_mtp)
    layout = geom.layout(8)
    arena = cache_mod.Qwen4CacheArena("cpu", layout, geom, max_batch_size=2)

    # Pre-fill the entire arena storage with non-zero sentinel bytes to detect recycled-slot leaks.
    arena.storage.fill_(0x3C)

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _interior_prefill_checkpoints=True,
        _prefill_interior_mask=None,
    )
    packing = packing_mod.PackedRows([(0, 200), (200, 456)], torch.device("cpu"))
    # Row 0: interior checkpoint at 128 -> slab 2, slot 0.
    # Row 1: interior checkpoint at 128 -> slab 4, slot 0; endpoint checkpoint at 256 -> slab 5, slot 0.
    state_plan = SimpleNamespace(
        checkpoint_slots=[
            (11, 0, 128, 2, 0),
            (12, 1, 128, 4, 0),
            (13, 1, 256, 5, 0),
        ]
    )
    plan = SimpleNamespace(
        cache_groups=[SimpleNamespace(state=None), SimpleNamespace(state=state_plan)]
    )
    capture, destinations, mask = cuda_mod.Qwen4CudaRunner._plan_interior_checkpoints(
        runner, plan, packing, [0, 0]
    )
    assert capture is not None
    assert capture.plan.rows == (0, 1)
    assert capture.plan.local_offsets == (128, 128)
    assert destinations == [(2, 0), (4, 0)]
    assert mask == (True, True, False)

    gen = torch.Generator().manual_seed(55)
    rec_layers = [
        torch.randn(
            (2, geom.linear_value_heads, geom.linear_key_head_dim, geom.linear_value_head_dim),
            generator=gen,
            dtype=torch.float32,
        )
        for _ in range(geom.linear_layers)
    ]
    conv_layers = [
        torch.randn((2, geom.conv_dim, geom.conv_state_length), generator=gen, dtype=torch.bfloat16)
        for _ in range(geom.linear_layers)
    ]
    ngram = torch.tensor([[17, 23], [41, 59]], dtype=torch.int64)
    ple_conv = torch.randn(
        (2, geom.ple_channels, geom.ple_state_length), generator=gen, dtype=torch.bfloat16
    )
    multi = torch.randn((2, geom.hidden_size), generator=gen, dtype=torch.bfloat16)
    capture.recurrent_layers.extend(rec_layers)
    capture.conv_layers.extend(conv_layers)
    capture.ple = (ngram, ple_conv)
    capture.multi = multi

    # Snapshot an untouched slab (slab 3) to verify writes stay strictly in destination slots.
    untouched_before = arena.storage[3].clone()

    cuda_mod.Qwen4CudaRunner._store_interior_checkpoints(
        runner, arena, capture, destinations, persist_mtp=persist_mtp
    )

    assert torch.equal(arena.storage[3], untouched_before)
    want_rec = torch.stack(rec_layers, dim=1)
    want_conv = torch.stack(conv_layers, dim=1)
    for idx, (slab, slot) in enumerate(destinations):
        assert torch.equal(arena.recurrent_states[slab, slot], want_rec[idx])
        assert torch.equal(arena.convolution_states[slab, slot], want_conv[idx])
        assert torch.equal(arena.ngram_context[slab, slot], ngram[idx])
        assert torch.equal(arena.ple_conv_states[slab, slot, 0], ple_conv[idx])
        if persist_mtp:
            assert torch.equal(arena.target_hidden_states[slab, slot], multi[idx])
        else:
            # Must zero the arena buffer in place (advanced-index .zero_() is a silent no-op).
            assert torch.equal(
                arena.target_hidden_states[slab, slot],
                torch.zeros_like(arena.target_hidden_states[slab, slot]),
            )


def test_cuda_runner_copy_state_checkpoints_filtering_and_env(cuda_arena_modules, monkeypatch):
    """_copy_state_checkpoints skips copy_state for interior slots and filters mixed batches cleanly."""
    _, _, _, cuda_mod, copy_calls = cuda_arena_modules

    # Strict env flag parsing.
    monkeypatch.delenv(cuda_mod.INTERIOR_CHECKPOINT_ENV, raising=False)
    assert cuda_mod.interior_checkpoint_from_env() is False
    monkeypatch.setenv(cuda_mod.INTERIOR_CHECKPOINT_ENV, "0")
    assert cuda_mod.interior_checkpoint_from_env() is False
    monkeypatch.setenv(cuda_mod.INTERIOR_CHECKPOINT_ENV, "1")
    assert cuda_mod.interior_checkpoint_from_env() is True
    monkeypatch.setenv(cuda_mod.INTERIOR_CHECKPOINT_ENV, "invalid")
    with pytest.raises(ValueError, match=cuda_mod.INTERIOR_CHECKPOINT_ENV):
        cuda_mod.interior_checkpoint_from_env()

    storage = torch.arange(8 * 1 * 16, dtype=torch.uint8).view(8, 1, 16)
    runner = SimpleNamespace(_prefill_interior_mask=(True, True))

    # 1. All-interior slots: copy_state is never launched; interior destination slabs untouched.
    addresses_all = torch.tensor([[1, 0, 2, 0], [3, 0, 4, 0]], dtype=torch.int64)
    candidates_all = torch.tensor([[0, 128], [1, 128]], dtype=torch.int64)
    ends_all = torch.tensor([200, 210], dtype=torch.int64)
    dst2_before = storage[2, 0].clone()
    flags = cuda_mod.Qwen4CudaRunner._copy_state_checkpoints(
        runner, storage, addresses_all, candidates=candidates_all, ends=ends_all
    )
    assert flags.tolist() == [True, True]
    assert copy_calls == []
    assert runner._prefill_interior_mask is None
    assert torch.equal(storage[2, 0], dst2_before)

    # 2. Mixed interior + endpoint slots: only the endpoint slot is forwarded to copy_state.
    runner._prefill_interior_mask = (True, False, True)
    addresses_mix = torch.tensor([[1, 0, 2, 0], [3, 0, 5, 0], [6, 0, 7, 0]], dtype=torch.int64)
    candidates_mix = torch.tensor([[0, 128], [1, 256], [2, 128]], dtype=torch.int64)
    ends_mix = torch.tensor([200, 256, 150], dtype=torch.int64)
    dst2_before = storage[2, 0].clone()
    dst7_before = storage[7, 0].clone()
    flags_mix = cuda_mod.Qwen4CudaRunner._copy_state_checkpoints(
        runner, storage, addresses_mix, candidates=candidates_mix, ends=ends_mix
    )
    assert flags_mix.tolist() == [True, True, True]
    assert len(copy_calls) == 1
    assert copy_calls[0]["addresses"].tolist() == [[3, 0, 5, 0]]
    assert copy_calls[0]["candidates"].tolist() == [[1, 256]]
    assert torch.equal(storage[5, 0], storage[3, 0])  # endpoint copied
    assert torch.equal(storage[2, 0], dst2_before)    # interior slot not overwritten
    assert torch.equal(storage[7, 0], dst7_before)    # interior slot not overwritten

    # 3. Mask length mismatch raises RuntimeError rather than silently misaligning slots.
    runner._prefill_interior_mask = (True,)
    with pytest.raises(RuntimeError, match="interior checkpoint mask length"):
        cuda_mod.Qwen4CudaRunner._copy_state_checkpoints(
            runner, storage, addresses_all, candidates=candidates_all, ends=ends_all
        )

