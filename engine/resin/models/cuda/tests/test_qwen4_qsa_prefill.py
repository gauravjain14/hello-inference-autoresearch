"""Tests for fused QSA prefill (``qsa_prefill.py``) and single-pass GDN prefill (``gdn_prefill.py``).

Covers:
* ``RESIN_QWEN4_QSA_PREFILL`` and ``RESIN_QWEN4_GDN_PREFILL`` switch validation (unknown values raise);
* PDL contract check on all kernels in ``qsa_prefill.PDL_KERNELS`` and ``gdn_prefill.PDL_KERNELS``;
* ``gdn_varlen_chunk`` input/checkpoint validation (non-pow2 value_dim, out-of-range and duplicate rows);
* ``QsaTiledPromptRun.run_gated`` parity against exact reference attention + sigmoid_gate across
  multi-row packed prompts (different contexts, lengths, mod-4 tails, prefix-cache resume,
  distinct top-K sets for adjacent queries in the same query group, ``torch.inference_mode()``);
* ``_PackedAttention.run_gated`` with mixed dense + ``QsaTiledPromptRun`` and rejection in ``run``;
* ``Qwen4GatedDeltaNet.forward`` single-pass interior checkpoints (``RESIN_QWEN4_GDN_PREFILL=single_pass``)
  against ``reference`` on single-row (aligned and unaligned offsets) and multi-row packed prompts,
  plus >64-token chunked rows on CUDA;
* CUDA full-Qwen4-geometry tests: ``QsaTiledPromptRun`` (G=16, BM=128, int32 union_msk, TOP=512,
  complete > 512, extreme score dynamic range exact radix top-512, ``pdl=True``), ``gdn_varlen_chunk``
  (aligned/unaligned checkpoints, ``pdl=True``), and identical-key (``beta=1, g=0``) stress test.

On CPU-only hosts Triton runs in interpreter mode (``TRITON_INTERPRET=1``, FP32).
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if CUDA and not INTERPRET else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET),
    reason="CUDA, or a CPU process where this module imports Triton first",
)

_MODELS = Path(__file__).resolve().parents[1]
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
_MEMORY_OP = re.compile(r"tl\.(load|store|atomic_\w+)\(\s*([A-Za-z_]\w*)")

PAGE = 128
BLOCK = 4
TOP = 4
HEADS = 8
KV_HEADS = 2
DIM = 32
INDEX_HEADS = 4
INDEX_DIM = 64
ROTARY = 16
LAYER = 1
LAYERS = 2


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _load_qwen4_module(name: str):
    path = _QWEN4 / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"resin_models_cuda.qwen4.{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def prefill_modules(monkeypatch):
    """Load real Qwen4 prefill modules with minimal CPU-safe package stubs."""
    pkg_root = _module("resin_models_cuda", __path__=[str(_MODELS / "resin_models_cuda")])
    pkg_q4 = _module("resin_models_cuda.qwen4", __path__=[str(_QWEN4)])
    monkeypatch.setitem(sys.modules, "resin_models_cuda", pkg_root)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4", pkg_q4)
    monkeypatch.setitem(sys.modules, "flashinfer", _module("flashinfer", BatchDecodeWithPagedKVCacheWrapper=object))
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.cache",
        _module(
            "resin_models_cuda.qwen4.cache",
            PAGE_TOKENS=PAGE,
            STATE_GROUP=1,
            TARGET_GROUP=0,
            Qwen4CacheArena=object,
            Qwen4CacheGeometry=object,
            Qwen4DeviceCache=object,
            packed_cache=None,
            select_rows=None,
            state_block_tokens=lambda: 4096,
        ),
    )
    _load_qwen4_module("norms")
    indexing = _load_qwen4_module("indexing")
    qsa_scores = _load_qwen4_module("qsa_scores")
    qsa_decode = _load_qwen4_module("qsa_decode")
    qsa_prefill = _load_qwen4_module("qsa_prefill")
    gdn_prefill = _load_qwen4_module("gdn_prefill")
    attention = _load_qwen4_module("attention")
    packing = _load_qwen4_module("packing")
    return SimpleNamespace(
        indexing=indexing,
        qsa_scores=qsa_scores,
        qsa_decode=qsa_decode,
        qsa_prefill=qsa_prefill,
        gdn_prefill=gdn_prefill,
        attention=attention,
        packing=packing,
    )


class _PagedArenaCache:
    """Scattered multi-layer KV + index-key arena matching Qwen4CacheArena's layout."""

    def __init__(
        self,
        rows: int,
        pages_per_row: int,
        *,
        kv_heads: int = KV_HEADS,
        dim: int = DIM,
        index_dim: int = INDEX_DIM,
        dtype: torch.dtype,
        device: str,
        seed: int,
    ):
        gen = torch.Generator().manual_seed(seed)
        total_pages = rows * pages_per_row + 1
        perm = torch.randperm(total_pages - 1, generator=gen) + 1
        slab_ids = perm.view(rows, pages_per_row).to(dtype=torch.int32, device=device)
        self.groups = [SimpleNamespace(slab_ids=slab_ids)]
        kv_arena = (
            torch.randn(total_pages * LAYERS, 2, PAGE, kv_heads, dim, generator=gen) * 0.3
        ).to(dtype=dtype, device=device)
        self.keys = kv_arena[:, 0]
        self.values = kv_arena[:, 1]
        self.index_rows = (
            torch.randn(total_pages * LAYERS * PAGE, index_dim, generator=gen) * 0.25
        ).to(dtype=dtype, device=device)

    def kv_unit_pages(self, starts: Tensor, layer: int) -> Tensor:
        pages = starts // PAGE
        slab = self.groups[0].slab_ids
        clamped = pages.clamp(max=slab.shape[1] - 1)
        sids = torch.where(pages < slab.shape[1], slab.gather(1, clamped), torch.zeros_like(pages, dtype=torch.int32))
        return sids * LAYERS + layer

    def index_key_rows(self, layer: int, positions: Tensor) -> Tensor:
        pages = positions // PAGE
        in_page = positions % PAGE
        slab = self.groups[0].slab_ids
        clamped = pages.clamp(max=slab.shape[1] - 1)
        sids = torch.where(pages < slab.shape[1], slab.gather(1, clamped), torch.zeros_like(pages, dtype=torch.int32))
        return (sids * LAYERS + layer) * PAGE + in_page


def _rotary(num_blocks: int, rotary_dim: int, *, dtype: torch.dtype, device: str) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(num_blocks, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype=dtype, device=device), emb.sin().to(dtype=dtype, device=device)


def _reference_qsa_gated(cache, geom, row_spans, positions, query, gate, iq, nw, eps, cos, sin, layer):
    device = query.device
    out = torch.empty((positions.numel(), geom.num_heads * geom.head_dim), dtype=query.dtype, device=device)
    group = geom.num_heads // geom.num_kv_heads
    rows_total = cache.groups[0].slab_ids.shape[0]
    for cache_row, first, stop, row_nb in row_spans:
        pos_b = torch.arange(row_nb * geom.block, device=device)
        idx_r = cache.index_key_rows(layer, pos_b.unsqueeze(0).expand(rows_total, -1))[cache_row]
        raw = cache.index_rows[idx_r].reshape(row_nb, geom.block, -1)
        pooled = raw.float().mean(dim=1).to(raw.dtype)
        normed = (
            pooled.float()
            * torch.rsqrt(pooled.float().square().mean(-1, keepdim=True) + eps)
            * (1.0 + nw.float())
        ).to(pooled.dtype)
        rdim = cos.shape[-1]
        half = rdim // 2
        rot = normed[:, :rdim]
        c_b, s_b = cos[:row_nb], sin[:row_nb]
        rot_half = torch.cat([-rot[:, half:], rot[:, :half]], dim=-1)
        rotated = rot * c_b + rot_half * s_b
        bkeys = torch.cat([rotated, normed[:, rdim:]], dim=-1)

        iq_r = iq[first:stop]
        pos_r = positions[first:stop]
        top = min(geom.top_blocks, row_nb)
        complete = torch.div(pos_r + 1, geom.block, rounding_mode="floor")
        cols = torch.arange(row_nb, device=device)
        sc = torch.relu(torch.matmul(iq_r.float(), bkeys.float().t())).sum(1) * (1.0 / math.sqrt(iq_r.shape[-1]))
        sc = torch.where(cols < complete[:, None], sc, float("-inf"))
        sel = torch.topk(sc, top, dim=-1).indices

        max_pos = int(pos_r.max().item()) + 1
        all_t = torch.arange(max_pos, device=device)
        u_all = cache.kv_unit_pages(all_t.unsqueeze(0).expand(rows_total, -1), layer)[cache_row]
        k_all = cache.keys[u_all, all_t % PAGE].repeat_interleave(group, dim=1)
        v_all = cache.values[u_all, all_t % PAGE].repeat_interleave(group, dim=1)
        for qi_local in range(stop - first):
            qi = first + qi_local
            p_val = int(pos_r[qi_local].item())
            comp = (p_val + 1) // geom.block
            k_cnt = min(comp, top)
            blks = sel[qi_local, :k_cnt]
            tok_blks = (blks[:, None] * geom.block + torch.arange(geom.block, device=device)[None, :]).reshape(-1)
            tail = torch.arange(comp * geom.block, p_val + 1, device=device)
            toks = torch.cat([tok_blks, tail])
            scores = torch.einsum("hd,lhd->hl", query[qi].float(), k_all[toks].float()) * geom.softmax_scale
            probs = torch.softmax(scores, dim=-1).to(query.dtype).float()
            att = torch.einsum("hl,lhd->hd", probs, v_all[toks].float()).to(query.dtype)
            out[qi] = (att * torch.sigmoid(gate[qi])).reshape(-1)
    return out


def _pdl_violations(module) -> list[str]:
    problems = []
    kernels = {
        name: value
        for name, value in vars(module).items()
        if name.startswith("_") and name.endswith("_kernel") and hasattr(value, "fn")
    }
    for name, kernel in kernels.items():
        if "gdc_" in inspect.getsource(kernel.fn) and name not in module.PDL_KERNELS:
            problems.append(f"{name} uses gdc_* but is not listed in PDL_KERNELS")
    for name, allowed in module.PDL_KERNELS.items():
        if name not in kernels:
            problems.append(f"PDL_KERNELS names {name}, which is not a kernel of the module")
            continue
        source = inspect.getsource(kernels[name].fn)
        wait = source.find("gdc_wait()")
        if wait < 0:
            problems.append(f"{name} never calls gdc_wait")
            continue
        trigger = source.find("gdc_launch_dependents()")
        if 0 <= trigger < wait:
            problems.append(f"{name} triggers its dependents before its gdc_wait")
        for match in _MEMORY_OP.finditer(source[:wait]):
            op, target = match.groups()
            if op != "load" or target not in allowed:
                problems.append(f"{name}: tl.{op}({target} ...) before gdc_wait")
    return problems


def _load_gdn_model_modules(prefill_modules, monkeypatch):
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen3_5", _module("resin_models_cuda.qwen3_5", __path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen3_5.cache",
        _module("resin_models_cuda.qwen3_5.cache", DeviceCache=type("_DeviceCache", (), {})),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.hyper",
        _module("h", apply_pending=None, counters_for=None, hyper_decode=None, pad_projection=None, prefill_mode=lambda: "torch"),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.moe_decode",
        _module("md", MAX_DECODE_ROWS=16, TOPK=8, block_operands=None, counters_for=None, decode_mode=lambda: "eager", moe_decode=None),
    )
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.moe", _module("mf", fused_experts_fp8=None))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4.pdl", _module("p", decode_pdl=lambda: False))

    gdn_prefill = prefill_modules.gdn_prefill

    def _ref_chunk_gated_delta_rule(q, k, v, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel, cu_seqlens):
        if q.is_cuda:
            return gdn_prefill.gdn_varlen_recurrent(q, k, v, g, beta, initial_state, cu_seqlens)
        return gdn_prefill.gdn_varlen_recurrent_reference(q, k, v, g, beta, initial_state, cu_seqlens)

    monkeypatch.setitem(sys.modules, "fla", _module("fla", __path__=[]))
    monkeypatch.setitem(sys.modules, "fla.ops", _module("fla.ops", __path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "fla.ops.gated_delta_rule",
        _module("fla.ops.gated_delta_rule", chunk_gated_delta_rule=_ref_chunk_gated_delta_rule),
    )
    return _load_qwen4_module("config"), _load_qwen4_module("model")


def test_prefill_mode_switches(prefill_modules, monkeypatch):
    qsa = prefill_modules.qsa_prefill
    gdn = prefill_modules.gdn_prefill

    monkeypatch.delenv(qsa.MODE_ENV, raising=False)
    assert qsa.prefill_mode() == "reference"
    monkeypatch.setenv(qsa.MODE_ENV, "fused")
    assert qsa.prefill_mode() == "fused"
    monkeypatch.setenv(qsa.MODE_ENV, "Fused")
    with pytest.raises(ValueError, match="RESIN_QWEN4_QSA_PREFILL"):
        qsa.prefill_mode()

    monkeypatch.delenv(gdn.MODE_ENV, raising=False)
    assert gdn.prefill_mode() == "reference"
    monkeypatch.setenv(gdn.MODE_ENV, "single_pass")
    assert gdn.prefill_mode() == "single_pass"
    monkeypatch.setenv(gdn.MODE_ENV, "bad_mode")
    with pytest.raises(ValueError, match="RESIN_QWEN4_GDN_PREFILL"):
        gdn.prefill_mode()


def test_pdl_contract_qsa_and_gdn_prefill(prefill_modules):
    assert prefill_modules.qsa_prefill.PDL_KERNELS
    assert _pdl_violations(prefill_modules.qsa_prefill) == []
    assert prefill_modules.gdn_prefill.PDL_KERNELS
    assert _pdl_violations(prefill_modules.gdn_prefill) == []


def test_gdn_varlen_chunk_validation(prefill_modules):
    gdn = prefill_modules.gdn_prefill
    q = torch.zeros(1, 16, 2, 16)
    v = torch.zeros(1, 16, 4, 32)
    g = torch.zeros(1, 16, 4)
    b = torch.zeros(1, 16, 4)
    h0 = torch.zeros(1, 4, 16, 32)
    cu = torch.tensor([0, 16], dtype=torch.int64)
    with pytest.raises(ValueError, match="checkpoint row"):
        gdn.gdn_varlen_chunk(q, q, v, g, b, h0, cu, (16,), ckpt_entries=((1, 4),))
    with pytest.raises(ValueError, match="duplicate checkpoint"):
        gdn.gdn_varlen_chunk(q, q, v, g, b, h0, cu, (16,), ckpt_entries=((0, 4), (0, 8)))
    with pytest.raises(ValueError, match="checkpoint offset"):
        gdn.gdn_varlen_chunk(q, q, v, g, b, h0, cu, (16,), ckpt_entries=((0, 16),))
    with pytest.raises(ValueError, match="checkpoint offset"):
        gdn.gdn_varlen_chunk(q, q, v, g, b, h0, cu, (16,), ckpt_entries=((0, 0),))


def test_qsa_tiled_prompt_run_matches_reference_packed(prefill_modules):
    """Multi-row packed QsaTiledPromptRun with distinct per-query top-K sets inside the same group.

    Because adjacent queries in the same group select disjoint blocks with large score margin,
    any per-query bitmask bug in ``_qsa_tiled_attn_kernel`` immediately fails this test.
    """
    indexing = prefill_modules.indexing
    qsa_prefill = prefill_modules.qsa_prefill

    geom = indexing.QsaGeometry(
        block=BLOCK,
        top_blocks=TOP,
        index_dim=INDEX_DIM,
        softmax_scale=DIM**-0.5,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        pages_per_unit=2 * PAGE // BLOCK,
    )
    cache = _PagedArenaCache(rows=2, pages_per_row=2, dtype=DTYPE, device=DEVICE, seed=19)
    row_specs = [(0, 36, 44), (1, 128, 135)]
    pos_parts, row_spans = [], []
    cur = 0
    for r, start_p, end_p in row_specs:
        pos_parts.append(torch.arange(start_p, end_p, dtype=torch.int64, device=DEVICE))
        row_spans.append((r, cur, cur + (end_p - start_p), end_p // BLOCK))
        cur += end_p - start_p
    positions = torch.cat(pos_parts)
    n_q = positions.numel()
    max_nb = max(nb for _, _, _, nb in row_spans)

    gen = torch.Generator().manual_seed(29)
    query = (torch.randn(n_q, HEADS, DIM, generator=gen) * 0.4).to(dtype=DTYPE, device=DEVICE)
    gate = (torch.randn(n_q, HEADS, DIM, generator=gen) * 0.5).to(dtype=DTYPE, device=DEVICE)
    nw = (torch.randn(INDEX_DIM, generator=gen) * 0.1).to(dtype=DTYPE, device=DEVICE)
    cos, sin = _rotary(max_nb, ROTARY, dtype=DTYPE, device=DEVICE)

    index_query = torch.zeros(n_q, INDEX_HEADS, INDEX_DIM, dtype=DTYPE, device=DEVICE)
    rows_total = 2
    for cache_row, first, stop, row_nb in row_spans:
        for b in range(row_nb):
            sig = torch.zeros(INDEX_DIM, dtype=DTYPE, device=DEVICE)
            sig[ROTARY + (b % (INDEX_DIM - ROTARY))] = 4.0
            toks = torch.arange(b * BLOCK, (b + 1) * BLOCK, device=DEVICE)
            idx_r = cache.index_key_rows(LAYER, toks.unsqueeze(0).expand(rows_total, -1))[cache_row]
            cache.index_rows[idx_r] = sig
        for qi_local in range(stop - first):
            qi = first + qi_local
            comp = (int(positions[qi].item()) + 1) // BLOCK
            chosen = [(qi_local * 2 + j) % comp for j in range(min(TOP, comp))]
            for b in chosen:
                index_query[qi, :, ROTARY + (b % (INDEX_DIM - ROTARY))] += 2.0

    ref = _reference_qsa_gated(cache, geom, row_spans, positions, query, gate, index_query, nw, 1e-6, cos, sin, LAYER)
    with torch.inference_mode():
        run = qsa_prefill.QsaTiledPromptRun(cache, geom, row_spans, positions, (cos, sin), pdl=False)
        got = run.run_gated(LAYER, query, gate, index_query, nw, 1e-6)
    atol = 5e-3 if DTYPE == torch.bfloat16 else 1e-3
    torch.testing.assert_close(got.float(), ref.float(), atol=atol, rtol=1e-2)


def test_packed_attention_run_gated_with_qsa_tiled(prefill_modules, monkeypatch):
    """Exercise real ``_PackedAttention.run_gated`` with mixed dense + ``QsaTiledPromptRun``
    and confirm ``_PackedAttention.run`` rejects ``QsaTiledPromptRun``."""
    indexing = prefill_modules.indexing
    qsa_prefill = prefill_modules.qsa_prefill
    attention = prefill_modules.attention

    for mod_name, attrs in (
        ("resin", dict(BatchPhase=object, RunnerConfig=object)),
        ("resin.backend", dict(__path__=[])),
        ("resin.backend.capacity", dict(plan_cache_capacity=None)),
        ("resin.backend.cuda", dict(__path__=[])),
        ("resin.backend.cuda.completion", dict(CudaContinuation=object, DeviceAcceptance=object)),
        ("resin.backend.cuda.graphs", dict(
            CudaGraphMode=object, CudaGraphStep=object, GraphShape=object, resolve_decode_graph_shapes=None
        )),
        ("resin.backend.cuda.runner", dict(
            CudaRunner=object, capture_sampling_inputs=None, graph_sample=None, pad_sampling_inputs=None
        )),
        ("resin.backend.cuda.scoring", dict(format_output=None, prompt_scores=None, score_completion=None)),
        ("resin.backend.cuda.slab", dict(graph_scratch_parent_count=None)),
        ("resin.backend.cuda.staging", dict(TensorStager=object)),
        ("resin.backend.speculative", dict(SpeculativeStats=object)),
        ("resin_models_cuda.qwen3_5", dict(__path__=[])),
        ("resin_models_cuda.qwen3_5.attention", dict(PagedAttentionRuntime=object)),
        ("resin_models_cuda.qwen3_5.cuda", dict(
            Qwen3_5CudaRunner=type("_Q35Runner", (), {}), _Completion=object, _Feedback=object
        )),
        ("resin_models_cuda.qwen4.checkpoint", dict(DEFAULT_MODEL="", load_model=None, resolve_model_path=None)),
        ("resin_models_cuda.qwen4.pdl", dict(decode_pdl=lambda: False)),
        ("resin_models_cuda.qwen4.prefill_graphs", dict(
            PrefillLayerGraphs=object, activation_reserve_use=None, region_buffer_bytes=None
        )),
    ):
        monkeypatch.setitem(sys.modules, mod_name, _module(mod_name, **attrs))

    cuda_mod = _load_qwen4_module("cuda")

    cache = _PagedArenaCache(rows=2, pages_per_row=2, dtype=DTYPE, device=DEVICE, seed=53)
    geom = indexing.QsaGeometry(
        block=BLOCK, top_blocks=TOP, index_dim=INDEX_DIM, softmax_scale=DIM**-0.5,
        num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=DIM, pages_per_unit=2 * PAGE // BLOCK,
    )
    dense_tokens = torch.tensor([0, 1, 2], dtype=torch.long, device=DEVICE)
    sparse_tokens = torch.tensor([3, 4, 5, 6], dtype=torch.long, device=DEVICE)
    sparse_pos = torch.tensor([36, 37, 38, 39], dtype=torch.long, device=DEVICE)
    cos, sin = _rotary(10, ROTARY, dtype=DTYPE, device=DEVICE)
    tiled = qsa_prefill.QsaTiledPromptRun(cache, geom, [(1, 0, 4, 10)], sparse_pos, (cos, sin), pdl=False)

    class _FakeDense:
        def run(self, q, layer):
            return q * 0.5

    packed = cuda_mod._PackedAttention(_FakeDense(), dense_tokens, (sparse_tokens, tiled))
    gen = torch.Generator().manual_seed(61)
    q = (torch.randn(1, 7, HEADS, DIM, generator=gen) * 0.3).to(dtype=DTYPE, device=DEVICE)
    g = (torch.randn(1, 7, HEADS, DIM, generator=gen) * 0.5).to(dtype=DTYPE, device=DEVICE)
    iq = (torch.randn(1, 7, INDEX_HEADS, INDEX_DIM, generator=gen) * 0.3).to(dtype=DTYPE, device=DEVICE)
    nw = (torch.randn(INDEX_DIM, generator=gen) * 0.1).to(dtype=DTYPE, device=DEVICE)

    with pytest.raises(TypeError, match="QsaTiledPromptRun"):
        packed.run(LAYER, q, iq, nw, 1e-6)

    got = packed.run_gated(LAYER, q, g, iq, nw, 1e-6)
    want_dense = attention.sigmoid_gate(q[:, dense_tokens] * 0.5, g[:, dense_tokens])
    want_sparse = tiled.run_gated(LAYER, q[0, sparse_tokens], g[0, sparse_tokens], iq[0, sparse_tokens], nw, 1e-6)
    torch.testing.assert_close(got[0, dense_tokens].float(), want_dense[0].float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got[0, sparse_tokens].float(), want_sparse.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("lengths", "entries"),
    [
        ((18,), [(0, 8, 1, 0)]),  # single-row aligned (multiple of 8)
        ((18,), [(0, 11, 1, 0)]),  # single-row unaligned
        ((12, 20, 15), [(0, 8, 1, 0), (2, 9, 2, 1)]),  # multi-row packed with aligned & unaligned + unsplit row
    ],
    ids=["single_aligned", "single_unaligned", "multi_row_packed"],
)
def test_gdn_single_pass_interior_checkpoints_matches_reference(prefill_modules, monkeypatch, lengths, entries):
    """Real ``Qwen4GatedDeltaNet.forward`` with ``RESIN_QWEN4_GDN_PREFILL=single_pass`` vs ``reference``."""
    config_mod, model_mod = _load_gdn_model_modules(prefill_modules, monkeypatch)
    gdn_prefill = prefill_modules.gdn_prefill
    packing_mod = prefill_modules.packing

    cfg = config_mod.Qwen4Config(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rotary_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=(0,),
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        seed=1,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        eos_token_id=63,
    )
    torch.manual_seed(17)
    gdn = model_mod.Qwen4GatedDeltaNet(cfg).to(dtype=DTYPE, device=DEVICE)
    gdn.A_log.data = gdn.A_log.data.float()
    gdn.dt_bias.data = gdn.dt_bias.data.float()

    spans, cursor = [], 0
    for length in lengths:
        spans.append((cursor, cursor + length))
        cursor += length
    packing = packing_mod.PackedRows(spans, DEVICE)
    interior = packing_mod.InteriorCheckpoints(packing, entries)
    hidden = (torch.randn(1, cursor, 64) * 0.3).to(dtype=DTYPE, device=DEVICE)
    rec0 = (torch.randn(len(lengths), 4, 16, 32) * 0.2).to(dtype=torch.float32, device=DEVICE)
    conv0 = (torch.randn(len(lengths), gdn.conv_dim, 3) * 0.3).to(dtype=DTYPE, device=DEVICE)

    def _run(mode: str):
        monkeypatch.setenv(gdn_prefill.MODE_ENV, mode)
        cache = SimpleNamespace(
            convolution_states=torch.zeros(4, 2, 2, gdn.conv_dim, 3, dtype=DTYPE, device=DEVICE),
            recurrent_states=torch.zeros(4, 2, 2, 4, 16, 32, dtype=torch.float32, device=DEVICE),
        )
        out, rec_f, conv_f = gdn(
            hidden, rec0, conv0, packing=packing, interior_checkpoints=interior, cache=cache, linear_layer=1
        )
        return out, rec_f, conv_f, cache.convolution_states, cache.recurrent_states

    r_out, r_rec, r_conv, r_ck_conv, r_ck_rec = _run("reference")
    s_out, s_rec, s_conv, s_ck_conv, s_ck_rec = _run("single_pass")

    atol = 1e-2 if DTYPE == torch.bfloat16 else 1e-4
    torch.testing.assert_close(s_out.float(), r_out.float(), atol=atol, rtol=1e-2)
    torch.testing.assert_close(s_rec, r_rec, atol=atol, rtol=1e-2)
    torch.testing.assert_close(s_conv.float(), r_conv.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_ck_conv.float(), r_ck_conv.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_ck_rec, r_ck_rec, atol=atol, rtol=1e-2)


@pytest.mark.skipif(DEVICE != "cuda", reason="Chunked (>64) GDN forward check requires CUDA")
@pytest.mark.parametrize(
    ("lengths", "entries"),
    [
        ((140,), [(0, 64, 1, 0)]),  # single-row chunk-aligned (offset=64)
        ((130, 80, 140), [(0, 64, 1, 0), (2, 128, 2, 1)]),  # multi-row >64 chunk-aligned + unsplit row
    ],
    ids=["single_chunk_aligned", "multi_chunk_aligned"],
)
def test_gdn_forward_chunked_interior_checkpoints_cuda(prefill_modules, monkeypatch, lengths, entries):
    """Exercise >64-token chunked ``gdn_varlen_chunk`` through ``Qwen4GatedDeltaNet.forward`` on CUDA."""
    config_mod, model_mod = _load_gdn_model_modules(prefill_modules, monkeypatch)
    gdn_prefill = prefill_modules.gdn_prefill
    packing_mod = prefill_modules.packing

    cfg = config_mod.Qwen4Config(
        vocab_size=64,
        hidden_size=128,
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rotary_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=(0,),
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        seed=1,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        eos_token_id=63,
    )
    torch.manual_seed(23)
    gdn = model_mod.Qwen4GatedDeltaNet(cfg).to(dtype=torch.bfloat16, device="cuda")
    gdn.A_log.data = gdn.A_log.data.float()
    gdn.dt_bias.data = gdn.dt_bias.data.float()

    spans, cursor = [], 0
    for length in lengths:
        spans.append((cursor, cursor + length))
        cursor += length
    packing = packing_mod.PackedRows(spans, "cuda")
    interior = packing_mod.InteriorCheckpoints(packing, entries)
    hidden = (torch.randn(1, cursor, 128, device="cuda") * 0.25).bfloat16()
    rec0 = (torch.randn(len(lengths), 4, 32, 64, device="cuda") * 0.2).float()
    conv0 = (torch.randn(len(lengths), gdn.conv_dim, 3, device="cuda") * 0.25).bfloat16()

    def _run(mode: str):
        monkeypatch.setenv(gdn_prefill.MODE_ENV, mode)
        cache = SimpleNamespace(
            convolution_states=torch.zeros(4, 2, 2, gdn.conv_dim, 3, dtype=torch.bfloat16, device="cuda"),
            recurrent_states=torch.zeros(4, 2, 2, 4, 32, 64, dtype=torch.float32, device="cuda"),
        )
        out, rec_f, conv_f = gdn(
            hidden, rec0, conv0, packing=packing, interior_checkpoints=interior, cache=cache, linear_layer=1
        )
        return out, rec_f, conv_f, cache.convolution_states, cache.recurrent_states

    r_out, r_rec, r_conv, r_ck_conv, r_ck_rec = _run("reference")
    s_out, s_rec, s_conv, s_ck_conv, s_ck_rec = _run("single_pass")
    torch.testing.assert_close(s_out.float(), r_out.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_rec, r_rec, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(s_conv.float(), r_conv.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_ck_conv.float(), r_ck_conv.float(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_ck_rec, r_ck_rec, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(DEVICE != "cuda", reason="Full Qwen4 chunked GDN GPU test requires CUDA")
def test_gdn_varlen_chunk_qwen4_geometry_cuda(prefill_modules):
    gdn = prefill_modules.gdn_prefill
    gen = torch.Generator(device="cuda").manual_seed(101)
    hk, hv, k_dim, v_dim = 16, 32, 128, 128
    lengths = (128, 300, 512)
    total = sum(lengths)
    cu = torch.tensor([0, 128, 428, 940], dtype=torch.int64, device="cuda")
    q = (torch.randn(1, total, hk, k_dim, generator=gen, device="cuda") * 0.4).bfloat16()
    k = (torch.randn(1, total, hk, k_dim, generator=gen, device="cuda") * 0.4).bfloat16()
    v = (torch.randn(1, total, hv, v_dim, generator=gen, device="cuda") * 0.4).bfloat16()
    g = (-torch.rand(1, total, hv, generator=gen, device="cuda") * 0.25 - 0.01).float()
    b = torch.sigmoid(torch.randn(1, total, hv, generator=gen, device="cuda")).bfloat16()
    h0 = (torch.randn(3, hv, k_dim, v_dim, generator=gen, device="cuda") * 0.2).float()
    entries = ((0, 64), (1, 150), (2, 256))

    ref_offs = torch.tensor([64, 150, 256], dtype=torch.int64, device="cuda")
    ref_maps = torch.tensor([0, 1, 2], dtype=torch.int64, device="cuda")
    ro, rht, rck = gdn.gdn_varlen_recurrent(q, k, v, g, b, h0, cu, ckpt_offsets=ref_offs, ckpt_map=ref_maps, ckpt_count=3)
    for pdl in (False, True):
        with torch.inference_mode():
            go, ght, gck = gdn.gdn_varlen_chunk(q, k, v, g, b, h0, cu, lengths, ckpt_entries=entries, pdl=pdl)
        assert gck is not None and torch.isfinite(go).all() and torch.isfinite(ght).all() and torch.isfinite(gck).all()
        torch.testing.assert_close(go.float(), ro.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(ght, rht, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(gck, rck, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(DEVICE != "cuda", reason="Identical-key chunked GDN stress test requires CUDA")
def test_gdn_varlen_chunk_identical_key_cuda(prefill_modules):
    gdn = prefill_modules.gdn_prefill
    gen = torch.Generator(device="cuda").manual_seed(109)
    hk, hv, k_dim, v_dim = 16, 32, 128, 128
    tokens = 128
    q = torch.ones(1, tokens, hk, k_dim, dtype=torch.bfloat16, device="cuda")
    k = torch.ones(1, tokens, hk, k_dim, dtype=torch.bfloat16, device="cuda")
    v = (torch.randn(1, tokens, hv, v_dim, generator=gen, device="cuda") * 0.4).bfloat16()
    g = torch.zeros(1, tokens, hv, dtype=torch.float32, device="cuda")
    b = torch.ones(1, tokens, hv, dtype=torch.bfloat16, device="cuda")
    h0 = torch.zeros(1, hv, k_dim, v_dim, dtype=torch.float32, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int64, device="cuda")
    ro, rht, rck = gdn.gdn_varlen_recurrent(
        q, k, v, g, b, h0, cu,
        ckpt_offsets=torch.tensor([64], dtype=torch.int64, device="cuda"),
        ckpt_map=torch.tensor([0], dtype=torch.int64, device="cuda"),
        ckpt_count=1,
    )
    go, ght, gck = gdn.gdn_varlen_chunk(q, k, v, g, b, h0, cu, (tokens,), ckpt_entries=((0, 64),))
    assert gck is not None and torch.isfinite(go).all() and torch.isfinite(ght).all() and torch.isfinite(gck).all()
    torch.testing.assert_close(go.float(), ro.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(ght, rht, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gck, rck, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(DEVICE != "cuda", reason="Full Qwen4 geometry QSA test requires CUDA")
def test_qsa_tiled_prompt_run_full_qwen4_geometry_cuda(prefill_modules):
    """Full Qwen4 geometry (H=16, KVH=2, D=256, G=16, BM=128, int32 union_msk, TOP=512, complete > 512, pdl=True)
    plus exact IEEE-754 float-bit radix top-512 verification under >1e8x score dynamic range."""
    indexing = prefill_modules.indexing
    qsa_prefill = prefill_modules.qsa_prefill

    geom = indexing.QsaGeometry(
        block=4,
        top_blocks=512,
        index_dim=128,
        softmax_scale=256**-0.5,
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        pages_per_unit=64,
    )
    # 2560 tokens => 640 complete blocks (> TOP=512); sparse suffix [2051, 2115) = 64 queries (4 groups of G=16).
    cache = _PagedArenaCache(
        rows=1, pages_per_row=21, kv_heads=2, dim=256, index_dim=128, dtype=torch.bfloat16, device="cuda", seed=131
    )
    positions = torch.arange(2051, 2115, dtype=torch.int64, device="cuda")
    n_q = positions.numel()
    nb = 2115 // 4
    row_spans = [(0, 0, n_q, nb)]

    gen = torch.Generator(device="cuda").manual_seed(137)
    query = (torch.randn(n_q, 16, 256, generator=gen, device="cuda") * 0.25).bfloat16()
    gate = (torch.randn(n_q, 16, 256, generator=gen, device="cuda") * 0.5).bfloat16()
    iq = (torch.randn(n_q, 4, 128, generator=gen, device="cuda") * 0.35).bfloat16()
    nw = (torch.randn(128, generator=gen, device="cuda") * 0.1).bfloat16()
    cos, sin = _rotary(nb, 64, dtype=torch.bfloat16, device="cuda")

    ref = _reference_qsa_gated(cache, geom, row_spans, positions, query, gate, iq, nw, 1e-6, cos, sin, LAYER)
    for pdl in (False, True):
        with torch.inference_mode():
            run = qsa_prefill.QsaTiledPromptRun(cache, geom, row_spans, positions, (cos, sin), pdl=pdl)
            assert run.group_q == 16 and run.bm == 128
            got = run.run_gated(LAYER, query, gate, iq, nw, 1e-6)
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-3, rtol=2e-2)

    # Verify exact IEEE-754 float-bit radix top-512 under >1e8x dynamic range (sink outlier + small tail).
    sc_ext = torch.rand(16, 1024, generator=gen, device="cuda", dtype=torch.float32) * 1e-4
    sc_ext[:, 0] = 1e4  # 1e8x sink outlier
    pos_ext = torch.full((16,), 1024 * 4 - 1, dtype=torch.int32, device="cuda")
    out_radix = torch.empty((16, 512), dtype=torch.int32, device="cuda")
    qsa_prefill._qsa_radix_topk_kernel[(16,)](
        sc_ext, pos_ext, out_radix, out_radix.stride(0), 1024,
        TOP_WIDTH=512, TOP_POW2=512, BLOCK=4, CHUNK=512, USE_PDL=False, num_warps=4,
    )
    ref_top = torch.topk(sc_ext, 512, dim=-1).indices.to(torch.int32)
    assert torch.equal(out_radix.sort(dim=-1).values, ref_top.sort(dim=-1).values)
