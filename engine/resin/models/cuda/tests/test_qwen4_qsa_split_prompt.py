"""Tests for ``QsaSplitPromptRun`` and ``_PackedAttention.run_gated`` over paged KV.

Exercises the real production ``QsaSplitPromptRun`` (``attention.py``),
``index_page_rows`` / ``block_scores`` / ``select_from_scores`` (``qsa_scores.py``),
``unit_rows`` / ``qsa_decode`` (``qsa_decode.py``), and ``_PackedAttention`` (``cuda.py``)
across scattered multi-layer paged KV tables for:

* single-row sparse prompt suffixes;
* multi-row packed sparse prompts (different contexts, lengths, and mod-4 tails);
* direct parity of ``QsaSplitPromptRun.run_gated`` against ``QsaPromptRun.run`` +
  ``sigmoid_gate`` (exercising ``QsaSparseRun``, ``kv_page_views``, ``sparse_pages``,
  and ``place_part_pages`` over a keys-then-values strided arena on both CPU and CUDA);
* mixed dense+sparse multi-row packed prompts through ``_PackedAttention.run_gated``;
* explicit rejection of ``QsaSplitPromptRun`` in ``_PackedAttention.run``.

On CPU-only hosts Triton runs in interpreter mode (``TRITON_INTERPRET=1``, FP32).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from dataclasses import dataclass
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

PAGE = 128
BLOCK = 4
TOP = 8
HEADS = 4
KV_HEADS = 2
DIM = 64
INDEX_HEADS = 16
INDEX_DIM = 32
ROTARY = 16
LAYERS = 3
LAYER = 1  # non-zero layer catches missing layer offset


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


@dataclass(frozen=True)
class _FakeGroup:
    slab_ids: Tensor
    slotnums: Tensor
    first_blocks: Tensor
    live_state: bool = False


class _PagedArenaCache:
    """Minimal real-addressing paged KV + index-key cache matching ``Qwen4DeviceCache``."""

    def __init__(
        self,
        *,
        rows: int,
        pages_per_row: int,
        dtype: torch.dtype,
        device: str,
        seed: int,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        full_layers = LAYERS
        unit_elements = 2 * PAGE * KV_HEADS * DIM
        index_elements = full_layers * PAGE * INDEX_DIM
        index_units = (index_elements + unit_elements - 1) // unit_elements
        block_units = full_layers + index_units
        blocks_per_slab = 2
        slab_units = block_units * blocks_per_slab
        total_blocks = rows * pages_per_row
        num_slabs = (total_blocks + blocks_per_slab - 1) // blocks_per_slab + 2

        self.geometry = SimpleNamespace(
            full_layers=full_layers,
            index_units=index_units,
            block_units=block_units,
            slab_units=slab_units,
            unit_elements=unit_elements,
            index_dim=INDEX_DIM,
            kv_heads=KV_HEADS,
            head_dim=DIM,
            target_blocks_per_slab=blocks_per_slab,
        )
        # Scatter (slab, slot) assignments across non-zero slabs so wrong row indexing fails.
        perm = torch.randperm(total_blocks, generator=gen)
        slab_ids = (perm // blocks_per_slab + 1).view(rows, pages_per_row).to(
            dtype=torch.int64, device=device
        )
        slotnums = (perm % blocks_per_slab).view(rows, pages_per_row).to(
            dtype=torch.int64, device=device
        )
        first_blocks = torch.zeros(rows, dtype=torch.int64, device=device)
        self.groups = (_FakeGroup(slab_ids, slotnums, first_blocks),)

        total_units = num_slabs * slab_units
        # Match Qwen4CacheArena's exact keys-then-values strided layout in one unit buffer
        # so ``kv_page_views`` (used by ``QsaSparseRun`` / ``QsaPromptRun``) succeeds.
        page_elements = PAGE * KV_HEADS * DIM
        page_shape = (total_units, PAGE, KV_HEADS, DIM)
        page_stride = (unit_elements, KV_HEADS * DIM, DIM, 1)
        self._kv_storage = torch.randn(total_units * unit_elements, generator=gen).to(
            dtype=dtype, device=device
        )
        self.keys = torch.as_strided(self._kv_storage, page_shape, page_stride)
        self.values = torch.as_strided(
            self._kv_storage, page_shape, page_stride, storage_offset=page_elements
        )
        rows_per_unit = unit_elements // INDEX_DIM
        self.index_rows = torch.randn(total_units * rows_per_unit, INDEX_DIM, generator=gen).to(
            dtype=dtype, device=device
        )

    def _page_locations(self, layer_offset: int, positions: Tensor) -> tuple[Tensor, Tensor]:
        group = self.groups[0]
        logical = positions.div(PAGE, rounding_mode="floor").clamp(0, group.slab_ids.shape[1] - 1)
        slabs = torch.gather(group.slab_ids, 1, logical)
        slots = torch.gather(group.slotnums, 1, logical)
        offsets = positions.remainder(PAGE)
        pages = (
            slabs * self.geometry.slab_units
            + slots * self.geometry.block_units
            + layer_offset
        )
        return pages, offsets

    def kv_unit_pages(self, positions: Tensor, layer: int) -> Tensor:
        pages, _ = self._page_locations(layer, positions)
        return pages

    def index_key_rows(self, layer: int, positions: Tensor) -> Tensor:
        pages, offsets = self._page_locations(self.geometry.full_layers, positions)
        rows_per_unit = self.geometry.unit_elements // INDEX_DIM
        return pages * rows_per_unit + layer * PAGE + offsets


@pytest.fixture
def qsa_modules(monkeypatch):
    pkg_root = _module("resin_models_cuda", __path__=[str(_MODELS / "resin_models_cuda")])
    pkg_q4 = _module("resin_models_cuda.qwen4", __path__=[str(_QWEN4)])
    monkeypatch.setitem(sys.modules, "resin_models_cuda", pkg_root)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4", pkg_q4)
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.cache",
        _module("resin_models_cuda.qwen4.cache", Qwen4DeviceCache=object),
    )
    indexing = _load_qwen4_module("indexing")
    qsa_decode = _load_qwen4_module("qsa_decode")
    qsa_scores = _load_qwen4_module("qsa_scores")
    attention = _load_qwen4_module("attention")
    return SimpleNamespace(
        indexing=indexing,
        qsa_decode=qsa_decode,
        qsa_scores=qsa_scores,
        attention=attention,
    )


def _reference_qsa_gated(
    attention,
    indexing,
    cache: _PagedArenaCache,
    geometry,
    query_rows: Tensor,
    positions: Tensor,
    query: Tensor,
    gate: Tensor,
    index_query: Tensor,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    layer: int,
) -> Tensor:
    """Exact gathered-token reference matching ``QsaPromptRun`` + ``sigmoid_gate``."""
    group = HEADS // KV_HEADS
    num_blocks = (int(positions.max()) + 1) // BLOCK
    rotary_pos = torch.arange(num_blocks, device=query.device) * BLOCK
    cos_b = cos[rotary_pos]
    sin_b = sin[rotary_pos]
    outputs = []
    for i in range(query.shape[0]):
        row = int(query_rows[i])
        pos = int(positions[i])
        complete, tail = divmod(pos + 1, BLOCK)
        tok = torch.arange(complete * BLOCK, device=query.device)
        row_slabs = cache.groups[0].slab_ids[row : row + 1]
        row_slots = cache.groups[0].slotnums[row : row + 1]
        # Gather raw index keys for this row's complete blocks and pool/norm/rotate.
        idx_rows = cache.index_key_rows(layer, tok[None].expand(cache.groups[0].slab_ids.shape[0], -1))[row]
        raw_keys = cache.index_rows[idx_rows].view(complete, BLOCK, INDEX_DIM)
        pooled = raw_keys.float().mean(dim=1).to(query.dtype)
        normed = attention.rms_norm_one_centered(pooled, norm_weight, eps)
        rotated = attention.apply_partial_rotary(normed, cos_b[:complete], sin_b[:complete])
        # Score and select top blocks.
        q_idx = index_query[i : i + 1].float()
        scores = torch.relu(torch.matmul(q_idx, rotated.float().t())).sum(1) / (INDEX_DIM**0.5)
        count = min(complete, TOP)
        selected = torch.topk(scores[0], count, dim=-1).indices.tolist() if count else []
        blocks = selected + ([complete] if tail else [])
        attended_toks = torch.tensor(
            [b * BLOCK + t for b in blocks for t in range(BLOCK if b != complete else tail)],
            dtype=torch.long,
            device=query.device,
        )
        logical = attended_toks // PAGE
        slabs = row_slabs[0, logical]
        slots = row_slots[0, logical]
        units = slabs * cache.geometry.slab_units + slots * cache.geometry.block_units + layer
        k = cache.keys[units, attended_toks % PAGE].float()
        v = cache.values[units, attended_toks % PAGE].float()
        q = query[i].float().view(KV_HEADS, group, DIM)
        probs = (torch.einsum("hgd,nhd->hgn", q, k) * geometry.softmax_scale).softmax(-1)
        out = torch.einsum("hgn,nhd->hgd", probs, v).reshape(HEADS * DIM).to(query.dtype)
        outputs.append(out * torch.sigmoid(gate[i].reshape(-1)))
    return torch.stack(outputs)


@pytest.mark.parametrize(
    "row_specs",
    [
        [(0, 256, 10)],
        [(0, 40, 5), (1, 128, 4), (2, 300, 7)],
    ],
    ids=["single_row_sparse", "multi_row_packed_sparse"],
)
def test_qsa_split_prompt_run_matches_reference(qsa_modules, row_specs):
    attention = qsa_modules.attention
    indexing = qsa_modules.indexing
    rows = len(row_specs)
    max_pos = max(ctx + length - 1 for _, ctx, length in row_specs)
    pages_per_row = max_pos // PAGE + 2
    num_blocks = (max_pos + 1) // BLOCK
    cache = _PagedArenaCache(
        rows=rows,
        pages_per_row=pages_per_row,
        dtype=DTYPE,
        device=DEVICE,
        seed=17 + rows,
    )
    geometry = indexing.QsaGeometry(
        block=BLOCK,
        top_blocks=TOP,
        index_dim=INDEX_DIM,
        softmax_scale=DIM**-0.5,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        pages_per_unit=2 * PAGE // BLOCK,
    )
    q_rows_list, pos_list = [], []
    for row, ctx, length in row_specs:
        for offset in range(length):
            q_rows_list.append(row)
            pos_list.append(ctx + offset)
    query_rows = torch.tensor(q_rows_list, dtype=torch.long, device=DEVICE)
    positions = torch.tensor(pos_list, dtype=torch.long, device=DEVICE)
    total = len(pos_list)

    gen = torch.Generator().manual_seed(23 + rows)
    query = torch.randn(total, HEADS, DIM, generator=gen).to(dtype=DTYPE, device=DEVICE)
    projected = torch.randn(total, HEADS, 2 * DIM, generator=gen).to(dtype=DTYPE, device=DEVICE)
    gate = projected[..., DIM:]  # strided, as produced by q_proj
    index_query = torch.randn(total, INDEX_HEADS, INDEX_DIM, generator=gen).to(
        dtype=DTYPE, device=DEVICE
    )
    norm_weight = (torch.randn(INDEX_DIM, generator=gen) * 0.1).to(dtype=DTYPE, device=DEVICE)
    angles = torch.randn(max_pos + 8, ROTARY, generator=gen)
    cos = torch.cos(angles).to(dtype=DTYPE, device=DEVICE)
    sin = torch.sin(angles).to(dtype=DTYPE, device=DEVICE)
    rotary_pos = torch.arange(num_blocks, device=DEVICE) * BLOCK
    block_rotary = (cos[rotary_pos].contiguous(), sin[rotary_pos].contiguous())
    eps = 1e-6

    # Give TOP distinct random blocks per row a clean score margin on the unrotated
    # tail dimensions so BF16 rounding between Triton block_scores and the PyTorch
    # reference never flips a rank-TOP / rank-(TOP+1) tie.
    index_query = index_query.clone()
    index_query[:, :, ROTARY:] = (index_query[:, :, ROTARY:].float() + 1.5).to(DTYPE)
    for r, ctx, _ in row_specs:
        complete_r = (ctx + 1) // BLOCK
        boosted = torch.randperm(complete_r, generator=gen)[: min(complete_r, TOP)].tolist()
        for blk in boosted:
            toks = torch.arange(blk * BLOCK, (blk + 1) * BLOCK, device=DEVICE)
            idx_r = cache.index_key_rows(LAYER, toks[None].expand(rows, -1))[r]
            cache.index_rows[idx_r, ROTARY:] = (
                cache.index_rows[idx_r, ROTARY:].float() + 3.0
            ).to(DTYPE)

    split_run = attention.QsaSplitPromptRun(
        cache,
        geometry,
        query_rows,
        positions,
        num_blocks,
        block_rotary,
        pdl=False,
    )
    actual = split_run.run_gated(LAYER, query, gate, index_query, norm_weight, eps)
    expected = _reference_qsa_gated(
        attention,
        indexing,
        cache,
        geometry,
        query_rows,
        positions,
        query,
        gate,
        index_query,
        norm_weight,
        eps,
        cos,
        sin,
        LAYER,
    )
    assert actual.shape == (total, HEADS * DIM) and actual.dtype == DTYPE
    atol = 3e-2 if DTYPE == torch.bfloat16 else 1e-4
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=2e-2)

    # Also verify direct parity against real QsaPromptRun (QsaSparseRun + kv_page_views
    # + sparse_pages + place_part_pages) + sigmoid_gate on both CPU and CUDA.
    class _ReferenceDecodeWrapper:
        def plan(
            self,
            indptr,
            indices,
            last,
            num_heads,
            num_kv_heads,
            head_dim,
            page_size,
            *,
            sm_scale,
            **_,
        ):
            self.indptr = indptr
            self.indices = indices
            self.last = last
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads
            self.head_dim = head_dim
            self.page_size = page_size
            self.sm_scale = sm_scale

        def run(self, q_in: Tensor, kv_pages: tuple[Tensor, Tensor]) -> Tensor:
            keys4, values4 = kv_pages
            group = self.num_heads // self.num_kv_heads
            indptr = self.indptr.tolist()
            last = self.last.tolist()
            pages_list = self.indices.tolist()
            outs = []
            for qi in range(q_in.shape[0]):
                start, stop = indptr[qi], indptr[qi + 1]
                ks, vs = [], []
                for idx in range(start, stop):
                    page_id = pages_list[idx]
                    n_tok = last[qi] if idx == stop - 1 else self.page_size
                    ks.append(keys4[page_id, :n_tok])
                    vs.append(values4[page_id, :n_tok])
                k_cat = torch.cat(ks, dim=0).float()
                v_cat = torch.cat(vs, dim=0).float()
                q_row = q_in[qi].float().view(self.num_kv_heads, group, self.head_dim)
                probs = (torch.einsum("hgd,nhd->hgn", q_row, k_cat) * self.sm_scale).softmax(-1)
                outs.append(
                    torch.einsum("hgn,nhd->hgd", probs, v_cat)
                    .reshape(self.num_heads, self.head_dim)
                    .to(q_in.dtype)
                )
            return torch.stack(outs)

    wrapper = _ReferenceDecodeWrapper()
    parts = []
    for row, ctx, length in row_specs:
        row_cache = SimpleNamespace(
            geometry=cache.geometry,
            groups=(
                _FakeGroup(
                    cache.groups[0].slab_ids[row : row + 1],
                    cache.groups[0].slotnums[row : row + 1],
                    cache.groups[0].first_blocks[row : row + 1],
                ),
            ),
            keys=cache.keys,
            values=cache.values,
            index_rows=cache.index_rows,
            kv_unit_pages=lambda pos, lyr, r=row: cache.kv_unit_pages(
                pos.expand(rows, -1), lyr
            )[r : r + 1],
            index_key_rows=lambda lyr, pos, r=row: cache.index_key_rows(
                lyr, pos.expand(rows, -1)
            )[r : r + 1],
        )
        row_pos = torch.arange(ctx, ctx + length, dtype=torch.long, device=DEVICE)
        row_blocks = (ctx + length) // BLOCK
        parts.append(
            attention.QsaPromptPart(
                attention.QsaSparseRun(
                    row_cache,
                    geometry,
                    row_pos,
                    row_blocks,
                    eager_wrapper=wrapper,
                ),
                tuple(row_pos.tolist()),
                (
                    cos[torch.arange(row_blocks, device=DEVICE) * BLOCK].contiguous(),
                    sin[torch.arange(row_blocks, device=DEVICE) * BLOCK].contiguous(),
                ),
            )
        )
    prompt_run = attention.QsaPromptRun(parts, geometry, wrapper)
    prompt_out = attention.sigmoid_gate(
        prompt_run.run(LAYER, query, index_query, norm_weight, eps)[None], gate[None]
    )[0]
    torch.testing.assert_close(actual.float(), prompt_out.float(), atol=atol, rtol=2e-2)


def test_packed_attention_run_gated_mixed_dense_and_sparse(qsa_modules, monkeypatch):
    """Exercise real ``_PackedAttention.run_gated`` with dense + ``QsaSplitPromptRun`` rows
    and confirm ``_PackedAttention.run`` rejects ``QsaSplitPromptRun``."""
    attention = qsa_modules.attention
    indexing = qsa_modules.indexing

    # Load _PackedAttention from cuda.py using minimal stubs for engine-only imports.
    for mod_name, attrs in (
        ("resin", dict(BatchPhase=object, RunnerConfig=object)),
        ("resin.backend", dict(__path__=[])),
        ("resin.backend.capacity", dict(plan_cache_capacity=None)),
        ("resin.backend.cuda", dict(__path__=[])),
        ("resin.backend.cuda.completion", dict(CudaContinuation=object, DeviceAcceptance=object)),
        ("resin.backend.cuda.graphs", dict(
            CudaGraphMode=object,
            CudaGraphStep=object,
            GraphShape=object,
            resolve_decode_graph_shapes=None,
        )),
        ("resin.backend.cuda.runner", dict(
            CudaRunner=object,
            capture_sampling_inputs=None,
            graph_sample=None,
            pad_sampling_inputs=None,
        )),
        ("resin.backend.cuda.scoring", dict(format_output=None, prompt_scores=None, score_completion=None)),
        ("resin.backend.cuda.slab", dict(graph_scratch_parent_count=None)),
        ("resin.backend.cuda.staging", dict(TensorStager=object)),
        ("resin.backend.speculative", dict(SpeculativeStats=object)),
        ("resin_models_cuda.qwen3_5", dict(__path__=[])),
        ("resin_models_cuda.qwen3_5.attention", dict(PagedAttentionRuntime=object)),
        ("resin_models_cuda.qwen3_5.cuda", dict(
            Qwen3_5CudaRunner=type("_Q35Runner", (), {}),
            _Completion=object,
            _Feedback=object,
        )),
        ("resin_models_cuda.qwen4.cache", dict(
            PAGE_TOKENS=PAGE,
            STATE_GROUP=1,
            TARGET_GROUP=0,
            Qwen4CacheArena=object,
            Qwen4CacheGeometry=object,
            Qwen4DeviceCache=object,
            packed_cache=None,
            select_rows=None,
            state_block_tokens=lambda: 4096,
        )),
        ("resin_models_cuda.qwen4.checkpoint", dict(DEFAULT_MODEL="", load_model=None, resolve_model_path=None)),
        ("resin_models_cuda.qwen4.packing", dict(
            InteriorCheckpoints=object,
            PackedRows=object,
            draft_prefill_plan=None,
        )),
        ("resin_models_cuda.qwen4.pdl", dict(decode_pdl=lambda: False)),
        ("resin_models_cuda.qwen4.prefill_graphs", dict(
            PrefillLayerGraphs=object,
            activation_reserve_use=None,
            region_buffer_bytes=None,
        )),
    ):
        monkeypatch.setitem(sys.modules, mod_name, _module(mod_name, **attrs))

    cuda_mod = _load_qwen4_module("cuda")

    # Packed batch: row 0 has 3 dense tokens (positions 0..2), row 1 has 4 sparse tokens (positions 256..259),
    # row 2 has 2 dense tokens (positions 33..34) + 3 sparse tokens (positions 35..37; dense_limit=34).
    cache = _PagedArenaCache(rows=3, pages_per_row=4, dtype=DTYPE, device=DEVICE, seed=71)
    geometry = indexing.QsaGeometry(
        block=BLOCK,
        top_blocks=TOP,
        index_dim=INDEX_DIM,
        softmax_scale=DIM**-0.5,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        pages_per_unit=2 * PAGE // BLOCK,
    )
    assert geometry.dense_limit() == 34

    # Token layout: [0,1,2] dense (row 0), [3,4,5,6] sparse (row 1), [7,8] dense (row 2), [9,10,11] sparse (row 2).
    dense_tokens = torch.tensor([0, 1, 2, 7, 8], dtype=torch.long, device=DEVICE)
    sparse_tokens = torch.tensor([3, 4, 5, 6, 9, 10, 11], dtype=torch.long, device=DEVICE)
    sparse_rows = torch.tensor([1, 1, 1, 1, 2, 2, 2], dtype=torch.long, device=DEVICE)
    sparse_pos = torch.tensor([256, 257, 258, 259, 35, 36, 37], dtype=torch.long, device=DEVICE)

    total = 12
    gen = torch.Generator().manual_seed(83)
    query = torch.randn(1, total, HEADS, DIM, generator=gen).to(dtype=DTYPE, device=DEVICE)
    gate = torch.randn(1, total, HEADS, DIM, generator=gen).to(dtype=DTYPE, device=DEVICE)
    index_query = torch.randn(1, total, INDEX_HEADS, INDEX_DIM, generator=gen).to(
        dtype=DTYPE, device=DEVICE
    )
    index_query[:, :, :, ROTARY:] = (index_query[:, :, :, ROTARY:].float() + 1.5).to(DTYPE)
    for r, complete_r in ((1, 64), (2, 9)):
        boosted = torch.randperm(complete_r, generator=gen)[: min(complete_r, TOP)].tolist()
        for blk in boosted:
            toks = torch.arange(blk * BLOCK, (blk + 1) * BLOCK, device=DEVICE)
            idx_r = cache.index_key_rows(LAYER, toks[None].expand(3, -1))[r]
            cache.index_rows[idx_r, ROTARY:] = (
                cache.index_rows[idx_r, ROTARY:].float() + 3.0
            ).to(DTYPE)
    norm_weight = (torch.randn(INDEX_DIM, generator=gen) * 0.1).to(dtype=DTYPE, device=DEVICE)
    angles = torch.randn(300, ROTARY, generator=gen)
    cos = torch.cos(angles).to(dtype=DTYPE, device=DEVICE)
    sin = torch.sin(angles).to(dtype=DTYPE, device=DEVICE)
    eps = 1e-6

    class _ToyDense:
        def run(self, q: Tensor, layer: int) -> Tensor:
            # Deterministic layer-tagged dense attention output for index_copy_ verification.
            return (q * (1.0 + 0.1 * layer)).to(q.dtype)

    num_blocks = (int(sparse_pos.max()) + 1) // BLOCK
    rotary_pos = torch.arange(num_blocks, device=DEVICE) * BLOCK
    block_rotary = (cos[rotary_pos].contiguous(), sin[rotary_pos].contiguous())
    split_run = attention.QsaSplitPromptRun(
        cache,
        geometry,
        sparse_rows,
        sparse_pos,
        num_blocks,
        block_rotary,
        pdl=False,
    )
    packed = cuda_mod._PackedAttention(_ToyDense(), dense_tokens, (sparse_tokens, split_run))
    out = packed.run_gated(LAYER, query, gate, index_query, norm_weight, eps)
    assert out.shape == (1, total, HEADS * DIM)

    # Check dense positions and sparse positions independently.
    expected_dense = attention.sigmoid_gate(
        _ToyDense().run(query[0].index_select(0, dense_tokens)[None], LAYER),
        gate[0].index_select(0, dense_tokens)[None],
    )[0]
    expected_sparse = _reference_qsa_gated(
        attention,
        indexing,
        cache,
        geometry,
        sparse_rows,
        sparse_pos,
        query[0].index_select(0, sparse_tokens),
        gate[0].index_select(0, sparse_tokens),
        index_query[0].index_select(0, sparse_tokens),
        norm_weight,
        eps,
        cos,
        sin,
        LAYER,
    )
    atol = 3e-2 if DTYPE == torch.bfloat16 else 1e-4
    torch.testing.assert_close(
        out[0].index_select(0, dense_tokens).float(), expected_dense.float(), atol=atol, rtol=1e-2
    )
    torch.testing.assert_close(
        out[0].index_select(0, sparse_tokens).float(), expected_sparse.float(), atol=atol, rtol=2e-2
    )

    # _PackedAttention.run must explicitly reject QsaSplitPromptRun.
    with pytest.raises(TypeError, match="run_gated"):
        packed.run(LAYER, query, index_query, norm_weight, eps)
