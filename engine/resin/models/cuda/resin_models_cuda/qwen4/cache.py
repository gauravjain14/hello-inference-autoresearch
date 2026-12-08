"""Qwen4 cache: paged BF16 KV + QSA index keys, and one per-sequence state atom.

Target group (128-token pages): each page block holds ``full_layers`` KV units (one
unit = keys then values for 128 tokens) followed by ``index_units`` units with the
raw (pre-norm, pre-RoPE) QSA indexer key of every token of every full layer, so the
index keys live, move, and are prefix-shared with the KV page that owns them.

State group: one atom per sequence (and per prefix-cache snapshot) holding everything
that is not a function of the KV pages: GDN recurrent (FP32) and convolution (BF16)
state, the last hidden state (pre-mixer multi stream when MTP is enabled), the PLE
dilated-convolution history (BF16) and the n-gram token context (int64). Snapshots
copy the whole atom.

MTP group (optional, when ``include_mtp``): 128-token pages holding the single MTP
full-attention layer's KV unit followed by its raw QSA index-key unit. Logical MTP
position ``p`` (pairing target multi stream at ``p`` with token ``p + 1``) is stored
at physical position ``p + 1`` (slot 0 unused), so a prefix checkpoint of length
``L`` shares physical slots ``0 .. L - 1`` (logical ``0 .. L - 2``, determined solely
by the prefix tokens ``0 .. L - 1``), and resuming at ``context = L`` writes logical
``L - 1`` into physical slot ``L`` on the first writable page without touching shared
read-only prefix pages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor

from resin import CacheGroupFamily, CacheGroupLayout, CacheLayout
from resin.backend.cache_storage import layered_cache_buffers
from resin.backend.cuda.slab import (
    DevicePageGroup,
    GraphPageTableArena,
    graph_scratch_address,
    graph_scratch_parent_count,
    stage_page_groups,
    state_view_factory,
)
from resin.backend.plans import PagedCachePlan
from resin.backend.resources import CachePoolBinding
from resin_models_cuda.qwen3_5.cache import DeviceCache as _Qwen35DeviceCache
from resin_models_cuda.qwen4.config import Qwen4Config
from resin_models_cuda.qwen4.packing import packed_slab_locations

PAGE_TOKENS = 128
STATE_BLOCK_TOKENS = 4096
TARGET_GROUP = 0
STATE_GROUP = 1
MTP_GROUP = 2

BF16_BYTES = 2
FP32_BYTES = 4
INT64_BYTES = 8


@dataclass(frozen=True, slots=True)
class Qwen4CacheGeometry:
    full_layers: int
    index_units: int
    linear_layers: int
    kv_heads: int
    head_dim: int
    index_dim: int
    linear_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    conv_dim: int
    conv_state_length: int
    hidden_size: int
    ple_layers: int
    ple_channels: int
    ple_state_length: int
    ngram_context: int
    slab_units: int
    target_blocks_per_slab: int
    state_blocks_per_slab: int
    include_mtp: bool = False
    mtp_index_units: int = 0
    mtp_blocks_per_slab: int = 0

    @classmethod
    def from_config(cls, config: Qwen4Config, *, include_mtp: bool = False) -> Qwen4CacheGeometry:
        """With ``include_mtp`` the MTP drafter's attention layer gets its own shifted
        page group (``MTP_GROUP``: 1 KV unit + ``mtp_index_units`` raw index-key units),
        and the state atom's hidden field holds the target's pre-mixer multi stream
        (``hc * H``) that seeds the drafter."""
        full_layers = config.full_layer_count
        unit_elements = 2 * PAGE_TOKENS * config.num_key_value_heads * config.head_dim
        index_elements = full_layers * PAGE_TOKENS * config.indexer_head_dim
        index_units = math.ceil(index_elements / unit_elements)
        mtp_index_units = (
            math.ceil(PAGE_TOKENS * config.indexer_head_dim / unit_elements)
            if include_mtp
            else 0
        )
        geometry = cls(
            full_layers=full_layers,
            index_units=index_units,
            linear_layers=config.linear_layer_count,
            kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            index_dim=config.indexer_head_dim,
            linear_value_heads=config.linear_num_value_heads,
            linear_key_head_dim=config.linear_key_head_dim,
            linear_value_head_dim=config.linear_value_head_dim,
            conv_dim=config.linear_conv_dim,
            conv_state_length=config.linear_conv_kernel_dim - 1,
            hidden_size=config.hc_hidden_size if include_mtp else config.hidden_size,
            ple_layers=len(config.ple_layers),
            ple_channels=config.hc_hidden_size,
            ple_state_length=config.ple_conv_state_length,
            ngram_context=config.ngram_size - 1,
            slab_units=0,
            target_blocks_per_slab=0,
            state_blocks_per_slab=0,
            include_mtp=include_mtp,
            mtp_index_units=mtp_index_units,
            mtp_blocks_per_slab=0,
        )
        block_bytes = geometry.block_units * geometry.unit_bytes
        min_bytes = max(geometry.state_bytes, geometry.mtp_block_units * geometry.unit_bytes)
        slab_bytes = math.ceil(min_bytes / block_bytes) * block_bytes
        slab_units = slab_bytes // geometry.unit_bytes
        mtp_blocks_per_slab = slab_units // geometry.mtp_block_units if include_mtp else 0
        return replace(
            geometry,
            slab_units=slab_units,
            target_blocks_per_slab=slab_units // geometry.block_units,
            state_blocks_per_slab=slab_bytes // geometry.state_bytes,
            mtp_blocks_per_slab=mtp_blocks_per_slab,
        )

    @property
    def block_units(self) -> int:
        """Units per 128-token target page block: KV for each full layer, then index keys."""
        return self.full_layers + self.index_units

    @property
    def mtp_block_units(self) -> int:
        """Units per 128-token MTP page block: 1 KV unit, then MTP index keys (0 when off)."""
        return 1 + self.mtp_index_units if self.include_mtp else 0

    @property
    def kv_element_bytes(self) -> int:
        return BF16_BYTES

    @property
    def unit_elements(self) -> int:
        return 2 * PAGE_TOKENS * self.kv_heads * self.head_dim

    @property
    def unit_bytes(self) -> int:
        return self.unit_elements * BF16_BYTES

    @property
    def slab_bytes(self) -> int:
        return self.slab_units * self.unit_bytes

    @property
    def recurrent_elements(self) -> int:
        return (
            self.linear_layers
            * self.linear_value_heads
            * self.linear_key_head_dim
            * self.linear_value_head_dim
        )

    @property
    def recurrent_bytes(self) -> int:
        return self.recurrent_elements * FP32_BYTES

    @property
    def convolution_elements(self) -> int:
        return self.linear_layers * self.conv_dim * self.conv_state_length

    # Byte offsets of the atom's fields (int64 first after FP32 keeps alignment).
    @property
    def ngram_offset(self) -> int:
        return self.recurrent_bytes

    @property
    def convolution_offset(self) -> int:
        return self.ngram_offset + self.ngram_context * INT64_BYTES

    @property
    def hidden_offset(self) -> int:
        return self.convolution_offset + self.convolution_elements * BF16_BYTES

    @property
    def ple_offset(self) -> int:
        return self.hidden_offset + self.hidden_size * BF16_BYTES

    @property
    def state_bytes(self) -> int:
        end = (
            self.ple_offset
            + self.ple_layers * self.ple_channels * self.ple_state_length * BF16_BYTES
        )
        return math.ceil(end / INT64_BYTES) * INT64_BYTES

    @property
    def packings(self) -> tuple[int, ...]:
        return (
            self.target_blocks_per_slab,
            self.state_blocks_per_slab,
            *((self.mtp_blocks_per_slab,) if self.include_mtp else ()),
        )

    def layout(self, slab_capacity: int) -> CacheLayout:
        groups = [
            CacheGroupLayout(PAGE_TOKENS, blocks_per_slab=self.target_blocks_per_slab),
            CacheGroupLayout(
                STATE_BLOCK_TOKENS,
                blocks_per_slab=self.state_blocks_per_slab,
                family=CacheGroupFamily.STATE,
            ),
        ]
        if self.include_mtp:
            groups.append(
                CacheGroupLayout(PAGE_TOKENS, blocks_per_slab=self.mtp_blocks_per_slab)
            )
        return CacheLayout(
            parent_capacity=slab_capacity,
            groups=groups,
            decode_write_extra_tokens=int(self.include_mtp),
        )


@dataclass(frozen=True, slots=True)
class Qwen4DeviceCache(_Qwen35DeviceCache):
    """Qwen3.5's state helpers plus PLE state and QSA index-key addressing."""

    ple_conv_states: Tensor
    ngram_context: Tensor
    index_rows: Tensor  # [N, index_dim] BF16 view of the whole arena

    def state_slots(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """[B] positions -> (slab, slot) of each row's live state atom."""
        slabs, slots, _ = self.locations(
            STATE_GROUP, positions[:, None], block_tokens=STATE_BLOCK_TOKENS
        )
        return slabs[:, 0].long(), slots[:, 0].long()

    def index_key_rows(
        self, layer: int, positions: Tensor, *, group: int = TARGET_GROUP
    ) -> Tensor:
        """Rows of ``index_rows`` holding full layer ``layer``'s keys at ``positions``."""
        geometry = self.geometry
        rows_per_unit = geometry.unit_elements // geometry.index_dim
        if group == TARGET_GROUP:
            pages, offsets = self.page_locations(
                TARGET_GROUP, geometry.full_layers, geometry.block_units, positions
            )
            return pages * rows_per_unit + layer * PAGE_TOKENS + offsets
        if group == MTP_GROUP:
            if not geometry.include_mtp:
                raise ValueError("MTP_GROUP requested on a cache without MTP")
            if layer != 0:
                raise ValueError(f"MTP_GROUP has only layer 0, got {layer}")
            pages, offsets = self.page_locations(
                MTP_GROUP, 1, geometry.mtp_block_units, positions
            )
            return pages * rows_per_unit + offsets
        raise ValueError(f"unsupported Qwen4 index cache group {group}")

    def kv_unit_pages(
        self, positions: Tensor, layer: int, *, group: int = TARGET_GROUP
    ) -> Tensor:
        if group == TARGET_GROUP:
            layer_count = self.geometry.block_units
        elif group == MTP_GROUP:
            if not self.geometry.include_mtp:
                raise ValueError("MTP_GROUP requested on a cache without MTP")
            layer_count = self.geometry.mtp_block_units
        else:
            raise ValueError(f"unsupported Qwen4 KV cache group {group}")
        pages, _ = self.page_locations(group, layer, layer_count, positions)
        return pages


@dataclass(frozen=True, slots=True)
class Qwen4PackedCache(Qwen4DeviceCache):
    """A multi-row cache addressed by packed prompt positions ``[1, T]``.

    Token ``t`` belongs to row ``token_rows[t]`` and resolves through that row's
    page table (same rules as ``slab_locations`` for one row), so one prompt forward
    over every row's tokens writes each token's keys, values and index keys where
    the row's own forward would.
    """

    token_rows: Tensor  # [T] int64

    def locations(
        self, group_index: int, positions: Tensor, *, block_tokens: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        return packed_slab_locations(
            self.groups[group_index], self.token_rows, positions, block_tokens
        )


def packed_cache(cache: Qwen4DeviceCache, token_rows: Tensor) -> Qwen4PackedCache:
    """``cache`` (one table row per packed row) addressed by packed positions."""
    fields = {name: getattr(cache, name) for name in Qwen4DeviceCache.__dataclass_fields__}
    return Qwen4PackedCache(**fields, token_rows=token_rows)


def select_rows(cache: Qwen4DeviceCache, rows: Tensor) -> Qwen4DeviceCache:
    """The same cache restricted to table rows ``rows`` (in that order)."""
    return replace(
        cache,
        groups=tuple(
            DevicePageGroup(
                group.slab_ids.index_select(0, rows),
                group.slotnums.index_select(0, rows),
                group.first_blocks.index_select(0, rows),
                group.live_state,
            )
            for group in cache.groups
        ),
    )


class Qwen4CacheArena(GraphPageTableArena):
    graph_label = "Qwen4"

    def __init__(
        self,
        device: Any,
        layout: CacheLayout,
        geometry: Qwen4CacheGeometry,
        *,
        max_batch_size: int,
    ) -> None:
        self.device = device
        self.layout = layout
        self.geometry = geometry
        self.max_batch_size = max_batch_size
        self.kv_dtype = torch.bfloat16
        self.binding = CachePoolBinding(layout, resource="Qwen4 cache")
        physical = (
            layout.parent_capacity
            + 1
            + graph_scratch_parent_count(geometry.packings, max_batch_size)
        )
        self.storage = torch.zeros(
            (physical, geometry.slab_bytes), dtype=torch.uint8, device=device
        )
        state_view = state_view_factory(
            self.storage, geometry.state_blocks_per_slab, geometry.state_bytes
        )
        self.state_blocks = {STATE_GROUP: state_view(torch.uint8, geometry.state_bytes)}
        kv = self.storage.view(torch.bfloat16)
        page_elements = PAGE_TOKENS * geometry.kv_heads * geometry.head_dim
        page_shape = (
            physical * geometry.slab_units,
            PAGE_TOKENS,
            geometry.kv_heads,
            geometry.head_dim,
        )
        page_stride = (
            geometry.unit_elements,
            geometry.kv_heads * geometry.head_dim,
            geometry.head_dim,
            1,
        )
        self.keys = torch.as_strided(kv, page_shape, page_stride)
        self.values = torch.as_strided(
            kv, page_shape, page_stride, storage_offset=page_elements
        )
        self.index_rows = kv.view(-1, geometry.index_dim)
        self.recurrent_states = state_view(
            torch.float32,
            geometry.linear_layers,
            geometry.linear_value_heads,
            geometry.linear_key_head_dim,
            geometry.linear_value_head_dim,
        )
        self.ngram_context = state_view(
            torch.int64, geometry.ngram_context, offset=geometry.ngram_offset
        )
        self.convolution_states = state_view(
            torch.bfloat16,
            geometry.linear_layers,
            geometry.conv_dim,
            geometry.conv_state_length,
            offset=geometry.convolution_offset,
        )
        self.target_hidden_states = state_view(
            torch.bfloat16, geometry.hidden_size, offset=geometry.hidden_offset
        )
        self.ple_conv_states = state_view(
            torch.bfloat16,
            geometry.ple_layers,
            geometry.ple_channels,
            geometry.ple_state_length,
            offset=geometry.ple_offset,
        )

    def cache_storage_buffers(self, groups, *, prefix_length):
        page_layers = (
            (self.geometry.block_units, None, self.geometry.mtp_block_units)
            if self.geometry.include_mtp
            else (self.geometry.block_units, None)
        )
        return layered_cache_buffers(
            self,
            groups,
            page_fields=("keys", "values"),
            page_layers=page_layers,
            state_fields=(
                "recurrent_states",
                "ngram_context",
                "convolution_states",
                "target_hidden_states",
                "ple_conv_states",
            ),
        )

    def reset_null(self) -> None:
        self.storage[0].zero_()
        self.storage[self.layout.parent_capacity + 1 :].zero_()

    def _graph_padding_address(self, index: int, row: int) -> tuple[int, int]:
        return graph_scratch_address(
            self.layout.parent_capacity,
            self.geometry.packings,
            self.max_batch_size,
            index,
            row,
        )

    def tensorize(self, plan: PagedCachePlan, staging: Any) -> Qwen4DeviceCache:
        return self._make_graph_cache(stage_page_groups(plan, staging))

    def _make_graph_cache(self, groups) -> Qwen4DeviceCache:
        return Qwen4DeviceCache(
            self.geometry,
            groups,
            self.keys,
            self.values,
            self.recurrent_states,
            self.convolution_states,
            self.target_hidden_states,
            self.ple_conv_states,
            self.ngram_context,
            self.index_rows,
        )


__all__ = [
    "MTP_GROUP",
    "PAGE_TOKENS",
    "STATE_BLOCK_TOKENS",
    "STATE_GROUP",
    "TARGET_GROUP",
    "Qwen4CacheArena",
    "Qwen4CacheGeometry",
    "Qwen4DeviceCache",
    "Qwen4PackedCache",
    "packed_cache",
    "select_rows",
]
