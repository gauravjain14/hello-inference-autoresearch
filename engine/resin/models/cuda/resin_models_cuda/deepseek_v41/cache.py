"""Packed FlashMLA KV and typed state views over one fungible byte slab pool."""

import math
from dataclasses import dataclass, replace

import torch

from resin import CacheGroupLayout, CacheLayout, CacheRetention
from resin.backend.cuda.slab import (
    PARENT_PAGE_NAMES,
    GraphPageTableArena,
    graph_scratch_address,
    graph_scratch_parent_count,
    slab_locations,
    slice_page_groups,
    stage_page_groups,
)
from resin.backend.resources import CachePoolBinding

PAGE_TOKENS = 128
WINDOW, COMPRESSED, COMPRESSOR, TOKENS = range(4)
FP8_BYTES, FP4_BYTES = 528, 288
INDEX_BYTES = 68  # 128 FP4 values plus four UE8M0 scales, block-wide sections.
# index_format "fp8" (vllm_indexer.py): 128 FP8 e4m3 values plus one fp32 scale per key, stored as blocks of 64 keys
# [64 x 128 B values][64 x 4 B scales], the block DeepGEMM's sm_90 paged MQA logits require (block_kv == 64).
FP8_INDEX_BYTES, FP8_INDEX_BLOCK = 132, 64
FP8_INDEX_BLOCK_BYTES = FP8_INDEX_BLOCK * FP8_INDEX_BYTES
INDEX_FORMATS = ("fp4", "fp8")


def fp8_index_blocks(storage: torch.Tensor, offset: int, page_stride: int, pages: int):
    """DeepGEMM's sm_90 paged view [blocks, 64, 1, 132] of one layer's FP8 index section, and blocks per page stride.

    Block `page * per_page + h` is the h-th group of 64 keys of `page` (h < 128 // ratio // 64): its 64 x 128 value
    bytes, then its 64 fp32 scales. One block stride of 8448 B addresses every page because the geometry keeps the
    compressed page stride a multiple of it."""
    if page_stride % FP8_INDEX_BLOCK_BYTES or offset % 16:
        raise ValueError(
            "FP8 index pages need a page stride divisible by 8448 B and 16 B aligned sections"
        )
    per_page = page_stride // FP8_INDEX_BLOCK_BYTES
    view = storage.as_strided(
        (pages * per_page, FP8_INDEX_BLOCK, 1, FP8_INDEX_BYTES),
        (FP8_INDEX_BLOCK_BYTES, FP8_INDEX_BYTES, FP8_INDEX_BYTES, 1),
        offset,
    )
    return view, per_page


@dataclass(frozen=True, slots=True)
class CacheGeometry:
    attention_layers: int
    kv_sources: tuple[int, ...]
    ratios: tuple[int, ...]
    compressed_offsets: tuple[int | None, ...]
    index_offsets: tuple[int | None, ...]
    compressor_sources: tuple[int, ...]
    packings: tuple[int, ...]
    parent_bytes: int
    max_write_tokens: int
    window_size: int
    draft_tokens: int
    max_batch_size: int = 1
    replay_suffix_tokens: int = 0
    index_format: str = "fp4"  # "fp8": vLLM's sm_90 FP8 index-K rows (vllm_indexer.py)

    @classmethod
    def build(
        cls,
        args,
        *,
        prefill_chunk_size: int,
        max_batch_size: int = 1,
        replay_suffix_tokens: int = 0,
        index_format: str = "fp4",
    ):
        if index_format not in INDEX_FORMATS:
            raise ValueError(f"index_format must be one of {INDEX_FORMATS}")
        index_bytes = FP8_INDEX_BYTES if index_format == "fp8" else INDEX_BYTES
        count = args.n_layers + args.n_mtp_layers
        ratios = tuple(args.compress_ratios)
        cursor, compressed, indices = 0, [None] * count, [None] * count
        for layer in args.kv_source_layers:
            compressed[layer] = cursor
            cursor += PAGE_TOKENS // ratios[layer] * FP4_BYTES
        for layer in args.kv_source_layers:
            indices[layer] = cursor
            cursor += PAGE_TOKENS // ratios[layer] * index_bytes
        for layer in range(args.n_layers):
            if ratios[layer]:
                owner = next(x for x in reversed(args.kv_source_layers) if x <= layer)
                compressed[layer], indices[layer] = compressed[owner], indices[owner]
        sources = tuple(x for x in args.kv_source_layers if ratios[x] > 1)
        sizes = (
            count * PAGE_TOKENS * FP8_BYTES,
            cursor,
            max(1, len(sources)) * PAGE_TOKENS * 2 * 512 * 4,
            PAGE_TOKENS * 8,
        )
        largest = max(sizes)
        packings = tuple(1 << ((largest // size).bit_length() - 1) for size in sizes)
        # FlashMLA's flattened TMA coordinates divide each page stride by its
        # encoded row width. State/index/token aliases retain natural alignment.
        alignment = math.lcm(
            packings[WINDOW] * FP8_BYTES,
            packings[COMPRESSED] * math.lcm(FP4_BYTES, 256),
            packings[COMPRESSOR] * 2048,
            packings[TOKENS] * 8,
            # FP8 index rows address every compressed page as whole 64-key blocks.
            packings[COMPRESSED] * (FP8_INDEX_BLOCK_BYTES if index_format == "fp8" else 1),
        )
        parent_bytes = (
            math.ceil(max(s * p for s, p in zip(sizes, packings)) / alignment)
            * alignment
        )
        return cls(
            count,
            tuple(args.kv_source_layers),
            ratios,
            tuple(compressed),
            tuple(indices),
            sources,
            packings,
            parent_bytes,
            max(prefill_chunk_size, args.dspark_block_size + 1),
            args.window_size,
            math.ceil(args.dspark_block_size / 8) * 8,
            max_batch_size,
            replay_suffix_tokens,
            index_format,
        )

    @property
    def index_row_bytes(self):
        return FP8_INDEX_BYTES if self.index_format == "fp8" else INDEX_BYTES

    @property
    def index_blocks_per_page(self):
        """64-key FP8 index blocks per compressed page stride (fp8_index_blocks)."""
        return self.parent_bytes // self.packings[COMPRESSED] // FP8_INDEX_BLOCK_BYTES

    @property
    def graph_scratch_parents(self):
        # A trailing mapped guard also covers the TMA span of layer-offset views.
        return (
            graph_scratch_parent_count(self.packings, self.max_batch_size)
            + self.guard_parents
        )

    @property
    def guard_parents(self):
        return max(
            1,
            math.ceil(
                self.max_batch_size * self.draft_tokens * FP8_BYTES / self.parent_bytes
            ),
        )

    @property
    def bytes_per_parent(self):
        return self.parent_bytes

    def layout(self, parent_capacity):
        def window(read):
            return dict(
                retention=CacheRetention.WINDOW,
                read_window_tokens=read,
                window_tokens=read + self.max_write_tokens - 1,
            )

        return CacheLayout(
            parent_capacity=parent_capacity,
            groups=(
                CacheGroupLayout(
                    PAGE_TOKENS,
                    blocks_per_slab=self.packings[WINDOW],
                    **window(self.window_size + 1),
                ),
                CacheGroupLayout(
                    PAGE_TOKENS, blocks_per_slab=self.packings[COMPRESSED]
                ),
                CacheGroupLayout(
                    PAGE_TOKENS, blocks_per_slab=self.packings[COMPRESSOR], **window(2)
                ),
                CacheGroupLayout(
                    PAGE_TOKENS, blocks_per_slab=self.packings[TOKENS], **window(4)
                ),
            ),
            replay_suffix_tokens=self.replay_suffix_tokens,
        )


@dataclass(frozen=True, slots=True)
class DeviceCache:
    geometry: CacheGeometry
    groups: tuple
    storage: torch.Tensor

    def prepare_metadata(self, positions, *, draft=False, valid_tokens=None):
        from resin_models_cuda.deepseek_v41.batch import prepare_forward

        return prepare_forward(self, positions, draft=draft, valid_tokens=valid_tokens)

    def row(self, index):
        return replace(self, groups=slice_page_groups(self.groups, index))

    def _locations(self, group, positions):
        return slab_locations(self.groups, group, positions, PAGE_TOKENS)

    def _bytes(self, group, positions):
        parents, slots, offsets = self._locations(group, positions)
        return (
            parents.long() * self.geometry.parent_bytes
            + slots.long()
            * (self.geometry.parent_bytes // self.geometry.packings[group])
        ), offsets

    def _rows(self, group, positions, ratio):
        parents, slots, offsets = self._locations(group, positions)
        pages = parents * self.geometry.packings[group] + slots
        return (pages * (PAGE_TOKENS // ratio) + offsets // ratio).int()

    def window_rows(self, positions):
        return self._rows(WINDOW, positions, 1)

    def compressed_rows(self, layer, ratio, positions):
        if self.geometry.compressed_offsets[layer] is None:
            raise ValueError("layer does not consume shared compressed KV")
        return self._rows(COMPRESSED, positions, ratio)

    def _view(self, group, offset, tokens, width):
        packing = self.geometry.packings[group]
        return self.storage.as_strided(
            (
                (self.storage.shape[0] - self.geometry.guard_parents) * packing,
                tokens,
                1,
                width,
            ),
            (self.geometry.parent_bytes // packing, width, width, 1),
            offset,
        )

    def window_cache(self, layer):
        return self._view(
            WINDOW, layer * PAGE_TOKENS * FP8_BYTES, PAGE_TOKENS, FP8_BYTES
        )

    def compressed_cache(self, layer):
        offset = self.geometry.compressed_offsets[layer]
        if offset is None:
            raise ValueError("layer does not consume shared compressed KV")
        return self._view(
            COMPRESSED, offset, PAGE_TOKENS // self.geometry.ratios[layer], FP4_BYTES
        )

    @property
    def draft_cache(self):
        tokens = self.geometry.draft_tokens
        return self.storage.as_strided(
            (self.geometry.max_batch_size, tokens, 1, FP8_BYTES),
            (tokens * FP8_BYTES, FP8_BYTES, FP8_BYTES, 1),
            (self.storage.shape[0] - self.geometry.guard_parents)
            * self.geometry.parent_bytes,
        )

    def index_cache(self, layer):
        """DeepGEMM's FP4 index ABI: page-wide values followed by scales."""
        offset = self.geometry.index_offsets[layer]
        if offset is None:
            raise ValueError("layer does not consume shared index keys")
        if self.geometry.index_format != "fp4":
            raise ValueError("FP8 index keys are addressed through index_blocks")
        return self._view(
            COMPRESSED, offset, PAGE_TOKENS // self.geometry.ratios[layer], INDEX_BYTES
        )

    def index_blocks(self, layer):
        """FP8 index keys as DeepGEMM's sm_90 paged view [blocks, 64, 1, 132] and the blocks per page stride."""
        offset = self.geometry.index_offsets[layer]
        if offset is None:
            raise ValueError("layer does not consume shared index keys")
        if self.geometry.index_format != "fp8":
            raise ValueError("FP4 index keys are addressed through index_cache")
        packing = self.geometry.packings[COMPRESSED]
        return fp8_index_blocks(
            self.storage,
            offset,
            self.geometry.parent_bytes // packing,
            (self.storage.shape[0] - self.geometry.guard_parents) * packing,
        )

    def compressor_rows(self, layer, positions):
        base, offsets = self._bytes(COMPRESSOR, positions)
        owner = self.geometry.compressor_sources.index(layer)
        values = base // 2048 + owner * PAGE_TOKENS * 2 + offsets.long() * 2
        return values, values + 1

    def compressor_state(self, layer):
        """Zero-copy paged compressor state, preserving [latent, score] slots."""
        packing = self.geometry.packings[COMPRESSOR]
        pages = (self.storage.shape[0] - self.geometry.guard_parents) * packing
        owner = self.geometry.compressor_sources.index(layer)
        return self.storage.view(torch.float32).as_strided(
            (pages, PAGE_TOKENS, 2, 512),
            (self.geometry.parent_bytes // packing // 4, 1024, 512, 1),
            owner * PAGE_TOKENS * 1024,
        )

    def compressor_pages(self, positions):
        return self._rows(COMPRESSOR, positions, 1).div(
            PAGE_TOKENS, rounding_mode="floor"
        )

    @property
    def compressor_values(self):
        return self.storage.view(torch.float32).reshape(-1, 512)

    def token_rows(self, positions):
        base, offsets = self._bytes(TOKENS, positions)
        return base // 8 + offsets.long()

    @property
    def token_values(self):
        return self.storage.view(torch.int64).flatten()


class CacheArena(GraphPageTableArena):
    graph_input_names = PARENT_PAGE_NAMES
    graph_label = "DeepSeek-V4.1"

    def __init__(self, device, layout, geometry):
        self.device, self.layout, self.geometry = device, layout, geometry
        self.binding = CachePoolBinding(layout, resource="DeepSeek-V4.1 KV")
        self.storage = torch.empty(
            (
                layout.parent_capacity + 1 + geometry.graph_scratch_parents,
                geometry.parent_bytes,
            ),
            dtype=torch.uint8,
            device=device,
        )
        self.reset_scratch()

    def cache_storage_buffers(self, groups, *, prefix_length):
        geometry, buffers = self.geometry, []
        kv_bytes = sum(
            PAGE_TOKENS // geometry.ratios[i] * FP4_BYTES for i in geometry.kv_sources
        )
        index_bytes = kv_bytes // FP4_BYTES * geometry.index_row_bytes
        for group, (first, addresses) in enumerate(groups):
            size = geometry.parent_bytes // geometry.packings[group]
            for logical, (slab, slot) in enumerate(addresses, first):
                page = self.storage[slab, slot * size : (slot + 1) * size]
                regions = {}
                if group == COMPRESSED:
                    # FP8 index pages get their own region name: no provider can restore
                    # FP4 index bytes into them, or the reverse.
                    index = "index" if geometry.index_format == "fp4" else "index_fp8"
                    regions = {
                        "kv": page[:kv_bytes],
                        index: page[kv_bytes : kv_bytes + index_bytes],
                    }
                else:
                    read = (geometry.window_size + 1, 0, 2, 4)[group]
                    lo = max(0, prefix_length - read - logical * PAGE_TOKENS)
                    hi = min(PAGE_TOKENS, prefix_length - logical * PAGE_TOKENS)
                    if lo < hi:
                        if group == WINDOW:
                            for layer in range(geometry.attention_layers):
                                offset = layer * PAGE_TOKENS * FP8_BYTES
                                regions[f"layer_{layer}"] = page[
                                    offset + lo * FP8_BYTES : offset + hi * FP8_BYTES
                                ]
                        elif group == COMPRESSOR:
                            for owner, layer in enumerate(geometry.compressor_sources):
                                offset = owner * PAGE_TOKENS * 2 * 512 * 4
                                regions[f"source_{layer}"] = page[
                                    offset + lo * 4096 : offset + hi * 4096
                                ]
                        else:
                            regions["tokens"] = page[lo * 8 : hi * 8]
                buffers.append(regions)
        return tuple(buffers)

    def reset_scratch(self):
        self.storage[0].zero_()
        self.storage[-self.geometry.graph_scratch_parents :].zero_()

    initialize_state_sentinels = reset_scratch

    def tensorize(self, plan, staging):
        return self._make_graph_cache(
            stage_page_groups(plan, staging, names=PARENT_PAGE_NAMES)
        )

    def _make_graph_cache(self, groups):
        return DeviceCache(self.geometry, tuple(groups), self.storage)

    def _graph_padding_address(self, index, row):
        return graph_scratch_address(
            self.layout.parent_capacity,
            self.geometry.packings,
            self.geometry.max_batch_size,
            index,
            row,
        )
