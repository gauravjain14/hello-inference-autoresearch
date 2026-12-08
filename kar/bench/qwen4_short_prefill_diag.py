"""End-to-end H200 verification for Gate 2:
1. Updated moe_decode (W2_BN_LARGE=64, W2_STAGES_LARGE=4): 0-ULP graph vs eager parity + ref accuracy
   across 1, 8, 16, 24, 32, 48 rows + concentrated count=48 + graph latency.
2. QSA block_scores(skip_tail=True, top_blocks=512) + select_from_scores: exact parity vs skip_tail=False
   + torch.topk, 0-ULP CUDA graph parity, and 12L inside-graph latency at rows=3, 24, 48.
3. End-to-end 4-layer Qwen4ForCausalLM (3 GDN + 1 QSA + 1 PLE + 1 MTP) short_prefill CUDA graph parity
   vs eager _prefill + _prefill_draft for:
   - B=1, context=2048, T=10 (drafter_complete=1) + 0-ULP graph vs eager parity
   - B=1, context=2048, T=10 (drafter_complete=0, verifies zero MTP KV mutation)
   - B=2, context=[2048, 2052], T=[10, 6] (heterogeneous lengths & contexts in one B=2 graph)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("RESIN_QWEN4_GDN_FUSED", "1")
os.environ.setdefault("RESIN_QWEN4_DECODE_PDL", "1")
os.environ.setdefault("RESIN_QWEN4_GDN_PDL", "1")
os.environ.setdefault("RESIN_QWEN4_MOE_DECODE", "fused")
os.environ.setdefault("RESIN_QWEN4_QSA_DECODE", "split")
os.environ.setdefault("RESIN_QWEN4_HC_PREFILL", "fused")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine" / "resin"))
sys.path.insert(0, str(REPO / "engine" / "resin" / "models" / "cuda"))

import types
import torch
import torch.nn.functional as F

# Stub cache module type-only imports so attention.py/gdn_decode.py load without native resin._resin in cuda-torch image.
_cache_stub = types.ModuleType("resin_models_cuda.qwen4.cache")
_cache_stub.Qwen4DeviceCache = object  # type: ignore[attr-defined]
sys.modules.setdefault("resin_models_cuda.qwen4.cache", _cache_stub)
_q35_cache_stub = types.ModuleType("resin_models_cuda.qwen3_5.cache")
_q35_cache_stub.RecurrentStatePool = object  # type: ignore[attr-defined]
sys.modules.setdefault("resin_models_cuda.qwen3_5.cache", _q35_cache_stub)

from resin_models_cuda.qwen4.attention import QsaSparseRun, QsaSplitPromptRun, split_only_graph_buffers
from resin_models_cuda.qwen4.config import Qwen4Config
from resin_models_cuda.qwen4.gdn_fused import gdn_verify_commit
from resin_models_cuda.qwen4.indexing import QsaGeometry, state_after
from resin_models_cuda.qwen4.model import Qwen4ForCausalLM
from resin_models_cuda.qwen4.moe_decode import (
    EXPERTS,
    GROUP,
    HIDDEN,
    INTER,
    counters_for as moe_counters_for,
    moe_decode,
)
from resin_models_cuda.qwen4.packing import PackedRows, draft_prefill_plan, packed_slab_locations
from resin_models_cuda.qwen4.qsa_scores import block_scores, select_from_scores

# Stub pytest so test_qwen4_moe_decode's reference() helper imports cleanly in cuda-torch image.
if "pytest" not in sys.modules:
    _pytest_stub = types.ModuleType("pytest")
    _pytest_stub.mark = SimpleNamespace(  # type: ignore[attr-defined]
        parametrize=lambda *a, **k: (lambda fn: fn),
        skipif=lambda *a, **k: (lambda fn: fn),
    )
    _pytest_stub.importorskip = lambda *a, **k: None  # type: ignore[attr-defined]
    sys.modules["pytest"] = _pytest_stub

# Load reference MoE from test_qwen4_moe_decode.py
_test_moe_path = REPO / "engine" / "resin" / "models" / "cuda" / "tests" / "test_qwen4_moe_decode.py"
_spec = importlib.util.spec_from_file_location("test_qwen4_moe_decode", _test_moe_path)
assert _spec is not None and _spec.loader is not None
_test_moe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_test_moe)


def time_graph(fn, warmup=10, iters=60) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def verify_moe(device: torch.device) -> dict:
    res: dict = {"parity": [], "timing_us": {}}
    counters = moe_counters_for(device)

    for rows in (1, 8, 16, 24, 32, 48):
        ops = _test_moe._operands(rows, "cuda", seed=100 + rows)
        ref = _test_moe._engine_reference(*ops)
        eager = moe_decode(*ops, counters=counters, pdl=True)
        err = (eager.float() - ref.float()).abs().max().item()

        # 0-ULP graph vs eager
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cap = moe_decode(*ops, counters=counters, pdl=True)
        cap.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        g_exact = bool(torch.equal(eager, cap))
        assert err < 4e-3, f"rows={rows} moe ref err {err}"
        assert g_exact, f"rows={rows} moe graph parity failed"
        res["parity"].append({"rows": rows, "max_ref_err": round(err, 6), "graph_0ulp": g_exact})
        if rows in (16, 24, 32, 48):
            res["timing_us"][str(rows)] = round(
                time_graph(lambda o=ops: moe_decode(*o, counters=counters, pdl=True)) * 1000.0, 2
            )

    # Concentrated count=48 (all 48 rows pick identical experts)
    ops_same = _test_moe._operands(48, "cuda", seed=480, concentrated=True)
    ref_same = _test_moe._engine_reference(*ops_same)
    eager_same = moe_decode(*ops_same, counters=counters, pdl=True)
    err_same = (eager_same.float() - ref_same.float()).abs().max().item()
    assert err_same < 4e-3, f"concentrated count=48 err {err_same}"
    res["concentrated_48_max_ref_err"] = round(err_same, 6)
    return res


def verify_qsa_scores_graph(device: torch.device) -> dict:
    res: dict = {"parity_ok": False, "graph_0ulp": False, "timing_12L_graph_ms": {}}
    num_blocks = 10240
    top_blocks = 512
    block = 4
    pages = 320
    torch.manual_seed(202)
    index_rows = torch.randn((34 * 1024, 128), dtype=torch.bfloat16, device=device) * 0.2
    norm_w = torch.randn((128,), dtype=torch.bfloat16, device=device) * 0.05
    angles = torch.arange(num_blocks, device=device)[:, None] * block * torch.rand((32,), device=device)
    angles = torch.cat((angles, angles), dim=-1)
    cos = angles.cos().to(torch.bfloat16).contiguous()
    sin = angles.sin().to(torch.bfloat16).contiguous()
    page_ids = (torch.arange(pages, dtype=torch.long, device=device) % 32) + 1

    # Parity across mixed positions including -1, <=2050, 2051, 2300, 4096, 8192
    pos_list = [-1, 2047, 2048, 2050, 2051, 2300, 4096, 8192]
    rows = len(pos_list)
    positions = torch.tensor(pos_list, dtype=torch.long, device=device)
    queries = torch.randn((rows, 4, 128), dtype=torch.bfloat16, device=device) * 0.2
    prows = (page_ids * 1024).unsqueeze(0).expand(rows, -1).contiguous()

    sc_full = block_scores(index_rows, prows, 0, queries, positions, norm_w, 1e-6, cos, sin, block, skip_tail=False)
    ref_idx = torch.topk(sc_full, top_blocks, dim=-1).indices
    ref_cnt = torch.div(positions + 1, block, rounding_mode="floor").clamp(0, top_blocks)

    sc_fast = block_scores(
        index_rows, prows, 0, queries, positions, norm_w, 1e-6, cos, sin, block, skip_tail=True, top_blocks=top_blocks
    )
    got_idx, got_cnt = select_from_scores(sc_fast, positions, block, top_blocks)
    assert torch.equal(got_cnt, ref_cnt)
    for r in range(rows):
        c = int(ref_cnt[r].item())
        if c == 0:
            continue
        assert set(got_idx[r, :c].tolist()) == set(ref_idx[r, :c].tolist()), f"row {r} pos={pos_list[r]} mismatch"
    res["parity_ok"] = True

    # 0-ULP graph parity
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sc_g = block_scores(
            index_rows, prows, 0, queries, positions, norm_w, 1e-6, cos, sin, block, skip_tail=True, top_blocks=top_blocks
        )
        g_idx, g_cnt = select_from_scores(sc_g, positions, block, top_blocks)
    g_idx.fill_(-1)
    g_cnt.fill_(-1)
    g.replay()
    torch.cuda.synchronize()
    res["graph_0ulp"] = bool(torch.equal(g_idx, got_idx) and torch.equal(g_cnt, got_cnt))
    assert res["graph_0ulp"]

    # 12L inside-CUDA-graph timing: old (skip_tail=False + torch.topk) vs new (skip_tail=True + select_from_scores)
    for r_cnt in (3, 24, 48):
        q_t = torch.randn((r_cnt, 4, 128), dtype=torch.bfloat16, device=device) * 0.2
        pr_t = (page_ids * 1024).unsqueeze(0).expand(r_cnt, -1).contiguous()
        for pos_val in (2047, 2300, 4096):
            pos_t = torch.full((r_cnt,), pos_val, dtype=torch.long, device=device)

            def old_12():
                for _ in range(12):
                    sc = block_scores(index_rows, pr_t, 0, q_t, pos_t, norm_w, 1e-6, cos, sin, block, skip_tail=False)
                    _ = torch.topk(sc, top_blocks, dim=-1).indices

            def new_12():
                for _ in range(12):
                    sc = block_scores(
                        index_rows, pr_t, 0, q_t, pos_t, norm_w, 1e-6, cos, sin, block, skip_tail=True, top_blocks=top_blocks
                    )
                    _ = select_from_scores(sc, pos_t, block, top_blocks)

            t_old = time_graph(old_12)
            t_new = time_graph(new_12)
            res["timing_12L_graph_ms"][f"r{r_cnt}_p{pos_val}"] = {
                "old_ms": round(t_old, 4),
                "new_ms": round(t_new, 4),
                "saved_ms": round(t_old - t_new, 4),
            }
    return res


@dataclass
class _MiniPageGroup:
    slab_ids: torch.Tensor
    slotnums: torch.Tensor
    first_blocks: torch.Tensor
    live_state: bool = False


class _MiniCache:
    """Minimal exact Qwen4DeviceCache stand-in for H200 model parity without native resin._resin."""

    def __init__(self, device: torch.device, config: Qwen4Config, rows: int, num_pages: int = 32):
        self.device = device
        self.config = config
        self.page_tokens = 128
        full_layers = config.full_layer_count + 1  # target full layers + MTP
        unit_elements = 2 * 128 * config.num_key_value_heads * config.head_dim
        index_units = (full_layers * 128 * config.indexer_head_dim + unit_elements - 1) // unit_elements
        block_units = full_layers + index_units
        self.geometry = SimpleNamespace(
            full_layers=full_layers,
            index_units=index_units,
            block_units=block_units,
            unit_elements=unit_elements,
            index_dim=config.indexer_head_dim,
            state_block_tokens=512,
        )
        # Slabs: 0 = null slab, 1..(rows * num_pages) = real page slabs (1 block per slab for simplicity)
        self.slab_units = block_units
        total_slabs = 1 + rows * num_pages
        total_units = total_slabs * self.slab_units
        self._kv = torch.zeros((total_units, 2, 128, config.num_key_value_heads, config.head_dim), dtype=torch.bfloat16, device=device)
        self.keys = self._kv[:, 0]
        self.values = self._kv[:, 1]
        rows_per_unit = unit_elements // config.indexer_head_dim
        self.index_rows = torch.zeros((total_units * rows_per_unit, config.indexer_head_dim), dtype=torch.bfloat16, device=device)

        # State storage: [rows + 1, 1, ...] (slab 0 = null, slab r+1 = row r's live state atom)
        self.recurrent_states = torch.zeros(
            (rows + 1, 1, config.linear_layer_count, config.linear_num_value_heads, config.linear_key_head_dim, config.linear_value_head_dim),
            dtype=torch.float32, device=device,
        )
        self.convolution_states = torch.zeros(
            (rows + 1, 1, config.linear_layer_count, config.linear_conv_dim, config.linear_conv_kernel_dim - 1),
            dtype=torch.bfloat16, device=device,
        )
        self.ngram_context = torch.zeros((rows + 1, 1, config.ngram_size - 1), dtype=torch.long, device=device)
        self.ple_conv_states = torch.zeros(
            (rows + 1, 1, len(config.ple_layers), config.hc_hidden_size, config.ple_conv_state_length),
            dtype=torch.bfloat16, device=device,
        )
        self.target_hidden_states = torch.zeros((rows + 1, 1, config.hc_hidden_size), dtype=torch.bfloat16, device=device)
        self.drafter_complete = torch.zeros((rows + 1, 1, 1), dtype=torch.long, device=device)

        # Page table: row r gets slabs 1 + r*num_pages .. (r+1)*num_pages
        slab_ids = torch.arange(1, 1 + rows * num_pages, dtype=torch.int32, device=device).view(rows, num_pages)
        slotnums = torch.zeros((rows, num_pages), dtype=torch.int32, device=device)
        first_blocks = torch.zeros((rows,), dtype=torch.int32, device=device)
        st_slabs = torch.arange(1, 1 + rows, dtype=torch.int32, device=device).view(rows, 1)
        st_slots = torch.zeros((rows, 1), dtype=torch.int32, device=device)
        self.groups = (
            _MiniPageGroup(slab_ids, slotnums, first_blocks, live_state=False),
            _MiniPageGroup(st_slabs, st_slots, torch.zeros((rows,), dtype=torch.int32, device=device), live_state=True),
        )
        self.token_rows: torch.Tensor | None = None

    def clone(self) -> "_MiniCache":
        c = _MiniCache.__new__(_MiniCache)
        c.device = self.device
        c.config = self.config
        c.page_tokens = self.page_tokens
        c.geometry = self.geometry
        c.slab_units = self.slab_units
        c._kv = self._kv.clone()
        c.keys = c._kv[:, 0]
        c.values = c._kv[:, 1]
        c.index_rows = self.index_rows.clone()
        c.recurrent_states = self.recurrent_states.clone()
        c.convolution_states = self.convolution_states.clone()
        c.ngram_context = self.ngram_context.clone()
        c.ple_conv_states = self.ple_conv_states.clone()
        c.target_hidden_states = self.target_hidden_states.clone()
        c.drafter_complete = self.drafter_complete.clone()
        c.groups = tuple(_MiniPageGroup(g.slab_ids.clone(), g.slotnums.clone(), g.first_blocks.clone(), g.live_state) for g in self.groups)
        c.token_rows = None
        return c

    def packed(self, token_rows: torch.Tensor) -> "_MiniCache":
        c = _MiniCache.__new__(_MiniCache)
        c.__dict__.update(self.__dict__)
        c.token_rows = token_rows
        return c

    def locations(self, group_index: int, positions: torch.Tensor, *, block_tokens: int):
        if self.token_rows is not None:
            return packed_slab_locations(self.groups[group_index], self.token_rows, positions, block_tokens)
        group = self.groups[group_index]
        logical = positions.div(block_tokens, rounding_mode="floor")
        first = group.first_blocks.view((-1,) + (1,) * (positions.ndim - 1))
        columns = torch.zeros_like(positions) if group.live_state else logical - first
        width = group.slab_ids.shape[1]
        gather = columns.flatten(1).clamp(0, width - 1).long()
        slabs = torch.gather(group.slab_ids, 1, gather).view_as(columns)
        slots = torch.gather(group.slotnums, 1, gather).view_as(columns)
        valid = (columns >= 0) & (columns < width) & (positions >= 0)
        offsets = torch.zeros_like(positions) if group.live_state else positions.remainder(block_tokens)
        return torch.where(valid, slabs, 0), torch.where(valid, slots, 0), torch.where(valid, offsets, 0)

    def page_locations(self, group_index: int, layer: int, layer_count: int, positions: torch.Tensor):
        slabs, slots, offsets = self.locations(group_index, positions, block_tokens=128)
        return (slabs * self.slab_units + slots * layer_count + layer).long(), offsets.long()

    def state_slots(self, positions: torch.Tensor):
        slabs, slots, _ = self.locations(1, positions[:, None], block_tokens=self.geometry.state_block_tokens)
        return slabs[:, 0].long(), slots[:, 0].long()

    def index_key_rows(self, layer: int, positions: torch.Tensor):
        g = self.geometry
        pages, offsets = self.page_locations(0, g.full_layers, g.block_units, positions)
        rows_per_unit = g.unit_elements // g.index_dim
        return pages * rows_per_unit + layer * 128 + offsets

    def kv_unit_pages(self, positions: torch.Tensor, layer: int):
        pages, _ = self.page_locations(0, layer, self.geometry.block_units, positions)
        return pages

    def recurrent_pool(self, previous: torch.Tensor, positions: torch.Tensor):
        src_slabs, src_slots = self.state_slots(previous)
        dst_slabs, dst_slots = self.state_slots(positions)
        rs = self.recurrent_states.stride()
        cs = self.convolution_states.stride()
        src = src_slabs * rs[0] + src_slots * rs[1]
        dst = dst_slabs * rs[0] + dst_slots * rs[1]
        csrc = src_slabs * cs[0] + src_slots * cs[1]
        cdst = dst_slabs * cs[0] + dst_slots * cs[1]
        return SimpleNamespace(
            states=self.recurrent_states,
            source=src,
            destination=dst,
            layer_stride=rs[2],
            pending=None,
            convolution_states=self.convolution_states,
            convolution_source=csrc,
            convolution_destination=cdst,
            convolution_layer_stride=cs[2],
            for_layer=lambda l: (src, dst, l * rs[2]),
        )


def _mini_config() -> Qwen4Config:
    return Qwen4Config(
        vocab_size=2048,
        hidden_size=2048,
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rotary_dim=64,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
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
        ple_layer_ids=(2,),  # layer index 1
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=503,
        make_ngram_vocab_size_divisible_by=64,
        seed=1234,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        eos_token_id=2,
    )


def _init_mini_model(config: Qwen4Config, device: torch.device) -> Qwen4ForCausalLM:
    torch.manual_seed(303)
    with torch.device(device):
        model = Qwen4ForCausalLM(config, include_mtp=True).to(dtype=torch.bfloat16)
    for name, param in model.named_parameters():
        if "weight" in name and param.ndim >= 2:
            param.data.normal_(0.0, 0.02)
        elif "dt_bias" in name or "A_log" in name:
            param.data.normal_(0.0, 0.05)
    # Initialize FP8 routed experts and PLE table
    for mod in model.modules():
        if hasattr(mod, "experts") and hasattr(mod.experts, "w13"):
            e = mod.experts
            e.register_buffer("w13", (torch.randn((EXPERTS, 2 * INTER, HIDDEN), dtype=torch.bfloat16, device=device) * 0.02).to(torch.float8_e4m3fn))
            e.register_buffer("w13_scale", torch.full((EXPERTS, 2 * INTER // GROUP, HIDDEN // GROUP), 0.1, dtype=torch.float32, device=device))
            e.register_buffer("w2", (torch.randn((EXPERTS, HIDDEN, INTER), dtype=torch.bfloat16, device=device) * 0.02).to(torch.float8_e4m3fn))
            e.register_buffer("w2_scale", torch.full((EXPERTS, HIDDEN // GROUP, INTER // GROUP), 0.1, dtype=torch.float32, device=device))
        if hasattr(mod, "ple_embedding"):
            pe = mod.ple_embedding
            pe.table = torch.randn((pe.padded_rows, pe.head_dim), dtype=torch.bfloat16, device=device) * 0.02
            pe.rows_per_scale = 0
    model.language_model.materialize_buffers(device)
    model.language_model.fuse_hyper_projections()
    assert model.mtp is not None
    model.mtp.fuse_hyper_projections()
    model.mtp.share_decode_counters(model.language_model)
    model.eval()
    return model


@torch.inference_mode()
def verify_end_to_end_short_prefill(device: torch.device) -> dict:
    """Compare full 4-layer + MTP short_prefill CUDA graph vs eager _prefill + _prefill_draft."""
    config = _mini_config()
    model = _init_mini_model(config, device)
    qsa = QsaGeometry(
        block=4, top_blocks=512, index_dim=128, softmax_scale=256**-0.5,
        num_heads=16, num_kv_heads=2, head_dim=256, pages_per_unit=64,
    )
    t_cap = 16
    num_blocks = 4096 // 4  # 1024 blocks covering 32 pages
    rotary_blocks = model.language_model.rotary(torch.arange(num_blocks, device=device) * 4, torch.bfloat16)

    def make_sparse_attn(cache, positions, queries_per_row):
        run = QsaSparseRun(cache, qsa, positions, num_blocks, graph=split_only_graph_buffers(), queries_per_row=queries_per_row)
        return SimpleNamespace(
            run_gated=lambda layer, q, g, iq, nw, eps: run.decode_gated(
                layer,
                q.reshape(-1, 16, 256),
                g.reshape(-1, 16, 256),
                iq.reshape(-1, 4, 128),
                nw,
                eps,
                *rotary_blocks,
                pdl=True,
            ).view(q.shape[0], q.shape[1], 16 * 256)
        )

    def run_case(contexts: list[int], token_lists: list[list[int]], drafter_flags: list[int]) -> dict:
        B = len(contexts)
        cache_base = _MiniCache(device, config, rows=B, num_pages=32)
        torch.manual_seed(404 + B + drafter_flags[0])
        cache_base.keys.normal_(0.0, 0.1)
        cache_base.values.normal_(0.0, 0.1)
        cache_base.index_rows.normal_(0.0, 0.1)
        cache_base.recurrent_states[1:].normal_(0.0, 0.05)
        cache_base.convolution_states[1:].normal_(0.0, 0.1)
        cache_base.ngram_context[1:].random_(0, config.vocab_size)
        cache_base.ple_conv_states[1:].normal_(0.0, 0.1)
        cache_base.target_hidden_states[1:].normal_(0.0, 0.1)
        for r, f in enumerate(drafter_flags):
            cache_base.drafter_complete[r + 1, 0, 0] = f

        # --- EAGER REFERENCE PATH (mirrors Qwen4CudaRunner._prefill + _prefill_draft) ---
        cache_e = cache_base.clone()
        rows_spans = []
        flat_ids, flat_pos = [], []
        off = 0
        for ctx, toks in zip(contexts, token_lists, strict=True):
            rows_spans.append((off, off + len(toks)))
            flat_ids.extend(toks)
            flat_pos.extend(range(ctx, ctx + len(toks)))
            off += len(toks)
        packing = PackedRows(rows_spans, device)
        e_ids = torch.tensor(flat_ids, dtype=torch.long, device=device)
        e_pos = torch.tensor(flat_pos, dtype=torch.long, device=device)
        e_ctx = torch.tensor(contexts, dtype=torch.long, device=device)
        before_e = cache_e.state_slots((e_ctx - 1).clamp_min(0))
        prev_multi_e = cache_e.target_hidden_states[before_e].clone()
        rec_in = cache_e.recurrent_states[before_e].clone()
        conv_in = cache_e.convolution_states[before_e].clone()
        ple_in = (cache_e.ngram_context[before_e].clone(), cache_e.ple_conv_states[before_e][:, 0].clone())
        split_run_e = QsaSplitPromptRun(cache_e, qsa, packing.token_rows, e_pos, num_blocks, rotary_blocks, pdl=True)
        attn_e = SimpleNamespace(
            run_gated=lambda layer, q, g, iq, nw, eps: split_run_e.run_gated(layer, q[0], g[0], iq[0], nw, eps)[None]
        )
        hid_e, rec_e, conv_e, ple_e, multi_e = model.language_model(
            e_ids[None], e_pos[None], cache=cache_e.packed(packing.token_rows), attention=attn_e,
            recurrent_states=rec_in, convolution_states=conv_in, ple_states=ple_in, packing=packing,
        )
        logits_e = model.logits(hid_e[0].index_select(0, packing.last_tokens))
        sampled_e = logits_e.argmax(-1)
        after_e = cache_e.state_slots(e_pos.index_select(0, packing.last_tokens))
        cache_e.target_hidden_states[after_e] = multi_e[0].index_select(0, packing.last_tokens)
        cache_e.recurrent_states[after_e] = rec_e
        cache_e.convolution_states[after_e] = conv_e
        cache_e.ngram_context[after_e] = ple_e[0]
        cache_e.ple_conv_states[after_e] = ple_e[1][:, None]

        seed_e = None
        if all(f == 1 for f in drafter_flags):
            dplan = draft_prefill_plan(packing.starts, packing.ends, contexts)
            d_ids = torch.cat((e_ids, sampled_e)).index_select(0, torch.tensor(dplan.ids, device=device))
            d_streams = torch.cat((prev_multi_e, multi_e[0])).index_select(0, torch.tensor(dplan.streams, device=device))
            d_pos = torch.tensor(dplan.positions, dtype=torch.long, device=device)
            d_pack = PackedRows(dplan.spans, device)
            d_run = QsaSplitPromptRun(cache_e, qsa, d_pack.token_rows, d_pos, num_blocks, rotary_blocks, pdl=True)
            d_attn = SimpleNamespace(
                run_gated=lambda layer, q, g, iq, nw, eps: d_run.run_gated(layer, q[0], g[0], iq[0], nw, eps)[None]
            )
            emb_d = model.language_model.embed_tokens(d_ids[None])
            cos_d, sin_d = model.language_model.rotary(d_pos[None], emb_d.dtype)
            dh_e, dm_e = model.mtp(emb_d, d_streams[None], d_pos[None], cos_d, sin_d, cache_e.packed(d_pack.token_rows), d_attn)
            s_idx = torch.tensor(dplan.seeds, device=device)
            seed_e = torch.cat((dh_e[0].index_select(0, s_idx), dm_e[0].index_select(0, s_idx)), dim=-1)

        # --- SHORT_PREFILL CUDA GRAPH PATH (mirrors Qwen4CudaRunner._new_short_prefill_graph_step) ---
        cache_g = cache_base.clone()
        t_ids = torch.zeros((B, t_cap), dtype=torch.long, device=device)
        t_pos = torch.full((B, t_cap), -1, dtype=torch.long, device=device)
        c_idx = torch.zeros((B,), dtype=torch.long, device=device)
        d_pos_g = torch.full((B, t_cap + 1), -1, dtype=torch.long, device=device)
        for r, (ctx, toks) in enumerate(zip(contexts, token_lists, strict=True)):
            L = len(toks)
            t_ids[r, :L] = torch.tensor(toks, dtype=torch.long, device=device)
            t_pos[r, :L] = torch.arange(ctx, ctx + L, dtype=torch.long, device=device)
            c_idx[r] = L - 1
            d_pos_g[r, : L + 1] = torch.arange(ctx - 1, ctx + L, dtype=torch.long, device=device)

        pending = torch.empty((config.linear_layer_count, B, t_cap - 1, 32, 258), dtype=torch.float32, device=device)
        conv_pending = torch.empty((config.linear_layer_count, B, t_cap, config.linear_conv_dim), dtype=torch.bfloat16, device=device)

        def short_prefill_body(target_cache):
            prev = (t_pos[:, 0] - 1).clamp_min(0)
            bslots = target_cache.state_slots(prev)
            prev_m = target_cache.target_hidden_states[bslots].clone()
            dcomp = target_cache.drafter_complete[bslots][:, 0] != 0
            pool = target_cache.recurrent_pool(prev, t_pos[:, 0])
            pool.pending = pending
            v_attn = make_sparse_attn(target_cache, t_pos.reshape(-1), t_cap)
            th, tm, _, ple_st = model.language_model.verify(
                t_ids, t_pos, target_cache, v_attn, pool, conv_pending=conv_pending
            )
            committed = t_pos[:, 0] + c_idx
            slots = target_cache.state_slots(committed)
            rs = target_cache.recurrent_states.stride()
            cs = target_cache.convolution_states.stride()
            gdn_verify_commit(
                pool, conv_pending, config.linear_layer_count, pool.destination,
                slots[0] * rs[0] + slots[1] * rs[1],
                slots[0] * cs[0] + slots[1] * cs[1],
                c_idx, num_value_heads=32, key_dim=128, value_dim=128, conv_dim=config.linear_conv_dim, conv_width=4,
            )
            target_cache.ngram_context[slots] = state_after(ple_st[0], c_idx, 2)
            target_cache.ple_conv_states[slots] = state_after(ple_st[1], c_idx, 9)[:, None]
            target_cache.target_hidden_states[slots] = tm.gather(1, c_idx[:, None, None].expand(-1, 1, config.hc_hidden_size)).squeeze(1)
            target_cache.drafter_complete[slots] = dcomp.long()[:, None]
            last_h = th.gather(1, c_idx[:, None, None].expand(-1, 1, config.hidden_size)).squeeze(1)
            lg = model.logits(last_h)
            samp = lg.argmax(-1)
            seed_pos = c_idx + 1
            d_ids_g = torch.cat((t_ids, samp[:, None]), dim=1).scatter(1, seed_pos[:, None], samp[:, None])
            d_streams_g = torch.cat((prev_m[:, None, :], tm), dim=1)
            eff_d_pos = torch.where(dcomp[:, None], d_pos_g, -1)
            d_attn_g = make_sparse_attn(target_cache, eff_d_pos.reshape(-1), t_cap + 1)
            emb_g = model.language_model.embed_tokens(d_ids_g)
            cos_g, sin_g = model.language_model.rotary(eff_d_pos, emb_g.dtype)
            dh_g, dm_g = model.mtp(emb_g, d_streams_g, eff_d_pos, cos_g, sin_g, target_cache, d_attn_g)
            s_idx_g = seed_pos[:, None, None]
            ns = torch.cat((
                dh_g.gather(1, s_idx_g.expand(-1, 1, config.hidden_size)).squeeze(1),
                dm_g.gather(1, s_idx_g.expand(-1, 1, config.hc_hidden_size)).squeeze(1),
            ), dim=-1)
            return lg, samp, dcomp, ns

        # Warmup on throwaway clone, then capture CUDA graph on cache_g
        for _ in range(3):
            short_prefill_body(cache_base.clone())
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lg_cap, samp_cap, dcomp_cap, ns_cap = short_prefill_body(cache_g)
        # Restore exact initial cache_base into cache_g and replay graph
        cache_g.keys.copy_(cache_base.keys)
        cache_g.values.copy_(cache_base.values)
        cache_g.index_rows.copy_(cache_base.index_rows)
        cache_g.recurrent_states.copy_(cache_base.recurrent_states)
        cache_g.convolution_states.copy_(cache_base.convolution_states)
        cache_g.ngram_context.copy_(cache_base.ngram_context)
        cache_g.ple_conv_states.copy_(cache_base.ple_conv_states)
        cache_g.target_hidden_states.copy_(cache_base.target_hidden_states)
        cache_g.drafter_complete.copy_(cache_base.drafter_complete)
        lg_cap.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()

        # Also run short_prefill_body eagerly on another clone to verify 0-ULP graph vs eager
        cache_ge = cache_base.clone()
        lg_ge, samp_ge, dcomp_ge, ns_ge = short_prefill_body(cache_ge)
        torch.cuda.synchronize()
        graph_0ulp = bool(
            torch.equal(lg_cap, lg_ge)
            and torch.equal(samp_cap, samp_ge)
            and torch.equal(dcomp_cap, dcomp_ge)
            and torch.equal(ns_cap, ns_ge)
            and torch.equal(cache_g.recurrent_states[1:], cache_ge.recurrent_states[1:])
            and torch.equal(cache_g.convolution_states[1:], cache_ge.convolution_states[1:])
            and torch.equal(cache_g.keys[cache_g.slab_units:], cache_ge.keys[cache_ge.slab_units:])
        )
        assert graph_0ulp, "short_prefill 0-ULP graph vs eager failed!"

        logits_err = (lg_cap.float() - logits_e.float()).abs().max().item()
        rec_err = (cache_g.recurrent_states[1:] - cache_e.recurrent_states[1:]).abs().max().item()
        conv_err = (cache_g.convolution_states[1:].float() - cache_e.convolution_states[1:].float()).abs().max().item()
        ngram_eq = bool(torch.equal(cache_g.ngram_context[1:], cache_e.ngram_context[1:]))
        ple_err = (cache_g.ple_conv_states[1:].float() - cache_e.ple_conv_states[1:].float()).abs().max().item()
        th_err = (cache_g.target_hidden_states[1:].float() - cache_e.target_hidden_states[1:].float()).abs().max().item()
        kv_err = (cache_g.keys[cache_g.slab_units:].float() - cache_e.keys[cache_e.slab_units:].float()).abs().max().item()
        seed_err = (ns_cap.float() - seed_e.float()).abs().max().item() if seed_e is not None else None
        mtp_kv_untouched = None
        if all(f == 0 for f in drafter_flags):
            # Verify MTP KV layer (layer 1) was completely untouched when drafter_complete=0
            mtp_units = torch.arange(cache_g.slab_units, cache_g.keys.shape[0], device=device)
            mtp_mask = (mtp_units % cache_g.slab_units) == 1
            mtp_kv_untouched = bool(
                torch.equal(cache_g.keys[mtp_units[mtp_mask]], cache_base.keys[mtp_units[mtp_mask]])
                and torch.equal(cache_g.values[mtp_units[mtp_mask]], cache_base.values[mtp_units[mtp_mask]])
                and bool((~dcomp_cap).all().item())
            )
            assert mtp_kv_untouched, "MTP KV was mutated when drafter_complete=0!"

        assert logits_err < 5e-2, f"logits err {logits_err}"
        assert rec_err < 5e-3, f"rec err {rec_err}"
        assert ngram_eq, "ngram mismatch"
        assert kv_err < 5e-2, f"kv err {kv_err}"
        if seed_err is not None:
            assert seed_err < 5e-2, f"seed err {seed_err}"

        return {
            "B": B,
            "contexts": contexts,
            "lengths": [len(t) for t in token_lists],
            "drafter_flags": drafter_flags,
            "graph_0ulp": graph_0ulp,
            "argmax_match": bool(torch.equal(samp_cap, sampled_e)),
            "logits_max_err": round(logits_err, 6),
            "rec_max_err": round(rec_err, 6),
            "conv_max_err": round(conv_err, 6),
            "ngram_exact": ngram_eq,
            "ple_max_err": round(ple_err, 6),
            "target_hidden_max_err": round(th_err, 6),
            "kv_max_err": round(kv_err, 6),
            "seed_max_err": None if seed_err is None else round(seed_err, 6),
            "mtp_kv_untouched_when_incomplete": mtp_kv_untouched,
        }

    return {
        "b1_complete": run_case([2048], [[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]], [1]),
        "b1_incomplete": run_case([2048], [[11, 21, 31, 41, 51, 61, 71, 81, 91, 101]], [0]),
        "b2_heterogeneous": run_case(
            [2048, 2052],
            [[10, 20, 30, 40, 50, 60, 70, 80, 90, 100], [15, 25, 35, 45, 55, 65]],
            [1, 1],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    device = torch.device("cuda")
    t0 = time.perf_counter()
    report = {
        "gpu": torch.cuda.get_device_name(device),
        "moe": verify_moe(device),
        "qsa_scores_graph": verify_qsa_scores_graph(device),
        "short_prefill_e2e": verify_end_to_end_short_prefill(device),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
