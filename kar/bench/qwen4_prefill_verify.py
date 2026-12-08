"""H200 verification and timing for production qsa_prefill.py and gdn_prefill.py modules."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine" / "resin" / "models" / "cuda"))

from resin_models_cuda.qwen4 import gdn_prefill, qsa_prefill
from resin_models_cuda.qwen4.indexing import PAGE_TOKENS, QsaGeometry


class _FakeCache:
    """Minimal Qwen4CacheArena stand-in with real 128-token unit/index layout and non-contiguous slabs."""

    def __init__(self, rows: int, row_tokens: list[int], kv_heads: int, dim: int, idx_dim: int, device: str):
        self.device = device
        self.layers = 2
        pages_per_row = [math.ceil((t + 4) / PAGE_TOKENS) for t in row_tokens]
        max_pages = max(pages_per_row)
        total_pages = sum(pages_per_row) + 1
        # Shuffle page->slab assignment so slabs are non-contiguous across pages/rows.
        g = torch.Generator(device=device).manual_seed(1234)
        perm = torch.randperm(total_pages - 1, generator=g, device=device) + 1
        slab_ids = torch.zeros((rows, max_pages), dtype=torch.int32, device=device)
        cursor = 0
        for r, npg in enumerate(pages_per_row):
            slab_ids[r, :npg] = perm[cursor : cursor + npg].to(torch.int32)
            cursor += npg
        self.groups = [SimpleNamespace(slab_ids=slab_ids)]
        # KV arena: [total_pages * layers, 2, PAGE_TOKENS, kv_heads, dim]
        kv_arena = (
            torch.randn((total_pages * self.layers, 2, PAGE_TOKENS, kv_heads, dim), generator=g, device=device) * 0.25
        ).bfloat16()
        self.keys = kv_arena[:, 0]
        self.values = kv_arena[:, 1]
        self.index_rows = (
            torch.randn((total_pages * self.layers * PAGE_TOKENS, idx_dim), generator=g, device=device) * 0.35
        ).bfloat16()

    def kv_unit_pages(self, starts: torch.Tensor, layer: int) -> torch.Tensor:
        pages = starts // PAGE_TOKENS
        slab = self.groups[0].slab_ids
        clamped = pages.clamp(max=slab.shape[1] - 1)
        sids = torch.where(pages < slab.shape[1], slab.gather(1, clamped), torch.zeros_like(pages, dtype=torch.int32))
        return sids * self.layers + layer

    def index_key_rows(self, layer: int, positions: torch.Tensor) -> torch.Tensor:
        pages = positions // PAGE_TOKENS
        in_page = positions % PAGE_TOKENS
        slab = self.groups[0].slab_ids
        clamped = pages.clamp(max=slab.shape[1] - 1)
        sids = torch.where(pages < slab.shape[1], slab.gather(1, clamped), torch.zeros_like(pages, dtype=torch.int32))
        return (sids * self.layers + layer) * PAGE_TOKENS + in_page


def _rotary(num_blocks: int, rotary_dim: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000.0 ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(num_blocks, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().bfloat16(), emb.sin().bfloat16()


def _ref_qsa_gated(cache: _FakeCache, geom: QsaGeometry, row_spans, positions, query, gate, iq, nw, eps, cos, sin, layer):
    """Exact reference QsaPromptRun + sigmoid_gate on BF16 tensors."""
    device = query.device
    out = torch.empty((positions.numel(), geom.num_heads * geom.head_dim), dtype=query.dtype, device=device)
    group = geom.num_heads // geom.num_kv_heads
    rows_total = cache.groups[0].slab_ids.shape[0]
    for cache_row, first, stop, row_nb in row_spans:
        # 1. block_keys reference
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

        # 2. select_blocks reference
        iq_r = iq[first:stop]
        pos_r = positions[first:stop]
        top = min(geom.top_blocks, row_nb)
        complete = torch.div(pos_r + 1, geom.block, rounding_mode="floor")
        cols = torch.arange(row_nb, device=device)
        sc = torch.relu(torch.matmul(iq_r.float(), bkeys.float().t())).sum(1) * (1.0 / math.sqrt(iq_r.shape[-1]))
        sc = torch.where(cols < complete[:, None], sc, float("-inf"))
        sel = torch.topk(sc, top, dim=-1).indices  # [M, top]

        # 3. Exact attention per query over selected blocks + tail tokens
        max_pos = int(pos_r.max().item()) + 1
        all_t = torch.arange(max_pos, device=device)
        u_all = cache.kv_unit_pages(all_t.unsqueeze(0).expand(rows_total, -1), layer)[cache_row]
        k_all = cache.keys[u_all, all_t % PAGE_TOKENS]  # [max_pos, KVH, D]
        v_all = cache.values[u_all, all_t % PAGE_TOKENS]
        k_rep = k_all.repeat_interleave(group, dim=1)  # [max_pos, H, D]
        v_rep = v_all.repeat_interleave(group, dim=1)
        for qi_local in range(stop - first):
            qi = first + qi_local
            p_val = int(pos_r[qi_local].item())
            comp = (p_val + 1) // geom.block
            k_cnt = min(comp, top)
            blks = sel[qi_local, :k_cnt]
            tok_blks = (blks[:, None] * geom.block + torch.arange(geom.block, device=device)[None, :]).reshape(-1)
            tail = torch.arange(comp * geom.block, p_val + 1, device=device)
            toks = torch.cat([tok_blks, tail])
            q_i = query[qi].float()  # [H, D]
            k_i = k_rep[toks].float()  # [L, H, D]
            v_i = v_rep[toks].float()  # [L, H, D]
            scores = torch.einsum("hd,lhd->hl", q_i, k_i) * geom.softmax_scale
            probs = torch.softmax(scores, dim=-1).to(query.dtype).float()
            att = torch.einsum("hl,lhd->hd", probs, v_i).to(query.dtype)
            out[qi] = (att * torch.sigmoid(gate[qi])).reshape(-1)
    return out


def _bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters


def test_qsa_prefill():
    print("=== 1. QSA PREFILL VERIFICATION (multi-row packed + prefix-cache resume + inference_mode + PDL) ===")
    device = "cuda"
    geom = QsaGeometry(
        block=4,
        top_blocks=512,
        index_dim=128,
        softmax_scale=256**-0.5,
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        pages_per_unit=64,
    )
    # Multi-row packed with different contexts, lengths, and mod-4 tails!
    # Row 0: context=0, len=2100 -> sparse [2050, 2100) (50 tokens, nb=525)
    # Row 1: context=2050, len=500 -> sparse [2050, 2550) (500 tokens, nb=637)
    # Row 2: context=4096, len=1027 -> sparse [4096, 5123) (1027 tokens, nb=1280, tail=3)
    row_specs = [(0, 2050, 2100), (1, 2050, 2550), (2, 4096, 5123)]
    row_tokens = [2100, 2550, 5123]
    cache = _FakeCache(3, row_tokens, 2, 256, 128, device)
    pos_list = []
    row_spans = []
    cur = 0
    for r, s, e in row_specs:
        pos_list.append(torch.arange(s, e, dtype=torch.int32, device=device))
        row_spans.append((r, cur, cur + (e - s), e // 4))
        cur += e - s
    positions = torch.cat(pos_list)
    N = positions.numel()
    max_nb = max(nb for _, _, _, nb in row_spans)
    g = torch.Generator(device=device).manual_seed(42)
    query = (torch.randn((N, 16, 256), generator=g, device=device) * 0.25).bfloat16()
    gate = (torch.randn((N, 16, 256), generator=g, device=device) * 0.5).bfloat16()
    iq = (torch.randn((N, 4, 128), generator=g, device=device) * 0.35).bfloat16()
    nw = (torch.randn((128,), generator=g, device=device) * 0.1).bfloat16()
    cos, sin = _rotary(max_nb, 64, device)

    ref = _ref_qsa_gated(cache, geom, row_spans, positions, query, gate, iq, nw, 1e-6, cos, sin, layer=1)
    for pdl in (False, True):
        with torch.inference_mode():
            run = qsa_prefill.QsaTiledPromptRun(cache, geom, row_spans, positions, (cos, sin), pdl=pdl)
            got = run.run_gated(1, query, gate, iq, nw, 1e-6)
        diff = (got.float() - ref.float()).abs()
        assert torch.isfinite(got).all(), f"NaN/Inf in QSA pdl={pdl}"
        print(f"  multi-row packed (pdl={pdl}): max_err={diff.max().item():.6f} mean_err={diff.mean().item():.6f}")
        assert diff.max().item() < 5e-3, f"QSA multi-row max_err too high: {diff.max().item()}"

    # Verify exact IEEE-754 float-bit radix top-512 under >1e8x dynamic range (sink outlier + small tail).
    sc_ext = torch.rand((64, 4096), device=device, dtype=torch.float32) * 1e-4
    sc_ext[:, 0] = 1e4
    pos_ext = torch.full((64,), 4096 * 4 - 1, dtype=torch.int32, device=device)
    out_ext = torch.empty((64, 512), dtype=torch.int32, device=device)
    qsa_prefill._qsa_radix_topk_kernel[(64,)](
        sc_ext, pos_ext, out_ext, out_ext.stride(0), 4096,
        TOP_WIDTH=512, TOP_POW2=512, BLOCK=4, CHUNK=512, USE_PDL=False, num_warps=4,
    )
    ref_ext = torch.topk(sc_ext, 512, dim=-1).indices.to(torch.int32)
    assert torch.equal(out_ext.sort(dim=-1).values, ref_ext.sort(dim=-1).values), "radix topk mismatch under 1e8x dynamic range!"
    print("  QSA exact IEEE-754 float-bit radix top-512 (1e8x dynamic range): 100.000% BIT-EXACT match vs torch.topk")

    # Single-row 36,864 timing benchmark (both i.i.d. random and temporally correlated queries)
    seq = 36864
    sp_start = 2051
    N36 = seq - sp_start
    nb36 = seq // 4
    cache36 = _FakeCache(1, [seq], 2, 256, 128, device)
    pos36 = torch.arange(sp_start, seq, dtype=torch.int32, device=device)
    q36 = (torch.randn((N36, 16, 256), device=device) * 0.25).bfloat16()
    g36 = (torch.randn((N36, 16, 256), device=device) * 0.5).bfloat16()
    iq36_rand = (torch.randn((N36, 4, 128), device=device) * 0.35).bfloat16()
    # Temporally correlated index queries (realistic prompt locality: consecutive tokens share ~70% of top-512 blocks)
    base_iq = torch.randn((N36 // 16 + 1, 4, 128), device=device) * 0.35
    iq36_corr = (0.85 * base_iq.repeat_interleave(16, dim=0)[:N36] + 0.15 * torch.randn((N36, 4, 128), device=device) * 0.35).bfloat16()
    cos36, sin36 = _rotary(nb36, 64, device)
    for label, iq_t in (("iid_rand", iq36_rand), ("corr_0.85", iq36_corr)):
        for pdl in (False, True):
            with torch.inference_mode():
                run36 = qsa_prefill.QsaTiledPromptRun(cache36, geom, [(0, 0, N36, nb36)], pos36, (cos36, sin36), pdl=pdl)
                ms = _bench(lambda: run36.run_gated(0, q36, g36, iq_t, nw, 1e-6), warmup=2, iters=6)
                out36 = run36.run_gated(0, q36, g36, iq_t, nw, 1e-6)
            assert torch.isfinite(out36).all()
            print(f"  QSA 36864 tok [{label}] (N={N36}, NB={nb36}, pdl={pdl}): {ms:.3f} ms/layer ({ms * 10:.1f} ms / 10 layers)")


def test_gdn_prefill():
    print("\n=== 2. GDN PREFILL VERIFICATION (conv_silu + single-pass chunk + aligned/unaligned ckpts + identical keys) ===")
    device = "cuda"
    g = torch.Generator(device=device).manual_seed(77)

    # 2a. Conv + SiLU verification on multi-row packed (including L=2 and offset=1, 2, 512)
    C = 8192
    lengths = (2, 70, 600)
    T = sum(lengths)
    cu = torch.tensor([0, 2, 72, 672], dtype=torch.int64, device=device)
    x = (torch.randn((1, T, C), generator=g, device=device) * 0.5).bfloat16()
    s0 = (torch.randn((3, C, 3), generator=g, device=device) * 0.5).bfloat16()
    w = (torch.randn((C, 1, 4), generator=g, device=device) * 0.3).bfloat16()
    ckpt_offs = torch.tensor([1, 2, 512], dtype=torch.int64, device=device)
    ckpt_map = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)

    # Exact reference
    ref_out = torch.empty_like(x)
    ref_tail = torch.empty_like(s0)
    ref_ckpt = torch.empty_like(s0)
    ends = cu.tolist()
    for r in range(3):
        seg = x[0, ends[r] : ends[r + 1]].transpose(0, 1).unsqueeze(0)
        ext = torch.cat([s0[r : r + 1], seg], dim=2)
        conv = F.conv1d(ext, w, groups=C)
        ref_out[0, ends[r] : ends[r + 1]] = F.silu(conv).squeeze(0).transpose(0, 1)
        ref_tail[r] = ext[0, :, -3:]
        off = int(ckpt_offs[r].item())
        ref_ckpt[r] = ext[0, :, off : off + 3]

    for pdl in (False, True):
        with torch.inference_mode():
            got_out, got_tail, got_ckpt = gdn_prefill.gdn_varlen_conv_silu(
                x, s0, w, cu, max(lengths), ckpt_offsets=ckpt_offs, ckpt_map=ckpt_map, ckpt_count=3, pdl=pdl
            )
        e_out = (got_out.float() - ref_out.float()).abs().max().item()
        e_tail = (got_tail.float() - ref_tail.float()).abs().max().item()
        e_ckpt = (got_ckpt.float() - ref_ckpt.float()).abs().max().item()
        print(f"  conv_silu multi-row (pdl={pdl}): out_err={e_out:.6f} tail_err={e_tail:.6f} ckpt_err={e_ckpt:.6f}")
        assert e_out < 2e-2 and e_tail == 0.0 and e_ckpt == 0.0

    # 2b. Single-pass gdn_varlen_chunk vs exact FP32 gdn_varlen_recurrent_reference
    # Test multi-row packed with aligned (128, 512) and unaligned (300) checkpoints!
    HK, HV, K, V = 16, 32, 128, 128
    r_lens = (200, 400, 640)
    T_g = sum(r_lens)
    cu_g = torch.tensor([0, 200, 600, 1240], dtype=torch.int64, device=device)
    q = (torch.randn((1, T_g, HK, K), generator=g, device=device) * 0.5).bfloat16()
    k = (torch.randn((1, T_g, HK, K), generator=g, device=device) * 0.5).bfloat16()
    v = (torch.randn((1, T_g, HV, V), generator=g, device=device) * 0.5).bfloat16()
    decay = (-torch.rand((1, T_g, HV), generator=g, device=device) * 0.25 - 0.01).float()
    beta = torch.sigmoid(torch.randn((1, T_g, HV), generator=g, device=device)).bfloat16()
    h0 = (torch.randn((3, HV, K, V), generator=g, device=device) * 0.2).float()
    ckpt_entries = ((0, 128), (1, 300), (2, 512))  # aligned, unaligned, aligned

    ref_offs = torch.tensor([128, 300, 512], dtype=torch.int64, device=device)
    ref_maps = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    ref_o, ref_ht, ref_ck = gdn_prefill.gdn_varlen_recurrent(
        q, k, v, decay, beta, h0, cu_g, ckpt_offsets=ref_offs, ckpt_map=ref_maps, ckpt_count=3
    )

    for pdl in (False, True):
        with torch.inference_mode():
            got_o, got_ht, got_ck = gdn_prefill.gdn_varlen_chunk(
                q, k, v, decay, beta, h0, cu_g, r_lens, ckpt_entries=ckpt_entries, pdl=pdl
            )
        eo = (got_o.float() - ref_o.float()).abs().max().item()
        eht = (got_ht - ref_ht).abs().max().item()
        eck0 = (got_ck[0] - ref_ck[0]).abs().max().item()
        eck1 = (got_ck[1] - ref_ck[1]).abs().max().item()
        eck2 = (got_ck[2] - ref_ck[2]).abs().max().item()
        print(
            f"  gdn_chunk multi-row (pdl={pdl}): out_err={eo:.6f} ht_err={eht:.6f} "
            f"ckpt_aligned0={eck0:.6f} ckpt_unaligned1={eck1:.6f} ckpt_aligned2={eck2:.6f}"
        )
        assert eo < 2e-2 and eht < 2e-2 and eck0 < 2e-2 and eck1 < 2e-2 and eck2 < 2e-2

    # 2c. Identical-key stress test (beta=1, g=0) to verify solve_tril has zero overflow
    T_id = 128
    q_id = torch.ones((1, T_id, HK, K), dtype=torch.bfloat16, device=device)
    k_id = torch.ones((1, T_id, HK, K), dtype=torch.bfloat16, device=device)
    v_id = (torch.randn((1, T_id, HV, V), generator=g, device=device) * 0.5).bfloat16()
    g_id = torch.zeros((1, T_id, HV), dtype=torch.float32, device=device)
    b_id = torch.ones((1, T_id, HV), dtype=torch.bfloat16, device=device)
    h0_id = torch.zeros((1, HV, K, V), dtype=torch.float32, device=device)
    cu_id = torch.tensor([0, T_id], dtype=torch.int64, device=device)
    ro_id, rht_id, rck_id = gdn_prefill.gdn_varlen_recurrent(
        q_id, k_id, v_id, g_id, b_id, h0_id, cu_id,
        ckpt_offsets=torch.tensor([64], dtype=torch.int64, device=device),
        ckpt_map=torch.tensor([0], dtype=torch.int64, device=device),
        ckpt_count=1,
    )
    go_id, ght_id, gck_id = gdn_prefill.gdn_varlen_chunk(
        q_id, k_id, v_id, g_id, b_id, h0_id, cu_id, (T_id,), ckpt_entries=((0, 64),)
    )
    assert torch.isfinite(go_id).all() and torch.isfinite(ght_id).all() and torch.isfinite(gck_id).all()
    print(
        f"  gdn_chunk identical-key (beta=1, g=0): out_err={(go_id.float()-ro_id.float()).abs().max().item():.6f} "
        f"ht_err={(ght_id-rht_id).abs().max().item():.6f} ckpt_err={(gck_id-rck_id).abs().max().item():.6f}"
    )

    # 2d. Timing at 36,864 tok (conv_silu + gdn_varlen_chunk with interior checkpoint at 36352)
    T36 = 36864
    cu36 = torch.tensor([0, T36], dtype=torch.int64, device=device)
    x36 = (torch.randn((1, T36, C), device=device) * 0.5).bfloat16()
    s36 = (torch.randn((1, C, 3), device=device) * 0.5).bfloat16()
    ck_off36 = torch.tensor([36352], dtype=torch.int64, device=device)
    ck_map36 = torch.tensor([0], dtype=torch.int64, device=device)
    ms_conv = _bench(
        lambda: gdn_prefill.gdn_varlen_conv_silu(
            x36, s36, w, cu36, T36, ckpt_offsets=ck_off36, ckpt_map=ck_map36, ckpt_count=1
        ),
        warmup=3,
        iters=10,
    )
    # Reference conv1d + silu
    def _ref_conv():
        seg = x36[0].transpose(0, 1).unsqueeze(0)
        ext = torch.cat([s36, seg], dim=2)
        c_out = F.silu(F.conv1d(ext, w, groups=C))
        return c_out.squeeze(0).transpose(0, 1).unsqueeze(0), ext[:, :, -3:].contiguous(), ext[:, :, 36352:36355].contiguous()
    ms_conv_ref = _bench(_ref_conv, warmup=3, iters=10)
    print(f"  conv_silu 36864 tok: ref={ms_conv_ref:.3f} ms vs fused={ms_conv:.3f} ms ({ms_conv_ref/ms_conv:.2f}x)")

    q36 = (torch.randn((1, T36, HK, K), device=device) * 0.5).bfloat16()
    k36 = (torch.randn((1, T36, HK, K), device=device) * 0.5).bfloat16()
    v36 = (torch.randn((1, T36, HV, V), device=device) * 0.5).bfloat16()
    g36 = (-torch.rand((1, T36, HV), device=device) * 0.25 - 0.01).float()
    b36 = torch.sigmoid(torch.randn((1, T36, HV), device=device)).bfloat16()
    h36 = torch.zeros((1, HV, K, V), dtype=torch.float32, device=device)
    for pdl in (False, True):
        ms_gdn = _bench(
            lambda: gdn_prefill.gdn_varlen_chunk(
                q36, k36, v36, g36, b36, h36, cu36, (T36,), ckpt_entries=((0, 36352),), pdl=pdl
            ),
            warmup=2,
            iters=6,
        )
        print(f"  gdn_chunk 36864 tok (single-pass + ckpt, pdl={pdl}): {ms_gdn:.3f} ms/layer ({ms_gdn * 30:.1f} ms / 30 layers)")

    # Sub-kernel breakdown for gdn_varlen_chunk at 36,864 tok
    total_chunks = T36 // 64
    chunk_off_t = torch.tensor([0, total_chunks], dtype=torch.int64, device=device)
    chunk_seq_t = torch.zeros((total_chunks,), dtype=torch.int32, device=device)
    chunk_loc_t = torch.arange(total_chunks, dtype=torch.int32, device=device)
    ckpt_chunk_t = torch.tensor([36352 // 64], dtype=torch.int32, device=device)
    ckpt_map_t = torch.tensor([0], dtype=torch.int32, device=device)
    g_cum = torch.empty((1, T36, HV), dtype=torch.float32, device=device)
    w_buf = torch.empty((1, T36, HV, K), dtype=torch.bfloat16, device=device)
    u_buf = torch.empty((1, T36, HV, V), dtype=torch.bfloat16, device=device)
    h_buf = torch.empty((total_chunks, HV, K, V), dtype=torch.bfloat16, device=device)
    v_new = torch.empty((1, T36, HV, V), dtype=torch.bfloat16, device=device)
    ht_buf = torch.empty((1, HV, K, V), dtype=torch.float32, device=device)
    ck_buf = torch.empty((1, HV, K, V), dtype=torch.float32, device=device)
    o_buf = torch.empty_like(v36)
    a_buf = torch.empty((total_chunks, HV, 64, 64), dtype=torch.float32, device=device)
    a_inv = torch.empty((total_chunks, HV, 64, 64), dtype=torch.bfloat16, device=device)
    ms_kkt = _bench(
        lambda: gdn_prefill._gdn_chunk_kkt_kernel[(total_chunks, HV)](
            k36, g36, b36, cu36, chunk_seq_t, chunk_loc_t, g_cum, a_buf,
            k36.stride(1), g36.stride(1), b36.stride(1),
            HK=HK, HV=HV, K=K, BT=64, USE_PDL=False, num_warps=4,
        ),
        warmup=2, iters=6,
    )
    ms_tril = _bench(
        lambda: gdn_prefill._gdn_chunk_solve_tril_kernel[(total_chunks, HV)](
            a_buf, a_inv, HV=HV, BT=64, USE_PDL=False, num_warps=4,
        ),
        warmup=2, iters=6,
    )
    ms_wu = _bench(
        lambda: gdn_prefill._gdn_chunk_wu_kernel[(total_chunks, HV)](
            a_inv, k36, v36, g_cum, b36, cu36, chunk_seq_t, chunk_loc_t, w_buf, u_buf,
            k36.stride(1), v36.stride(1), b36.stride(1),
            HK=HK, HV=HV, K=K, V=V, BT=64, USE_PDL=False, num_warps=4,
        ),
        warmup=2, iters=6,
    )
    ms_h = _bench(
        lambda: gdn_prefill._gdn_chunk_fwd_h_ckpt_kernel[(V // 32, HV)](
            k36, w_buf, u_buf, g_cum, h36, h_buf, v_new, ht_buf, cu36, chunk_off_t,
            ckpt_chunk_t, ckpt_map_t, ck_buf, k36.stride(1),
            HK=HK, HV=HV, K=K, V=V, BT=64, BV=32, HAS_CKPT=True, USE_PDL=False, num_warps=4,
        ),
        warmup=2, iters=6,
    )
    ms_o = _bench(
        lambda: gdn_prefill._gdn_chunk_fwd_o_kernel[(1, total_chunks, HV)](
            q36, k36, v_new, h_buf, g_cum, o_buf, cu36, chunk_seq_t, chunk_loc_t,
            q36.stride(1), k36.stride(1), o_buf.stride(1), K**-0.5,
            HK=HK, HV=HV, K=K, V=V, BT=64, BV=128, USE_PDL=False, num_warps=8,
        ),
        warmup=2, iters=6,
    )
    print(
        f"  gdn_chunk 36864 breakdown: kkt={ms_kkt:.3f} ms, solve_tril={ms_tril:.3f} ms, wu={ms_wu:.3f} ms, "
        f"fwd_h={ms_h:.3f} ms, fwd_o={ms_o:.3f} ms (sum={ms_kkt+ms_tril+ms_wu+ms_h+ms_o:.3f} ms)"
    )


if __name__ == "__main__":
    test_qsa_prefill()
    test_gdn_prefill()
    print("\nALL CHECKS PASSED")
