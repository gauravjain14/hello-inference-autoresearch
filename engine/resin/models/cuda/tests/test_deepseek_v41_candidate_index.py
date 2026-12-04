"""Exact candidate scoring of the CED consumer indexer (candidate_index.py, ARC_INDEXER_CANDIDATE_SCORING) on CPU.

The reference is the full path itself: vllm_indexer.decode_select / prefill_select with the source's candidates.
DeepGEMM is replaced by `_FakeDeepGEMM`, which has the one property the candidate path assumes of the real kernels
(checked bitwise on H200 by test_candidate_scoring_gpu): each (row, key) logit is a fixed function of the row's q
and weights and the key's FP8 bytes and scale, wherever the key sits. Its dot products of FP8 values are exact in
fp64 and its head sum runs in one order. Columns past a row's keys come back NaN (DeepGEMM leaves them unwritten).
The Triton kernels (candidate gather, vLLM's candidate mask) run in the interpreter: TRITON_INTERPRET=1.

Every comparison asserts identical int32 outputs (ascending indices, -1 tail, so equal tensors are equal sets) and
records the top-k overlap with the full path per path and context, the gate's metric (1.0 when exact)."""

from __future__ import annotations

import json
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1",
                                reason="CPU tests of Triton kernels: run with TRITON_INTERPRET=1")

HEADS, TOPK, CANDIDATES, BLOCK = 32, 512, 2048, 8
KEY_CHUNK = 1 << 16


def _record(name, **metrics):
    row = {"test": name, **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def _overlap(got, ref):
    """Share of the full path's selected keys that the candidate path also selected."""
    shared = total = 0
    for a, b in zip(got.tolist(), ref.tolist()):
        b = {x for x in b if x >= 0}
        shared += len(b & {x for x in a if x >= 0})
        total += len(b)
    return shared / max(total, 1)


def _pool_bytes(pool):
    """[blocks, 64, 128] uint8 FP8 values and [blocks, 64] fp32 scales of a 64-key FP8 index block pool."""
    flat = pool.reshape(pool.shape[0], -1)
    values = flat[:, :8192].reshape(-1, 64, 128)
    scales = flat[:, 8192:].reshape(-1, 64, 4).contiguous().view(torch.float32)[..., 0]
    return values, scales


def _logits(q, w, values, scales):
    """sum_h w[h] * relu(q[h] . k) * scale per key -> fp32: FP8 dot products are exact in fp64 (multiples of 2^-18
    below 2^25), power-of-two scales are exact, the heads are summed in one order."""
    s = torch.relu(q.double() @ values.double().T) * scales.double()[None, :]
    out = torch.zeros(s.shape[1], dtype=torch.float64)
    for h in range(s.shape[0]):
        out += w[h].double() * s[h]
    return out.float()


class _FakeDeepGEMM:
    """vllm_indexer's two sm_90 DeepGEMM logits calls, with the reference arithmetic of `_logits`."""

    def __init__(self):
        self.keys_scored = 0
        self.contiguous_calls = 0

    @staticmethod
    def get_num_sms():
        return 132

    @staticmethod
    def get_paged_mqa_logits_metadata(lengths, block, sms):
        assert block == 64
        return lengths.clone()

    def fp8_fp4_paged_mqa_logits(self, q, pool, weights, lengths, table, schedule, width):
        assert torch.equal(schedule, lengths), "the schedule must come from the lengths of this call"
        q8, (values, scales) = q[0][:, 0].float(), _pool_bytes(pool)
        out = torch.full((q8.shape[0], width), float("nan"))
        for r in range(q8.shape[0]):
            n = int(lengths[r, 0])
            assert n <= width
            self.keys_scored += n
            for c0 in range(0, n, KEY_CHUNK):
                t = torch.arange(c0, min(n, c0 + KEY_CHUNK))
                b, i = table[r, t // 64].long(), t % 64
                assert bool((b >= 0).all())
                out[r, t] = _logits(q8[r], weights[r], values[b, i].view(torch.float8_e4m3fn).float(), scales[b, i])
        return out

    def fp8_fp4_mqa_logits(self, q, kv, weights, starts, ends, width):
        (q8, _), (k, k_scale) = q, kv
        self.contiguous_calls += 1
        out = torch.full((q8.shape[0], width), float("nan"))
        for r in range(q8.shape[0]):
            s, e = int(starts[r]), int(ends[r])
            assert 0 <= e - s <= width
            self.keys_scored += e - s
            for c0 in range(s, e, KEY_CHUNK):
                c1 = min(e, c0 + KEY_CHUNK)
                out[r, c0 - s:c1 - s] = _logits(q8[r].float(), weights[r], k[c0:c1].float(), k_scale[c0:c1])
        return out


def _cache(request_keys, rows_per_request, gen, distinct=0):
    """A 64-key FP8 index block pool holding each request's keys in randomly placed blocks (plus spare blocks), and
    every row's 64-key block table (a request's rows share it). distinct > 0 draws every key from `distinct` value
    rows with scale 1, so logits repeat exactly (ties)."""
    request_blocks = [-(-n // 64) for n in request_keys]
    total = sum(request_blocks) + 3
    pool = torch.empty(total, 64, 1, 132, dtype=torch.uint8)
    flat = pool.view(total, -1)
    if distinct:
        base = (torch.randn(distinct, 128, generator=gen) * 2).to(torch.float8_e4m3fn).view(torch.uint8)
        flat[:, :8192] = base[torch.randint(0, distinct, (total * 64,), generator=gen)].reshape(total, 8192)
        scales = torch.ones(total, 64)
    else:
        for b0 in range(0, total, 1024):
            b1 = min(total, b0 + 1024)
            flat[b0:b1, :8192] = (torch.randn(b1 - b0, 8192, generator=gen) * 2).to(torch.float8_e4m3fn).view(
                torch.uint8)
        scales = torch.exp2(torch.randint(-6, 2, (total, 64), generator=gen).float())
    flat[:, 8192:] = scales.view(torch.uint8).reshape(total, 256)
    order = torch.randperm(total, generator=gen)
    width, at, tables = max(request_blocks + [1]), 0, []
    for blocks, rows in zip(request_blocks, rows_per_request):
        row = torch.full((width,), -1, dtype=torch.int32)
        row[:blocks] = order[at:at + blocks].int()
        at += blocks
        tables += [row] * rows
    return pool, torch.stack(tables)


def _candidates(lengths, gen):
    """The candidate source's output format: per row min(2048, blocks) distinct visible 8-key blocks including the
    newest (the source pins it), in a random order, -1 padded."""
    rows = []
    for n in lengths.tolist():
        out = torch.full((CANDIDATES,), -1, dtype=torch.int32)
        blocks = -(-n // BLOCK)
        if blocks:
            chosen = torch.cat([torch.randperm(blocks - 1, generator=gen)[:CANDIDATES - 1], torch.tensor([blocks - 1])])
            out[:len(chosen)] = chosen[torch.randperm(len(chosen), generator=gen)].int()
        rows.append(out)
    return torch.stack(rows)


def _queries(rows, gen):
    q = (torch.randn(rows, HEADS, 128, generator=gen) * 2).to(torch.float8_e4m3fn)
    return q, torch.randn(rows, HEADS, generator=gen) * 0.1


def _contiguous_keys(pool, table_row, keys):
    """vllm_indexer.gather_fp8_index's layout for one request, read with torch: [keys, 128] FP8 and [keys] fp32."""
    values, scales = _pool_bytes(pool)
    t = torch.arange(keys)
    b, i = table_row[t // 64].long(), t % 64
    return values[b, i].view(torch.float8_e4m3fn), scales[b, i].contiguous()


def _tie_broken_topk(scores, k, end):
    """A correct top-k whose choice among equal values follows a hash of the absolute column (a GPU top-k's choice
    may depend on where a column sits): the candidate path must not rely on any tie rule."""
    columns = torch.arange(scores.shape[-1])
    end = end.reshape(-1, 1).long()
    masked = scores.float().masked_fill(columns[None, :] >= end, float("-inf"))
    perm = torch.argsort((columns * 2654435761) % 4294967291)
    order = torch.sort(masked[:, perm], dim=-1, descending=True, stable=True).indices
    picked = perm[order[:, :min(k, scores.shape[-1])]]
    picked = torch.where(picked < end, picked, torch.iinfo(torch.int32).max).sort(-1).values
    return torch.where(picked == torch.iinfo(torch.int32).max, -1, picked).int()


@pytest.fixture
def fake(monkeypatch):
    deep_gemm = _FakeDeepGEMM()
    monkeypatch.setitem(sys.modules, "deep_gemm", deep_gemm)
    return deep_gemm


@pytest.fixture
def unsettled(monkeypatch):
    """Counts the rows candidate_index sends to the full path."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C

    counts, real = [], C.unsettled_rows

    def spy(*args):
        rows = real(*args)
        counts.append(int(rows.sum()))
        return rows

    monkeypatch.setattr(C, "unsettled_rows", spy)
    return counts


def _decode_inputs(request_keys, per_request, gen, **cache_args):
    """Verify rows (per_request per request, the last row sees all the request's keys) and one padded graph row
    (no keys, no candidates)."""
    pool, table = _cache(request_keys, [per_request] * len(request_keys), gen, **cache_args)
    table = torch.cat([table, torch.full((1, table.shape[1]), -1, dtype=torch.int32)])
    lengths = [max(n - per_request + 1 + j, 0) for n in request_keys for j in range(per_request)] + [0]
    lengths = torch.tensor(lengths, dtype=torch.int32)
    q, w = _queries(len(lengths), gen)
    width = max(-(-int(lengths.max()) // 1024) * 1024, TOPK)
    return pool, table, lengths, _candidates(lengths, gen), q, w, width


def _full_decode(fake, pool, table, lengths, candidates, q, w, width):
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    schedule = fake.get_paged_mqa_logits_metadata(lengths[:, None], 64, 132)
    return V.decode_select(q, w, pool, table, lengths, schedule, width, TOPK, candidates=candidates, block_size=BLOCK)


DECODE_CASES = {  # request keys (C1: keys = tokens), verify rows per request
    "1k": ((1000, 300), 3),
    "32k": ((32771, 20000), 3),
    "128k": ((131067,), 4),
    "700k": ((700001,), 2),
}


@pytest.mark.parametrize("case", list(DECODE_CASES))
def test_candidate_decode_selects_the_full_path_set(case, fake, unsettled):
    """Decode/verify rows at 1k, 32k, 128k and 700k keys (chunk ends off the 8- and 64-key grid, rows below 512 keys,
    a padded row): the candidate path returns the full path's int32 output, settles every row itself (no fallback on
    distinct values) and scores at most 2048 * 8 keys per row. A second consumer reuses the per-forward plan."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C

    gen = torch.Generator().manual_seed(1000 + list(DECODE_CASES).index(case))
    pool, table, lengths, candidates, q, w, width = _decode_inputs(*DECODE_CASES[case], gen)
    ref = _full_decode(fake, pool, table, lengths, candidates, q, w, width)
    full_keys, fake.keys_scored = fake.keys_scored, 0
    runtime = {}
    got = C.decode_select(q, w, pool, table, lengths, width, TOPK, candidates, BLOCK, runtime)
    again = C.decode_select(q, w, pool, table, lengths, width, TOPK, candidates, BLOCK, runtime)
    plans = [key for key in runtime["index_metadata"] if key[0] == "candidate_plan"]
    _record("candidate_index_decode", context=case, rows=len(lengths), topk_overlap=_overlap(got, ref),
            identical=bool(torch.equal(got, ref)), fallback_rows=unsettled, full_keys_scored=full_keys,
            candidate_keys_scored=fake.keys_scored // 2)
    assert torch.equal(got, ref) and torch.equal(again, ref)
    assert len(plans) == 1 and unsettled == [0, 0]
    assert fake.keys_scored <= 2 * len(lengths) * CANDIDATES * BLOCK


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capturing"])
@pytest.mark.parametrize("case", ["32k", "128k", "700k"])
def test_candidate_prefill_selects_the_full_path_set(case, capturing, fake, unsettled, monkeypatch):
    """A prefill chunk of one request (consecutive rows ending at the request's last key), in row groups forced by a
    small budget: the candidate path returns the full path's int32 output. Eagerly it scores only the compact keys
    (one logits call per group, no fallback call); under stream capture every full-path row chunk also runs the
    empty fallback."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    keys, rows, group = {"32k": (32771, 96, 40), "128k": (131072, 24, 10), "700k": (700001, 3, 2)}[case]
    gen = torch.Generator().manual_seed(2000 + keys)
    pool, table = _cache((keys,), [rows], gen)
    lengths = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32)
    k, k_scale = _contiguous_keys(pool, table[0], keys)
    starts = torch.zeros(rows, dtype=torch.int32)
    candidates = _candidates(lengths, gen)
    q, w = _queries(rows, gen)
    ref = V.prefill_select(q, w, k, k_scale, starts, lengths, keys, TOPK, candidates=candidates, block_size=BLOCK)
    budget = group * CANDIDATES * BLOCK * 136
    fake.contiguous_calls = 0
    got = C.prefill_select(q, w, k, k_scale, starts, lengths, keys, TOPK, candidates, BLOCK, pool, table,
                           budget_bytes=budget)
    groups, chunks = -(-rows // group), -(-rows // max(1, budget // 4 // keys))
    _record("candidate_index_prefill", context=case, capturing=capturing, rows=rows, groups=groups,
            fallback_chunks=chunks, topk_overlap=_overlap(got, ref), identical=bool(torch.equal(got, ref)),
            fallback_rows=unsettled)
    assert torch.equal(got, ref)
    assert unsettled == [0] * groups and fake.contiguous_calls == groups + (chunks if capturing else 0)


def test_candidate_source_selection_drives_the_same_set(fake, unsettled):
    """Candidates from the source path itself (vllm_indexer.select_candidate_blocks on a source layer's logits) at
    32k: same output as the full path."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    gen = torch.Generator().manual_seed(3)
    pool, table, lengths, _, q, w, width = _decode_inputs((32768 + 5, 17000), 3, gen)
    q_source, w_source = _queries(len(lengths), gen)
    candidates = torch.empty(len(lengths), CANDIDATES, dtype=torch.int32)
    schedule = fake.get_paged_mqa_logits_metadata(lengths[:, None], 64, 132)
    V.decode_select(q_source, w_source, pool, table, lengths, schedule, width, TOPK, candidate_out=candidates)
    ref = _full_decode(fake, pool, table, lengths, candidates, q, w, width)
    got = C.decode_select(q, w, pool, table, lengths, width, TOPK, candidates, BLOCK, {})
    _record("candidate_index_source_candidates", context="32k", topk_overlap=_overlap(got, ref),
            fallback_rows=unsettled)
    assert torch.equal(got, ref) and unsettled == [0]


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("tie_check", [True, False], ids=["checked", "negative_control_unchecked"])
def test_candidate_boundary_ties_take_the_full_path(mode, tie_check, fake, monkeypatch):
    """Keys drawn from 12 distinct rows, so exact ties straddle the 512th value in every row, under a top-k whose
    choice among ties depends on the absolute column. The boundary check sends those rows to the full path and the
    outputs match. Negative control: without the check the candidate path's tie choice differs, and the comparison
    must catch it."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import hopper
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    monkeypatch.setattr(hopper, "topk_indices", _tie_broken_topk)
    counts, real = [], C.unsettled_rows

    def check(logits, chosen, plan, lengths, topk):
        rows = real(logits, chosen, plan, lengths, topk) if tie_check else plan.irregular.clone()
        counts.append(int(rows.sum()))
        return rows

    monkeypatch.setattr(C, "unsettled_rows", check)
    gen = torch.Generator().manual_seed(4)
    if mode == "decode":
        pool, table, lengths, candidates, q, w, width = _decode_inputs((40000, 9001), 3, gen, distinct=12)
        ref = _full_decode(fake, pool, table, lengths, candidates, q, w, width)
        got = C.decode_select(q, w, pool, table, lengths, width, TOPK, candidates, BLOCK, {})
        expected = int((lengths > TOPK).sum())
    else:
        keys, rows = 40000, 16
        pool, table = _cache((keys,), [rows], gen, distinct=12)
        lengths = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32)
        k, k_scale = _contiguous_keys(pool, table[0], keys)
        starts = torch.zeros(rows, dtype=torch.int32)
        candidates = _candidates(lengths, gen)
        q, w = _queries(rows, gen)
        ref = V.prefill_select(q, w, k, k_scale, starts, lengths, keys, TOPK, candidates=candidates, block_size=BLOCK)
        got = C.prefill_select(q, w, k, k_scale, starts, lengths, keys, TOPK, candidates, BLOCK, pool, table)
        expected = rows
    _record("candidate_index_ties", mode=mode, tie_check=tie_check, topk_overlap=_overlap(got, ref),
            identical=bool(torch.equal(got, ref)), fallback_rows=counts)
    if tie_check:
        assert torch.equal(got, ref) and counts == [expected]
    else:
        assert not torch.equal(got, ref)


def test_candidate_irregular_rows_take_the_full_path(fake, unsettled, monkeypatch):
    """Rows the compact values cannot settle alone, one request each: a duplicate candidate block, a candidate block
    past the row's end, a NaN key among the candidates, and 40 candidate blocks (320 keys < 512) in a row that sees
    30,000 keys (the full path then picks -inf columns by its tie rule; here a column-hash rule). A fifth, regular
    row stays on the candidate path. Each output equals the full path's."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import hopper

    monkeypatch.setattr(hopper, "topk_indices", _tie_broken_topk)
    gen = torch.Generator().manual_seed(5)
    pool, table = _cache((30000,) * 5, [1] * 5, gen)
    lengths = torch.full((5,), 30000, dtype=torch.int32)
    candidates = _candidates(lengths, gen)
    candidates[0, 1] = candidates[0, 0]  # duplicate
    candidates[1, 7] = 30000 // BLOCK + 2  # past the end
    nan_key = int(candidates[2, 3]) * BLOCK + 1  # a NaN scale on one key of a candidate block of row 2
    block, slot = int(table[2, nan_key // 64]), nan_key % 64
    pool.view(pool.shape[0], -1)[block, 8192 + 4 * slot:8192 + 4 * slot + 4] = 255
    candidates[3, 40:] = -1  # few candidates
    q, w = _queries(5, gen)
    ref = _full_decode(fake, pool, table, lengths, candidates, q, w, 30720)
    got = C.decode_select(q, w, pool, table, lengths, 30720, TOPK, candidates, BLOCK, {})
    plan = C.order_candidates(candidates, lengths, BLOCK)
    _record("candidate_index_irregular", topk_overlap=_overlap(got, ref), identical=bool(torch.equal(got, ref)),
            fallback_rows=unsettled)
    assert plan.irregular.tolist() == [True, True, False, False, False]
    assert unsettled == [4] and torch.equal(got, ref)


def test_candidate_negative_control_wrong_keys(fake, monkeypatch):
    """Planted bug: the plan scores each candidate block's right-hand neighbour. The comparison must catch it."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C

    gen = torch.Generator().manual_seed(6)
    pool, table, lengths, candidates, q, w, width = _decode_inputs((50000,), 2, gen)
    ref = _full_decode(fake, pool, table, lengths, candidates, q, w, width)
    real = C.order_candidates

    def shifted(candidates, lengths, block_size):
        plan = real(candidates, lengths, block_size)
        newest = (lengths.long()[:, None] - 1).clamp_min(0) // block_size
        return plan._replace(ordered=torch.where(plan.ordered >= 0, (plan.ordered + 1).minimum(newest), -1))

    monkeypatch.setattr(C, "order_candidates", shifted)
    got = C.decode_select(q, w, pool, table, lengths, width, TOPK, candidates, BLOCK, {})
    assert not torch.equal(got, ref)


@pytest.mark.parametrize("paged", [True, False], ids=["paged", "contiguous"])
def test_candidate_gather_copies_exactly_the_kept_keys(paged):
    """The compact keys are exactly the columns vLLM's apply_candidate_mask keeps, in ascending order, with their FP8
    bytes and fp32 scales copied from randomly placed blocks; lengths on and off the 8- and 64-key grid, and 0."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    gen = torch.Generator().manual_seed(7)
    lengths = torch.tensor([8, 9, 63, 64, 65, 16384, 20003, 0], dtype=torch.int32)
    pool, table = _cache(lengths.tolist(), [1] * len(lengths), gen)
    candidates = _candidates(lengths, gen)
    plan = C.order_candidates(candidates, lengths, BLOCK)
    width = 20480
    kept = torch.zeros(len(lengths), width)
    V.apply_candidate_mask(kept, None, lengths, candidates, BLOCK)
    values, scales = _pool_bytes(pool)
    if paged:
        compact, compact_table = C.gather_paged(pool, table, plan, lengths)
        compact_values, compact_scales = _pool_bytes(compact)
    else:
        k, k_scale = C.gather_contiguous(pool, table, plan, lengths)
    for r in range(len(lengths)):
        expected = torch.nonzero(torch.isfinite(kept[r])).flatten()
        n = int(plan.keys[r])
        slot = torch.arange(n)
        assert n == len(expected)
        assert torch.equal(C.restore_indices(slot[None].int(), plan._replace(ordered=plan.ordered[r:r + 1]),
                                             BLOCK)[0].long(), expected)
        b, i = table[r, expected // 64].long(), expected % 64
        if paged:
            cb, ci = compact_table[r, slot // 64].long(), slot % 64
            got_values, got_scales = compact_values[cb, ci], compact_scales[cb, ci]
        else:
            got_values = k.view(torch.uint8)[r * plan.width + slot]
            got_scales = k_scale[r * plan.width + slot]
        assert torch.equal(got_values, values[b, i])
        assert torch.equal(got_scales.view(torch.int32), scales[b, i].contiguous().view(torch.int32))


def test_candidate_gather_reads_the_engine_page_table():
    """The gather reads the engine page table (128 keys per page, blocks page * per_page + h, as cache.index_blocks
    lays them out) to the same bytes as the 64-key block table vllm_indexer.fp8_block_table builds from it."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    gen = torch.Generator().manual_seed(9)
    per_page, lengths = 3, torch.tensor([20003, 129, 64, 0], dtype=torch.int32)
    pages = -(-int(lengths.max()) // 128)
    pool, _ = _cache((pages * per_page * 64,), [1], gen)
    page_table = torch.stack([torch.randperm(pages, generator=gen).int() for _ in lengths])
    table = V.fp8_block_table(page_table, 1, per_page)
    plan = C.order_candidates(_candidates(lengths, gen), lengths, BLOCK)
    for gather in (C.gather_paged, C.gather_contiguous):
        by_blocks = gather(pool, table, plan, lengths)
        by_pages = gather(pool, page_table, plan, lengths, tokens_per_page=128, blocks_per_page=per_page)
        for a, b in zip(by_blocks, by_pages):
            if a.dtype == torch.int32:  # the compact block table
                assert torch.equal(a, b)
                continue
            for r, n in enumerate(plan.keys.tolist()):  # written slots only
                if gather is C.gather_paged:
                    rows_a, rows_b = _pool_bytes(a), _pool_bytes(b)
                    t = torch.arange(n)
                    blk = r * (plan.width // 64) + t // 64
                    assert torch.equal(rows_a[0][blk, t % 64], rows_b[0][blk, t % 64])
                    assert torch.equal(rows_a[1][blk, t % 64].view(torch.int32),
                                       rows_b[1][blk, t % 64].view(torch.int32))
                else:
                    sl = slice(r * plan.width, r * plan.width + n)
                    assert torch.equal(a[sl].view(torch.uint8), b[sl].view(torch.uint8))
    with pytest.raises(ValueError):
        C.gather_paged(pool, page_table, plan, lengths, tokens_per_page=128, blocks_per_page=1)


def test_candidate_mask_skip_empty_rows_leaves_only_empty_rows_unwritten():
    """apply_candidate_mask(skip_empty_rows=True), the fallback's mask: rows with a visible column are masked exactly
    as without the flag; rows of length 0 keep their logits (the top-k reads none of them)."""
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    gen = torch.Generator().manual_seed(10)
    lengths = torch.tensor([3000, 0, 17, 0, 2048], dtype=torch.int32)
    candidates = _candidates(lengths, gen)
    logits = torch.randn(len(lengths), 3072, generator=gen)
    plain, skipped = logits.clone(), logits.clone()
    V.apply_candidate_mask(plain, None, lengths, candidates, BLOCK)
    V.apply_candidate_mask(skipped, None, lengths, candidates, BLOCK, skip_empty_rows=True)
    empty = lengths == 0
    assert torch.equal(skipped[~empty], plain[~empty]) and torch.equal(skipped[empty], logits[empty])
    assert bool(torch.isinf(plain[empty]).all())


@pytest.mark.parametrize("width", [3072, 3000, 1024])
def test_candidate_mask_to_length_matches_below_each_rows_end(width):
    """RESIN_M_MASK_TO_LENGTH: apply_candidate_mask_to_length gives every column below a row's end (the columns the
    top-k reads) exactly the full-width mask's value, and writes nothing at or past the end. Rows: long, empty,
    short, exactly a block, past the width (the edge slot), and candidates clamped past the width."""
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    gen = torch.Generator().manual_seed(11)
    lengths = torch.tensor([min(3000, width), 0, 17, 8, width, width - 1, 1], dtype=torch.int32)
    candidates = _candidates(lengths, gen)
    candidates[4, :3] = width // BLOCK + 5  # clamped onto the edge slot
    logits = torch.randn(len(lengths), width, generator=gen)
    full, bounded = logits.clone(), logits.clone()
    V.apply_candidate_mask(full, None, lengths, candidates, BLOCK)
    V.apply_candidate_mask_to_length(bounded, None, lengths, candidates, BLOCK)
    cols = torch.arange(width)
    below = cols[None, :] < lengths[:, None].long()
    assert torch.equal(bounded[below], full[below])
    assert torch.equal(bounded[~below], logits[~below])
    assert bool(torch.isinf(full[below]).any())  # the mask did mask something


def test_candidate_probe_records_overlap_per_layer_and_context(fake, monkeypatch):
    """With ARC_DISCRETE_PROBE=1 (eager) a consumer call also runs the full path and adds, under
    candidate_L<layer>_<decode|prefill>_le<context>k, the rows whose set is identical and the full path's keys the
    candidate path shared: the top-k overlap the gate tracks per layer and context length."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import hopper

    monkeypatch.setenv("ARC_DISCRETE_PROBE", "1")
    monkeypatch.setattr(hopper, "PROBE_STATS", {})
    gen = torch.Generator().manual_seed(8)
    pool, table, lengths, candidates, q, w, width = _decode_inputs((40000,), 3, gen)
    C.decode_select(q, w, pool, table, lengths, width, TOPK, candidates, BLOCK, {}, layer=24)
    keys = 40000
    k, k_scale = _contiguous_keys(pool, table[0], keys)
    rows = torch.arange(keys - 7, keys + 1, dtype=torch.int32)
    C.prefill_select(q[:1].expand(8, -1, -1).contiguous(), w[:1].expand(8, -1).contiguous(), k, k_scale,
                     torch.zeros(8, dtype=torch.int32), rows, keys, TOPK, _candidates(rows, gen), BLOCK, pool,
                     table[:1].expand(8, -1).contiguous(), layer=28)
    stats = dict(hopper.PROBE_STATS)
    _record("candidate_index_probe", stats=stats)
    assert set(stats) == {"candidate_L24_decode_le64k", "candidate_L28_prefill_le64k"}
    for entry, rows_seen in zip(stats.values(), (len(lengths), 8)):
        assert entry["rows"] == entry["rows_identical"] == rows_seen and entry["shared"] == entry["keys"] > 0


@pytest.mark.parametrize("prefill", [False, True], ids=["decode", "prefill"])
@pytest.mark.parametrize("enabled,min_keys,expected", [("0", 0, "full"), ("1", 0, "candidate"),
                                                       ("1", 4000, "full")], ids=["off", "on", "below_minimum"])
def test_consumer_calls_follow_the_setting(prefill, enabled, min_keys, expected, fake, monkeypatch):
    """vllm_paged_index sends a CED consumer (layer 6) to candidate_index only with ARC_INDEXER_CANDIDATE_SCORING=1
    and a key capacity above ARC_INDEXER_CANDIDATE_MIN_KEYS (4,000 keys here); the candidate source (layer 5) always
    takes the full path."""
    from types import ModuleType, SimpleNamespace

    from resin_models_cuda.deepseek_v41 import candidate_index as C
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    monkeypatch.setattr(C, "_agreed", None)
    monkeypatch.setenv(C.ENV, enabled)
    monkeypatch.setenv(C.MIN_KEYS_ENV, str(min_keys))
    attention = ModuleType("resin_models_cuda.deepseek_v41.attention")
    attention._cos_sin = lambda freqs: freqs
    monkeypatch.setitem(sys.modules, attention.__name__, attention)
    rows, ctx, calls = 4, 4000, []

    def route(name):
        def select(*args, **kwargs):
            calls.append(name)
            return torch.zeros(rows, TOPK, dtype=torch.int32)

        return select

    for module, path in ((C, "candidate"), (V, "full")):
        monkeypatch.setattr(module, "decode_select", route(path))
        monkeypatch.setattr(module, "prefill_select", route(path))
    monkeypatch.setattr(V, "quantize_index_q", lambda *args: (torch.zeros(rows, HEADS, 128).to(torch.float8_e4m3fn),
                                                              torch.zeros(rows, HEADS)))
    monkeypatch.setattr(V, "gather_fp8_index", lambda *args: (None, None))
    metadata = SimpleNamespace(positions=torch.zeros(1, rows, dtype=torch.int32),
                               klen={1: torch.full((rows,), ctx, dtype=torch.int32)},
                               block_tables=torch.zeros(rows, 40, dtype=torch.int32))
    cache = SimpleNamespace(index_blocks=lambda layer: (None, 2), geometry=SimpleNamespace(index_blocks_per_page=2))
    runtime = {"metadata": metadata}
    for layer in (5, 6):
        indexer = SimpleNamespace(layer=layer, ratio=1, owns_k=False, head_dim=128, rope_dim=64, n_heads=HEADS,
                                  local_heads=HEADS, topk=TOPK, max_kv_len=1 << 20, candidate_source=5,
                                  candidate_topk=CANDIDATES, block_size=BLOCK, weights_proj=lambda h: h)
        V.vllm_paged_index(indexer, torch.zeros(rows, HEADS), torch.zeros(rows, HEADS * 128), None,
                           metadata.positions, ctx, cache, None, runtime, prefill=prefill)
    assert calls == ["full", expected]


def test_candidate_setting_defaults_off_and_reads_the_agreement(monkeypatch):
    """ARC_INDEXER_CANDIDATE_SCORING is off unless "1"; the minimum key capacity only picks the path; invalid values
    raise; the runner's agreed values override this process's environment."""
    from resin_models_cuda.deepseek_v41 import candidate_index as C

    monkeypatch.setattr(C, "_agreed", None)
    for raw, expected in ((None, 0), ("0", 0), ("1", 1), ("on", -1), ("2", -1)):
        if raw is None:
            monkeypatch.delenv(C.ENV, raising=False)
        else:
            monkeypatch.setenv(C.ENV, raw)
        assert C.local_setting() == expected
    for raw, expected in ((None, C.DEFAULT_MIN_KEYS), ("0", 0), ("4096", 4096), ("-1", -1), ("lots", -1),
                          (str((1 << 62) - 1), (1 << 62) - 1), (str(1 << 62), -1), (str(1 << 70), -1)):
        if raw is None:
            monkeypatch.delenv(C.MIN_KEYS_ENV, raising=False)
        else:
            monkeypatch.setenv(C.MIN_KEYS_ENV, raw)
        assert C.local_min_keys() == expected
    monkeypatch.delenv(C.ENV, raising=False)
    monkeypatch.delenv(C.MIN_KEYS_ENV, raising=False)
    assert not C.applies(1 << 20)
    monkeypatch.setenv(C.ENV, "1")
    monkeypatch.setenv(C.MIN_KEYS_ENV, "100")
    assert C.applies(101) and not C.applies(100)
    monkeypatch.setenv(C.ENV, "maybe")
    with pytest.raises(ValueError):
        C.applies(101)
    C.set_agreed(True, 100)
    assert C.applies(101)
    C.set_agreed(False, 100)
    assert not C.applies(1 << 20)
