"""vLLM v0.33.0's Hopper DeepSeek-V4.1 indexer, timed per op in two images on identical inputs.

  vllm_bench(names, reps)     vLLM's own image: its ops (sparse_attn_indexer's sm_90 path, called op by op)
  engine_bench(names, reps)   engine image: the port (resin_models_cuda.deepseek_v41.vllm_indexer) and the FP4
                              stand-in (standins_k2.k2_standin_bf16)

Inputs are the kar K2 task's (kar/tasks/K2_indexer/inputs.py: K2's request structure, ragged contexts, scattered
pages, CED candidates), plus prefill chunks at more contexts (`SHAPES`). The stand-in runs on K2's FP4 index pages as
they are. For the FP8 recipe the same keys are dequantized from those pages and re-quantized as vLLM's K store does
(one power-of-two fp32 scale per key) into 64-key blocks [64 x 128 B][64 x 4 B], packed contiguously, so vLLM and the
port read byte-identical caches through the same 64-key block tables.

One timed call = one index layer: index-Q RoPE + FP8 quant + weight fold, (prefill: the K gather,) logits, candidate
selection or mask, top-512. Per-forward metadata shared by all layers of a ratio (vLLM's metadata builder: the
64-key block table and DeepGEMM's paged schedule) is prepared outside the timed call in both. vLLM sizes decode
logits [rows, max_model_len // ratio]; "vllm_served" uses the reference server's --max-model-len 1048576, "vllm_cap"
the port's capacity-sized width (the block table's span rounded up to 1024). Timing as kar's run_bench: one CUDA graph
per call (eager if capture fails), 512 MB L2 flush before each replay, median of reps.
"""
import os
import statistics
import sys

import torch

TASK_DIRS = ("/opt/lanek/tasks/K2_indexer", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tasks",
                                                          "K2_indexer"))
TOPK, CAND_BLOCK, CAND_TOPK = 512, 8, 2048
SERVED_MAX_MODEL_LEN = 1048576


def _s(name, **args):
    return {"name": name, "args": args}


SHAPES = [  # K2's scored shapes (kar/tasks/K2_indexer/shapes.py SCORED), then prefill chunks at more contexts
    _s("verify_b1_c2_64k", batch=1, next_n=6, ctx=65536, ratio=2),
    _s("verify_b8_c2_128k", batch=8, next_n=6, ctx=131072, ratio=2),
    _s("verify_b32_c2_32k", batch=32, next_n=6, ctx=32768, ratio=2),
    _s("verify_b64_c2_128k", batch=64, next_n=6, ctx=131072, ratio=2),
    _s("source_b8_c1_64k", batch=8, next_n=6, ctx=65536, ratio=1, mode="source"),
    _s("source_b64_c1_128k", batch=64, next_n=6, ctx=131072, ratio=1, mode="source"),
    _s("ced_b1_c1_64k", batch=1, next_n=6, ctx=65536, mode="ced"),
    _s("ced_b8_c1_128k", batch=8, next_n=6, ctx=131072, mode="ced"),
    _s("ced_b32_c1_32k", batch=32, next_n=6, ctx=32768, mode="ced"),
    _s("ced_b64_c1_128k", batch=64, next_n=6, ctx=131072, mode="ced"),
    _s("prefill_2048_c2_64k", batch=1, next_n=2048, ctx=65536, ratio=2),
    _s("prefill_2048_ced_64k", batch=1, next_n=2048, ctx=65536, mode="ced"),
    _s("prefill_2048_c2_8k", batch=1, next_n=2048, ctx=8192, ratio=2),
    _s("prefill_2048_c2_32k", batch=1, next_n=2048, ctx=32768, ratio=2),
    _s("prefill_2048_c2_114k", batch=1, next_n=2048, ctx=116736, ratio=2),
    _s("prefill_2048_ced_8k", batch=1, next_n=2048, ctx=8192, mode="ced"),
    _s("prefill_2048_ced_32k", batch=1, next_n=2048, ctx=32768, mode="ced"),
    _s("prefill_2048_ced_114k", batch=1, next_n=2048, ctx=116736, mode="ced"),
    _s("prefill_2048_source_64k", batch=1, next_n=2048, ctx=65536, ratio=1, mode="source"),
]
# Shapes whose selections both images return in full, to compare vLLM and the port on identical inputs.
PARITY = ("verify_b8_c2_128k", "source_b8_c1_64k", "ced_b8_c1_128k", "prefill_2048_c2_8k", "prefill_2048_ced_8k")


def _task():
    for path in TASK_DIRS:
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)
    import inputs

    return inputs


def fp8_blocks(cache4, table):
    """K2's FP4 pages -> the FP8 recipe's keys: per key, FP4 values (exact in BF16) -> FP8 e4m3 with one fp32 scale
    2^ceil(log2(max(amax, 1e-4) / 448)) (vLLM's K store arithmetic), in contiguous 64-key blocks. Returns the uint8
    pool [blocks, 64, 132], the 64-key block table [rows, pages * blocks_per_page] (-1 past a request's pages) and
    blocks per page."""
    from k2fmt import dequant_keys

    pages, tokens = cache4.shape[0], cache4.shape[1]
    per_page = tokens // 64
    dev = cache4.device
    pool = torch.full((pages * per_page, 64, 132), 255, dtype=torch.uint8, device=dev)
    flat = pool.view(pages * per_page, 64 * 132)
    used = table[table >= 0].unique().long()
    t = torch.arange(tokens, device=dev)
    for lo in range(0, len(used), 2048):
        page = used[lo:lo + 2048].repeat_interleave(tokens)
        slot = t.repeat(len(used[lo:lo + 2048]))
        keys = dequant_keys(cache4, page, slot, torch.float32)
        finite = torch.isfinite(keys).all(-1)  # slots K2 filled with 0xFF stay 0xFF
        keys, page, slot = keys[finite], page[finite], slot[finite]
        amax = keys.abs().amax(-1).clamp_min(1e-4)
        exponent = torch.ceil(torch.log2(amax * torch.tensor(1 / 448, device=dev)))
        codes = (keys * torch.exp2(-exponent)[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        scales = torch.exp2(exponent).float().contiguous().view(torch.uint8).view(-1, 4)
        block, row = (page * per_page + slot // 64)[:, None], (slot % 64)[:, None]
        flat[block, row * 128 + torch.arange(128, device=dev)] = codes
        flat[block, 64 * 128 + row * 4 + torch.arange(4, device=dev)] = scales
    halves = torch.arange(per_page, device=dev)
    blocks = table.long()[..., None] * per_page + halves
    block_table = torch.where(table.long()[..., None] >= 0, blocks, -1).flatten(-2).int().contiguous()
    return pool, block_table, per_page


class Case:
    """One shape's inputs in both recipes, built identically in either image."""

    def __init__(self, shape, seed=7):
        (self.q, self.positions, self.cos_sin, self.weights, self.cache4, self.table, self.lengths, self.next_n,
         _, cand) = _task().make(seed, **shape["args"])
        args = shape["args"]
        self.name, self.ratio = shape["name"], args.get("ratio", 1)
        self.mode = args.get("mode", "dense")
        self.prefill = self.next_n > 64
        self.rows = self.q.shape[0]
        self.requests = self.rows // self.next_n
        self.cand = cand if cand.shape[1] else None
        self.raw_weights = (self.weights.float() * 64).bfloat16()  # weights_proj output; the Q kernels apply 2^-6
        self.pool, self.block_table, self.per_page = fp8_blocks(self.cache4, self.table)
        self.lengths = self.lengths.int().contiguous()
        self.request_lengths = self.lengths.view(self.requests, self.next_n).amax(1).contiguous()
        self.keys = int(self.request_lengths.max())  # prefill: keys gathered per request
        self.capacity_width = max(-(-(self.table.shape[1] * self.cache4.shape[1]) // 1024) * 1024, TOPK)
        self.max_len = int(self.lengths.max())

    def checksum(self):
        return {"q": int(self.q.view(torch.int16).long().sum()), "pool": int(self.pool.long().sum()),
                "lengths": int(self.lengths.long().sum()),
                "cand": int(self.cand.long().sum()) if self.cand is not None else 0}


def time_fn(fn, reps, flush):
    """kar run_bench.time_fn: CUDA graph per call (eager when capture fails), L2 flush, median."""
    graph = None
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        run = graph.replay
    except Exception as e:  # noqa: BLE001
        graph = None
        print(f"  capture failed ({type(e).__name__}: {str(e)[:300]}); timing eager", flush=True)
        torch.cuda.synchronize()
        run = fn
    times = []
    for _ in range(reps):
        flush.add_(1)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        run()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1e3)
    return {"us_median": statistics.median(times), "us_min": min(times), "graph": graph is not None}


def _sorted_sets(indices):
    """Selections as sorted int32 rows (-1 last), for exact cross-image comparison."""
    big = torch.iinfo(torch.int32).max
    s = torch.where(indices >= 0, indices, big).sort(-1).values
    return torch.where(s == big, -1, s).int().cpu().tolist()


class _Call:
    """A timed closure that keeps its last outputs for the parity comparison."""

    def __init__(self, body):
        self.body, self.out, self.cand = body, None, None

    def __call__(self):
        self.out, self.cand = self.body()


def _bench(names, reps, variants):
    import traceback

    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    rows = []
    for shape in SHAPES:
        if shape["name"] not in names:
            continue
        row = {"name": shape["name"], "args": shape["args"]}
        try:
            case = Case(shape)
            row["checksum"] = case.checksum()
            for label, make in variants:
                try:
                    fn = make(case)
                    if fn is None:
                        continue
                    row[label] = time_fn(fn, reps, flush)
                    if shape["name"] in PARITY and isinstance(fn, _Call):
                        fn()
                        torch.cuda.synchronize()
                        row.setdefault("selected", {})[label] = _sorted_sets(fn.out)
                        if fn.cand is not None:
                            row.setdefault("candidates", {})[label] = _sorted_sets(fn.cand)
                except Exception as e:  # noqa: BLE001
                    row[label] = {"error": f"{type(e).__name__}: {str(e)[:500]}",
                                  "trace": traceback.format_exc()[-2500:]}
                torch.cuda.synchronize()
            del case
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            row["trace"] = traceback.format_exc()[-2500:]
        torch.cuda.empty_cache()
        print({k: v for k, v in row.items() if k not in ("selected", "candidates")}, flush=True)
        rows.append(row)
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows}


# ---------------------------------------------------------------------------------------------- vLLM's image


def _vllm_variant(width_mode):
    def make(case):
        from vllm import _custom_ops as ops
        from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
            apply_candidate_mask,
            select_candidate_blocks,
        )
        from vllm.models.deepseek_v41.common.ops import fused_indexer_q_rope_quant
        from vllm.utils.deep_gemm import (
            fp8_fp4_mqa_logits,
            fp8_fp4_paged_mqa_logits,
            get_num_sms,
            get_paged_mqa_logits_metadata,
        )

        if case.prefill and width_mode != "served":
            return None  # prefill logits are [rows, keys] either way
        dev = case.q.device
        positions = case.positions.long()
        seq_lens = case.lengths[:, None].contiguous()
        workspace = torch.zeros(1024 * 1024, dtype=torch.uint8, device=dev)  # RADIX_TOPK_WORKSPACE_SIZE
        out = torch.full((case.rows, TOPK), -1, dtype=torch.int32, device=dev)
        source = case.mode == "source"
        cand_out = torch.empty(case.rows, CAND_TOPK, dtype=torch.int32, device=dev) if source else None
        if case.prefill:
            keys = case.keys
            k_quant = torch.empty(keys, 128, dtype=torch.float8_e4m3fn, device=dev)
            k_scale = torch.empty(keys, 4, dtype=torch.uint8, device=dev)
            cu = torch.tensor([0, keys], dtype=torch.int32, device=dev)
            table = case.block_table[:1].contiguous()
            ks = torch.zeros(case.rows, dtype=torch.int32, device=dev)
            ke = ks + case.lengths
            row_ends = ke - ks
            starts = torch.zeros_like(row_ends)
            step = max(1, (512 * 1024 * 1024 // 4) // keys)  # chunk planner: VLLM_SPARSE_INDEXER_MAX_LOGITS_MB

            def body():
                q8, w = fused_indexer_q_rope_quant(positions, case.q, case.cos_sin, case.raw_weights, 128 ** -0.5,
                                                   32 ** -0.5, use_fp4=False)
                out.fill_(-1)
                ops.cp_gather_indexer_k_quant_cache(case.pool, k_quant, k_scale, table, cu)
                for r0 in range(0, case.rows, step):
                    r1 = min(case.rows, r0 + step)
                    logits = fp8_fp4_mqa_logits((q8[r0:r1], None), (k_quant, k_scale.view(torch.float32).squeeze(-1)),
                                                w[r0:r1], ks[r0:r1], ke[r0:r1], keys)
                    if case.cand is not None:
                        apply_candidate_mask(logits, None, row_ends[r0:r1], case.cand[r0:r1], CAND_BLOCK)
                    if cand_out is not None:
                        select_candidate_blocks(logits, None, row_ends[r0:r1], CAND_TOPK, CAND_BLOCK, cand_out[r0:r1])
                    ops.top_k_per_row_prefill(logits, starts[r0:r1], row_ends[r0:r1], out[r0:r1], r1 - r0,
                                              logits.stride(0), logits.stride(1), TOPK)
                return out, cand_out
        else:
            width = SERVED_MAX_MODEL_LEN // case.ratio if width_mode == "served" else case.capacity_width
            kv = case.pool.unsqueeze(-2)
            schedule = get_paged_mqa_logits_metadata(seq_lens, 64, get_num_sms())
            # SparseIndexerTopk "auto" on sm_90: cooperative_topk up to 64 rows, then persistent_topk
            topk_op = torch.ops._C.cooperative_topk if case.rows <= 64 else torch.ops._C.persistent_topk

            def body():
                q8, w = fused_indexer_q_rope_quant(positions, case.q, case.cos_sin, case.raw_weights, 128 ** -0.5,
                                                   32 ** -0.5, use_fp4=False)
                logits = fp8_fp4_paged_mqa_logits((q8.view(case.rows, 1, 32, 128), None), kv, w, seq_lens,
                                                  case.block_table, schedule, max_model_len=width)
                if case.cand is not None:
                    apply_candidate_mask(logits, None, case.lengths, case.cand, CAND_BLOCK, 1)
                if cand_out is not None:
                    select_candidate_blocks(logits, None, case.lengths, CAND_TOPK, CAND_BLOCK, cand_out, 1)
                topk_op(logits, seq_lens, out, workspace, TOPK, case.max_len)
                return out, cand_out
        return _Call(body)

    return make


def vllm_bench(names, reps=30):
    import vllm

    result = _bench(names, reps, [("vllm_served", _vllm_variant("served")), ("vllm_cap", _vllm_variant("cap"))])
    result["vllm"] = vllm.__version__
    return result


# ---------------------------------------------------------------------------------------------- engine image


def _port(case):
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    dev = case.q.device
    source = case.mode == "source"
    cand_out = torch.empty(case.rows, CAND_TOPK, dtype=torch.int32, device=dev) if source else None
    blocks = case.pool.view(-1, 64, 1, 132)
    scale = 128 ** -0.5 * 32 ** -0.5
    if case.prefill:
        starts = (torch.arange(case.rows, device=dev, dtype=torch.int32) // case.next_n) * case.keys

        def body():
            q8, w = V.quantize_index_q(case.q, case.positions, case.cos_sin, case.raw_weights, scale)
            k, k_scale = V.gather_fp8_index(blocks, case.per_page, case.table, case.next_n, case.request_lengths,
                                            case.ratio, case.keys)
            sel = V.prefill_select(q8, w, k, k_scale, starts, case.lengths, case.keys, TOPK, candidates=case.cand,
                                   candidate_out=cand_out, block_size=CAND_BLOCK)
            return sel, cand_out
    else:
        schedule = deep_gemm.get_paged_mqa_logits_metadata(case.lengths[:, None], 64, deep_gemm.get_num_sms())

        def body():
            q8, w = V.quantize_index_q(case.q, case.positions, case.cos_sin, case.raw_weights, scale)
            sel = V.decode_select(q8, w, blocks, case.block_table, case.lengths, schedule, case.capacity_width, TOPK,
                                  candidates=case.cand, candidate_out=cand_out, block_size=CAND_BLOCK)
            return sel, cand_out
    return _Call(body)


def _standin(case):
    import standins_k2

    cand = case.cand if case.cand is not None else torch.empty(case.rows, 0, dtype=torch.int32, device=case.q.device)
    args = (case.q, case.positions, case.cos_sin, case.weights, case.cache4, case.table, case.lengths, case.next_n,
            case.mode == "source", cand)
    return lambda: standins_k2.k2_standin_bf16(*args)


def engine_bench(names, reps=30):
    return _bench(names, reps, [("port", _port), ("standin_bf16", _standin)])
