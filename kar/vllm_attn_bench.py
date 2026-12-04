"""vLLM v0.33.0's Hopper sparse-MLA attention for DeepSeek-V4.1, run in vLLM's own image (Modal app
arc-lane-k-vllm-attn).

    python kar/vllm_attn_bench.py source OUT_DIR      # CPU: tar the attention source files and FlashMLA build out
    python kar/vllm_attn_bench.py bench [--tag T]     # 1x H200 under the project GPU lease: per-op timing

`source` is how the port in engine/resin/.../deepseek_v41/sm90/vllm_sparse_prefill.py was checked against v0.33.0
(the local reading copy is vLLM 0.34.0). `bench` times vLLM's own ops as its H200 deployment runs them: V4 records
(584 B) in 64-token pages for both caches, the CuteDSL gather when CuteDSL is installed, vLLM's combine kernel and
FlashMLA (vllm-project/FlashMLA@e2afa5fd) sparse prefill at 64 heads (Resin's attention-DP shard) and 16 heads
(vLLM's TP4 shard, the small-head kernel), plus the sparse FP8 decode kernel on the verify shapes. Index structure
(positions, window rows, top-k picks, page placement) comes from kar's K1 inputs (inputs.make), the same inputs the
port and the stand-ins are timed on; cache bytes are random V4 records. Timing as kar/bench/run_bench.py: one CUDA
graph per op, L2 flushed before each replay, median of reps.
"""
import argparse
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude")

VLLM_IMAGE = ("vllm/vllm-openai:v0.33.0@sha256:"
              "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e")
image = (modal.Image.from_registry(
    VLLM_IMAGE, setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE / "tasks" / "K1_sparse_mla", "/opt/lanek/K1", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "tasks" / "K1d_sparse_decode", "/opt/lanek/K1d", ignore=["**/__pycache__"]))
app = modal.App("arc-lane-k-vllm-attn")

SOURCES = [
    "models/deepseek_v41/sparse_mla.py", "models/deepseek_v41/attention.py", "models/deepseek_v41/nvidia/flashmla.py",
    "models/deepseek_v41/nvidia/ops/o_proj.py", "models/deepseek_v41/common/ops/__init__.py",
    "models/deepseek_v41/common/ops/cache_utils.py", "models/deepseek_v41/common/ops/fused_layout.py",
    "models/deepseek_v41/common/rope.py", "models/deepseek_v4/nvidia/ops/dequant_gather_k_cutedsl.py",
    "v1/attention/backends/mla/sparse_swa.py", "v1/attention/ops/flashmla.py",
    "third_party/flashmla/flash_mla_interface.py", "_flashmla_C.abi3.so", "_version.py",
]
PREFILL = [  # kar K1 shapes (kar/tasks/K1_sparse_mla/shapes.py)
    ("prefill_2048_c1_8k", dict(batch=1, q=2048, ext="fp4", ctx=8192)),
    ("prefill_2048_c2_32k", dict(batch=1, q=2048, ext="fp4", ctx=32768, ratio=2)),
    ("prefill_2048_c1_64k", dict(batch=1, q=2048, ext="fp4", ctx=65536)),
    ("prefill_2048_c1_114k", dict(batch=1, q=2048, ext="fp4", ctx=116736)),
]
VERIFY = [
    ("verify_b1_c1_32k", dict(batch=1, q=6, ext="fp4", ctx=32768)),
    ("verify_b8_c1_32k", dict(batch=8, q=6, ext="fp4", ctx=32768)),
    ("verify_b32_c2_64k", dict(batch=32, q=6, ext="fp4", ctx=65536, ratio=2)),
    ("verify_b64_c1_128k", dict(batch=64, q=6, ext="fp4", ctx=131072)),
]
PAGE = 64  # vLLM's sm90 KV block size (DeepseekV4SparseMLABackend.get_supported_kernel_block_sizes)


@app.function(image=image, cpu=2, memory=8192, timeout=1200)
def source() -> dict:
    import hashlib
    import subprocess

    import vllm

    root = Path(vllm.__file__).resolve().parent
    buf = io.BytesIO()
    digests = {}
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in SOURCES:
            path = root / rel
            if path.exists():
                tar.add(path, arcname=f"vllm/{rel}")
                digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    so = root / "_flashmla_C.abi3.so"
    strings = subprocess.run(f"strings {so} | grep -E 'flashmla-src/csrc/(api|cuda_kernels/legacy/sm90)|"
                             f"small_heads_kernelILi512' | sort -u", shell=True, capture_output=True, text=True).stdout
    pip = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True).stdout
    keep = [x for x in pip.splitlines() if any(k in x.lower() for k in ("vllm", "cutlass", "triton", "torch"))]
    from vllm import _version

    return {"tar": buf.getvalue(), "vllm": vllm.__version__, "commit_id": getattr(_version, "commit_id", None),
            "sha256": digests, "packages": keep, "flashmla_strings": strings.splitlines()}


def _v4_cache(slots, page, device, gen):
    """Random V4 records (584 B: 448 e4m3 + 64 BF16 RoPE dims; 7 UE8M0 scales + pad per token, after the page's
    data rows) in pages of `page` tokens."""
    import torch

    pages = -(-slots // page)
    cache = torch.empty(pages, page, 584, dtype=torch.uint8, device=device)
    flat = cache.view(pages, -1)
    data = flat[:, : page * 576].view(pages, page, 576)
    data[..., :448] = (torch.randn(pages, page, 448, generator=gen, device=device)
                       .to(torch.float8_e4m3fn).view(torch.uint8))
    data[..., 448:] = (torch.randn(pages, page, 64, generator=gen, device=device)
                       .bfloat16().view(torch.uint8).view(pages, page, 128))
    scales = flat[:, page * 576:].view(pages, page, 8)
    scales[..., :7] = 127
    scales[..., 7] = 0
    return cache


def _timer(reps):
    import statistics

    import torch

    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")

    def run(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                fn()
            go, graphed = graph.replay, True
        except Exception as e:  # noqa: BLE001
            print(f"  capture failed ({type(e).__name__}: {str(e)[:160]}); eager", flush=True)
            torch.cuda.synchronize()
            go, graphed = fn, False
        times = []
        for _ in range(reps):
            flush.add_(1)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            go()
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b) * 1e3)
        return {"us_median": round(statistics.median(times), 1), "us_min": round(min(times), 1), "graph": graphed}

    return run


def _prefill(name, args, run):
    import torch
    from vllm.models.deepseek_v41.common.ops import cache_utils as cu
    from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

    import inputs

    dev = torch.device("cuda")
    q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale = inputs.make(7, **args)
    del cos_sin
    rows, ctx, ratio = q.shape[0], args["ctx"], args.get("ratio", 1)
    gen = torch.Generator(device=dev).manual_seed(11)
    # window: K1's slot of each window position (128-token pages) -> vLLM's 64-token page table
    wslots = win_cache.shape[0] * win_cache.shape[1]
    swa_cache = _v4_cache(wslots, PAGE, dev, gen)
    wpos = positions[:, None].long() - 127 + torch.arange(128, device=dev)
    ok = win_idx >= 0
    swa_table = torch.zeros(1, -(-ctx // PAGE), dtype=torch.int32, device=dev)
    swa_table[0, wpos[ok] // PAGE] = (win_idx[ok] // PAGE).int()
    # compressed history: position k is pool row k % pool (as in kar/bench/standins_vllm_attn.py)
    pool = ext_cache.shape[0] * ext_cache.shape[1]
    n = max(ctx // ratio, pool)
    per_page = PAGE // ratio
    c_cache = _v4_cache(pool, per_page, dev, gen)
    c_table = ((torch.arange(-(-n // per_page), device=dev) * per_page % pool) // per_page)[None].int()
    gather_len = rows + min(ctx - rows, 127)
    m = n + gather_len
    seq_lens = torch.full((1,), ctx, dtype=torch.int32, device=dev)
    c_lens = torch.full((1,), n, dtype=torch.int32, device=dev)
    gather_lens = torch.full((1,), gather_len, dtype=torch.int32, device=dev)
    qsl = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    topk = ext_idx.int().contiguous()
    kv = torch.empty(1, m, 512, dtype=torch.bfloat16, device=dev)
    combined_topk = (512 + 128 + 127) // 128 * 128
    idx_out = torch.empty(rows, combined_topk, dtype=torch.int32, device=dev)
    lens_out = torch.empty(rows, dtype=torch.int32, device=dev)
    out = torch.empty(rows, 64, 512, dtype=torch.bfloat16, device=dev)

    def gather_c():
        cu.dequantize_and_gather_k_cache(kv, c_cache, seq_lens=c_lens, gather_lens=None, block_table=c_table,
                                         block_size=per_page, offset=0)

    def gather_w():
        cu.dequantize_and_gather_k_cache(kv, swa_cache, seq_lens=seq_lens, gather_lens=gather_lens,
                                         block_table=swa_table, block_size=PAGE, offset=n)

    def combine():
        return cu.combine_topk_swa_indices(topk, qsl, seq_lens, gather_lens, 128, ratio, 512, m, n,
                                           out=(idx_out, lens_out))

    def attn(heads):
        def fn():
            flash_mla_sparse_fwd(q=q[:, :heads], kv=kv.view(-1, 1, 512), indices=idx_out.unsqueeze(1), sm_scale=scale,
                                 attn_sink=sink[:heads], topk_length=lens_out, out=out[:, :heads])
        return fn

    gather_c(), gather_w(), combine()
    torch.cuda.synchronize()
    # sanity: the workspace and combined indices are what vLLM's reference math reads
    finite = bool(torch.isfinite(kv.float()).all())
    full_rows = float((lens_out == 640).float().mean())
    row = {"name": name, "rows": rows, "ctx": ctx, "ratio": ratio, "compressed_rows": n, "window_rows": gather_len,
           "kv_finite": finite, "rows_with_640_keys": full_rows,
           "gather_path": "cutedsl" if cu.has_cutedsl() else "triton"}
    row["gather_compressed"] = run(gather_c)
    row["gather_window"] = run(gather_w)
    row["combine"] = run(combine)
    row["flashmla_h64"] = run(attn(64))
    row["flashmla_h16"] = run(attn(16))
    for heads in (64, 16):
        def total(heads=heads):
            gather_c(), gather_w(), combine()
            attn(heads)()
        row[f"total_h{heads}"] = run(total)
    return row


def _verify(name, args, run):
    import torch
    from vllm.v1.attention.ops.flashmla import FlashMLASchedMeta, flash_mla_with_kvcache

    import inputs

    dev = torch.device("cuda")
    q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale = inputs.make(7, **args)
    del cos_sin, positions
    ratio = args.get("ratio", 1)
    gen = torch.Generator(device=dev).manual_seed(11)
    swa_cache = _v4_cache(win_cache.shape[0] * win_cache.shape[1], PAGE, dev, gen)[:, :, None]
    c_cache = _v4_cache(ext_cache.shape[0] * ext_cache.shape[1], PAGE // ratio, dev, gen)[:, :, None]
    tokens = q.shape[0]
    swa_idx = win_idx.int().view(tokens, 1, -1)
    ext = ext_idx.int().view(tokens, 1, -1)
    swa_lens = (win_idx >= 0).sum(-1).int()
    ext_lens = (ext_idx >= 0).sum(-1).int()
    meta = FlashMLASchedMeta()
    out = torch.empty(tokens, 1, 64, 512, dtype=torch.bfloat16, device=dev)

    def fn():
        flash_mla_with_kvcache(q=q.unsqueeze(1), k_cache=swa_cache, block_table=None, head_dim_v=512,
                               tile_scheduler_metadata=meta, cache_seqlens=None, is_fp8_kvcache=True, indices=swa_idx,
                               topk_length=swa_lens, softmax_scale=scale, attn_sink=sink, extra_k_cache=c_cache,
                               extra_indices_in_kvcache=ext, extra_topk_length=ext_lens, out=out)

    return {"name": name, "rows": tokens, "flashmla_decode_h64": run(fn)}


@app.function(image=image, gpu="H200", cpu=8, memory=65536, timeout=3600)
def bench(reps: int, verify: list | None = None) -> dict:
    """`verify`: [(name, args)] decode/verify shapes only (K1d's), no prefill rows."""
    import torch

    sys.path.insert(0, "/opt/lanek/K1")
    run = _timer(reps)
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": []}
    for name, args in ([] if verify else PREFILL):
        t = time.time()
        try:
            row = _prefill(name, args, run)
        except Exception as e:  # noqa: BLE001
            import traceback
            row = {"name": name, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
        row["wall_s"] = round(time.time() - t, 1)
        print(json.dumps(row), flush=True)
        report["rows"].append(row)
        torch.cuda.empty_cache()
    for name, args in (verify or VERIFY):
        try:
            row = _verify(name, args, run)
        except Exception as e:  # noqa: BLE001
            import traceback
            row = {"name": name, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
        print(json.dumps(row), flush=True)
        report["rows"].append(row)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("source", "bench"))
    ap.add_argument("out", nargs="?", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--task", default="", help="a kar task whose SCORED+NEARBY shapes are the verify rows (e.g. K1d_sparse_decode)")
    ap.add_argument("--priority", default="lane", choices=("launch", "lane", "run", "low"))
    ap.add_argument("--max-s", type=int, default=1200, help="the job's time limit on Modal")
    a = ap.parse_args()
    if a.cmd == "source":
        with modal.enable_output(), app.run():
            res = source.remote()
        os.makedirs(a.out, exist_ok=True)
        Path(a.out, "vllm_v0.33.0_attention.tar.gz").write_bytes(res.pop("tar"))
        Path(a.out, "source.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1)[:4000])
        return
    from arc import ledger
    from arc.gpu_lease import gpu_lease

    tag = a.tag or time.strftime("%Y%m%d-%H%M%S")
    verify = None
    if a.task:
        import importlib.util
        spec = importlib.util.spec_from_file_location("task_shapes", HERE / "tasks" / a.task / "shapes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        verify = [(x["name"], x["args"]) for x in mod.SCORED + mod.NEARBY if x["args"].get("q", 0) < 64]
    from arc import remote_end
    label = f"lane-ds-decode-vllm-{tag}"
    with remote_end.guarded(gpu_lease(1, label, poll_s=2, priority=a.priority), app, label=label, run="dsv41-h200"):
        with modal.enable_output():
            res = bench.with_options(timeout=a.max_s).remote(a.reps, verify)
    out = HERE / "results" / f"vllm_attn_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    ledger.append("dsv41-h200", "kar", {"kind": "lane_k_vllm_attn_bench", "tag": tag, "gpu": res["gpu"],
                                         "file": str(out)})
    for row in res["rows"]:
        print(json.dumps({k: v for k, v in row.items() if k != "trace"}))
    print("saved", out)


if __name__ == "__main__":
    main()
