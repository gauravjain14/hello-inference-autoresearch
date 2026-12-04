"""Modal app arc-bench-ds-router-vllm: vLLM v0.33.0's DeepSeek-V4.1 router and decode indexer top-k on 1x H200, at the
decode row counts of our 1/2.7/16/32-user steps (draft_tokens 5: six rows a user), for the knowledge lane's comparison
with our kernels (engine/resin/models/cuda/tests/test_deepseek_v41_router_gpu.py, ..._mask_to_length_gpu.py).

Router (vllm/models/deepseek_v4/nvidia/model.py: GateLinear(5120, 384, out_dtype fp32), then fused_topk_bias ->
dsv4_topk for sqrtsoftplus): GateLinear's H200 tiers for a BF16 weight are cuteDSL ll_bf16_gemm at <= 16 rows and
cuBLAS `torch.mm(x, w.T, out_dtype=fp32)` above; both are timed where they apply, then dsv4_topk (a Triton kernel,
one row per program). 43 distinct weights (40 layers + 3 DSpark stages share the shape here), one call each, in one
CUDA graph, so the weights do not sit in L2 between calls; per-call time = replay / 43.

Indexer top-k (vllm/model_executor/layers/indexer_topk.py, backend "auto" on sm90: cooperative_topk up to 64 rows,
persistent_topk above): FP32 logits [rows, width] with lengths near the context (six verify rows per sequence), top
512, per call.

    ARC_LEASE_MAX_S=2400 /home/gaurav/anaconda3/bin/python infra/bench/ds_router_indexer_vllm.py <out.json>
"""
from __future__ import annotations

import json
import os
import sys
import time

import modal

IMAGE = "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"
RUN = "ds-router-indexer-1204"
LABEL = "lane-bench-ds-router-vllm-1204"
app = modal.App("arc-bench-ds-router-vllm")
vimage = (modal.Image.from_registry(IMAGE, setup_dockerfile_commands=[
    "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"])
    .entrypoint([]).env({"PYTHONUNBUFFERED": "1"}))
DIM, EXPERTS, TOPK, LAYERS = 5120, 384, 6, 43
ROWS = (6, 16, 24, 96, 192)


@app.function(image=vimage, gpu="H200", cpu=8, memory=65536, timeout=1800)
def bench() -> dict:
    import torch

    dev = torch.device("cuda", 0)
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "router": [], "topk": [], "errors": []}

    def graph(fn):
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g

    def timed(g, n=50):
        for _ in range(3):
            g.replay()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / n * 1e3  # us per replay

    gen = torch.Generator(device=dev).manual_seed(0)
    weights = [(torch.randn(EXPERTS, DIM, generator=gen, device=dev) * DIM ** -0.5).bfloat16() for _ in range(LAYERS)]
    bias = torch.randn(EXPERTS, generator=gen, device=dev) * 0.05
    try:
        from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk
    except Exception as e:  # noqa: BLE001
        dsv4_topk = None
        out["errors"].append(f"dsv4_topk import: {type(e).__name__}: {e}"[:300])
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import is_available, ll_bf16_gemm
        ll = ll_bf16_gemm if is_available() else None
    except Exception as e:  # noqa: BLE001
        ll = None
        out["errors"].append(f"ll_bf16_gemm import: {type(e).__name__}: {e}"[:300])
    for rows in ROWS:
        x = torch.randn(rows, DIM, generator=gen, device=dev).bfloat16()
        entry = {"rows": rows}
        try:
            logits = [torch.mm(x, w.T, out_dtype=torch.float32) for w in weights[:1]]
            entry["cublas_us"] = timed(graph(lambda: [torch.mm(x, w.T, out_dtype=torch.float32) for w in weights])) / LAYERS
            if ll is not None and rows <= 16:
                entry["ll_bf16_us"] = timed(graph(lambda: [ll(x, w) for w in weights])) / LAYERS
            if dsv4_topk is not None:
                lg = logits[0]
                entry["dsv4_topk_us"] = timed(graph(lambda: [dsv4_topk(lg, bias, torch.int32, 1.5)
                                                             for _ in range(LAYERS)])) / LAYERS
            gemm = "ll_bf16_us" if "ll_bf16_us" in entry else "cublas_us"
            entry["vllm_router_us"] = entry[gemm] + entry.get("dsv4_topk_us", 0.0)
            entry["vllm_gemm_tier"] = gemm
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"{type(e).__name__}: {e}"[:400]
        out["router"].append(entry)
        print(json.dumps(entry), flush=True)

    width_by_ctx = {512: 1 << 20, 8192: 1 << 20, 32768: 1 << 20, 100_000: 1 << 20}
    work = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
    for rows in (16, 96, 192):
        for ctx, width in width_by_ctx.items():
            entry = {"rows": rows, "context": ctx, "width": width}
            try:
                seqs = max(1, rows // 6)
                lens = (ctx - (torch.arange(rows, device=dev) % 6)).clamp(min=1).int()
                logits = torch.randn(rows, width, generator=gen, device=dev)
                idx = torch.empty(rows, 512, dtype=torch.int32, device=dev)
                seq_lens = lens.view(seqs, -1) if rows % 6 == 0 else lens.view(-1, 1)
                for name in ("cooperative_topk", "persistent_topk"):
                    if name == "cooperative_topk" and rows > 64:
                        continue
                    op = getattr(torch.ops._C, name)
                    entry[f"{name}_us"] = timed(graph(lambda: op(logits, seq_lens, idx, work, 512, ctx)))
            except Exception as e:  # noqa: BLE001
                entry["error"] = f"{type(e).__name__}: {e}"[:400]
            out["topk"].append(entry)
            print(json.dumps(entry), flush=True)
    return out


def main(argv: list[str]) -> int:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from arc.gpu_lease import gpu_lease
    from arc.remote_end import guarded
    path = argv[0] if argv else f"{LABEL}.result.json"
    max_s = float(os.environ.get("ARC_LEASE_MAX_S") or 2400)
    with guarded(gpu_lease(1, LABEL, wait_s=6 * 3600, poll_s=15, priority="launch", max_s=max_s), app,
                 label=LABEL, run=RUN):
        res = bench.remote()
    res.update(image=IMAGE, when=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
