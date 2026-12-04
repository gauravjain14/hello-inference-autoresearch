"""Modal app: re-score recorded oracle rows on the reference engine at chosen prefill chunk sizes (a fresh server per
size), to measure how far two correct runs of the reference differ. Environment as vllm_app's (ARC_REF_IMAGE, ARC_JOB_*)."""
from __future__ import annotations

import time

from infra.launcher import vllm_app
from infra.launcher.vllm_app import KW, app


@app.function(**KW)
def rescore(repo: str, revision: str | None, ctx: int, rows: dict[int, list[int]], chunks: list[int], k: int = 20) -> dict:
    """{chunk: {row: npz bytes}} with `actual` and `ids` (top-k) per position, plus each server's log tail and args."""
    vllm_app._lib()
    import httpx
    import numpy as np

    path = vllm_app._snapshot(repo, revision)
    out: dict = {"engine": vllm_app._engine(), "gpus": vllm_app._gpu_names(), "files": {}, "servers": {}}
    for chunk in chunks:
        log_path = f"/tmp/rescore-{chunk}.log"
        proc, args = vllm_app._serve(path, repo, 1, ctx, k, prefix_cache=False, max_seqs=128, log_path=log_path,
                                     extra=["--max-num-batched-tokens", str(chunk)])
        try:
            vllm_app._wait_ready(proc, log_path)
            with httpx.Client(timeout=3600) as c:
                for row, seq in rows.items():
                    t = time.time()
                    r = c.post(f"http://localhost:{vllm_app.PORT}/v1/completions", json={
                        "model": repo, "prompt": seq, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": k}).json()
                    ids, lps, actual = vllm_app._parse_prompt_logprobs(r["choices"][0]["prompt_logprobs"], seq, k)
                    out["files"].setdefault(str(chunk), {})[str(row)] = vllm_app._npz(
                        ids=ids, lps=lps, actual=actual, tokens=np.asarray(seq, dtype=np.int32))
                    print(f"[rescore] chunk {chunk} row {row}: {len(seq)} tokens in {time.time() - t:.1f} s", flush=True)
        finally:
            vllm_app._stop(proc)
        log = open(log_path, errors="replace").read()
        out["servers"][str(chunk)] = {"args": args[3:], "chunked": [ln[-160:] for ln in log.splitlines()
                                                                   if "max_num_batched_tokens" in ln][:2]}
    return out
