"""Lane M (decode-step structure) Modal app `arc-resin-h200-lane-m`: same image and volumes as `arc-resin-h200`.

Functions (launch through infra/h200/lane_m.py, which holds the GPU lease and writes the ledger):
  bench1   1x H200: truncated real-checkpoint model WITH DSpark (4 target layers + 3 draft layers), decode benchmark.
  bench4   4x H200: full model (ADP4/EP4, DSpark), decode benchmark, optional teacher-forced parity rows.
  optests  1x H200: lane M op tests (fused glue kernels vs the torch reference chains they replace).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

from infra.h200 import resin_app as R

app = modal.App("arc-resin-h200-lane-m")

# Layers 0-3 of the checkpoint: dense SWA (0), Engram (1), C2 compressor/indexer source (2), C2 consumer (3, the
# typical layer shape of 3-19), plus the three DSpark stages (checkpoint mtp.0-2) tapping layers 1-3.
BENCH_OVERRIDES = {
    "n_layers": 4, "compress_ratios": [0, 0, 2, 2, 0, 0, 0], "kv_source_layers": [2],
    "index_source_layers": [2], "candidate_source_layer": -1, "engram_layer_ids": [1],
    "engram_num_embeddings": [384006168], "dspark_target_layer_ids": [1, 2, 3],
}


def _env(flags: dict | None) -> None:
    for key, value in (flags or {}).items():
        os.environ[key] = str(value)


@app.function(image=R.image, gpu="H200", cpu=16, memory=(65536, 262144), timeout=2 * 3600, volumes=R.VOLUMES)
def bench1(tag: str, flags: dict | None = None, draft: int = 3, tokens: int = 96, prompt: int = 2565,
           max_batch: int = 4, overrides: dict | None = None, census: bool = True, smoke_prompts: int = 3) -> dict:
    _env(flags)
    R._prepare_runtime()
    import arc_v41_harness as H
    out_dir = f"{R.RESULTS}/lane_m/bench1/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = H.config_json(model_path=R._model_path(), out_dir=out_dir, world_size=1, attn_dp=1, ep=1, context=32768,
                        max_batch=max_batch, chunk=2048, draft=draft, gmu=0.8, swa_replay_mode="off",
                        decode_graph="full", serve_http=False, smoke_prompts=smoke_prompts,
                        inference_overrides=overrides or BENCH_OVERRIDES, count_graph_nodes=census,
                        bench_tokens=tokens, bench_prompt=prompt, profile_phases=True)
    t = time.time()
    error = None
    try:
        H.rank_main(0, 0, cfg)
    except BaseException as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
    status = json.loads(Path(f"{out_dir}/rank0_status.json").read_text()) if Path(
        f"{out_dir}/rank0_status.json").exists() else {}
    R.kernel_volume.commit()
    R.results_volume.commit()
    return {"seconds": round(time.time() - t, 1), "gpus": R.gpu_names(), "error": error, "status": status,
            "flags": flags or {}}


@app.function(image=R.image, gpu="H200:4", cpu=48, memory=(327680, 786432), timeout=3 * 3600, volumes=R.VOLUMES)
def bench4(tag: str, flags: dict | None = None, draft: int = 3, tokens: int = 128, prompt: int = 2565,
           max_batch: int = 8, oracle_rel: str | None = None, parity_rows: list[int] | None = None,
           context: int = 131072) -> dict:
    """Full model on 4x H200: decode benchmark on every driver, then (optionally) the teacher-forced parity pass."""
    import socket

    import resin
    _env(flags)
    R._prepare_runtime()
    import arc_v41_harness as H
    started = time.time()
    model_path = R._model_path()
    out_dir = f"{R.RESULTS}/lane_m/bench4/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    oracle = f"{R.RESULTS}/{oracle_rel}" if oracle_rel else None
    cfg = H.config_json(model_path=model_path, out_dir=out_dir, world_size=4, attn_dp=4, ep=4, context=context,
                        max_batch=max_batch, chunk=2048, draft=draft, gmu=0.85, swa_replay_mode="off",
                        oracle=oracle, parity_rows=parity_rows, serve_http=False, bench_tokens=tokens,
                        bench_prompt=prompt, profile_phases=True, count_graph_nodes=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ctx = resin.process.spawn(H.rank_main, args=(port, cfg), devices=[f"cuda:{i}" for i in range(4)], join=False)
    report = {"tag": tag, "gpus": R.gpu_names(), "config": json.loads(cfg), "flags": flags or {}}
    try:
        done = R._wait_ranks(out_dir, ctx, 4, "done", 2.5 * 3600)
        report["ok"] = done["ok"]
        report["errors"] = done.get("errors")
        report["ranks"] = {r: {k: v for k, v in s.items() if k != "traceback"}
                           for r, s in done.get("statuses", {}).items()}
        report["tracebacks"] = {r: s.get("traceback") for r, s in done.get("statuses", {}).items()
                                if s.get("traceback")}
        if oracle and done["ok"]:
            from parity_report import compare
            from tokenizers import Tokenizer
            ours = {}
            for path in sorted(Path(out_dir).glob("parity_driver*.json")):
                for rec in json.load(open(path)):
                    ours[rec["index"]] = rec
            summary, rows = compare(json.load(open(oracle)), ours,
                                    Tokenizer.from_file(f"{model_path}/tokenizer.json"))
            json.dump({"summary": summary, "rows": rows}, open(f"{out_dir}/parity_report.json", "w"), indent=1)
            report["parity"] = summary
    finally:
        report["minutes"] = round((time.time() - started) / 60, 1)
        json.dump(report, open(f"{out_dir}/report.json", "w"), indent=1, default=str)
        for p in ctx.processes:
            if p.is_alive():
                p.terminate()
        R.kernel_volume.commit()
        R.results_volume.commit()
    return report


@app.function(image=R.image, gpu="H200", cpu=8, memory=65536, timeout=3600, volumes=R.VOLUMES)
def optests(selector: str = "", tag: str = "", files: list[str] | None = None) -> dict:
    R._prepare_runtime()
    tag = tag or time.strftime("%Y%m%d-%H%M%S")
    out_dir = f"{R.RESULTS}/lane_m/op_tests/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    tests = [f"{R.LIVE}/tests/models_cuda_tests/{name}" for name in (files or ["test_lane_m_gpu.py"])]
    argv = [R.VENV_PY, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", *tests,
            f"--junitxml={out_dir}/junit.xml"]
    if selector:
        argv += ["-k", selector]
    env = {**os.environ, "ARC_OPTEST_REPORT": f"{out_dir}/report.jsonl"}
    t = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd="/tmp")
    Path(f"{out_dir}/stdout.txt").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    report = []
    if os.path.exists(env["ARC_OPTEST_REPORT"]):
        report = [json.loads(x) for x in Path(env["ARC_OPTEST_REPORT"]).read_text().splitlines() if x.strip()]
    R.kernel_volume.commit()
    R.results_volume.commit()
    return {"rc": proc.returncode, "seconds": round(time.time() - t, 1), "gpus": R.gpu_names(), "tag": tag,
            "tail": (proc.stdout[-8000:] + proc.stderr[-3000:]), "report": report}
