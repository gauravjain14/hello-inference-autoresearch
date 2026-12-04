"""vLLM v0.33.0's Hopper sparse indexer for DeepSeek-V4.1 next to its port in the engine (Modal app
arc-lane-k-vllm-indexer).

    python kar/vllm_indexer_bench.py source OUT.tar           # CPU, vLLM image: tar the indexer sources out
    python kar/vllm_indexer_bench.py vllm [--shapes a,b]      # 1x H200, vLLM's image: vLLM's own indexer ops
    python kar/vllm_indexer_bench.py engine [--shapes a,b]    # 1x H200, engine image: the port and the FP4 stand-in

`source` is how the port (engine/resin/.../deepseek_v41/vllm_indexer.py) was checked against v0.33.0; the local
reading copy is vLLM 0.34.0. `vllm` and `engine` time one index layer per shape on identical inputs
(kar/bench/standins_vllm_indexer.py) under the project GPU lease, and return the selections of the PARITY shapes so
vLLM and the port can be compared row by row (`compare`).

    python kar/vllm_indexer_bench.py compare VLLM.json ENGINE.json
    python kar/vllm_indexer_bench.py summary VLLM.json ENGINE.json OUT.json   # timings table + parity, no selections
    python kar/vllm_indexer_bench.py cputests [PYTEST_K]      # CPU, engine image: cache/index unit tests
    python kar/vllm_indexer_bench.py cputests_h200 [PYTEST_K] # the same on 1x H200 under the lease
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
WT = HERE.parent
os.environ.setdefault("ARC_ENGINE_ROOT", str(WT / "engine" / "resin"))
sys.path.insert(0, str(WT))
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude")

try:
    from infra.h200 import resin_app  # noqa: E402
except ImportError:
    try:  # inside the engine container: infra/h200 is on PYTHONPATH
        import resin_app  # noqa: E402
    except ImportError:  # inside vLLM's container, where only the vLLM functions run
        resin_app = None

VLLM_IMAGE = ("vllm/vllm-openai:v0.33.0@sha256:"
              "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e")
K2_DIR = HERE / "tasks" / "K2_indexer"
vllm_image = (modal.Image.from_registry(
    VLLM_IMAGE, setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python"])
    .entrypoint([])
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(K2_DIR, "/opt/lanek/tasks/K2_indexer", ignore=["**/__pycache__"])
    .add_local_file(HERE / "bench" / "standins_vllm_indexer.py", "/opt/lanek/bench/standins_vllm_indexer.py"))
engine_image = (resin_app.image
                .add_local_dir(K2_DIR, "/opt/lanek/tasks/K2_indexer", ignore=["**/__pycache__"])
                .add_local_dir(HERE / "bench", "/opt/lanek/bench", ignore=["**/__pycache__"])) if resin_app else vllm_image
ENGINE_VOLUMES = resin_app.VOLUMES if resin_app else {}
app = modal.App("arc-lane-k-vllm-indexer")

SOURCES = [
    "vllm/model_executor/layers/sparse_attn_indexer.py",
    "vllm/model_executor/layers/sparse_mqa_indexer.py",
    "vllm/model_executor/layers/indexer_topk.py",
    "vllm/model_executor/kernels/attention/dsa/candidate_blocks.py",
    "vllm/model_executor/kernels/attention/dsa/fused_mqa_topk.py",
    "vllm/v1/attention/backends/mla/indexer.py",
    "vllm/v1/attention/backends/mla/sparse_indexer.py",
    "vllm/models/deepseek_v41/attention.py",
    "vllm/models/deepseek_v41/common/ops/indexer_k_store.py",
    "vllm/models/deepseek_v41/common/ops/__init__.py",
    "vllm/models/deepseek_v4/common/ops/fused_indexer_q.py",
    "vllm/models/deepseek_v4/nvidia/ops/fused_indexer_q_cutedsl.py",
    "vllm/utils/deep_gemm.py",
    "vllm/config/attention.py",
    "vllm/config/kernel.py",
    "vllm/envs.py",
]


@app.function(image=vllm_image, cpu=2, memory=8192, timeout=1200)
def source() -> dict:
    import importlib.util
    import subprocess

    import vllm

    root = Path(vllm.__file__).resolve().parent.parent
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for rel in SOURCES:
            if (root / rel).exists():
                tar.add(root / rel, arcname=rel)
    pip = subprocess.run([sys.executable, "-m", "pip", "list"], capture_output=True, text=True).stdout
    keep = [x for x in pip.splitlines() if any(k in x.lower() for k in ("vllm", "deep", "cutlass", "triton", "torch",
                                                                         "flashinfer"))]
    return {"tar": buf.getvalue(), "vllm": vllm.__version__, "packages": keep,
            "has_cutlass_dsl": importlib.util.find_spec("cutlass") is not None,
            "has_deepselect_C": importlib.util.find_spec("vllm._deepselect_C") is not None}


@app.function(image=vllm_image, gpu="H200", cpu=8, memory=131072, timeout=3600)
def bench_vllm(names: list, reps: int) -> dict:
    import importlib.util

    sys.path.insert(0, "/opt/lanek/bench")
    import standins_vllm_indexer as S

    result = S.vllm_bench(names, reps)
    dg = importlib.util.find_spec("vllm.third_party.deep_gemm") or importlib.util.find_spec("deep_gemm")
    result["deep_gemm"] = getattr(dg, "origin", None)
    return result


@app.function(image=engine_image, gpu="H200", cpu=8, memory=131072, timeout=3600, volumes=ENGINE_VOLUMES)
def bench_engine(names: list, reps: int) -> dict:
    resin_app._prepare_runtime()
    sys.path.insert(0, "/opt/lanek/bench")
    import standins_vllm_indexer as S

    result = S.engine_bench(names, reps)
    resin_app.kernel_volume.commit()
    return result


def _cpu_tests(selector: str) -> dict:
    import subprocess

    tests = "/opt/arc/tests/models_cuda_tests"
    # test_deepseek_v41_model.py loads model.py relative to the tests' parent, as in the repository layout
    if not os.path.exists("/opt/arc/tests/resin_models_cuda"):
        os.symlink("/opt/arc/models_cuda/resin_models_cuda", "/opt/arc/tests/resin_models_cuda")
    argv = [resin_app.VENV_PY, "-m", "pytest", "-q", "-rfE", "-p", "no:cacheprovider", f"{tests}/test_deepseek_v41.py",
            f"{tests}/test_deepseek_v41_contracts.py", f"{tests}/test_deepseek_v41_yoco.py",
            f"{tests}/test_deepseek_v41_batch.py"] + (["-k", selector] if selector else [])
    proc = subprocess.run(argv, capture_output=True, text=True, cwd="/tmp")
    return {"rc": proc.returncode, "tail": proc.stdout[-6000:] + proc.stderr[-2000:]}


@app.function(image=engine_image, cpu=8, memory=32768, timeout=3600)
def cpu_tests(selector: str) -> dict:
    """CPU-only engine unit tests over the cache geometry and index paths (no GPU, no lease)."""
    return _cpu_tests(selector)


@app.function(image=engine_image, gpu="H200", cpu=8, memory=32768, timeout=3600)
def cpu_tests_h200(selector: str) -> dict:
    """The same unit tests on an H200 container (under the project GPU lease)."""
    result = _cpu_tests(selector)
    result["gpus"] = resin_app.gpu_names()
    return result


def compare(vllm_path, engine_path):
    """Row-by-row selection agreement of vLLM and the port on the PARITY shapes (identical inputs: checksums)."""
    import numpy as np

    v = {r["name"]: r for r in json.load(open(vllm_path))["rows"]}
    e = {r["name"]: r for r in json.load(open(engine_path))["rows"]}
    out = {}
    for name in v:
        if name not in e or "selected" not in v[name] or "selected" not in e[name]:
            continue
        a, b = np.array(v[name]["selected"]["vllm_served"]), np.array(e[name]["selected"]["port"])
        inter = sum(len(set(x[x >= 0]) & set(y[y >= 0])) for x, y in zip(a, b))
        total = sum(max(int((x >= 0).sum()), 1) for x in a)
        row = {"same_inputs": v[name]["checksum"] == e[name]["checksum"], "top512_agreement": inter / total,
               "rows_identical": float(np.mean([np.array_equal(x, y) for x, y in zip(a, b)]))}
        if "candidates" in v[name]:
            ca, cb = np.array(v[name]["candidates"]["vllm_served"]), np.array(e[name]["candidates"]["port"])
            row["candidate_agreement"] = (sum(len(set(x[x >= 0]) & set(y[y >= 0])) for x, y in zip(ca, cb))
                                          / sum(max(int((x >= 0).sum()), 1) for x in ca))
        out[name] = row
    return out


def summary(vllm_path, engine_path, out_path):
    """Per-shape microseconds (vLLM served / capacity width, port, FP4 stand-in) and the parity comparison, without the
    selections, as a small JSON next to the raw results."""
    v = {r["name"]: r for r in json.load(open(vllm_path))["rows"]}
    e = {r["name"]: r for r in json.load(open(engine_path))["rows"]}

    def us(row, key):
        cell = (row or {}).get(key) or {}
        return round(cell["us_median"], 1) if "us_median" in cell else cell.get("error")

    table = [{"shape": name, "vllm_served": us(v.get(name), "vllm_served"), "vllm_cap": us(v.get(name), "vllm_cap"),
              "port": us(e.get(name), "port"), "standin_bf16": us(e.get(name), "standin_bf16"),
              "same_inputs": v.get(name, {}).get("checksum") == e.get(name, {}).get("checksum")}
             for name in e]
    res = {"table": table, "parity": compare(vllm_path, engine_path), "sources": [vllm_path, engine_path]}
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["source", "vllm", "engine", "compare", "summary", "cputests", "cputests_h200"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--shapes", default="all")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "source":
        with modal.enable_output(), app.run():
            res = source.remote()
        Path(a.paths[0]).write_bytes(res.pop("tar"))
        print(json.dumps(res, indent=1))
        return
    if a.cmd == "cputests":
        with modal.enable_output(), app.run():
            res = cpu_tests.remote(a.paths[0] if a.paths else "")
        print(res["tail"])
        return
    if a.cmd == "cputests_h200":
        from arc.gpu_lease import gpu_lease

        tag = a.tag or time.strftime("%Y%m%d-%H%M%S")
        with gpu_lease(1, "lane-k-vllm-indexer", wait_s=8 * 3600, poll_s=2):
            with modal.enable_output(), app.run() as running:
                res = cpu_tests_h200.remote(a.paths[0] if a.paths else "")
                res["app_id"] = running.app_id
        out = HERE / "results" / f"vllm_indexer_cputests_h200_{tag}.json"
        out.write_text(json.dumps(res, indent=1))
        print(res["tail"][-3000:])
        print("saved", out)
        return
    if a.cmd == "compare":
        print(json.dumps(compare(*a.paths), indent=1))
        return
    if a.cmd == "summary":
        print(json.dumps(summary(*a.paths), indent=1))
        return
    sys.path.insert(0, str(HERE / "bench"))
    import standins_vllm_indexer as S
    from arc.gpu_lease import gpu_lease

    names = [s["name"] for s in S.SHAPES] if a.shapes == "all" else a.shapes.split(",")
    tag = a.tag or time.strftime("%Y%m%d-%H%M%S")
    fn = bench_vllm if a.cmd == "vllm" else bench_engine
    with gpu_lease(1, "lane-k-vllm-indexer", wait_s=8 * 3600, poll_s=2):
        with modal.enable_output(), app.run():
            res = fn.remote(names, a.reps)
    out = HERE / "results" / f"vllm_indexer_{a.cmd}_{tag}.json"
    out.write_text(json.dumps(res))
    for row in res["rows"]:
        print(json.dumps({k: v for k, v in row.items() if k not in ("selected", "candidates")})[:1500])
    print("saved", out)


if __name__ == "__main__":
    main()
