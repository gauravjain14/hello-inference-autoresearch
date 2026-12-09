"""Lane D: Modal app `arc-io-resin`. A Resin engine on 1x H200 with the inference-observe tap, its proxy, a load
loop, and a bridge whose feed reaches the collector on the workstation through a `modal.forward` tunnel.

Inside one container:
    serve_resin.py   Resin engine (gpt-oss-20b by default) + ResinTap  -> UDP 127.0.0.1:18201
    harness.proxy    OpenAI proxy :18000 -> engine :18100             -> /_events
    harness.bridge   tap + proxy + NVML -> token-gated WebSocket :18250/feed
    harness.replay   inference-observe workloads through the proxy, in a loop
    modal.forward(18250)  the tunnel URL and token go into the Modal Dict `arc-io-bridge` (keys: <tag>, "current")

On the workstation, the collector reads the feed with `--remote modal-dict:arc-io-bridge/current`.
Launch only through infra/io/launch.py, which holds the GPU lease (1 GPU, 5-GPU cap across arc-*).

The image shares its first layers with lane A's `arc-resin-h200` image (same CUDA base, uv.lock dependency set and
FlashInfer wheels, so Modal reuses those cached layers); it skips lane A's DeepSeek-only kernel builds and adds the
harness's three packages.
"""
from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
RESIN = ROOT / "engine" / "resin"
def _resolve_io_repo() -> Path | None:
    if env := os.environ.get("ARC_IO_REPO", "").strip():
        p = Path(env).expanduser()
        return p if p.is_dir() else None
    for cand in (
        ROOT / "vendor" / "inference-observe",
        ROOT.parent / "inference-observe",
        ROOT.parent.parent / "inference" / "inference-observe",
    ):
        if cand.is_dir():
            return cand
    return None


IO: Path | None = _resolve_io_repo()
DEPS = "/opt/resin-deps"
SRC = "/opt/resin"
LIVE = "/opt/arc"
OBS = "/opt/io"
SYSTEM_PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
VENV_PY = f"{DEPS}/.venv/bin/python"
HF_MOUNT = "/hfcache"
KERNEL_MOUNT = "/cache/resin-kernels"  # gpt-oss's kernel_mount in deploy/models.py
RESULTS = "/results"
GPT_OSS_20B = ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee")
DICT = "arc-io-bridge"
PORTS = {"engine": 18100, "proxy": 18000, "tap": 18201, "bridge": 18250}

app = modal.App("arc-io-resin")
hf_volume = modal.Volume.from_name("arc-hf-cache", version=2)
kernel_volume = modal.Volume.from_name("arc-io-kernels", create_if_missing=True, version=2)
results_volume = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
VOLUMES = {HF_MOUNT: hf_volume, KERNEL_MOUNT: kernel_volume, RESULTS: results_volume}
bridge_dict = modal.Dict.from_name(DICT, create_if_missing=True)


def _runtime_env() -> dict[str, str]:
    sys.path.insert(0, str(RESIN))
    try:
        from deploy.jit_cache import KERNEL_CACHE_ENV
    finally:
        sys.path.pop(0)
    return {**KERNEL_CACHE_ENV, "MAX_JOBS": "12", "CMAKE_BUILD_PARALLEL_LEVEL": "12",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{HF_MOUNT}/hf",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{LIVE}/models_cuda:{LIVE}/resin_deploy:{OBS}:{OBS}/taps:{LIVE}/io"}


def _build_image() -> modal.Image:
    ign = ["**/__pycache__", "**/*.py[co]"]
    img = (
        # --- identical to lane A's first layers (infra/h200/resin_app.py) so Modal's layer cache is shared ---
        modal.Image.from_registry("nvidia/cuda:13.3.1-devel-ubuntu22.04", add_python="3.12")
        .apt_install("build-essential", "curl", "git", "ninja-build", "pciutils",
                     "software-properties-common", "libdw-dev", "libelf-dev", "numactl")
        .run_commands(
            "add-apt-repository -y ppa:ubuntu-toolchain-r/test",
            "apt-get update && apt-get install -y gcc-13 g++-13",
            "git config --global url.https://github.com/.insteadOf git@github.com:",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        )
        .env({
            "PATH": f"/root/.cargo/bin:{SYSTEM_PATH}",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "MAX_JOBS": "16",
            "CMAKE_BUILD_PARALLEL_LEVEL": "16",
            "CUDA_HOME": "/usr/local/cuda",
            "CC": "gcc-13",
            "CXX": "g++-13",
            "NVCC_PREPEND_FLAGS": "-ccbin /usr/bin/g++-13",
            "TORCH_CUDA_ARCH_LIST": "9.0a",
        })
        .pip_install("uv==0.12.5")
        .add_local_file(RESIN / "pyproject.toml", f"{DEPS}/pyproject.toml", copy=True)
        .add_local_file(RESIN / "uv.lock", f"{DEPS}/uv.lock", copy=True)
        .add_local_file(RESIN / "models/cuda/pyproject.toml", f"{DEPS}/models/cuda/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/torch/pyproject.toml", f"{DEPS}/models/torch/pyproject.toml", copy=True)
        .run_commands(
            f"uv sync --project {DEPS} --frozen --no-install-workspace --no-default-groups "
            "--group deployment --compile-bytecode --no-install-package flash-mla --no-install-package deep-select",
        )
        .env({"PATH": f"{DEPS}/.venv/bin:/root/.cargo/bin:{SYSTEM_PATH}"})
        .uv_pip_install("flashinfer-cubin==0.7.1", extra_index_url="https://flashinfer.ai/whl")
        .uv_pip_install("flashinfer-jit-cache==0.7.1+cu130", extra_index_url="https://flashinfer.ai/whl/cu130")
        .run_commands(f"uv pip install --python {VENV_PY} setuptools wheel ninja pytest==8.4.2")
        # --- lane D: the harness's packages, then Resin core (Rust + `resin`) -----------------------------------
        .run_commands(f"uv pip install --python {VENV_PY} 'aiohttp>=3.13' 'uvloop>=0.21' 'nvidia-ml-py>=12'")
        .add_local_file(RESIN / "Cargo.toml", f"{SRC}/Cargo.toml", copy=True)
        .add_local_file(RESIN / "Cargo.lock", f"{SRC}/Cargo.lock", copy=True)
        .add_local_file(RESIN / "pyproject.toml", f"{SRC}/pyproject.toml", copy=True)
        .add_local_file(RESIN / "README.md", f"{SRC}/README.md", copy=True)
        .add_local_file(RESIN / "LICENSE", f"{SRC}/LICENSE", copy=True)
        .add_local_file(RESIN / "NOTICE", f"{SRC}/NOTICE", copy=True)
        .add_local_dir(RESIN / "docs", f"{SRC}/docs", copy=True)
        .add_local_dir(RESIN / "crates", f"{SRC}/crates", copy=True)
        .add_local_dir(RESIN / "resin", f"{SRC}/resin", copy=True, ignore=ign)
        .add_local_file(RESIN / "models/torch/pyproject.toml", f"{SRC}/models/torch/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/torch/resin_models_torch/__init__.py",
                        f"{SRC}/models/torch/resin_models_torch/__init__.py", copy=True)
        .add_local_file(RESIN / "models/mlx/pyproject.toml", f"{SRC}/models/mlx/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/cuda/pyproject.toml", f"{SRC}/models/cuda/pyproject.toml", copy=True)
        .uv_pip_install(SRC, extra_options="--no-deps")
        .uv_pip_install(f"{SRC}/models/torch", extra_options="--no-deps")
        .env(_runtime_env())
        # live sources, mounted at start (no rebuild on edit)
        .add_local_dir(RESIN / "models/cuda/resin_models_cuda", f"{LIVE}/models_cuda/resin_models_cuda", ignore=ign)
        .add_local_dir(RESIN / "deploy", f"{LIVE}/resin_deploy/deploy", ignore=ign)
        .add_local_dir(ROOT / "infra" / "io", f"{LIVE}/io", ignore=ign)
    )
    if IO is not None and (IO / "harness").is_dir():
        img = (
            img.add_local_dir(IO / "harness", f"{OBS}/harness", ignore=ign)
            .add_local_dir(IO / "taps" / "io_taps", f"{OBS}/taps/io_taps", ignore=ign)
            .add_local_dir(IO / "traces", f"{OBS}/traces", ignore=["ghcp/**", "demo.jsonl", "mooncake-*"])
        )
    return img


image = _build_image()


def _snapshot(repo: str, rev: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=rev, local_files_only=True)


def _spawn(argv: list[str], log: str, env: dict | None = None) -> subprocess.Popen:
    fh = open(log, "a", buffering=1)
    return subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})},
                            cwd="/tmp", start_new_session=True)


def _get(url: str, timeout: float = 3.0) -> tuple[int, bytes]:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except Exception as e:  # noqa: BLE001
        return 0, str(e).encode()


def _gpu_names() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def _engine_argv(ckpt: str, gmu: float, max_batch: int, moe: int, status: str, tap: int = 1) -> list[str]:
    return [VENV_PY, f"{LIVE}/io/serve_resin.py", "--checkpoint", ckpt, "--port", str(PORTS["engine"]), "--gmu",
            str(gmu), "--max-batch", str(max_batch), "--moe", str(moe), "--status", status, "--tap", str(tap)]


def _wait_ready(proc: subprocess.Popen, status_file: str, out: str, limit_s: float = 45 * 60) -> dict:
    deadline = time.time() + limit_s
    state: dict = {}
    while time.time() < deadline:  # engine start: load, JIT, graph capture, warmup
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited rc={proc.returncode}; see {out}/engine.log")
        try:
            state = json.loads(Path(status_file).read_text())
        except (OSError, json.JSONDecodeError):
            pass
        if state.get("state") == "ready" and _get(f"http://127.0.0.1:{PORTS['engine']}/v1/models")[0] == 200:
            return state
        time.sleep(3)
    raise TimeoutError(f"engine not ready after {limit_s / 60:.0f} min")


def _replay(w: str, d: str, speed: float, engine: subprocess.Popen, port: int, limit_s: float = 600) -> dict:
    p = _spawn([VENV_PY, "-m", "harness.replay", f"{OBS}/traces/{w}.jsonl", "--base", f"http://127.0.0.1:{port}",
                "--out", d, "--speed", str(speed)], f"{d}.log")
    deadline = time.time() + limit_s
    while p.poll() is None and time.time() < deadline:
        time.sleep(1)
        if engine.poll() is not None:
            raise RuntimeError(f"engine exited during load rc={engine.returncode}")
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
    try:
        return {"workload": w, **json.loads(Path(f"{d}/summary.json").read_text())}
    except (OSError, json.JSONDecodeError):
        return {"workload": w, "error": "no summary"}


def _stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@app.function(image=image, gpu="H200", cpu=8, memory=65536, timeout=3 * 3600, volumes=VOLUMES)
def observe(tag: str, minutes: float = 30.0, workloads: str = "chat agentic burst rag spec", speed: float = 4.0,
            gmu: float = 0.25, max_batch: int = 64, moe: int = 1, ab_rounds: int = 0,
            ab_workloads: str = "burst chat", ab_configs: str = "none,tap+moe") -> dict:
    """Serve gpt-oss-20b through Resin with the tap, run the load loop for `minutes`, keep the tunnel open."""
    import importlib
    sys.path.insert(0, f"{LIVE}/resin_deploy")
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    del importlib

    out = f"{RESULTS}/lane_d/{tag}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    gpus = _gpu_names()
    ckpt = _snapshot(*GPT_OSS_20B)
    token = secrets.token_urlsafe(24)
    procs: dict[str, subprocess.Popen] = {}
    report: dict = {"tag": tag, "gpus": gpus, "checkpoint": ckpt, "model": GPT_OSS_20B[0], "rev": GPT_OSS_20B[1]}
    status_file = "/tmp/io_engine_status.json"
    tap_env = {"IO_TAP_PORT": str(PORTS["tap"]), "IO_TAP_INSTANCE": "engine"}
    try:
        if ab_rounds:
            # Tap overhead, measured: the same engine and workloads, alternately without any tap and with the tap
            # plus GPU expert counting, a fresh engine process each time. No proxy yet: the replay goes straight
            # to the engine, so only the tap differs.
            ab = []
            flags = {"none": (0, 0), "tap": (1, 0), "tap+moe": (1, 1)}
            for r in range(ab_rounds):
                for cfg in ab_configs.split(","):
                    tap_on, moe_on = flags[cfg]
                    sf = f"/tmp/io_engine_status_ab{r}-{cfg}.json"
                    eng = _spawn(_engine_argv(ckpt, gmu, max_batch, moe_on, sf, tap=tap_on),
                                 f"{out}/engine_ab{r}-{cfg}.log", tap_env)
                    st = _wait_ready(eng, sf, out)
                    os.makedirs(f"{out}/ab", exist_ok=True)
                    for k, w in enumerate(ab_workloads.split()):  # k: a workload may repeat within one engine
                        res = _replay(w, f"{out}/ab/r{r}-{cfg}-{k}-{w}", speed, eng, PORTS["engine"])  # straight to the engine
                        ab.append({"round": r, "config": cfg, "tap": bool(tap_on), "moe": bool(moe_on),
                                   "ready_s": st.get("ready_s"), **res})
                        print(f"[io] ab r{r} {cfg} {w}: {json.dumps(res)[:240]}", flush=True)
                    _stop(eng)
            report["ab"] = ab
            if minutes <= 0:
                return report  # the finally block still writes the report and commits the volumes
        procs["engine"] = _spawn(_engine_argv(ckpt, gmu, max_batch, moe, status_file), f"{out}/engine.log", tap_env)
        procs["bridge"] = _spawn([VENV_PY, "-m", "harness.bridge", "--port", str(PORTS["bridge"]), "--tap-port",
                                  str(PORTS["tap"]), "--proxy", f"http://127.0.0.1:{PORTS['proxy']}", "--gpus", "0"],
                                 f"{out}/bridge.log", {"IO_BRIDGE_TOKEN": token})
        procs["proxy"] = _spawn([VENV_PY, "-m", "harness.proxy", "--upstream", f"http://127.0.0.1:{PORTS['engine']}",
                                 "--port", str(PORTS["proxy"]), "--events", f"{out}/proxy.jsonl"], f"{out}/proxy.log")
        with modal.forward(PORTS["bridge"]) as tunnel:
            rec = {"url": tunnel.url.replace("https://", "wss://", 1), "token": token, "tag": tag, "t": time.time(),
                   "state": "starting", "model": GPT_OSS_20B[0], "gpus": gpus}
            bridge_dict.put(tag, rec)
            bridge_dict.put("current", rec)
            print(f"[io] tunnel up for {tag}: feed published in Dict {DICT}", flush=True)
            state = _wait_ready(procs["engine"], status_file, out)
            report["engine"] = state
            print(f"[io] engine ready: {json.dumps(state)[:400]}", flush=True)
            bridge_dict.put(tag, {**rec, "state": "serving", "engine": state})
            bridge_dict.put("current", {**rec, "state": "serving", "engine": state})
            # load loop: the workloads in turn through the proxy, until the time is up
            end = time.time() + minutes * 60
            os.makedirs(f"{out}/load", exist_ok=True)
            runs, i = [], 0
            wl = workloads.split()
            while time.time() < end:
                w = wl[i % len(wl)]
                runs.append(_replay(w, f"{out}/load/{i:04d}-{w}", speed, procs["engine"], PORTS["proxy"],
                                    limit_s=max(60, end - time.time() + 120)))
                print(f"[io] {w}: {json.dumps(runs[-1])[:300]}", flush=True)
                i += 1
            report["load"] = runs
            _, health = _get(f"http://127.0.0.1:{PORTS['bridge']}/health?token={token}")
            report["bridge"] = json.loads(health or b"{}") if health.startswith(b"{") else health.decode()[:300]
            bridge_dict.put(tag, {**rec, "state": "ended", "engine": state})
            bridge_dict.put("current", {**rec, "state": "ended", "engine": state})
    except BaseException as e:  # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"[:1000]
        try:
            report["engine_log_tail"] = Path(f"{out}/engine.log").read_text()[-6000:]
        except OSError:
            pass
    finally:
        for p in procs.values():
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        report["minutes"] = round((time.time() - t0) / 60, 2)
        Path(f"{out}/report.json").write_text(json.dumps(report, indent=1, default=str))
        kernel_volume.commit()
        results_volume.commit()
    return report


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def check_image() -> dict:
    """CPU: build the image and import everything the GPU run needs."""
    import importlib
    import importlib.metadata as md
    out: dict = {"imports": {}, "versions": {}}
    for mod in ("torch", "flashinfer", "quack", "flash_attn.cute", "resin", "resin.server",
                "resin_models_cuda.gpt_oss.cuda", "deploy.models", "harness.bridge", "harness.proxy",
                "harness.replay", "io_taps.resin_tap", "pynvml", "aiohttp", "uvloop", "transformers"):
        try:
            importlib.import_module(mod)
            out["imports"][mod] = "ok"
        except Exception as e:  # noqa: BLE001
            out["imports"][mod] = f"{type(e).__name__}: {e}"[:400]
    for dist in ("torch", "flashinfer-python", "resin", "aiohttp", "nvidia-ml-py", "transformers"):
        try:
            out["versions"][dist] = md.version(dist)
        except Exception as e:  # noqa: BLE001
            out["versions"][dist] = f"missing ({type(e).__name__})"
    try:
        out["checkpoint"] = _snapshot(*GPT_OSS_20B)
        out["checkpoint_files"] = sorted(os.listdir(out["checkpoint"]))
    except Exception as e:  # noqa: BLE001
        out["checkpoint"] = f"{type(e).__name__}: {e}"[:300]
    return out
