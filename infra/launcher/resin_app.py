"""Job `resin`: the template engine (a Resin registry runner) brought up, gated and measured in one container.

resin_worker.py runs the engine: fidelity against the reference oracle on identical ids, the GSM8K subset, time
accounting (decode at batch 1 and at the top concurrency, one prefill chunk, per-kernel GPU time), then Resin's
OpenAI server. This function then drives the load harness (AgentX / fixed / trace) against it, one point per
concurrency, through the same harness and flags as the reference.

Sources: ARC_RESIN_SRC (a worktree root, e.g. a lane's) supplies engine/resin; default is main. Engine settings
(max_batch, chunk, gmu) are the model's Resin preset's (infra.launcher.registry); the optional arc_engine.json overrides
the engine config: {context, max_batch, chunk, gmu, prefix_cache, enable_overlap, draft_tokens, weight_quantization,
kv_cache_dtype, request_timeout_s, sigterm_drain_s, env:{...}}; weight_quantization and kv_cache_dtype are lossy (docs/quantization.md);
draft_tokens defaults to the registry preset's published drafter (published_drafter). The engine runs `topology`
(infra/launcher/layout.py: the run's saved layout, or the preset's) on every GPU of the job; a layout of N engine
copies runs N workers, each on its own GPUs, behind the session router (infra/launcher/router.py) on the job's port:
copy 0 is measured (fidelity, accuracy, time accounting), the others only serve, and the load runs through the router.
The load harness sees all of it as one server (Fleet): when any worker or the router ends, the point being measured has
failed. A restart (infra/launcher/loadgen.py) starts every copy and the router again, from the same config on the same
GPUs, and is refused when the engine that comes up is not the one that was measured.
The image's first layers are lane D's (infra/io/io_app.py, itself lane A's), so Modal reuses
their cached layers; the AgentX venv is pinned to the reference image's own (agentx_requirements.txt).
App name, GPU, timeout: env ARC_JOB_APP / ARC_JOB_GPU / ARC_JOB_TIMEOUT, set by infra.launcher.job before import.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import modal

from infra.launcher import outbox

ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(os.environ.get("ARC_RESIN_SRC") or ROOT)
RESIN = SRC_ROOT / "engine" / "resin"
HERE = Path(__file__).resolve().parent
def _resolve_io_repo() -> Path | None:
    """Optional inference-observe checkout (ARC_IO_REPO or sibling dir); never required to build or run."""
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


IO: Path | None = _resolve_io_repo()  # optional: harness (proxy, bridge, collector, advisor), taps
DEPS = "/opt/resin-deps"
SRC = "/opt/resin"
LIVE = "/opt/arc"
OBS = "/opt/io"
LIB = "/opt/arcl"
SYSTEM_PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
VENV_PY = f"{DEPS}/.venv/bin/python"
HF_MOUNT = "/hfcache"
KERNEL_MOUNT = "/cache/resin-kernels"
RESULTS = "/results"
PORT = 18100
DIAG_PORTS = {"tap": 18201, "bridge": 18250, "proxy": 18000, "collector": 18210, "collector_tap": 18211}
BRIDGE_DICT = "neon-arc-io-bridge"  # isolated feed registry for arc-neon

app = modal.App(os.environ.get("ARC_JOB_APP", "neon-arc-run-dev-resin"))
hf_volume = modal.Volume.from_name("arc-hf-cache", version=2)
kernel_volume = modal.Volume.from_name("neon-arc-kernels", create_if_missing=True, version=2)
results_volume = modal.Volume.from_name("neon-arc-results", create_if_missing=True, version=2)
KSTORE = "/kstore"  # tensors of recorded op calls by content (kernel_trace STORE_MIN), mounted read-only in the loop's boxes
kstore_volume = modal.Volume.from_name("neon-arc-kstore", create_if_missing=True, version=2)
VOLUMES = {HF_MOUNT: hf_volume, KERNEL_MOUNT: kernel_volume, RESULTS: results_volume, KSTORE: kstore_volume}
GPU = os.environ.get("ARC_JOB_GPU", "H200:1")
NGPU = int(GPU.split(":")[1]) if ":" in GPU else 1
TIMEOUT = int(os.environ.get("ARC_JOB_TIMEOUT", "3600"))
FAMILY = os.environ.get("ARC_JOB_FAMILY", "")  # the model family the job runs (infra/launcher/job.py)
HOPPER_REVS = {"deep_select": "bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18",  # the pins of infra/h200/resin_app.py
               "flash_mla_sm90": "15f13e5030374295491c5ce31b02d7e63a7772c6"}
# What this module reads when it is imported again inside the container: without it the container takes the defaults above
# (one GPU, one hour) whatever was asked for.
CONTAINER_ENV = {
    "ARC_JOB_GPU": GPU,
    "ARC_JOB_TIMEOUT": str(TIMEOUT),
    "ARC_JOB_FAMILY": FAMILY,
    "ARC_JOB_HOST_TIER_GB": os.environ.get("ARC_JOB_HOST_TIER_GB", "0"),
}
# DeepSeek keeps about 200 GB of lookup tables in host memory, besides what the workers use
HOST_TIER_MIB = int(float(os.environ.get("ARC_JOB_HOST_TIER_GB") or 0) * 1024)  # a setting's host prefix tier (pinned)
MEMORY = (max(65536 * NGPU, 327680 if FAMILY == "deepseek_v41" else 0) + HOST_TIER_MIB, 196608 * NGPU + HOST_TIER_MIB)


def _runtime_env() -> dict[str, str]:
    # identical to infra/io/io_app.py's, so the cached layer is shared
    sys.path.insert(0, str(RESIN))
    try:
        from deploy.jit_cache import KERNEL_CACHE_ENV, KERNEL_CACHE_ROOT
    finally:
        sys.path.pop(0)
    return {**KERNEL_CACHE_ENV, "MAX_JOBS": "12", "CMAKE_BUILD_PARALLEL_LEVEL": "12",
            # Humming JIT-compiles its expert GEMMs at load: keep them with the ABI-scoped kernel caches
            "HUMMING_CACHE_DIR": f"{KERNEL_CACHE_ROOT}/humming",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{HF_MOUNT}/hf",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": f"{LIVE}/models_cuda:{LIVE}/resin_deploy:{OBS}:{OBS}/taps:{LIVE}/io"}


def _hopper_kernels(image: modal.Image) -> modal.Image:
    """DeepSeek-V4.1's two kernel libraries built for Hopper, as infra/h200's image builds them (its v2 recipe). Only a
    DeepSeek job carries them, so every other model keeps its image."""
    if FAMILY != "deepseek_v41":
        return image
    k = f"{KERNEL_MOUNT}"
    return (
        image.add_local_dir(ROOT / "infra" / "h200" / "patches", "/opt/arc-patches", copy=True)
        .run_commands(
            "mkdir -p /opt/arc-bin && printf '#!/bin/sh\\nexit 0\\n' > /opt/arc-bin/lspci && chmod +x /opt/arc-bin/lspci",
            "git clone https://github.com/deepseek-ai/DeepSelect /opt/src/DeepSelect",
            f"cd /opt/src/DeepSelect && git checkout {HOPPER_REVS['deep_select']} && git submodule update --init --recursive",
            f"{VENV_PY} /opt/arc-patches/patch_deepselect_sm90.py /opt/src/DeepSelect",
            "cd /opt/src/DeepSelect && PATH=/opt/arc-bin:$PATH DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA "
            "DEEP_SELECT_DISABLE_REG_SPILL_CHECK=1 MAX_JOBS=8 NVCC_THREADS=4 python setup.py bdist_wheel "
            f"> /opt/deepselect_build.log 2>&1 && uv pip install --python {VENV_PY} --no-deps dist/*.whl",
        )
        .run_commands(
            "git clone https://github.com/deepseek-ai/FlashMLA /opt/src/FlashMLA-sm90",
            f"cd /opt/src/FlashMLA-sm90 && git checkout {HOPPER_REVS['flash_mla_sm90']} && git submodule update --init csrc/cutlass",
            f"{VENV_PY} /opt/arc-patches/patch_flashmla_sm90.py /opt/src/FlashMLA-sm90",
            "cd /opt/src/FlashMLA-sm90 && CPLUS_INCLUDE_PATH=/usr/local/cuda/targets/x86_64-linux/include/cccl "
            "NVCC_APPEND_FLAGS='-I/usr/local/cuda/targets/x86_64-linux/include/cccl' FLASH_MLA_DISABLE_SM100=1 "
            f"MAX_JOBS=8 NVCC_THREADS=4 uv pip install --python {VENV_PY} --no-build-isolation --no-deps . "
            "> /opt/flashmla_sm90_build.log 2>&1",
        )
        .env({"DG_JIT_CACHE_DIR": f"{k}/deep_gemm", "TILELANG_CACHE_DIR": f"{k}/tilelang", "TVM_FFI_CACHE_DIR": f"{k}/tvm-ffi",
              "CUDA_TILE_CACHE_DIR": f"{k}/cutile-python"})
    )


def _build_image() -> modal.Image:
    ign = ["**/__pycache__", "**/*.py[co]"]
    base = (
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
        .run_commands(f"uv pip install --python {VENV_PY} 'aiohttp>=3.13' 'uvloop>=0.21' 'nvidia-ml-py>=12'")
    )
    img = (
        _hopper_kernels(base)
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
        # lane P: the AgentX harness, pinned to the reference image's venv
        .add_local_file(HERE / "agentx_requirements.txt", "/opt/agentx-requirements.txt", copy=True)
        .run_commands("python -m venv /opt/agentx && /opt/agentx/bin/pip install -q -r /opt/agentx-requirements.txt")
        # Hopper expert GEMMs: humming-kernels, the JIT mixed-precision GEMM library vLLM runs MoE experts with on
        # Hopper (Apache-2.0, github.com/vllm-project/humming); the same pin as infra/h200's image. No import here:
        # importing torch under this environment creates cache folders in the kernel volume's mount point, which must
        # stay empty in the image (check() imports humming.forward instead).
        .run_commands(f"uv pip install --python {VENV_PY} --no-deps humming-kernels==0.1.19")
        # live sources, mounted at start (no rebuild on edit)
        .add_local_dir(RESIN / "models/cuda/resin_models_cuda", f"{LIVE}/models_cuda/resin_models_cuda", ignore=ign)
        .add_local_dir(RESIN / "deploy", f"{LIVE}/resin_deploy/deploy", ignore=ign)
        .add_local_dir(HERE, LIB, ignore=ign)
        .add_local_file(ROOT / "arc" / "agentx_metrics.py", f"{LIB}/agentx_metrics.py")
        .add_local_file(ROOT / "arc" / "profile_phase.py", f"{LIB}/profile_phase.py")
        .add_local_file(ROOT / "arc" / "step_structure.py", f"{LIB}/step_structure.py")
        .add_local_file(ROOT / "arc" / "comm_skew.py", f"{LIB}/comm_skew.py")
        .add_local_file(ROOT / "arc" / "comm_accounting.py", f"{LIB}/comm_accounting.py")
        .add_local_file(ROOT / "infra" / "launcher" / "route_counts.py", f"{LIB}/route_counts.py")
        .add_local_file(ROOT / "arc" / "profile_groups.json", f"{LIB}/profile_groups.json")
    )
    if IO is not None and (IO / "harness").is_dir() and (IO / "taps" / "io_taps").is_dir():
        img = (
            img.add_local_dir(IO / "harness", f"{OBS}/harness", ignore=ign)
            .add_local_dir(IO / "taps" / "io_taps", f"{OBS}/taps/io_taps", ignore=ign)
        )
    return img


image = _build_image()
WORK = "/tmp/resin_job"  # the resin job's working folder in its container
DEFAULT_ENGINE = {"prefix_cache": True, "enable_overlap": True, "draft_tokens": 0,
                  "request_timeout_s": None, "sigterm_drain_s": None}  # None: the engine's default
SETTINGS = ("max_batch", "chunk", "gmu")  # from the model's preset unless arc_engine.json sets them


def engine_config(ctx: int, preset: dict, drafter: dict, overrides: dict, topology: dict | None) -> dict:
    """The worker's engine config: the preset's settings, its published drafter, then arc_engine.json; where each
    setting came from; and the topology to run."""
    over = {k: v for k, v in (overrides or {}).items() if k != "env"}
    return {"context": ctx, **DEFAULT_ENGINE, **{k: preset[k] for k in SETTINGS}, **drafter, **over,
            "topology": topology,
            "settings_source": {k: "arc_engine.json" if k in over else "preset" for k in SETTINGS}}


def copy_gpus(topology: dict | None, ngpu: int) -> list[list[int]]:
    """Each engine copy's GPUs: copy i takes the i-th block of world_size GPUs (one copy on all GPUs by default)."""
    t = topology or {}
    copies, world = int(t.get("copies") or 1), int(t.get("world_size") or ngpu)
    if copies * world != ngpu:
        raise ValueError(f"{copies} engine copies of {world} GPU(s) need {copies * world} GPUs; the job has {ngpu}")
    return [list(range(i * world, (i + 1) * world)) for i in range(copies)]


def router_argv(copies: int, work: str) -> list[str]:
    """The session router (infra/launcher/router.py, lane G5's) on PORT in front of the copies on PORT+1.., so the
    load harness sees one engine: sessions stay on their copy (its prefix cache), new ones go to the least busy, and
    a copy that goes down ends the router (the job must not measure fewer copies than the layout)."""
    ups = [x for i in range(copies) for x in ("--upstream", f"c{i}=http://127.0.0.1:{PORT + 1 + i}")]
    return [VENV_PY, f"{LIB}/router.py", "--port", str(PORT), *ups, "--policy", "least", "--require-all",
            "--exit-on-down", "--stats-file", f"{work}/router_stats.json", "--log", f"{work}/router.jsonl",
            "--log-request-ids"]


# The longest a model may stay in "loading" before the job gives up, per family; families not listed wait for the job's own
# limit. DeepSeek on 4x H200: every load in our logs took 129 to 542 s (the last file reads included).
LOAD_LIMIT_S = {"deepseek_v41": 1200.0}
LOAD_TELL_S = 125.0  # how often a load prints where it is (the ranks save their stacks every 120 s)


def _read_gb(pid: int | None) -> float | None:
    """What a process has read from files so far, as the kernel counts it; None when it can't be known."""
    try:
        rows = dict(ln.split(": ") for ln in Path(f"/proc/{pid}/io").read_text().splitlines())
        return round(int(rows["rchar"]) / 1e9, 2)
    except (OSError, ValueError, KeyError):
        return None


def _memory_gb() -> dict:
    """The container's memory in use, from whichever of the kernel's files is there."""
    out: dict = {}
    for name, path in (("cgroup", "/sys/fs/cgroup/memory.current"), ("cgroup", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            out.setdefault(name, round(int(Path(path).read_text()) / 1e9, 1))
        except (OSError, ValueError):
            continue
    try:
        info = dict(ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines())
        out.update({k.lower(): round(int(info[k].split()[0]) / 1e6, 1) for k in ("MemTotal", "MemAvailable", "Shmem") if k in info})
    except (OSError, ValueError, IndexError):
        pass
    return out


def print_load(directory: str, since_s: float) -> None:
    """Where the load is, on Modal's own output: a container that is killed loses its files, not what it printed. The stacks
    are cut to the lines that name code."""
    try:
        print(f"[load] {since_s:.0f} s: memory GB {json.dumps(_memory_gb())}", flush=True)
        for rank, r in load_report(directory).items():
            stage = r["stages"][-1] if r["stages"] else ["none", 0]
            print(f"[load] {rank}: {stage[0]} since {stage[1]} s, read {r['read_gb']} GB", flush=True)
            for ln in [x for x in r["stack"].splitlines() if x.strip().startswith(("File", "Thread", "Current"))][-40:]:  # the main thread comes last
                print(f"[load] {rank}   {ln.strip()[:180]}", flush=True)
    except Exception as e:  # noqa: BLE001 - a report about a load may never end it
        print(f"[load] report failed: {type(e).__name__}: {e}", flush=True)


def load_report(directory: str) -> dict:
    """Where each rank was when the load stopped: its stages with their times, and its last saved Python stack."""
    out: dict = {}
    for f in sorted(Path(directory).glob("load_rank*.json")):
        rows = []
        for ln in f.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        stack = f.with_suffix(".stack")
        text = stack.read_text(errors="replace") if stack.exists() else ""
        pid = next((r["pid"] for r in reversed(rows) if r.get("pid")), None)
        out[f.stem.removeprefix("load_")] = {"stages": [[r["stage"], r["at_s"]] for r in rows], "read_gb": _read_gb(pid),
                                             "stack": text[max(0, text.rfind("Timeout (")):][-20000:]}
    return out


def _wait_state(proc: subprocess.Popen, status_path: str, deadline: float, name: str = "worker",
                t0: float | None = None, load_limit_s: float | None = None) -> dict:
    """A worker's last status once it serves, fails or exits, or the deadline passes; `exited` is its exit code when it
    has ended. `name` and `t0` label the log. A worker still "loading" after `load_limit_s` ends the wait: `load_stalled`
    says how long it had been."""
    state: dict = {}
    last, t0 = "", time.time() if t0 is None else t0
    began = told = time.time()
    while time.time() < deadline and proc.poll() is None:
        try:
            state = json.loads(Path(status_path).read_text())
        except (OSError, json.JSONDecodeError):
            pass
        if state.get("state") != last:
            last = state.get("state", "")
            print(f"[resin] {name}: {last} at {time.time() - t0:.0f} s", flush=True)
        if state.get("state") in ("serving", "error", "done"):  # done: a profile-phase engine has finished and closed
            break
        loading = load_limit_s and state.get("state") in (None, "loading")
        starting = load_limit_s and state.get("state") in (None, "loading", "capturing")
        if starting and time.time() - told >= min(LOAD_TELL_S, load_limit_s / 2):
            told = time.time()
            print_load(os.path.dirname(status_path), told - began)
        if loading and time.time() - began > load_limit_s:
            state = {**state, "load_stalled": round(time.time() - began)}
            print_load(os.path.dirname(status_path), time.time() - began)
            print(f"[resin] {name}: still loading after {state['load_stalled']} s, giving up", flush=True)
            break
        time.sleep(min(3, max(0.05, (load_limit_s or 60) / 20)))
    return state if proc.poll() is None else {**state, "exited": proc.returncode}


def _wait_http(url: str, tries: int = 60) -> bool:
    import urllib.request
    for _ in range(tries):  # the HTTP server binds right after the status flips
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return False


def published_drafter(model_key: str) -> dict:
    """The registry preset's published speculative decoding, as an engine default: {"draft_tokens": n} when the
    preset names a drafter that its checkpoint bundles (an assistant checkpoint in a separate repository is not
    fetched by this job), else {}. arc_engine.json overrides it. Speculative decoding is lossless in distribution,
    so the fidelity gate still judges the target model."""
    from deploy.models import get_model

    spec = get_model(model_key)
    return {"draft_tokens": spec.draft_tokens} if spec.draft_tokens and spec.assistant is None else {}


def _gpu_names() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def _arch_env(gpu_names: list[str]) -> dict[str, str]:
    """Compile target and kernel-cache namespace for the GPUs this container got. The image bakes SM90's
    (_runtime_env); on another arch the engine must neither compile for SM90 nor load SM90 objects. {} for a GPU
    the engine has no compile target for (deploy.models.GPU_ARCH)."""
    from deploy.jit_cache import KERNEL_CACHE_MOUNT, kernel_cache_env
    from deploy.models import GPU_ARCH, gpu_from_device_name

    gpu = gpu_from_device_name(gpu_names[0]) if gpu_names else None
    if gpu is None:
        return {}
    env = kernel_cache_env(GPU_ARCH[gpu])
    env["HUMMING_CACHE_DIR"] = f"{KERNEL_CACHE_MOUNT}/{env['RESIN_KERNEL_CACHE_ABI']}/humming"
    return env


def _snapshot(repo: str, rev: str | None) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=rev, local_files_only=True)


def _group_alive(pgid: int) -> bool:
    """Whether a process group still has a running process (one that has exited but waits to be collected does not
    count)."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            rest = stat.read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if rest[2] == str(pgid) and rest[0] not in "ZX":
            return True
    return False


def _stop(*procs: subprocess.Popen) -> None:
    """Stop each process and everything in its group, together: SIGTERM, then SIGKILL for what is left after a minute.
    A worker's GPU processes can outlive the worker, and a restart needs their GPUs and ports free."""
    for sig, wait_s in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        until = time.time() + wait_s
        for p in procs:
            try:
                p.wait(timeout=max(0.1, until - time.time()))
            except subprocess.TimeoutExpired:
                continue
            while sig == signal.SIGKILL and _group_alive(p.pid) and time.time() < until:
                time.sleep(0.2)


MEASURED = ("deployment", "numerics", "fp8_weights", "max_batch_tokens")  # what a worker records about its engine


def other_engine(measured: dict, now: dict) -> str | None:
    """Why a restarted worker's engine is not the one the job measured (its topology, engine settings or numerics, as
    each worker recorded them), or None."""
    diff = [k for k in MEASURED if measured.get(k) != now.get(k)]
    return f"its {', '.join(diff)} differ from the measured engine's: {[(measured.get(k), now.get(k)) for k in diff]}" \
        if diff else None


def host_tier_counters(fleet) -> dict | None:
    """The host tier's copy counters (resin_worker.watch_host_tier: copies, bytes, seconds per direction, most queued)
    from the live worker's result file, read when a load's point is taken: the worker writes them every few seconds
    while it serves and the job never re-reads that file otherwise. None without a tier or a file."""
    try:
        return json.loads(Path(fleet.cfgs[0]["result"]).read_text()).get("host_tier")
    except (OSError, ValueError, IndexError, KeyError, AttributeError):
        return None


class Fleet:
    """One start of the engine: a worker per copy and, in front of several copies, the session router. To the load
    harness it is one process (poll): it has ended as soon as any part has, because a layout of N copies must never be
    measured on fewer. `passes` False starts an engine that only serves: the same config, without the gate's work."""

    def __init__(self, cfg: dict, parts: list[list[int]], work: str, env: dict, log, passes: bool = True):
        self.parts, self.work, self.env, self.log = parts, work, env, log
        self.many = len(parts) > 1
        self.router: subprocess.Popen | None = None
        self.cfgs: list[dict] = []
        self.workers: list[subprocess.Popen] = []
        self.logs: list = []  # copy 0 and the router write to `log`; every other copy to its own file
        self.stopped = False
        try:
            for i in range(len(parts)):
                self._start(i, cfg, passes)
        except BaseException:
            self.stop()  # never leave a half-started engine on the GPUs
            raise

    def _start(self, i: int, cfg: dict, passes: bool) -> None:
        d = self.work if i == 0 else f"{self.work}/copy{i}"
        os.makedirs(d, exist_ok=True)
        c = {**cfg, "port": PORT + 1 + i if self.many else PORT, "status": f"{d}/status.json",
             "result": f"{d}/result.json"}
        if i or not passes:  # copy 0 of the job's first start is the one measured
            c.update(passes=False, oracle_dir=None, gsm8k={}, evals={}, profile=False, fidelity_dir=None)
        Path(f"{d}/worker.json").write_text(json.dumps(c))
        if i:
            self.logs.append(open(f"{d}/worker.log", "a", buffering=1))
        env = {**self.env, "CUDA_VISIBLE_DEVICES": ",".join(map(str, self.parts[i]))} if self.many else self.env
        self.cfgs.append(c)
        wrap = list((c.get("profile_phase") or {}).get("wrap_argv") or []) if i == 0 else []
        self.workers.append(subprocess.Popen(
            wrap + [VENV_PY, f"{LIB}/resin_worker.py", "--config", f"{d}/worker.json"],
            stdout=self.logs[-1] if i else self.log, stderr=subprocess.STDOUT, env=env, cwd="/tmp",
            start_new_session=True))

    def wait(self, i: int, deadline: float, t0: float) -> dict:
        return _wait_state(self.workers[i], self.cfgs[i]["status"], deadline, f"copy {i}" if self.many else "worker", t0,
                           load_limit_s=LOAD_LIMIT_S.get(FAMILY))

    def result(self, i: int) -> dict:
        try:
            return json.loads(Path(self.cfgs[i]["result"]).read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    def route(self) -> bool:
        """Start the session router in front of the copies; False when it never reported every copy ready."""
        self.router = subprocess.Popen(router_argv(len(self.parts), self.work), stdout=self.log,
                                       stderr=subprocess.STDOUT, env=self.env, cwd="/tmp", start_new_session=True)
        return _wait_http(f"http://127.0.0.1:{PORT}/health")

    def _ends(self) -> list[tuple[str, int]]:
        named = [(f"engine copy {i}" if self.many else "the worker", p) for i, p in enumerate(self.workers)]
        named += [("the session router", self.router)] if self.router else []
        return [(name, p.returncode) for name, p in named if p.poll() is not None]

    def poll(self) -> int | None:
        return next((rc for _, rc in self._ends()), None)

    def ended(self) -> str:
        """Which parts have ended, in words ("" while all run)."""
        return ", ".join(f"{name} exited rc={rc}" for name, rc in self._ends())

    def stop(self) -> None:
        if not self.stopped:  # once: a process id may belong to something else later
            self.stopped = True
            _stop(*([self.router] if self.router else []), *self.workers)


def _diagnostic(base_cfg: dict, work: str, concs: list[int], diag_s: int, mode: str, workload: dict,
                trace_text: str | None, repo: str, ckpt: str, ctx: int, run_id: str, env: dict, files: dict) -> dict:
    """After the scored work: a fresh engine with inference-observe's tap (steps + expert counting), its proxy in
    front, bridge -> in-container collector recording collector.jsonl, a short load at the top concurrency, then the
    advisor's detectors and the signals (infra/launcher/diag.py). The bridge is also published through a tunnel
    under Modal Dict arc-io-bridge key run-<rid>, so Plate I can watch it live."""
    import gzip
    import secrets

    import diag as diag_mod
    import loadgen

    if not Path(f"{OBS}/harness").is_dir():
        return {"skipped": "inference-observe not bundled in this image (set ARC_IO_REPO to enable diagnostic tap)"}

    d = f"{work}/diag"
    os.makedirs(d, exist_ok=True)
    cfg = {**base_cfg, "status": f"{d}/status.json", "result": f"{d}/result.json", "tap": True, "moe": True,
           "oracle_dir": None, "gsm8k": {}, "profile": False}
    Path(f"{d}/worker.json").write_text(json.dumps(cfg))
    token = secrets.token_urlsafe(24)
    P = DIAG_PORTS
    # every concurrency point of the workload, each in its own window, so the time accounting has one regime share
    # per point (the windows' wall-clock bounds are passed to the analysis); diag_s is split across them
    per_s = max(120, diag_s // max(1, len(concs)))
    out: dict = {"diag_s": per_s * len(concs), "conc": concs, "ports": P, "windows": []}
    procs: dict[str, subprocess.Popen] = {}

    def spawn(name: str, argv: list[str], extra: dict | None = None) -> None:
        fh = open(f"{d}/{name}.log", "a", buffering=1)
        procs[name] = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env={**env, **(extra or {})},
                                       cwd="/tmp", start_new_session=True)

    t0 = time.time()
    key = f"run-{run_id}"
    bridge_dict = modal.Dict.from_name(BRIDGE_DICT, create_if_missing=True)
    try:
        spawn("engine", [VENV_PY, f"{LIB}/resin_worker.py", "--config", f"{d}/worker.json"],
              {"IO_TAP_PORT": str(P["tap"]), "IO_TAP_INSTANCE": "engine", "IO_RESIN_MOE": "1"})
        spawn("bridge", [VENV_PY, "-m", "harness.bridge", "--port", str(P["bridge"]), "--tap-port", str(P["tap"]),
                         "--proxy", f"http://127.0.0.1:{P['proxy']}", "--gpus", ",".join(map(str, range(NGPU)))],
              {"IO_BRIDGE_TOKEN": token})
        spawn("proxy", [VENV_PY, "-m", "harness.proxy", "--upstream", f"http://127.0.0.1:{PORT}", "--port",
                        str(P["proxy"]), "--events", f"{d}/proxy.jsonl"])
        spawn("collector", [VENV_PY, "-m", "harness.collector", "--engine", "resin", "--remote",
                            f"ws://127.0.0.1:{P['bridge']}/feed?token={token}", "--port", str(P["collector"]),
                            "--tap-port", str(P["collector_tap"]), "--out", d, "--model", repo,
                            "--label", f"Resin diagnostic pass · run {run_id}"])
        with modal.forward(P["bridge"]) as tunnel:
            rec = {"url": tunnel.url.replace("https://", "wss://", 1), "token": token, "tag": key, "t": time.time(),
                   "state": "starting", "model": repo, "run": run_id}
            try:
                bridge_dict.put(key, rec)
                out["feed"] = {"dict": BRIDGE_DICT, "key": key}
            except Exception as e:  # noqa: BLE001 - live viewing is optional
                out["feed_error"] = str(e)[:200]
            st: dict = {}
            deadline = time.time() + 1800
            while time.time() < deadline:
                if procs["engine"].poll() is not None:
                    raise RuntimeError(f"diagnostic engine exited rc={procs['engine'].returncode}")
                try:
                    st = json.loads(Path(cfg["status"]).read_text())
                except (OSError, json.JSONDecodeError):
                    pass
                if st.get("state") in ("serving", "error"):
                    break
                time.sleep(3)
            if st.get("state") != "serving":
                raise RuntimeError(f"diagnostic engine did not serve: {st}")
            out["ready_s"] = st.get("ready_s")
            try:
                bridge_dict.put(key, {**rec, "state": "serving"})
            except Exception:  # noqa: BLE001
                pass
            time.sleep(5)  # collector connected, tap hello through
            trace_file = None
            if trace_text:
                trace_file = f"{d}/trace.jsonl"
                Path(trace_file).write_text(trace_text)
            out["load"] = []
            for c in concs:
                a = loadgen.argv(url=f"http://127.0.0.1:{P['proxy']}", model=repo, tokenizer=ckpt, conc=c,
                                 duration=per_s, mode=mode, workload=loadgen.windowed(workload, per_s), context=ctx,
                                 out_dir=f"{d}/load-c{c}/aiperf_artifacts", metrics_url=None, trace_file=trace_file)
                t_start = time.time_ns()
                diag_dl = time.time() + max(300, per_s * 2 + 120)
                r = loadgen.run(a, f"{d}/load-c{c}", alive=lambda: procs["engine"].poll() is None,
                                deadline=diag_dl, hard_deadline=diag_dl + 120)
                time.sleep(3)  # the last steps of this point reach the collector
                out["windows"].append({"conc": c, "t0_ns": t_start, "t1_ns": time.time_ns()})
                out["load"].append({"conc": c, "rc": r["rc"], "minutes": r["minutes"], "failure": r["failure"],
                                    "replay": r.get("replay"),
                                    "tail": r["tail"][-1500:] if r["rc"] else None})
                if r["failure"] and r["failure"]["class"] in loadgen.ENGINE_FAILURES:
                    raise RuntimeError(f"diagnostic engine failed during the c{c} load: {r['failure']['detail']}")
            try:
                bridge_dict.put(key, {**rec, "state": "ended"})
            except Exception:  # noqa: BLE001
                pass
    finally:
        for name in ("collector", "proxy", "bridge", "engine"):
            if name in procs:
                _stop(procs[name])
    try:
        out.update(diag_mod.analyze(d, out["windows"]))
    except Exception as e:  # noqa: BLE001 - keep the recordings even if the analysis fails
        out["analysis_error"] = f"{type(e).__name__}: {e}"[:1500]
    out["minutes"] = round((time.time() - t0) / 60, 2)
    for name in ("collector.jsonl", "proxy.jsonl"):
        p = Path(d) / name
        if p.exists():
            files[f"diag/{name}.gz"] = gzip.compress(p.read_bytes())
    for name in ("engine.log", "collector.log", "proxy.log", "bridge.log"):
        p = Path(d) / name
        if p.exists():
            files[f"diag/{name}"] = p.read_bytes()[-500_000:]
    return out


if (SRC_ROOT / "arc_kernels").is_dir():  # the kernel loop's kernels and site map (infra/launcher/kernel_slots.py)
    image = image.add_local_dir(SRC_ROOT / "arc_kernels", f"{LIVE}/arc_kernels")


def _to_kstore(folder: Path) -> dict:
    """The recorded calls' large tensors (kernel_trace STORE_MIN), by content, onto the arc-kstore volume: a file already
    there is the same bytes (its name is their sha256). They stay off the job's result, which travels home."""
    out = {"files": 0, "bytes": 0, "new": 0}
    if not folder.is_dir():
        return out
    for f in sorted(folder.glob("*.npy")):
        if f.name.endswith(".part.npy"):
            continue
        dst = Path(KSTORE) / f.name
        out["files"] += 1
        out["bytes"] += f.stat().st_size
        if not dst.exists():
            tmp = dst.with_name(f".{f.name}.part")
            shutil.copyfile(f, tmp)
            tmp.rename(dst)
            out["new"] += 1
    if out["new"]:
        kstore_volume.commit()
    return out


def _gpu_memory() -> list[dict]:
    """Free and total memory of each GPU now, in MiB, as nvidia-smi reports it."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = [ln.split(",") for ln in out.splitlines() if ln.strip()]
    return [{"free_mib": int(f), "total_mib": int(t)} for f, t in rows]


def _ask(base: str, model: str, item: dict) -> dict:
    """One streamed chat answer: its text, the time of its first token and the server's own token counts."""
    import urllib.request
    body = {"model": model, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0.0,
            "max_tokens": int(item.get("max_tokens", 160)), "messages": [{"role": "user", "content": item["text"]}]}
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    out: dict = {"name": item["name"]}
    t = time.time()
    text, first = [], None
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                out["usage"] = ev.get("usage") or out.get("usage")
                for ch in ev.get("choices") or []:
                    d = (ch.get("delta") or {}).get("content") or ""
                    if d and first is None:
                        first = time.time() - t
                    text.append(d)
    except Exception as e:  # noqa: BLE001 - a failed question is a failed question, not a failed job
        out["error"] = f"{type(e).__name__}: {e}"[:400]
    out.update(first_token_s=None if first is None else round(first, 3), seconds=round(time.time() - t, 3), text="".join(text))
    return out


def _probe(base: str, model: str, items: list) -> list:
    """The questions, all asked at once (each as its own user)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(items)) as ex:
        return list(ex.map(lambda i: _ask(base, model, i), items))


@app.function(image=image, gpu=GPU, cpu=8.0 * NGPU, memory=MEMORY, timeout=TIMEOUT,
              volumes=VOLUMES, env=CONTAINER_ENV)
@outbox.durable(results_volume, RESULTS)
def resin(model_key: str, repo: str, revision: str | None, ctx: int, oracle_files: dict, gsm: dict, conc: list[int],
          duration: int, mode: str, workload: dict, trace_text: str | None, threshold: float, overrides: dict,
          profile: bool = True, ref_accuracy: dict | None = None, diagnostic: bool = False, diag_s: int = 300,
          run_id: str = "dev", evals: dict | None = None, topology: dict | None = None, preset: dict | None = None,
          reliability: dict | None = None, probe: list | None = None, fresh_per_load: bool = False,
          profile_phase: dict | None = None, step_prompt_tokens: int | None = None, step_batches: list[int] | None = None,
          step_prefill_depths: list[int] | None = None, step_decode: list[list[int]] | None = None,
          overhead_ab: dict | None = None,
          capture: str = "off", comm_windows: bool = False, route_counts: bool = False,
          step_prompts: list[list[int]] | None = None) -> dict:
    """capture (a load's records, infra/launcher/step_recorder.py): "full" (the engine's request log and step telemetry,
    and the runner's step recorder), "engine" (the engine's own records only), "off" (the default until their overhead
    is measured within noise). overhead_ab (resin_worker.overhead_ab): no load and no gate checks; the step recorder is
    attached switched off, and the same step shapes are timed with it off and on (the GSM8K prompts, when given, are
    only the text the shapes read)."""
    sys.path.insert(0, f"{LIVE}/resin_deploy")
    sys.path.insert(0, LIB)
    seen = len(_gpu_names())
    if seen != NGPU:  # a count that is wrong here would also be wrong in every per-GPU number below
        return {"error": f"the job was started for {NGPU} GPU(s) and the container has {seen}", "points": [], "files": {}}
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches

    import loadgen
    import points

    os.environ.update(_arch_env(_gpu_names()))  # before any cache is touched or kernel compiled
    scope_host_object_caches(KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    t0 = time.time()
    work = WORK
    os.makedirs(f"{work}/oracle/oracle", exist_ok=True)
    for rel, b in (oracle_files or {}).items():
        Path(f"{work}/oracle/{rel}").parent.mkdir(parents=True, exist_ok=True)
        Path(f"{work}/oracle/{rel}").write_bytes(b)
    ckpt = _snapshot(repo, revision)
    eng = engine_config(ctx, preset, published_drafter(model_key), overrides, topology)
    env_over = {str(k): str(v) for k, v in ((overrides or {}).get("env") or {}).items()}
    top = max(conc) if conc else 1
    parts = copy_gpus(topology, NGPU)
    many = len(parts) > 1  # engine copies behind the session router; copy 0 is measured, the others serve
    cfg = {"model": model_key, "checkpoint": ckpt, "engine": eng, "port": PORT, "lib": LIB, "threshold": threshold,
           "oracle_dir": f"{work}/oracle" if oracle_files else None, "gsm8k": gsm or {}, "evals": evals or {},
           "k": 20,
           "top_batch": min(top, eng["max_batch"]), "profile": profile, "fidelity_dir": f"{work}/fidelity", "flags": env_over,
           "step_prompt_tokens": step_prompt_tokens, "step_batches": step_batches, "step_prefill_depths": step_prefill_depths,
           "step_decode": step_decode,
           **({"step_prompts": step_prompts} if step_prompts else {}),
           # each measured regime once more with every GPU recorded, for its comm accounting (arc/comm_accounting.py)
           **({"comm_windows": {"folder": f"{work}/comm"}} if comm_windows and NGPU > 1 else {}),
           # routed-expert counts per measured regime (infra/launcher/route_counts.py; the expert placement planner)
           **({"route_counts": True} if route_counts else {}),
           # every engine start that serves a load records its requests and steps (infra/launcher/step_recorder.py)
           "capture": capture if conc and capture in ("full", "engine") else None}
    if overhead_ab:  # the step recorder's cost: the same step shapes with it off and on, in one engine; no load
        cfg.update(oracle_dir=None, evals={}, profile=False, capture="switch", overhead_ab=overhead_ab)
        conc = []
    if profile_phase:  # the profile phase: the scenarios only, no gate work and no load
        folder = f"{RESULTS}/profile/{run_id}/{profile_phase['tag']}"
        os.makedirs(folder, exist_ok=True)
        # every scenario reads prompts in the engine's own pieces (2026-12-03: 4,096 was assumed; Inkling reads 8,192)
        scens = [{**sc, "chunk": int(eng["chunk"])} for sc in profile_phase.get("scenarios") or []]
        cfg.update(oracle_dir=None, gsm8k={}, evals={}, profile=False,
                   profile_phase={**profile_phase, "scenarios": scens, "folder": folder,
                                  "wrap_argv": tool_argv(profile_phase.get("tool"), folder,
                                                         profile_phase.get("ncu_kernels"))})
        conc = []
    gpus = _gpu_names()
    report: dict = {"gpus": gpus, "engine_config": {**eng, "env": env_over}, "checkpoint": ckpt, "points": [],
                    "files": {}, "ref_accuracy": ref_accuracy}
    outbox.watch(report)  # each load's point and files reach the volume as they land (infra/launcher/outbox.py)
    outbox.mirror_dir(work, exclude=("oracle",))  # the whole folder but the inputs, checked by a manifest
    log = open(f"{work}/worker.log", "a", buffering=1)
    outbox.mirror(f"{work}/worker.log")
    env = {**os.environ, **env_over, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{LIB}"}
    fleet = Fleet(cfg, parts, work, env, log)
    fleets = [fleet]  # every start of the engine, the live one last
    try:
        deadline = time.time() + max(600, TIMEOUT - 120)
        state = fleet.wait(0, deadline, t0)
        try:
            report.update(json.loads(Path(fleet.cfgs[0]["result"]).read_text()))
            for fp in sorted(Path(f"{work}/fidelity").glob("*.npz")):  # per-row candidate scores, for diagnosis
                report["files"][f"fidelity/{fp.name}"] = fp.read_bytes()
            for fp in sorted(Path(f"{work}/trace").glob("golden_*.npz")):  # recorded op calls, for the kernel loop
                report["files"][f"trace/{fp.name}"] = fp.read_bytes()
            report["kstore"] = _to_kstore(Path(f"{work}/trace/store"))
        except (OSError, json.JSONDecodeError):
            report.setdefault("error", f"worker ended in state {state.get('state')!r} without a result" + (
                f" (exit code {state['exited']})" if state.get("exited") is not None else "") + (
                f": still loading after {state['load_stalled']} s" if state.get("load_stalled") else ""))
        if report.get("error"):  # a start that failed for any reason: where every rank was, and its last stack
            report["load"] = load_report(os.path.dirname(fleet.cfgs[0]["status"]))
        measured, ready_s = [fleet.result(0)], float(state.get("ready_s") or 0)
        if many:
            report["copies"] = [{"copy": 0, "gpus": parts[0], "deployment": report.get("deployment")}]
            for i in range(1, len(parts)):
                st_i = fleet.wait(i, deadline, t0)
                measured.append(fleet.result(i))
                ready_s = max(ready_s, float(st_i.get("ready_s") or 0))
                report["copies"].append({"copy": i, "gpus": parts[i], "deployment": measured[i].get("deployment"),
                                         "state": st_i.get("state"), "error": st_i.get("error")})
                if st_i.get("state") != "serving":
                    state = {"state": "error"}
                    report.setdefault("error", f"engine copy {i} ended in state {st_i.get('state')!r}: "
                                               f"{st_i.get('error')}")
            if report.get("deployment"):
                report["deployment"] = {**report["deployment"], "copies": len(parts),
                                        "copy_devices": [(c.get("deployment") or {}).get("devices")
                                                         for c in report["copies"]]}
            if state.get("state") == "serving" and not fleet.route():
                state = {"state": "error"}
                report.setdefault("error", "the session router never reported every copy ready")
        if state.get("state") == "serving" and conc:
            if workload.get("kind", "agentx") == "agentx":
                report["datasets"] = loadgen.datasets_ready()
            trace_file = None
            if trace_text:
                trace_file = f"{work}/trace.jsonl"
                Path(trace_file).write_text(trace_text)

            def restart(n: int) -> tuple[Fleet, float]:
                """The engine again: every copy (and the router) from the same config on the same GPUs, measured and
                gated above, so these workers only serve. Refused when what came up is not what was measured."""
                t = time.time()
                again = Fleet(cfg, parts, f"{work}/restart-{n}", env, log, passes=False)
                fleets.append(again)
                why, limit = None, t + max(600.0, 2 * ready_s)
                for i in range(len(parts)):
                    st = again.wait(i, limit, t)
                    if st.get("state") != "serving" or "exited" in st:
                        why = f"did not serve: {st}"
                    else:
                        why = other_engine(measured[i], again.result(i))
                    if why:
                        why = f"the restarted {f'engine copy {i}' if many else 'worker'}: {why}"
                        break
                if not why and many and not again.route():
                    why = "the session router never reported every copy ready after the restart"
                if why:
                    again.stop()
                    raise RuntimeError(why[:600])
                # a fresh start for a load (n is its label, srv.fresh) is not a crash restart: kept apart
                report.setdefault("fresh_starts" if isinstance(n, str) else "restarts", []).append(
                    {"restart": n, "ready_s": round(time.time() - t, 1), "copies": len(parts),
                     "caches": [again.result(i).get("cache") for i in range(len(parts))]})
                return again, time.time() - t

            base = f"http://127.0.0.1:{PORT}"
            srv = loadgen.Server(restart, Fleet.stop, f"{base}/health", [f"{base}/health", f"{base}/v1/models"],
                                 reliability)
            srv.proc, srv.ready_s = fleet, ready_s
            # the fixed benchmark (job.py decides): every load on a server that served nothing before it, as InferenceX
            # (run.py:79-87). The checks above ran once on the first start; these starts only serve, the same engine.
            fresh = bool(fresh_per_load)
            try:
                if mode == "micro":
                    import micro_bench
                    if not loadgen.ready([f"{base}/health", f"{base}/v1/models"], timeout_s=120.0):
                        report.setdefault("error", "micro_bench: server did not pass readiness check")
                    else:
                        pts, meta = micro_bench.run_micro_suite(
                            base=base, work=work, model=repo, tokenizer=ckpt, context=ctx,
                            concs=[int(c) for c in conc], gpus=NGPU, gpu_names=gpus,
                            per_sweep_cap_s=float(duration),
                        )
                        report["points"].extend(pts)
                        report["micro_suite"] = meta
                        for pt in pts:
                            tier = host_tier_counters(fleets[-1])
                            if tier is not None:
                                pt["host_tier"] = report["host_tier"] = tier
                else:
                    def one(c: int) -> None:
                        def argv(d: str, c: int = c) -> list[str]:
                            return loadgen.argv(url=base, model=repo, tokenizer=ckpt, conc=c, duration=duration, mode=mode,
                                                workload=workload, context=ctx, out_dir=f"{d}/aiperf_artifacts",
                                                metrics_url=f"{base}/metrics", trace_file=trace_file)  # as the reference's

                        def measure(d: str, r: dict, c: int = c) -> dict:
                            return points.point(Path(f"{d}/aiperf_artifacts"), engine="resin", conc=c, gpus=NGPU, mode=mode,
                                                duration_s=duration, gpu_names=gpus, stdout=r["stdout"],
                                                **loadgen.schedule(workload, trace_file))

                        pt = loadgen.run_point(srv, c, f"{work}/c{c}", argv, measure, duration_s=duration,
                                               container_end=t0 + TIMEOUT,
                                               live={"engine": "resin", "metrics_url": f"{base}/metrics",
                                                     "publish": outbox.live, "host_tier_dir": work})  # every 3 min
                        pt["fresh_server"] = fresh  # its own server start (the fixed benchmark), or one server for all loads
                        tier = host_tier_counters(fleets[-1])
                        if tier is not None:  # the host tier's copy counters as the live worker last wrote them
                            pt["host_tier"] = report["host_tier"] = tier
                        report["points"].append(pt)
                        print(f"[resin] c{c}: {json.dumps({k: pt.get(k) for k in ('p90_intvty', 'tput_per_gpu', 'p90_ttft', 'requests', 'errors', 'valid', 'after_restart')})}",
                              flush=True)
                        report["files"].update(loadgen.collect_point(work, c, pt))

                    if why := loadgen.each_load(srv, conc, fresh, one):
                        report.setdefault("error", why)
                if probe:
                    report["probe"] = _probe(base, repo, probe)
                report["gpu_memory_left"] = _gpu_memory()
            finally:
                report["server_failures"], report["server_restarts"] = srv.failures, srv.restarts
                report["fresh_per_load"] = fresh
        if diagnostic and many:
            report["diag"] = {"skipped": f"{len(parts)} engine copies: the diagnostic pass taps one engine"}
        elif diagnostic and state.get("state") == "serving":
            for f in fleets:  # the scored engine (tap off) is done; the diagnostic engine is a fresh process
                f.stop()
            try:  # instrumentation must never cost the scored results
                report["diag"] = _diagnostic(cfg, work, sorted({min(c, eng["max_batch"]) for c in conc} or {1}),
                                             int(diag_s), mode, workload,
                                             trace_text, repo, ckpt, ctx, run_id, env, report["files"])
                report["signals"] = report["diag"].pop("signals", None)
                report["advisor_notes"] = report["diag"].pop("advisor_notes", None)
            except Exception as e:  # noqa: BLE001
                report["diag"] = {"error": f"{type(e).__name__}: {e}"[:1500]}
    except BaseException as e:  # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"[:2000]
    finally:
        for f in fleets:
            f.stop()
            tag = os.path.relpath(f.work, work) + "/" if f.work != work else ""  # "", then "restart-1/"
            for i, fh in enumerate(f.logs, start=1):
                fh.close()
                report["files"][f"{tag}copy{i}/worker.log"] = Path(fh.name).read_bytes()[-1_000_000:]
            if f.router is None:
                continue
            try:  # the live router's counts; an earlier one's stay in its file
                report["router"] = json.loads(Path(f"{f.work}/router_stats.json").read_text())
                report["files"][f"{tag}router_stats.json"] = Path(f"{f.work}/router_stats.json").read_bytes()
            except (OSError, json.JSONDecodeError):
                pass
            if Path(f"{f.work}/router.jsonl").exists():
                report["files"][f"{tag}router.jsonl"] = Path(f"{f.work}/router.jsonl").read_bytes()[-3_000_000:]
        log.close()
        try:
            txt = Path(f"{work}/worker.log").read_bytes()
            report["files"]["worker.log"] = txt[-3_000_000:]
            if report.get("error") or report.get("traceback"):
                report["worker_log_tail"] = txt[-6000:].decode(errors="replace")
        except OSError:
            pass
        kernel_volume.commit()
        if profile_phase:
            try:
                report["profile_phase"] = {**(report.get("profile_phase") or {}), **profile_analysis(folder, NGPU)}
                if profile_phase.get("tool"):
                    report["profile_phase"]["tool_outputs"] = tout = tool_outputs(folder, profile_phase["tool"])
                    # nsys ends the engine when its capture ends (stop-shutdown), so the worker leaves no result file;
                    # the tool's report is the result then, and the record says so
                    if any(d.get("kernels") for d in tout.get("devices") or []) and "without a result" in str(report.get("error")):
                        report["profile_phase"]["ended_by_tool"] = report.pop("error")
                    if report.get("profile_phase", {}).get("ended_by_tool") is None and tout.get("devices") and \
                            not (report.get("profile_phase") or {}).get("records"):
                        report["profile_phase"]["ended_by_tool"] = "the engine ended when the tool's capture did"
            except Exception as e:  # noqa: BLE001 - the raw files stay on the volume either way
                report["profile_phase"] = {**(report.get("profile_phase") or {}),
                                           "analysis_error": f"{type(e).__name__}: {e}"[:1500]}
            results_volume.commit()
        report["minutes"] = round((time.time() - t0) / 60, 2)
    return report


# The profilers the profile phase can run the engine under (docs/profile_phase.md). Both record only between
# cudaProfilerStart and cudaProfilerStop, which the recorder calls around a window. ncu cannot lock clocks in a Modal
# container (docs/gpu_jobs.md), and replays one kernel at a time: it is limited to the large kernels of a decode step.
def tool_argv(tool: str | None, folder: str, kernels: str | None = None) -> list[str]:
    """nsys: every GPU, a timeline. ncu: GPU 0 only (`--devices 0`; 2026-12-03 ncu on all four GPUs never finished a
    20-step window), every kernel node unless the job names some (`kernels`, an ncu --kernel-name value; no model's
    names are built in):
      ncu          SpeedOfLight + MemoryWorkloadAnalysis, several passes (2026-12-03 inside the engine: "Failed to save
                   memory for replay" with the engine holding 85% of 141 GB)
      ncu-metrics  profile_phase.NCU_METRICS: time and DRAM bytes, one pass, nothing backed up (probe run 2)
      ncu-tensor   profile_phase.NCU_TENSOR_METRICS: tensor ops and FFMA, 3 passes with a backup (probe run 3 decides)
      ncu-graph    each CUDA graph launch as one result"""
    if not tool:
        return []
    if tool in ("nsys", "nsys-metrics"):
        extra = ["--gpu-metrics-devices=all", "--gpu-metrics-frequency=20000"] if tool == "nsys-metrics" else []
        return ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop-shutdown", *extra, "--force-overwrite=true", "--output", f"{folder}/nsys_report"]
    if tool in ("ncu", "ncu-metrics", "ncu-tensor", "ncu-graph"):
        # matched against the whole demangled name, as the recorder and nsys name kernels (ncu's default base, "function",
        # left template arguments out: probe run 3's `direct_copy` matched nothing)
        pick = ["--kernel-name-base", "demangled", "--kernel-name", kernels] if kernels else []
        if tool == "ncu-graph":
            what = ["--graph-profiling", "graph", "--launch-count", "8", "--section", "SpeedOfLight"]
        elif tool == "ncu":
            what = ["--graph-profiling", "node", *pick, "--launch-count", "8", "--section", "SpeedOfLight", "--section",
                    "MemoryWorkloadAnalysis"]
        else:
            sys.path.insert(0, LIB)
            import profile_phase as pp
            what = ["--graph-profiling", "node", *pick, "--metrics",
                    ",".join(pp.NCU_TENSOR_METRICS if tool == "ncu-tensor" else pp.NCU_METRICS)]
        return ["ncu", "--clock-control", "none", "--profile-from-start", "off", "--target-processes", "all", "--devices",
                "0", *what, "--force-overwrite", "--export", f"{folder}/ncu_report"]
    raise ValueError(f"unknown profiler {tool!r}")


def tool_outputs(folder: str, tool: str | None) -> dict:
    """The tool's report, read into numbers: nsys exported to SQLite and split like the recorder's windows; ncu exported
    to CSV (one row per profiled kernel and metric)."""
    out: dict = {"tool": tool}
    if tool in ("nsys", "nsys-metrics"):
        reps = sorted(Path(folder).glob("nsys_report*.nsys-rep"))
        out["reports"] = [str(r) for r in reps]
        for rep in reps:
            p = subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "--output",
                                str(rep.with_suffix(".sqlite")), str(rep)], capture_output=True, text=True, timeout=900)
            out.setdefault("export", []).append({"rc": p.returncode, "tail": (p.stdout + p.stderr)[-800:]})
        sys.path.insert(0, LIB)
        import profile_phase as pp
        meta = json.loads(Path(f"{folder}/meta_0.json").read_text()) if Path(f"{folder}/meta_0.json").exists() else {}
        steps = float(meta.get("steps") or 0)
        out["devices"] = []
        for db in sorted(Path(folder).glob("nsys_report*.sqlite")):
            for rec in pp.read_nsys(db):
                sp = pp.split(rec, steps) if steps else {"kernels": 0}
                out["devices"].append({"file": str(db), "device": rec["device"],
                                       **{k: v for k, v in sp.items() if k != "host_calls_per_step"},
                                       "host_calls_per_step": sp.get("host_calls_per_step")})
    elif tool in ("ncu", "ncu-metrics", "ncu-tensor", "ncu-graph"):
        sys.path.insert(0, LIB)
        import profile_phase as pp
        reps = sorted(Path(folder).glob("ncu_report*.ncu-rep"))
        out["reports"] = [str(r) for r in reps]
        for rep in reps:
            p = subprocess.run(["ncu", "--import", str(rep), "--page", "raw", "--csv", "--print-units", "base"],
                               capture_output=True, text=True, timeout=900)
            csv_path = rep.with_suffix(".csv")
            csv_path.write_text(p.stdout)
            out.setdefault("csv", []).append({"file": str(csv_path), "rc": p.returncode, "rows": p.stdout.count("\n"),
                                              "head": p.stdout[:3000], "err": p.stderr[-800:]})
            try:
                out.setdefault("kernels", []).extend(pp.read_ncu_csv(p.stdout))
            except ValueError as e:
                out["kernels_error"] = str(e)
        # ncu's own log of an error (2026-12-03: the engine's "Failed to save memory for replay" pointed to one in /tmp
        # that was lost with the container)
        for f in Path("/tmp").glob("nsight-compute-*.log"):
            Path(folder, f.name).write_bytes(f.read_bytes())
            out.setdefault("ncu_logs", {})[f.name] = f.read_text(errors="replace")[-4000:]
    return out


def sites_window(folder: str, k: int, world: int, meta: dict) -> list[dict]:
    """Every rank's sites file for window k, joined to the graphed window it pairs with (profile_phase.site_guard: a
    kernel name is attributed only if its launches per step are the same with graphs off and on)."""
    import gzip

    sys.path.insert(0, LIB)
    import profile_phase as pp

    pair = meta.get("pairs_with")
    gmeta = Path(f"{folder}/meta_{pair}.json")
    gsteps = float(json.loads(gmeta.read_text()).get("steps") or 0) if pair is not None and gmeta.exists() else 0.0
    ranks = []
    for r in range(world):
        path = Path(f"{folder}/sites_{k}_rank{r}.json.gz")
        if not path.exists():
            ranks.append({"rank": r, "missing": _missing(folder, k, r, "sites", meta)})
            continue
        sites = json.loads(gzip.decompress(path.read_bytes()))
        graph_names: dict = {}
        gp = Path(f"{folder}/prof_{pair}_rank{r}.json.gz")
        if gp.exists():
            g = json.loads(gzip.decompress(gp.read_bytes()))
            for kern in g["kernels"]:
                name = g["names"][kern[2]]
                graph_names[name] = graph_names.get(name, 0) + 1
        ranks.append({"rank": r, "file": str(path), "graphs_switched_off": sites.get("graphs_switched_off"),
                      "pairs_with": pair, **pp.site_guard(sites, float(meta.get("steps") or 0), graph_names, gsteps)})
    return ranks


def _missing(folder: str, k: int, r: int, kind: str, meta: dict) -> str:
    """Why rank r has no recording of window k: the error its recorder wrote, else where it stalled (the driver's record
    in meta["stalled"]: the phase, its trail's last lines, the first lines of its threads' stacks), else "no file"."""
    err = Path(f"{folder}/{kind}_{k}_rank{r}.error")
    if err.exists():
        return err.read_text()[-500:]
    stall = (meta.get("stalled") or {}).get(str(r))
    if stall:
        return (f"stalled at window {stall.get('window')}'s {stall.get('phase')}; last lines: "
                + " | ".join(stall.get("last_lines") or []) + ("; stacks: " + " | ".join((stall.get("stacks") or [])[:12])
                                                               if stall.get("stacks") else ""))[:1500]
    return "no file"


def profile_analysis(folder: str, world: int) -> dict:
    """Every recorded window, every GPU: milliseconds per step by kernel group (arc/profile_phase.py), from the files the
    recorders wrote. Steps come from the driver's own count of the window. The files stay on the results volume; each is
    named with its size and sha256."""
    import gzip
    import hashlib

    sys.path.insert(0, LIB)
    import profile_phase as pp

    groups = pp.load_groups()
    out: dict = {"folder": folder, "windows": []}
    k = 0
    while os.path.exists(f"{folder}/meta_{k}.json"):
        meta = json.loads(Path(f"{folder}/meta_{k}.json").read_text())
        steps = float(meta.get("steps") or 0)
        if meta.get("eager"):  # a sites window: no times, the launching code per kernel, checked against its graphed pair
            out["windows"].append({"meta": meta, "sites": sites_window(folder, k, world, meta)})
            k += 1
            continue
        ranks = []
        for r in range(world):
            path = Path(f"{folder}/prof_{k}_rank{r}.json.gz")
            if not path.exists():
                ranks.append({"rank": r, "missing": _missing(folder, k, r, "prof", meta)})
                continue
            raw = path.read_bytes()
            rec = json.loads(gzip.decompress(raw))
            trim = meta.get("trim_before_ns")  # the window's settle steps are left out
            sp = pp.split(rec, steps, groups, trim) if steps else {"kernels": 0}
            if trim:
                rec = {**rec, "kernels": [x for x in rec["kernels"] if x[0] >= trim]}
            sp = {key: v for key, v in sp.items() if key != "calls_per_step" or True}
            entry = {"rank": r, "file": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                     "window_s": round(rec["stopped"] - rec["started"], 3), "memory": rec.get("memory"),
                     "coverage_failures": pp.coverage_failures(sp), **sp}
            if rec.get("launches") and steps:  # idle split at the launch call of the kernel that ends it
                entry["idle_split"] = pp.idle_split(rec["kernels"], rec["launches"], steps, names=rec.get("names"))
            hp = Path(f"{folder}/host_{k}_rank{r}.json.gz")
            if hp.exists():  # what the host ran while the GPU waited (in-process sampler)
                host = json.loads(gzip.decompress(hp.read_bytes()))
                entry["host_during_idle"] = {"file": str(hp), "hz": host.get("hz"),
                                             **pp.host_during_idle(rec["kernels"], host["samples"], host["stacks"], steps)}
            ranks.append(entry)
        splits = [x for x in ranks if "missing" not in x]
        comm = None
        if world > 1 and steps and len(splits) == world:  # collectives split into transfer and waiting for a rank
            try:
                import comm_skew as cs
                res = cs.split(cs.load(Path(folder), k), steps, meta.get("trim_before_ns"))
                comm = {"totals": cs.totals(res), **res}
            except Exception as e:  # noqa: BLE001 - said in the record, never stops the analysis
                comm = {"error": f"{type(e).__name__}: {e}"[:300]}
            try:  # skew, exposed and hidden time, each rank's compute before each collective (arc/comm_accounting.py)
                import comm_accounting as ca
                import comm_skew as cs
                accounting = ca.account(cs.load(Path(folder), k), steps, meta.get("trim_before_ns"))
            except Exception as e:  # noqa: BLE001
                accounting = {"error": f"{type(e).__name__}: {e}"[:300]}
            comm = {**(comm or {}), "accounting": accounting}
        out["windows"].append({"meta": meta, "ranks": ranks, "rank_disagreement": pp.compare_ranks(splits),
                               **({"comm_split": comm} if comm else {})})
        k += 1
    return out


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES, env=CONTAINER_ENV)
def check(family: str = "", flags: dict | None = None, repo: str = "", revision: str = "", read_gb: float = 0.0,
          watch: bool = False) -> dict:
    """CPU: build the image, import what the GPU job needs (the family's own kernel libraries too), the corpus offline
    from the agentx venv."""
    import importlib
    sys.path.insert(0, LIB)
    out: dict = {"imports": {}, "read_in_container": {"gpus": NGPU, "timeout_s": TIMEOUT, "family": FAMILY}}
    for mod in ("torch", "flashinfer", "resin", "resin.server", "resin_models_cuda.gpt_oss.cuda",
                "resin_models_cuda.inkling2.cuda", "flash_attn.cute", "humming.forward", "deploy.models",
                "tokenizers", "numpy", "fidelity", "gsm8k", "evals", "points", "loadgen", "io_taps.resin_tap", "router",
                *(("deep_select", "flash_mla_sm90", "tilelang", "deep_gemm", "resin_models_cuda.deepseek_v41.cuda",
                   "resin_models_cuda.deepseek_v41.vllm_moe", "resin_models_cuda.deepseek_v41.vllm_indexer")
                  if family == "deepseek_v41" else ())):
        try:
            importlib.import_module(mod)
            out["imports"][mod] = "ok"
        except Exception as e:  # noqa: BLE001
            out["imports"][mod] = f"{type(e).__name__}: {e}"[:300]
    import loadgen
    try:  # the diagnostic analysis: inference-observe's harness package must win over anything in LIB
        import diag
        diag._io()
        from harness import advisor, diagnose  # noqa: F401
        out["imports"]["harness.advisor"] = f"ok ({advisor.__file__})"
        out["diag_empty"] = list(diag.analyze("/tmp").keys())
    except Exception as e:  # noqa: BLE001
        out["imports"]["harness.advisor"] = f"{type(e).__name__}: {e}"[:300]
    try:
        out["datasets"] = loadgen.datasets_ready()
    except Exception as e:  # noqa: BLE001
        out["datasets"] = {"error": str(e)[:600]}
    out["agentx"] = subprocess.run(["/opt/agentx/bin/agentx", "--version"], capture_output=True,
                                   text=True).stdout.strip()[:200]
    if watch:
        out["watch"], out["crash"] = _watch_trial(), _crash_trial()
    if flags:
        out["imports_with_flags"] = _import_with_flags(flags)
    if read_gb:
        try:
            out["checkpoint_read"] = _read_speed(_snapshot(repo, revision or None), read_gb)
        except Exception as e:  # noqa: BLE001
            out["checkpoint_read"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return out


def _watch_trial() -> dict:
    """Two processes that stand still, watched as a load is, in this container: is the stack saved, printed and cut off?"""
    import tempfile
    d = tempfile.mkdtemp()
    code = ("import importlib.util, sys, time\n"
            "s = importlib.util.spec_from_file_location('rw', %r); W = importlib.util.module_from_spec(s); s.loader.exec_module(W)\n"
            "w = W.LoadWatch(%r, int(sys.argv[1]), every_s=2.0)\n"
            "open('/proc/self/cmdline', 'rb').read(1000)\n"
            "W.status(%r if sys.argv[1] == '0' else None, state='loading')\n"
            "w.stage('loading the model')\n"
            "def standing_still():\n    time.sleep(120)\nstanding_still()\n" % (f"{LIB}/resin_worker.py", d, f"{d}/status.json"))
    ps = [subprocess.Popen([VENV_PY, "-c", code, str(r)], cwd="/tmp") for r in range(2)]
    try:
        state = _wait_state(ps[0], f"{d}/status.json", time.time() + 60, load_limit_s=12.0)
        return {"state": state, "ranks": load_report(d), "memory": _memory_gb()}
    finally:
        for p in ps:
            p.kill()


def _crash_trial() -> dict:
    """A process that dies of a segmentation fault in this container: does its log name where?"""
    code = ("import importlib.util, ctypes\n"
            "s = importlib.util.spec_from_file_location('rw', %r); W = importlib.util.module_from_spec(s); s.loader.exec_module(W)\n"
            "W.trace_crashes()\n"
            "def the_call_that_crashes():\n    ctypes.string_at(0)\nthe_call_that_crashes()\n" % f"{LIB}/resin_worker.py")
    p = subprocess.run([VENV_PY, "-c", code], cwd="/tmp", capture_output=True, text=True)
    return {"exit": p.returncode, "names_the_call": "the_call_that_crashes" in p.stderr, "stderr": p.stderr[-600:]}


def _import_with_flags(flags: dict, timeout_s: float = 300.0) -> dict:
    """Import what a rank imports before it loads the model, in four processes at once (as the engine does), with the setting's
    flags. A process that hangs is ended and its Python stack is kept."""
    code = ("import faulthandler, time; faulthandler.dump_traceback_later(%r, exit=True); t = time.time()\n"
            "from deploy.models import create_recipe, create_runner, get_model, prepare_runtime\n"
            "from resin.backend.distributed import DistributedEngine, DistributedWorker\n"
            "import resin_models_cuda.deepseek_v41.cuda, resin_models_cuda.deepseek_v41.hopper, resin_models_cuda.deepseek_v41.lane_m\n"
            "print('ok', round(time.time() - t, 1))" % (timeout_s - 10))
    env = {**os.environ, **{str(k): str(v) for k, v in flags.items()}}
    ps = [subprocess.Popen([VENV_PY, "-c", code], env=env, cwd="/tmp", stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
    rows = []
    for p in ps:
        try:
            o, e = p.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
            o, e = p.communicate()
        rows.append({"exit": p.returncode, "out": o.strip()[-200:], **({"err": e[-2500:]} if p.returncode else {})})
    return {"ok": all(r["exit"] == 0 and r["out"].startswith("ok") for r in rows), "processes": rows}


def _read_speed(ckpt: str, gb: float, threads: int = 16, piece: int = 256 << 20) -> dict:
    """How fast this container reads the checkpoint volume: `gb` gigabytes, 16 readers, 256 MB pieces spread over its largest
    files (what the lookup tables' loader does)."""
    from concurrent.futures import ThreadPoolExecutor
    files = sorted(((f.stat().st_size, f) for f in Path(ckpt).glob("*.safetensors")), reverse=True)
    total = sum(size for size, _ in files)
    if not files:
        return {"error": f"no checkpoint files in {ckpt}"}
    jobs = [(f, o) for o in range(0, files[0][0], piece) for size, f in files if o + piece <= size][: max(1, int(gb * 1e9 / piece))]

    def read(job) -> tuple[int, float]:
        t = time.time()
        buf, n = bytearray(piece), 0
        with open(job[0], "rb", buffering=0) as h:
            h.seek(job[1])
            view = memoryview(buf)
            while n < piece:
                c = h.readinto(view[n:])
                if not c:
                    break
                n += c
        return n, time.time() - t
    t = time.time()
    with ThreadPoolExecutor(threads) as ex:
        got = list(ex.map(read, jobs))
    s = time.time() - t
    return {"files": len(files), "checkpoint_gb": round(total / 1e9, 1), "read_gb": round(sum(n for n, _ in got) / 1e9, 1), "seconds": round(s, 1),
            "gb_per_s": round(sum(n for n, _ in got) / 1e9 / max(s, 1e-6), 2), "slowest_piece_s": round(max(x for _, x in got), 1)}
