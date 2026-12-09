"""Modal app `arc-resin-h200`: Resin's DeepSeek-V4.1-Flash runner on Hopper (sm_90a, H200).

The image follows Resin's own recipe (engine/resin/deploy/modal_image.py: CUDA 13.3.1 devel, Python 3.12, the
uv.lock dependency set, FlashInfer cubin/JIT wheels) with three Hopper changes:
  * the pinned sm100-only FlashMLA (2e5429fc) and the sm100-only DeepSelect build are skipped at `uv sync`;
  * DeepSelect @bfa4507d is rebuilt with its sm_90a gencode re-enabled (sm_90a only);
  * FlashMLA @15f13e5 (last revision with csrc/sm90) is built for sm_90a as the separate package `flash_mla_sm90`.
Resin core (Rust + `resin`) is installed into the image. The model package (`resin_models_cuda`) and Resin's
`deploy/` helpers are mounted from engine/resin at container start, so editing model code never rebuilds the image.

Functions (launch them through infra/h200/launch.py, which holds the GPU lease):
  check_image   CPU: import every kernel library and record versions/revisions.
  op_tests      1x H200: pytest the Hopper stand-in op tests.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
# Integration gate: ARC_ENGINE_ROOT points at a lane worktree's engine/resin, so a branch is tested with main's
# lease, ledger and launcher (state/ is per checkout and must stay the single 5-GPU lease log).
RESIN = Path(os.environ.get("ARC_ENGINE_ROOT") or ROOT / "engine" / "resin").resolve()
DEPS = "/opt/resin-deps"
SRC = "/opt/resin"
LIVE = "/opt/arc"  # mounted live sources: models/cuda package and deploy helpers
SYSTEM_PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
VENV_PY = f"{DEPS}/.venv/bin/python"

REVS = {
    "resin": "157eb81 (vendored at engine/resin, plus local Hopper commits)",
    "deep_gemm": "1fc9c66975ee322d628b3288534ca0e9ce12a64d",
    "deep_select": "bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18",
    "flash_mla_sm90": "15f13e5030374295491c5ce31b02d7e63a7772c6",
    "flash_mla_pinned_sm100_not_installed": "2e5429fc5653bab6e081f09477126f731882a6a9",
    "flashinfer": "0.7.1 (+ flashinfer-cubin 0.7.1, flashinfer-jit-cache 0.7.1+cu130)",
    "tilelang": "0.1.14", "tile_kernels": "1.0.0", "torch": "2.15.0", "triton": "3.9.0",
    "cuda_image": "nvidia/cuda:13.3.1-devel-ubuntu22.04",
    "lm_eval": "b315ef3b05176acc9732bb7fdec116abe1ecc476",
}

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


IO: Path | None = _resolve_io_repo()  # optional: lane D's tap and bridge (read only)
OBS = "/opt/io"
BRIDGE_DICT = "arc-io-bridge"
OBS_PORTS = {"tap": 18201, "bridge": 18250}
KERNEL_MOUNT = "/cache/resin-kernels"
HF_MOUNT = "/hfcache"
RESULTS = "/results"

app = modal.App("arc-resin-h200")
hf_volume = modal.Volume.from_name("arc-hf-cache", version=2)
results_volume = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
kernel_volume = modal.Volume.from_name("arc-resin-h200-kernels", create_if_missing=True, version=2)
VOLUMES = {HF_MOUNT: hf_volume, RESULTS: results_volume, KERNEL_MOUNT: kernel_volume}


def _runtime_env() -> dict[str, str]:
    import sys
    sys.path.insert(0, str(RESIN))
    from deploy.jit_cache import KERNEL_CACHE_ENV, KERNEL_CACHE_ROOT
    env = dict(KERNEL_CACHE_ENV)
    env.update({
        "DG_JIT_CACHE_DIR": f"{KERNEL_CACHE_ROOT}/deep_gemm",
        "TILELANG_CACHE_DIR": f"{KERNEL_CACHE_ROOT}/tilelang",
        "TVM_FFI_CACHE_DIR": f"{KERNEL_CACHE_ROOT}/tvm-ffi",
        "CUDA_TILE_CACHE_DIR": f"{KERNEL_CACHE_ROOT}/cutile-python",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{HF_MOUNT}/hf",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": f"{LIVE}/models_cuda:{LIVE}/resin_deploy:{LIVE}/tests:{LIVE}/h200:{LIVE}/arcpkg:{OBS}:{OBS}/taps",
        "ARC_HOPPER_REVS": json.dumps(REVS),
    })
    sys.path.pop(0)
    return env


def _observe_layers(image: modal.Image) -> modal.Image:
    """Lane D's inference-observe tap + bridge (non-scored runs) and the shared `arc` package (agentx_metrics)."""
    ign = ["**/__pycache__", "**/*.py[co]"]
    if IO is not None and (IO / "harness").is_dir() and (IO / "taps" / "io_taps").is_dir():
        image = (
            image.add_local_dir(IO / "harness", f"{OBS}/harness", ignore=ign)
            .add_local_dir(IO / "taps" / "io_taps", f"{OBS}/taps/io_taps", ignore=ign)
        )
    return image.add_local_dir(ROOT / "arc", f"{LIVE}/arcpkg/arc", ignore=ign)


def _build_image() -> modal.Image:
    patches = ROOT / "infra" / "h200" / "patches"
    image = (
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
            # Same dependency set as Resin's image, minus the two sm100-only CUDA builds.
            f"uv sync --project {DEPS} --frozen --no-install-workspace --no-default-groups "
            "--group deployment --compile-bytecode --no-install-package flash-mla --no-install-package deep-select",
        )
        .env({"PATH": f"{DEPS}/.venv/bin:/root/.cargo/bin:{SYSTEM_PATH}"})
        .uv_pip_install("flashinfer-cubin==0.7.1", extra_index_url="https://flashinfer.ai/whl")
        .uv_pip_install("flashinfer-jit-cache==0.7.1+cu130", extra_index_url="https://flashinfer.ai/whl/cu130")
        .run_commands(f"uv pip install --python {VENV_PY} setuptools wheel ninja pytest==8.4.2")
        .add_local_dir(patches, "/opt/arc-patches", copy=True)
        # DeepSelect for sm_90a. Best effort: on failure a marker is written and the runner falls back to torch.topk.
        .run_commands(
            "git clone https://github.com/deepseek-ai/DeepSelect /opt/src/DeepSelect",
            f"cd /opt/src/DeepSelect && git checkout {REVS['deep_select']} && git submodule update --init --recursive",
            f"{VENV_PY} /opt/arc-patches/patch_deepselect_sm90.py /opt/src/DeepSelect",
            f"cd /opt/src/DeepSelect && (MAX_JOBS=8 NVCC_THREADS=4 uv pip install --python {VENV_PY} "
            "--no-build-isolation --no-deps . > /opt/deepselect_build.log 2>&1 || echo failed > /opt/deepselect_failed); "
            "tail -5 /opt/deepselect_build.log",
        )
        # FlashMLA @15f13e5 sm_90a kernels as `flash_mla_sm90` (same best-effort marker).
        .run_commands(
            "git clone https://github.com/deepseek-ai/FlashMLA /opt/src/FlashMLA",
            f"cd /opt/src/FlashMLA && git checkout {REVS['flash_mla_sm90']} && git submodule update --init csrc/cutlass",
            f"{VENV_PY} /opt/arc-patches/patch_flashmla_sm90.py /opt/src/FlashMLA",
            "cd /opt/src/FlashMLA && (FLASH_MLA_DISABLE_SM100=1 MAX_JOBS=8 NVCC_THREADS=4 "
            f"uv pip install --python {VENV_PY} --no-build-isolation --no-deps . > /opt/flashmla_sm90_build.log 2>&1 "
            "|| echo failed > /opt/flashmla_sm90_failed); tail -5 /opt/flashmla_sm90_build.log",
        )
        # lm-evaluation-harness at InferenceX's pin, isolated in its own venv.
        .run_commands(
            "uv venv --python 3.12 /opt/lmeval",
            f"uv pip install --python /opt/lmeval/bin/python 'lm-eval[api] @ "
            f"git+https://github.com/EleutherAI/lm-evaluation-harness.git@{REVS['lm_eval']}' 'huggingface-hub>=0.35'",
        )
        # Resin core: Rust engine + `resin` package (rebuilt only when core sources change).
        .add_local_file(RESIN / "Cargo.toml", f"{SRC}/Cargo.toml", copy=True)
        .add_local_file(RESIN / "Cargo.lock", f"{SRC}/Cargo.lock", copy=True)
        .add_local_file(RESIN / "pyproject.toml", f"{SRC}/pyproject.toml", copy=True)
        .add_local_file(RESIN / "README.md", f"{SRC}/README.md", copy=True)
        .add_local_file(RESIN / "LICENSE", f"{SRC}/LICENSE", copy=True)
        .add_local_file(RESIN / "NOTICE", f"{SRC}/NOTICE", copy=True)
        .add_local_dir(RESIN / "docs", f"{SRC}/docs", copy=True)
        .add_local_dir(RESIN / "crates", f"{SRC}/crates", copy=True)
        .add_local_dir(RESIN / "resin", f"{SRC}/resin", copy=True, ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_file(RESIN / "models/torch/pyproject.toml", f"{SRC}/models/torch/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/torch/resin_models_torch/__init__.py",
                        f"{SRC}/models/torch/resin_models_torch/__init__.py", copy=True)
        .add_local_file(RESIN / "models/mlx/pyproject.toml", f"{SRC}/models/mlx/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/cuda/pyproject.toml", f"{SRC}/models/cuda/pyproject.toml", copy=True)
        .uv_pip_install(SRC, extra_options="--no-deps")
        .uv_pip_install(f"{SRC}/models/torch", extra_options="--no-deps")
        # DeepSelect retry: its setup.py probes `lspci` (absent on CPU builders) to pick the platform, and fails
        # on any register spill. Give it an empty PCI listing plus the CUDA override; spills only cost speed.
        .run_commands(
            "mkdir -p /opt/arc-bin && printf '#!/bin/sh\\nexit 0\\n' > /opt/arc-bin/lspci && chmod +x /opt/arc-bin/lspci",
            "cd /opt/src/DeepSelect && (PATH=/opt/arc-bin:$PATH DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA "
            "DEEP_SELECT_DISABLE_REG_SPILL_CHECK=1 MAX_JOBS=8 NVCC_THREADS=4 "
            f"uv pip install --python {VENV_PY} --no-build-isolation --no-deps . > /opt/deepselect_retry_build.log 2>&1 "
            "&& echo ok > /opt/deepselect_sm90_ok || echo failed > /opt/deepselect_retry_failed); "
            "tail -5 /opt/deepselect_retry_build.log",
        )
        # The retry compiled every kernel but uv's two-phase build saw two datetime-stamped versions. One
        # `setup.py bdist_wheel` invocation reuses those objects (ninja) and stamps the version once.
        .run_commands(
            "cd /opt/src/DeepSelect && (PATH=/opt/arc-bin:$PATH DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA "
            "DEEP_SELECT_DISABLE_REG_SPILL_CHECK=1 MAX_JOBS=8 NVCC_THREADS=4 python setup.py bdist_wheel "
            "> /opt/deepselect_wheel_build.log 2>&1 && "
            f"uv pip install --python {VENV_PY} --no-deps dist/*.whl >> /opt/deepselect_wheel_build.log 2>&1 "
            "&& echo ok > /opt/deepselect_sm90_ok || echo failed > /opt/deepselect_wheel_failed); "
            "tail -5 /opt/deepselect_wheel_build.log",
        )
        # FlashMLA 15f13e5 retry: CUDA 13 moved cuda/std (CCCL) headers under targets/*/include/cccl; later FlashMLA
        # revisions add that include dir in setup.py. Same fix through the compiler environment, fresh checkout.
        .run_commands(
            "git clone https://github.com/deepseek-ai/FlashMLA /opt/src/FlashMLA-sm90",
            f"cd /opt/src/FlashMLA-sm90 && git checkout {REVS['flash_mla_sm90']} && git submodule update --init csrc/cutlass",
            f"{VENV_PY} /opt/arc-patches/patch_flashmla_sm90.py /opt/src/FlashMLA-sm90",
            "cd /opt/src/FlashMLA-sm90 && (CPLUS_INCLUDE_PATH=/usr/local/cuda/targets/x86_64-linux/include/cccl "
            "NVCC_APPEND_FLAGS='-I/usr/local/cuda/targets/x86_64-linux/include/cccl' FLASH_MLA_DISABLE_SM100=1 "
            f"MAX_JOBS=8 NVCC_THREADS=4 uv pip install --python {VENV_PY} --no-build-isolation --no-deps . "
            "> /opt/flashmla_sm90_retry_build.log 2>&1 && echo ok > /opt/flashmla_sm90_ok "
            "|| echo failed > /opt/flashmla_sm90_retry_failed); grep -i -m 20 'error' /opt/flashmla_sm90_retry_build.log; "
            "tail -3 /opt/flashmla_sm90_retry_build.log",
        )
        # lm-eval's model utilities import torch; InferenceX installs lm-eval[api,hf]. CPU torch is enough here.
        .run_commands(
            "uv pip install --python /opt/lmeval/bin/python torch --index-url https://download.pytorch.org/whl/cpu",
            "uv pip install --python /opt/lmeval/bin/python transformers accelerate 'huggingface-hub>=1.5,<2'",
        )
        # The official AgentX client (InferenceX's pin, as in infra/vllm_ref.py), isolated in its own venv.
        .run_commands(
            "uv venv --python 3.12 /opt/agentx",
            "uv pip install --python /opt/agentx/bin/python 'agentx-harness==1.0.14'",
        )
        .run_commands(f"uv pip install --python {VENV_PY} 'aiohttp>=3.13' 'uvloop>=0.21' 'nvidia-ml-py>=12'")
        .env(_runtime_env())
        # Live sources (no rebuild on edit).
        .add_local_dir(RESIN / "models/cuda/resin_models_cuda", f"{LIVE}/models_cuda/resin_models_cuda",
                       ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(RESIN / "tests", f"{LIVE}/tests/resin_tests", ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(RESIN / "models/cuda/tests", f"{LIVE}/tests/models_cuda_tests",
                       ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(RESIN / "deploy", f"{LIVE}/resin_deploy/deploy", ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(ROOT / "infra" / "h200", f"{LIVE}/h200", ignore=["**/__pycache__", "**/*.py[co]"])
    )
    return image


def _build_image_v2() -> modal.Image:
    """Same packages as v1, layered for integration work: every compiled kernel library (DeepSelect, FlashMLA sm90)
    and the eval/benchmark venvs come before Resin core, so a lane's Rust/core change rebuilds only the last layers
    (~5 min) instead of recompiling DeepSelect (~30 min) and FlashMLA (~15 min). Select with ARC_IMAGE=v2."""
    patches = ROOT / "infra" / "h200" / "patches"
    shim = "mkdir -p /opt/arc-bin && printf '#!/bin/sh\\nexit 0\\n' > /opt/arc-bin/lspci && chmod +x /opt/arc-bin/lspci"
    image = (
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
        .add_local_dir(patches, "/opt/arc-patches", copy=True)
        .run_commands(  # DeepSelect @bfa4507d, sm_90a only, one setup.py invocation (see v1 notes)
            shim,
            "git clone https://github.com/deepseek-ai/DeepSelect /opt/src/DeepSelect",
            f"cd /opt/src/DeepSelect && git checkout {REVS['deep_select']} && git submodule update --init --recursive",
            f"{VENV_PY} /opt/arc-patches/patch_deepselect_sm90.py /opt/src/DeepSelect",
            "cd /opt/src/DeepSelect && PATH=/opt/arc-bin:$PATH DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA "
            "DEEP_SELECT_DISABLE_REG_SPILL_CHECK=1 MAX_JOBS=8 NVCC_THREADS=4 python setup.py bdist_wheel "
            f"> /opt/deepselect_build.log 2>&1 && uv pip install --python {VENV_PY} --no-deps dist/*.whl",
        )
        .run_commands(  # FlashMLA @15f13e5 sm_90a as flash_mla_sm90, CCCL include dir for CUDA 13
            "git clone https://github.com/deepseek-ai/FlashMLA /opt/src/FlashMLA-sm90",
            f"cd /opt/src/FlashMLA-sm90 && git checkout {REVS['flash_mla_sm90']} && git submodule update --init csrc/cutlass",
            f"{VENV_PY} /opt/arc-patches/patch_flashmla_sm90.py /opt/src/FlashMLA-sm90",
            "cd /opt/src/FlashMLA-sm90 && CPLUS_INCLUDE_PATH=/usr/local/cuda/targets/x86_64-linux/include/cccl "
            "NVCC_APPEND_FLAGS='-I/usr/local/cuda/targets/x86_64-linux/include/cccl' FLASH_MLA_DISABLE_SM100=1 "
            f"MAX_JOBS=8 NVCC_THREADS=4 uv pip install --python {VENV_PY} --no-build-isolation --no-deps . "
            "> /opt/flashmla_sm90_build.log 2>&1",
        )
        .run_commands(
            "uv venv --python 3.12 /opt/lmeval",
            f"uv pip install --python /opt/lmeval/bin/python 'lm-eval[api] @ "
            f"git+https://github.com/EleutherAI/lm-evaluation-harness.git@{REVS['lm_eval']}' 'huggingface-hub>=0.35'",
            "uv pip install --python /opt/lmeval/bin/python torch --index-url https://download.pytorch.org/whl/cpu",
            "uv pip install --python /opt/lmeval/bin/python transformers accelerate 'huggingface-hub>=1.5,<2'",
            "uv venv --python 3.12 /opt/agentx",
            "uv pip install --python /opt/agentx/bin/python 'agentx-harness==1.0.14'",
        )
        # Resin core last: lane changes to crates/ or resin/ rebuild only from here.
        .add_local_file(RESIN / "Cargo.toml", f"{SRC}/Cargo.toml", copy=True)
        .add_local_file(RESIN / "Cargo.lock", f"{SRC}/Cargo.lock", copy=True)
        .add_local_file(RESIN / "pyproject.toml", f"{SRC}/pyproject.toml", copy=True)
        .add_local_file(RESIN / "README.md", f"{SRC}/README.md", copy=True)
        .add_local_file(RESIN / "LICENSE", f"{SRC}/LICENSE", copy=True)
        .add_local_file(RESIN / "NOTICE", f"{SRC}/NOTICE", copy=True)
        .add_local_dir(RESIN / "docs", f"{SRC}/docs", copy=True)
        .add_local_dir(RESIN / "crates", f"{SRC}/crates", copy=True)
        .add_local_dir(RESIN / "resin", f"{SRC}/resin", copy=True, ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_file(RESIN / "models/torch/pyproject.toml", f"{SRC}/models/torch/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/torch/resin_models_torch/__init__.py",
                        f"{SRC}/models/torch/resin_models_torch/__init__.py", copy=True)
        .add_local_file(RESIN / "models/mlx/pyproject.toml", f"{SRC}/models/mlx/pyproject.toml", copy=True)
        .add_local_file(RESIN / "models/cuda/pyproject.toml", f"{SRC}/models/cuda/pyproject.toml", copy=True)
        .uv_pip_install(SRC, extra_options="--no-deps")
        .uv_pip_install(f"{SRC}/models/torch", extra_options="--no-deps")
        .run_commands(f"uv pip install --python {VENV_PY} 'aiohttp>=3.13' 'uvloop>=0.21' 'nvidia-ml-py>=12'")
        .env(_runtime_env())
        .add_local_dir(RESIN / "models/cuda/resin_models_cuda", f"{LIVE}/models_cuda/resin_models_cuda",
                       ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(RESIN / "tests", f"{LIVE}/tests/resin_tests", ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(RESIN / "models/cuda/tests", f"{LIVE}/tests/models_cuda_tests",
                       ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(RESIN / "deploy", f"{LIVE}/resin_deploy/deploy", ignore=["**/__pycache__", "**/*.py[co]"])
        .add_local_dir(ROOT / "infra" / "h200", f"{LIVE}/h200", ignore=["**/__pycache__", "**/*.py[co]"])
    )
    return image


IMAGE_VERSION = os.environ.get("ARC_IMAGE", "v1")
image = _observe_layers(_build_image_v2() if IMAGE_VERSION == "v2" else _build_image())


def gpu_names() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def _prepare_runtime():
    import sys
    sys.path.insert(0, f"{LIVE}/resin_deploy")
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    for key in ("DG_JIT_CACHE_DIR", "TILELANG_CACHE_DIR", "TVM_FFI_CACHE_DIR", "CUDA_TILE_CACHE_DIR"):
        os.makedirs(os.environ[key], exist_ok=True)
    install_flashinfer_hash_cache()


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def check_image() -> dict:
    import importlib
    import importlib.metadata as md
    out = {"revs": REVS, "markers": {}, "imports": {}, "versions": {}}
    for marker in ("/opt/deepselect_failed", "/opt/flashmla_sm90_failed"):
        out["markers"][marker] = os.path.exists(marker)
    for log in sorted(str(p) for p in Path("/opt").glob("*build*.log")):
        try:
            text = Path(log).read_text(errors="replace")
            errors = [ln for ln in text.splitlines() if "error" in ln.lower() or "Error" in ln][:60]
            out["markers"][log] = {"tail": text[-2500:], "errors": errors}
        except OSError as e:
            out["markers"][log] = repr(e)
    out["markers"]["opt_listing"] = sorted(p.name for p in Path("/opt").iterdir())
    for mod in ("torch", "triton", "tilelang", "tile_kernels", "deep_gemm", "deep_select", "flash_mla_sm90",
                "flashinfer", "resin", "resin_models_cuda.deepseek_v41.model", "arc.agentx_metrics", "arc_observe",
                "arc_v41_harness", "io_taps.resin_tap", "harness.bridge", "harness.proxy", "aiohttp", "pynvml"):
        try:
            importlib.import_module(mod)
            out["imports"][mod] = "ok"
        except Exception as e:  # noqa: BLE001
            out["imports"][mod] = f"{type(e).__name__}: {e}"[:500]
    for dist in ("torch", "triton", "tilelang", "tile-kernels", "deep-gemm", "deep-select", "flash_mla_sm90",
                 "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache", "resin", "transformers",
                 "nvidia-cutlass-dsl", "quack-kernels"):
        try:
            out["versions"][dist] = md.version(dist)
        except Exception as e:  # noqa: BLE001
            out["versions"][dist] = f"missing ({type(e).__name__})"
    out["lm_eval"] = subprocess.run(["/opt/lmeval/bin/python", "-c", "import lm_eval; print(lm_eval.__version__)"],
                                    capture_output=True, text=True).stdout.strip()
    out["nvcc"] = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return out


@app.function(image=image, gpu="H200", cpu=8, memory=65536, timeout=3 * 3600, volumes=VOLUMES)
def op_tests(selector: str = "", tag: str = "", suite: str = "gpu") -> dict:
    """suite "gpu": the Hopper / lane K / lane M op tests and the shared-runtime storage tests the gate runs.
    suite "cpu": the DeepSeek-V4.1 model unit tests (model, contracts, YOCO, batch) on the same image.
    suite "cargo": `cargo test` in the image's Resin core sources; selector "crate[:filter]", e.g.
    "resin-http:cached_tokens" (library tests of that crate whose names contain the filter)."""
    _prepare_runtime()
    tag = tag or time.strftime("%Y%m%d-%H%M%S")
    out_dir = f"{RESULTS}/lane_a/op_tests/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    if suite == "cpu":
        # The model tests load models/cuda/resin_models_cuda/deepseek_v41/model.py relative to their own directory
        # (Path(__file__).parents[1]); mirror the repo layout next to the mounted tests.
        mirror = Path(f"{LIVE}/tests/resin_models_cuda")
        if not mirror.exists():
            mirror.symlink_to(f"{LIVE}/models_cuda/resin_models_cuda", target_is_directory=True)
        files = [str(p) for p in [Path(f"{LIVE}/tests/models_cuda_tests/{name}") for name in (
            "test_deepseek_v41.py", "test_deepseek_v41_contracts.py", "test_deepseek_v41_yoco.py",
            "test_deepseek_v41_batch.py")] if p.exists()]
    else:
        files = [f"{LIVE}/tests/models_cuda_tests/test_deepseek_v41_hopper_gpu.py",
                 *[str(p) for p in [Path(f"{LIVE}/tests/models_cuda_tests/{name}") for name in (
                     "test_deepseek_v41_k1_native_gpu.py", "test_lane_m_gpu.py",
                     "test_deepseek_v41_yoco.py")] if p.exists()],
                 # shared-runtime tests the gate also runs (engine/resin/tests)
                 *[str(p) for p in [Path(f"{LIVE}/tests/resin_tests/{name}") for name in (
                     "test_distributed_cache_storage.py", "test_cache_storage_errors.py",
                     "test_host_cached_metrics.py", "test_storage_reuse_probe.py", "test_storage_reuse.py")]
                   if p.exists()]]
    # No deletes (lead, standing rule): pytest removes an existing --basetemp and, without one, prunes its old numbered
    # temp folders and every garbage-* folder. A fresh, unique basetemp (it does not exist yet) and keep-everything
    # retention leave every folder in place.
    basetemp = f"/tmp/pytest-arc-{tag}-{os.urandom(4).hex()}"
    argv = [VENV_PY, "-m", "pytest", "-x" if os.environ.get("ARC_FAILFAST") else "-q", "-rA", "-p", "no:cacheprovider",
            f"--basetemp={basetemp}", "-o", "tmp_path_retention_count=1000000000", "-o",
            "tmp_path_retention_policy=all", *files, f"--junitxml={out_dir}/junit.xml"]
    if selector and suite != "cargo":
        argv += ["-k", selector]
    env = {**os.environ, "ARC_OPTEST_REPORT": f"{out_dir}/report.jsonl"}
    # engine/resin's pytest pythonpath (pyproject: "tests", "tests/runtime") for the shared-runtime test helpers
    env["PYTHONPATH"] = ":".join([f"{LIVE}/tests/resin_tests", f"{LIVE}/tests/resin_tests/runtime",
                                  env.get("PYTHONPATH", "")])
    cwd = "/tmp"
    if suite == "cargo":
        crate, _, name = (selector or "resin-core").partition(":")
        argv = ["cargo", "test", "--locked", "-p", crate, "--lib", *([name] if name else [])]
        env["CARGO_TARGET_DIR"] = "/tmp/cargo-target"
        cwd = SRC
    t = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=cwd)
    Path(f"{out_dir}/stdout.txt").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    report = []
    if os.path.exists(env["ARC_OPTEST_REPORT"]):
        report = [json.loads(x) for x in Path(env["ARC_OPTEST_REPORT"]).read_text().splitlines() if x.strip()]
    kernel_volume.commit()
    results_volume.commit()
    return {"rc": proc.returncode, "seconds": round(time.time() - t, 1), "gpus": gpu_names(), "tag": tag,
            "tail": (proc.stdout[-6000:] + proc.stderr[-3000:]), "report": report}


def _model_path() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash", local_files_only=True)


SMOKE_OVERRIDES = {  # first three layers: Engram (1), C2 compressor/indexer source (2); no DSpark
    "n_layers": 3, "n_mtp_layers": 0, "compress_ratios": [0, 0, 2], "kv_source_layers": [2],
    "index_source_layers": [2], "candidate_source_layer": -1, "engram_layer_ids": [1],
    "engram_num_embeddings": [384006168], "dspark_target_layer_ids": [],
}


@app.function(image=image, gpu="H200", cpu=16, memory=(65536, 262144), timeout=2 * 3600, volumes=VOLUMES)
def smoke(tag: str, decode_graph: str = "full", n_prompts: int = 3, overrides: dict | None = None,
          census: bool = False) -> dict:
    """Truncated real-checkpoint model on 1x H200 (no EP): load, host Engram, graphs, prefill + greedy decode."""
    _prepare_runtime()
    import arc_v41_harness as H
    out_dir = f"{RESULTS}/lane_a/smoke/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = H.config_json(model_path=_model_path(), out_dir=out_dir, world_size=1, attn_dp=1, ep=1, context=32768,
                        max_batch=4, chunk=2048, draft=0, gmu=0.8, swa_replay_mode="off",
                        decode_graph=decode_graph, serve_http=False, smoke_prompts=n_prompts,
                        inference_overrides=overrides or SMOKE_OVERRIDES, count_graph_nodes=census,
                        profile_prefill=census)
    t = time.time()
    error = None
    try:
        H.rank_main(0, 0, cfg)
    except BaseException as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
    status = json.loads(Path(f"{out_dir}/rank0_status.json").read_text()) if Path(
        f"{out_dir}/rank0_status.json").exists() else {}
    kernel_volume.commit()
    results_volume.commit()
    return {"seconds": round(time.time() - t, 1), "gpus": gpu_names(), "error": error, "status": status}


class _Observe:
    """inference-observe for non-scored runs (lead, 2026-12-01): lane D's bridge in this container, a Modal tunnel to
    it, and the record in the Modal Dict `arc-io-bridge` that the local collector (:18210) follows. The ranks attach
    lane D's Resin step tap plus our DeepSeek expert counter themselves (ARC_IO_TAP=1, ARC_IO_MOE=1). Optionally the
    inference-observe proxy sits in front of ours for per-request lifecycle events. Scored AgentX points never use it."""

    def __init__(self, tag: str, out_dir: str, kind: str, proxy_port: int | None = None, moe: bool = True):
        self.tag, self.out_dir, self.kind, self.proxy_port, self.moe = tag, out_dir, kind, proxy_port, moe
        self.rec: dict | None = None
        self.procs: list = []
        self.tunnel_cm = None

    def __enter__(self):
        import secrets

        os.environ["ARC_IO_TAP"] = "1"  # inherited by the spawned ranks
        os.environ["ARC_IO_MOE"] = "1" if self.moe else "0"
        try:
            token = secrets.token_urlsafe(24)
            log = open(f"{self.out_dir}/bridge.log", "a", buffering=1)
            proxy = f"http://127.0.0.1:{self.proxy_port}" if self.proxy_port else ""
            self.procs.append(subprocess.Popen(
                [VENV_PY, "-m", "harness.bridge", "--port", str(OBS_PORTS["bridge"]), "--tap-port",
                 str(OBS_PORTS["tap"]), "--proxy", proxy, "--gpus", "0,1,2,3"], stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "IO_BRIDGE_TOKEN": token}, cwd="/tmp", start_new_session=True))
            self.tunnel_cm = modal.forward(OBS_PORTS["bridge"])
            tunnel = self.tunnel_cm.__enter__()
            self.rec = {"url": tunnel.url.replace("https://", "wss://", 1), "token": token, "tag": self.tag,
                        "t": time.time(), "state": "serving", "model": "deepseek-ai/DeepSeek-V4.1-Flash",
                        "engine": "arc-resin (ADP4 x EP4, DSpark5)", "kind": self.kind, "gpus": gpu_names()}
            self._put(self.rec)
            print(f"[observe] bridge up for {self.tag}; feed published in Dict {BRIDGE_DICT}", flush=True)
        except Exception as error:  # noqa: BLE001 - observability must never fail the run
            print(f"[observe] disabled: {type(error).__name__}: {error}", flush=True)
        return self

    def start_proxy(self, upstream_port: int) -> None:
        """inference-observe's proxy on self.proxy_port in front of `upstream_port` (request lifecycle events)."""
        log = open(f"{self.out_dir}/io_proxy.log", "a", buffering=1)
        self.procs.append(subprocess.Popen(
            [VENV_PY, "-m", "harness.proxy", "--upstream", f"http://127.0.0.1:{upstream_port}", "--port",
             str(self.proxy_port), "--events", f"{self.out_dir}/io_proxy_events.jsonl"], stdout=log,
            stderr=subprocess.STDOUT, cwd="/tmp", start_new_session=True))
        for _ in range(60):
            try:
                import urllib.request
                urllib.request.urlopen(f"http://127.0.0.1:{self.proxy_port}/v1/models", timeout=3)
                return
            except Exception:  # noqa: BLE001
                time.sleep(1)

    def _put(self, rec: dict) -> None:
        d = modal.Dict.from_name(BRIDGE_DICT, create_if_missing=True)
        d.put(self.tag, rec)
        d.put("current", rec)

    def __exit__(self, *exc):
        try:
            if self.rec:
                self._put({**self.rec, "state": "ended", "t_end": time.time()})
            if self.tunnel_cm is not None:
                self.tunnel_cm.__exit__(None, None, None)
        except Exception as error:  # noqa: BLE001
            print(f"[observe] close: {type(error).__name__}: {error}", flush=True)
        for proc in self.procs:
            if proc.poll() is None:
                proc.terminate()
        os.environ["ARC_IO_TAP"] = "0"
        return False


def _wait_ranks(out_dir: str, ctx, world: int, key: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        statuses = {}
        for r in range(world):
            path = Path(f"{out_dir}/rank{r}_status.json")
            if path.exists():
                try:
                    statuses[r] = json.loads(path.read_text())
                except json.JSONDecodeError:
                    pass
        errors = {r: s["error"] for r, s in statuses.items() if s.get("error")}
        if errors:
            return {"ok": False, "errors": errors, "statuses": statuses}
        dead = [i for i, p in enumerate(ctx.processes) if not p.is_alive()]
        if dead and not all(statuses.get(r, {}).get(key) for r in range(world)):
            return {"ok": False, "errors": {"dead_processes": dead}, "statuses": statuses}
        if all(statuses.get(r, {}).get(key) for r in range(world)):
            return {"ok": True, "statuses": statuses}
        time.sleep(15)
    return {"ok": False, "errors": {"timeout": key}}


def _http_json(port: int, path: str, body: dict | None = None, timeout: float = 3600) -> tuple[int, dict]:
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    if body is None:
        conn.request("GET", path)
    else:
        conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    try:
        return resp.status, json.loads(data)
    except json.JSONDecodeError:
        return resp.status, {"raw": data[:2000].decode(errors="replace")}


def _http_checks(out_dir: str, model_path: str, oracle: str | None) -> dict:
    model = "deepseek-ai/DeepSeek-V4.1-Flash"
    checks = {}
    t = time.time()
    checks["chat"] = _http_json(8000, "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": "What is 17 * 23? Answer with the number."}],
        "max_tokens": 64, "temperature": 0})
    checks["chat_s"] = round(time.time() - t, 2)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{model_path}/tokenizer.json")
    ids = tok.encode("The capital of France is", add_special_tokens=True).ids
    t = time.time()
    checks["completions_ids"] = _http_json(8000, "/v1/completions", {
        "model": model, "prompt": ids, "max_tokens": 16, "temperature": 0, "logprobs": 5, "prompt_logprobs": 1})
    checks["completions_text"] = _http_json(8000, "/v1/completions", {
        "model": model, "prompt": "def fibonacci(n):", "max_tokens": 32, "temperature": 0, "logprobs": 2})
    checks["completions_s"] = round(time.time() - t, 2)
    checks["models"] = _http_json(8000, "/v1/models")
    if oracle:  # one short oracle row over HTTP: prompt logprobs must agree with the offline Engine pass
        rows = json.load(open(oracle))
        row = min(rows, key=lambda r: len(r["prompt_ids"]))
        checks["oracle_row_http"] = {"id": row.get("id"), "response": _http_json(8000, "/v1/completions", {
            "model": model, "prompt": row["prompt_ids"], "max_tokens": 8, "temperature": 0, "logprobs": 5,
            "prompt_logprobs": 1})}
    json.dump(checks, open(f"{out_dir}/http_checks.json", "w"), indent=1)
    return checks


def _gsm8k(out_dir: str, limit: int | None, concurrency: int, context: int) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0", "HF_HOME": "/tmp/hf-eval",
           "OPENAI_API_KEY": "EMPTY", "PYTHONPATH": f"{LIVE}/h200/evals"}
    max_tokens = min(context - 4096, 16384)  # InferenceX lm_eval.max_output_tokens
    argv = ["/opt/lmeval/bin/python", "-m", "lm_eval", "--model", "local-chat-completions", "--apply_chat_template",
            "--tasks", f"{LIVE}/h200/evals/gsm8k.yaml", "--output_path", f"{out_dir}/gsm8k", "--log_samples",
            "--model_args", ",".join([
                "model=deepseek-ai/DeepSeek-V4.1-Flash", "base_url=http://127.0.0.1:8000/v1/chat/completions",
                "api_key=EMPTY", "eos_string=</s>", "max_retries=5", f"num_concurrent={concurrency}",
                "timeout=1800", "tokenized_requests=False", f"max_length={context}"]),
            "--gen_kwargs", f"max_tokens={max_tokens},temperature=0"]
    if limit:
        argv += ["--limit", str(limit)]
    t = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd="/tmp")
    Path(f"{out_dir}/gsm8k_stdout.txt").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    results = {}
    for path in Path(f"{out_dir}/gsm8k").rglob("results_*.json"):
        results = json.loads(path.read_text())
    scores = (results.get("results") or {}).get("gsm8k", {})
    return {"rc": proc.returncode, "minutes": round((time.time() - t) / 60, 1), "scores": scores,
            "n_samples": (results.get("n-samples") or {}).get("gsm8k"), "argv": argv,
            "stderr_tail": proc.stderr[-3000:]}


@app.function(image=image, gpu="H200:4", cpu=48, memory=(327680, 786432), timeout=4 * 3600, volumes=VOLUMES)
def full(tag: str, oracle_rel: str | None = None, parity_rows: list[int] | None = None, gsm8k_limit: int | None = 0,
         gsm8k_conc: int = 64, draft: int = 5, max_batch: int = 32, context: int = 131072,
         hold_s: int = 0, gsm8k_budget_min: float = 70.0, tap: bool = True,
         fidelity_tag: str | None = None, fidelity_max_tokens: int = 8192, swa_replay: str = "off",
         swa_replay_tokens: int = 140, max_batch_tokens: int = 0, env_overrides: dict | None = None) -> dict:
    """Full model on 4x H200 (ADP4/EP4, Hopper stand-ins, host Engram): parity pass, HTTP checks, GSM8K.
    env_overrides (KEY=VALUE flags, e.g. a measured numerics variant) are inherited by every rank."""
    import socket

    import resin
    _prepare_runtime()
    import arc_v41_proxy as P
    import arc_v41_harness as H
    os.environ.update(env_overrides or {})  # inherited by the spawned rank processes
    started = time.time()
    model_path = _model_path()
    out_dir = f"{RESULTS}/lane_a/full/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    oracle = f"{RESULTS}/{oracle_rel}" if oracle_rel else None
    cfg = H.config_json(model_path=model_path, out_dir=out_dir, world_size=4, attn_dp=4, ep=4, context=context,
                        max_batch=max_batch, chunk=2048, draft=draft, gmu=0.85, swa_replay_mode=swa_replay,
                        swa_replay_tokens=swa_replay_tokens, max_batch_tokens=max_batch_tokens,
                        oracle=oracle, parity_rows=parity_rows, serve_http=True,
                        fidelity={"vllm_dir": f"{RESULTS}/lane_a/fidelity/vllm/{fidelity_tag}", "k": 64,
                                  "max_tokens": fidelity_max_tokens} if fidelity_tag else None)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    observe = _Observe(tag, out_dir, "full").__enter__() if tap else None
    if tap:  # per-request lifecycle log (engines with the request-id change; others ignore it)
        os.environ["RESIN_REQUEST_LOG"] = f"{out_dir}/resin_requests.jsonl"
    ctx = resin.process.spawn(H.rank_main, args=(port, cfg), devices=[f"cuda:{i}" for i in range(4)], join=False)
    report = {"tag": tag, "gpus": gpu_names(), "config": json.loads(cfg), "observe": bool(observe and observe.rec),
              "env_overrides": env_overrides or {}}
    try:
        ready = _wait_ranks(out_dir, ctx, 4, "ready_for_http", 3 * 3600)
        report["startup"] = {"ok": ready["ok"], "errors": ready.get("errors"),
                             "minutes": round((time.time() - started) / 60, 1),
                             "ranks": {r: {k: v for k, v in s.items() if k not in ("traceback",)}
                                       for r, s in ready.get("statuses", {}).items()}}
        if not ready["ok"]:
            report["tracebacks"] = {r: s.get("traceback") for r, s in ready.get("statuses", {}).items()
                                    if s.get("traceback")}
            return report
        for _ in range(240):
            try:
                if _http_json(8100, "/health", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(5)
        if oracle:
            from parity_report import compare
            from tokenizers import Tokenizer
            ours = {}
            for path in sorted(Path(out_dir).glob("parity_driver*.json")):
                for rec in json.load(open(path)):
                    ours[rec["index"]] = rec
            summary, rows = compare(json.load(open(oracle)), ours, Tokenizer.from_file(f"{model_path}/tokenizer.json"))
            json.dump({"summary": summary, "rows": rows}, open(f"{out_dir}/parity_report.json", "w"), indent=1)
            report["parity"] = summary
            results_volume.commit()
        if fidelity_tag:  # KL vs the vLLM reference passes, scored by the ranks before HTTP came up
            from kl_report import report as kl
            report["fidelity"] = kl(f"{RESULTS}/lane_a/fidelity/vllm/{fidelity_tag}", f"{out_dir}/fidelity_ours")
            json.dump(report["fidelity"], open(f"{out_dir}/fidelity_report.json", "w"), indent=1)
            results_volume.commit()
        P.serve_proxy(8000, 8100, f"{model_path}/tokenizer.json")
        report["http_checks"] = _http_checks(out_dir, model_path, oracle)
        if gsm8k_limit is not None and gsm8k_limit > 0:
            report["gsm8k"] = _gsm8k(out_dir, gsm8k_limit, gsm8k_conc, context)
        elif gsm8k_limit == 0:
            # Probe 100 questions; run the full 1,319 only if it projects inside the time budget.
            probe = _gsm8k(f"{out_dir}/probe100", 100, gsm8k_conc, context)
            report["gsm8k_probe100"] = probe
            projected = probe["minutes"] * 1319 / 100
            report["gsm8k_projected_minutes"] = round(projected, 1)
            results_volume.commit()
            if probe["rc"] == 0 and projected <= gsm8k_budget_min:
                report["gsm8k"] = _gsm8k(out_dir, None, gsm8k_conc, context)
        if hold_s:
            time.sleep(hold_s)
    finally:
        report["minutes"] = round((time.time() - started) / 60, 1)
        json.dump(report, open(f"{out_dir}/report.json", "w"), indent=1, default=str)
        for p in ctx.processes:
            if p.is_alive():
                p.terminate()
        if observe:
            observe.__exit__(None, None, None)
        kernel_volume.commit()
        results_volume.commit()
    return report


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES)
def lmeval_selftest() -> dict:
    """CPU: run the exact GSM8K lm-eval command against a stub chat server (always answers '#### 42')."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Steps.\n#### 42"},
                 "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                                      "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 8000), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = f"{RESULTS}/lane_a/lmeval_selftest/{time.strftime('%Y%m%d-%H%M%S')}"
    result = _gsm8k(out, 8, 4, 131072)
    server.shutdown()
    results_volume.commit()
    return result


AGENTX_DATASETS = ("semianalysisai/cc-traces-weka-062126",)
_DS_CHECK = ("import sys; from datasets import load_dataset; "
             "[print(n, len(load_dataset(n, split='train'))) for n in sys.argv[1:]]")


def _agentx_datasets_ok() -> str:
    """Corpus preflight before any model load (the corpora were warmed into arc-hf-cache by infra/vllm_ref.py)."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    p = subprocess.run(["/opt/agentx/bin/python", "-c", _DS_CHECK, *AGENTX_DATASETS], env=env, capture_output=True,
                       text=True)
    if p.returncode != 0:
        raise RuntimeError("AgentX corpus not loadable offline:\n" + p.stderr[-1500:])
    return p.stdout.strip()


def _agentx_point(out_dir: str, model_path: str, conc: int, duration: int, url: str = "http://localhost:8000") -> dict:
    """One AgentX point with the official harness against our proxy on :8000, InferenceX fast-mode settings."""
    art = f"{out_dir}/c{conc}/aiperf_artifacts"
    os.makedirs(art, exist_ok=True)
    argv = ["/opt/agentx/bin/agentx", "profile", "--url", url,
            "--model", "deepseek-ai/DeepSeek-V4.1-Flash", "--tokenizer", model_path, "--concurrency", str(conc),
            "--benchmark-duration", str(duration), "--tokenizer-trust-remote-code", "--no-server-metrics",
            "--output-artifact-dir", art, "--public-dataset", "semianalysis_cc_traces_weka_062126"]
    if duration <= 1200:
        argv += ["--warmup-requests-per-lane", "1"]  # InferenceX AIPERF_EXPERIMENTAL_FAST settings
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    t = time.time()
    proc = subprocess.run(argv, env=env, capture_output=True, text=True, cwd="/tmp")
    Path(f"{out_dir}/c{conc}/agentx.stdout").write_text(proc.stdout)
    Path(f"{out_dir}/c{conc}/agentx.stderr").write_text(proc.stderr)
    point = {"conc": conc, "rc": proc.returncode, "minutes": round((time.time() - t) / 60, 1), "argv": argv}
    summary = Path(f"{art}/profile_export_aiperf.json")
    if summary.exists():
        from arc.agentx_metrics import point as infx_point

        d = json.loads(summary.read_text())
        duration_s = d["benchmark_duration"]["avg"]
        isl, osl = d["total_isl"]["avg"], d["total_osl"]["avg"]
        point.update(infx_point(art, 4))  # tput_per_gpu, p90_intvty, p90_ttft: InferenceX definitions, warmup out
        point.update({
            "aiperf_aggregate": {"p90_intvty": round(1000.0 / d["inter_token_latency"]["p90"], 2),
                                 "p90_ttft": round(d["time_to_first_token"]["p90"] / 1000.0, 3),
                                 "note": "aiperf's own aggregate (warmup records included); not the scored number"},
            "duration_s": round(duration_s, 1), "total_isl": isl, "total_osl": osl,
            "requests_all": d.get("request_count", {}).get("avg"),
            "itl_ms": {k: d["inter_token_latency"].get(k) for k in ("avg", "p50", "p90", "p99")},
            "ttft_ms": {k: d["time_to_first_token"].get(k) for k in ("avg", "p50", "p90", "p99")},
            "isl_p50": d["input_sequence_length"].get("p50"), "osl_avg": d["output_sequence_length"].get("avg"),
            "errors": d.get("error_summary"), "was_cancelled": d.get("was_cancelled"),
        })
    else:
        point["stderr_tail"] = proc.stderr[-3000:]
    return point


@app.function(image=image, gpu="H200:4", cpu=48, memory=(327680, 1048576), timeout=10 * 3600, volumes=VOLUMES)
def agentx(tag: str, concs: list[int], duration: int = 1200, draft: int = 5, al: float = 3.51, max_batch: int = 64,
           context: int = 1048576, sanity_rows: list[int] | None = None,
           oracle_rel: str = "vllm_ref/20261201-200057-oracle-c1/oracle.json", diagnostic: bool = False,
           swa_replay: str = "off", swa_replay_tokens: int = 140, max_batch_tokens: int = 0,
           host_cache_gb: float = 0.0, host_cache_policy: str = "write_through", checkpoint_interval: int = 0,
           env_overrides: dict | None = None) -> dict:
    """AgentX fast-mode points for our engine on 4x H200: real DSpark-K drafts with the golden synthetic AL,
    ignore_eos serving, session-affine DP routing. A lossless parity sanity subset runs first (offline, real
    verification) at the same K. Scored runs keep the inference-observe tap fully off; `diagnostic=True` turns on the
    tap, the expert counter and the inference-observe proxy (points are then diagnostics, never scored)."""
    import socket

    import resin
    report = {"tag": tag, "gpus": gpu_names(), "datasets": _agentx_datasets_ok()}  # preflight before model load
    report["env_overrides"] = env_overrides or {}
    os.environ.update(env_overrides or {})  # inherited by the spawned rank processes (a measured variant)
    _prepare_runtime()
    import arc_v41_harness as H
    import arc_v41_proxy as P
    started = time.time()
    model_path = _model_path()
    out_dir = f"{RESULTS}/lane_a/agentx/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    oracle = f"{RESULTS}/{oracle_rel}"
    rows = sanity_rows if sanity_rows is not None else [0, 1, 2, 3, 18, 19, 20, 9]
    cfg = H.config_json(model_path=model_path, out_dir=out_dir, world_size=4, attn_dp=4, ep=4, context=context,
                        max_batch=max_batch, chunk=2048, draft=draft, gmu=0.85, swa_replay_mode=swa_replay,
                        swa_replay_tokens=swa_replay_tokens, max_batch_tokens=max_batch_tokens,
                        host_cache_gb=host_cache_gb, host_cache_policy=host_cache_policy,
                        checkpoint_interval=checkpoint_interval,
                        oracle=oracle, parity_rows=rows, serve_http=True, synthetic_al=al, agentx=True)
    report["config"] = json.loads(cfg)
    report["diagnostic"] = diagnostic
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ["ARC_IO_TAP"] = "0"
    observe = _Observe(tag, out_dir, "agentx-diagnostic", proxy_port=8002).__enter__() if diagnostic else None
    if diagnostic:  # per-request lifecycle (engine request id, cached tokens, queue, TTFT); ignored by older engines
        os.environ["RESIN_REQUEST_LOG"] = f"{out_dir}/resin_requests.jsonl"
    ctx = resin.process.spawn(H.rank_main, args=(port, cfg), devices=[f"cuda:{i}" for i in range(4)], join=False)
    try:
        ready = _wait_ranks(out_dir, ctx, 4, "ready_for_http", 4 * 3600)
        report["startup"] = {"ok": ready["ok"], "errors": ready.get("errors"),
                             "minutes": round((time.time() - started) / 60, 1),
                             "ranks": {r: {k: v for k, v in st.items() if k != "traceback"}
                                       for r, st in ready.get("statuses", {}).items()}}
        if not ready["ok"]:
            report["tracebacks"] = {r: st.get("traceback") for r, st in ready.get("statuses", {}).items()
                                    if st.get("traceback")}
            return report
        from parity_report import compare
        from tokenizers import Tokenizer
        ours = {}
        for path in sorted(Path(out_dir).glob("parity_driver*.json")):
            for rec in json.load(open(path)):
                ours[rec["index"]] = rec
        oracle_rows = json.load(open(oracle))
        summary, prow = compare([oracle_rows[i] for i in sorted(ours)], {k: ours[i] for k, i in enumerate(sorted(ours))},
                                Tokenizer.from_file(f"{model_path}/tokenizer.json"))
        report["parity_sanity"] = summary
        json.dump({"summary": summary, "rows": prow}, open(f"{out_dir}/parity_sanity.json", "w"), indent=1)
        for _ in range(240):
            try:
                if _http_json(8100, "/health", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(5)
        router = P.SessionRouter(4, f"{out_dir}/router.jsonl")
        P.serve_proxy(8000, 8100, f"{model_path}/tokenizer.json", router=router)
        # AgentX contract checks: ignore_eos honoured (exact output length) and usage present in the stream.
        status, body = _http_json(8000, "/v1/chat/completions", {
            "model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": "Say hi."}],
            "max_tokens": 64, "ignore_eos": True, "temperature": 1.0})
        report["ignore_eos_check"] = {"status": status, "usage": body.get("usage")}
        report["points"] = []
        url = "http://localhost:8000"
        if observe:
            observe.start_proxy(8000)
            url = "http://localhost:8002"
        results_volume.commit()
        for conc in concs:
            point = _agentx_point(out_dir, model_path, conc, duration, url)
            point["router"] = dict(router.stats)
            try:  # engine prefix-cache counters after the point (one scrape, not a tap)
                import urllib.request
                metrics = urllib.request.urlopen("http://127.0.0.1:8100/metrics", timeout=10).read().decode()
                Path(f"{out_dir}/c{conc}/engine_metrics.txt").write_text(metrics)
                point["prefix_cache"] = {line.split()[0]: float(line.split()[-1]) for line in metrics.splitlines()
                                         if line.startswith("resin:prefix_cache")}
            except Exception as error:  # noqa: BLE001
                point["prefix_cache"] = {"error": f"{type(error).__name__}: {error}"[:200]}
            report["points"].append(point)
            json.dump(report, open(f"{out_dir}/report.json", "w"), indent=1, default=str)
            results_volume.commit()
    finally:
        report["minutes"] = round((time.time() - started) / 60, 1)
        json.dump(report, open(f"{out_dir}/report.json", "w"), indent=1, default=str)
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
        if observe:
            observe.__exit__(None, None, None)
        kernel_volume.commit()
        results_volume.commit()
    return report


@app.function(image=image, gpu="H200:4", cpu=32, memory=(262144, 786432), timeout=3 * 3600, volumes=VOLUMES)
def reference(tag: str, vllm_tag: str = "fid1-k64", max_len: int = 1024, k: int = 1024,
              ours_rel: str | None = None) -> dict:
    """Fidelity gate part 2: the checkpoint's own inference/model.py in reference precision (ckpt_ref/kernel.py: FP64
    accumulation, the checkpoint's quantization points, FP64 all-reduce), teacher-forced on vLLM run A's token ids
    for every row up to max_len tokens. Then KL(reference || vLLM A, vLLM B, ours)."""
    import socket

    import numpy as np
    import resin
    _prepare_runtime()
    started = time.time()
    model_path = _model_path()
    out_dir = f"{RESULTS}/lane_a/fidelity/reference/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    vdir = f"{RESULTS}/lane_a/fidelity/vllm/{vllm_tag}"
    rows = []
    for path in sorted(Path(f"{vdir}/run_a").glob("row*.npz")):
        d = np.load(path)
        n = len(d["tokens"])
        if n > max_len:
            continue
        at = np.full((n, d["ids"].shape[1]), -1, dtype=np.int64)
        at[: n - 1] = d["ids"][1:n]                       # reference row t scores token t+1 = vLLM row t+1
        rows.append({"index": int(path.stem.removeprefix("row")), "ids": d["tokens"].tolist(), "at_ids": at.tolist()})
    json.dump(rows, open(f"{out_dir}/rows.json", "w"))
    cfg = json.dumps({"model_path": model_path, "inference_dir": f"{model_path}/inference", "out_dir": out_dir,
                      "rows_file": f"{out_dir}/rows.json", "max_seq_len": max(2048, max_len + 64), "k": k})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    from ckpt_ref.run_reference import rank_main
    ctx = resin.process.spawn(rank_main, args=(4, port, cfg), devices=[f"cuda:{i}" for i in range(4)], join=False)
    report = {"tag": tag, "gpus": gpu_names(), "rows": [r["index"] for r in rows], "vllm_tag": vllm_tag}
    try:
        deadline = time.time() + 2.5 * 3600
        while time.time() < deadline:
            st = {}
            for r in range(4):
                try:
                    st[r] = json.load(open(f"{out_dir}/ref_rank{r}_status.json"))
                except (OSError, json.JSONDecodeError):
                    pass
            if any(v.get("error") for v in st.values()) or (len(st) == 4 and all(v.get("done") for v in st.values())):
                break
            if not any(p.is_alive() for p in ctx.processes) and len(st) < 4:
                break
            time.sleep(10)
        report["ranks"] = st
        if st.get(0, {}).get("done"):
            from kl_report import report_vs_reference
            report["kl"] = report_vs_reference(out_dir, vdir, f"{RESULTS}/{ours_rel}" if ours_rel else None)
    finally:
        report["minutes"] = round((time.time() - started) / 60, 1)
        json.dump(report, open(f"{out_dir}/report.json", "w"), indent=1, default=str)
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
        results_volume.commit()
    return report


@app.function(image=image, cpu=4, memory=32768, timeout=1800, volumes=VOLUMES)
def agentx_preflight() -> dict:
    """CPU: corpus loadable offline from arc-hf-cache, harness CLI present, tokenizer loads in the harness venv."""
    out = {"datasets": _agentx_datasets_ok()}
    out["cli"] = subprocess.run(["/opt/agentx/bin/agentx", "profile", "--help"], capture_output=True,
                                text=True).stdout[:400]
    path = _model_path()
    p = subprocess.run(["/opt/agentx/bin/python", "-c",
                        "import sys; from transformers import AutoTokenizer; "
                        "t = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True); "
                        "print(type(t).__name__, len(t('hello world')['input_ids']))", path],
                       capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    out["tokenizer"] = (p.stdout + p.stderr[-800:]).strip()
    return out


@app.function(image=image, gpu="H200:4", cpu=48, memory=(327680, 786432), timeout=4 * 3600, volumes=VOLUMES)
def timeline(tag: str, configs: list[list[int]], draft: int = 5, al: float = 3.51, max_batch: int = 64,
             context: int = 1048576, oracle_rel: str = "vllm_ref/20261201-200057-oracle-c1/oracle.json",
             fidelity_tag: str | None = None, env_overrides: dict | None = None, tap: bool = True,
             swa_replay: str = "off", swa_replay_tokens: int = 140, fidelity_max_tokens: int = 8192) -> dict:
    """Time accounting on 4x H200 (offline Engine API): per config (total concurrency, context) a profiled prefill
    chunk, decode step wall time with and without overlap, DSpark phase timings and a decode kernel census."""
    import socket

    import resin
    _prepare_runtime()
    import arc_v41_harness as H
    started = time.time()
    model_path = _model_path()
    out_dir = f"{RESULTS}/lane_a/timeline/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    os.environ.update(env_overrides or {})  # inherited by the spawned rank processes
    cfg = H.config_json(model_path=model_path, out_dir=out_dir, world_size=4, attn_dp=4, ep=4, context=context,
                        max_batch=max_batch, chunk=2048, draft=draft, gmu=0.85, swa_replay_mode=swa_replay,
                        swa_replay_tokens=swa_replay_tokens,
                        oracle=f"{RESULTS}/{oracle_rel}", parity_rows=[], serve_http=False, synthetic_al=al if draft else None,
                        timeline={"configs": configs, "warm": 5, "measure": 20, "profile": 3} if configs else None,
                        fidelity={"vllm_dir": f"{RESULTS}/lane_a/fidelity/vllm/{fidelity_tag}", "k": 64,
                                  "max_tokens": fidelity_max_tokens} if fidelity_tag else None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # PLAN rule: every diagnostic run counts experts too. The counter adds a few small kernels per MoE layer to each
    # captured step; time accounting reports them separately (kernel census class "observe").
    observe = _Observe(tag, out_dir, "fidelity+timeline").__enter__() if tap else None
    ctx = resin.process.spawn(H.rank_main, args=(port, cfg), devices=[f"cuda:{i}" for i in range(4)], join=False)
    report = {"tag": tag, "gpus": gpu_names(), "config": json.loads(cfg), "env_overrides": env_overrides or {},
              "observe": bool(observe and observe.rec)}
    try:
        done = _wait_ranks(out_dir, ctx, 4, "done", 3 * 3600)
        report["ok"] = done["ok"]
        report["errors"] = done.get("errors")
        report["ranks"] = {r: {k: v for k, v in st.items() if k not in ("traceback",)}
                           for r, st in done.get("statuses", {}).items()}
        report["tracebacks"] = {r: st.get("traceback") for r, st in done.get("statuses", {}).items()
                                if st.get("traceback")}
        if fidelity_tag:
            from kl_report import report as kl
            report["fidelity"] = kl(f"{RESULTS}/lane_a/fidelity/vllm/{fidelity_tag}", f"{out_dir}/fidelity_ours")
            json.dump(report["fidelity"], open(f"{out_dir}/fidelity_report.json", "w"), indent=1)
    finally:
        report["minutes"] = round((time.time() - started) / 60, 1)
        json.dump(report, open(f"{out_dir}/report.json", "w"), indent=1, default=str)
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
        if observe:
            observe.__exit__(None, None, None)
        kernel_volume.commit()
        results_volume.commit()
    return report
