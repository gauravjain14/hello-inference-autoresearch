"""The registry offers a preset on any GPU its kernels (or labelled stand-ins) cover, and says which stand-ins run;
the launcher's engine container compiles for, and caches under, the GPU it actually got."""
from __future__ import annotations

import sys

import pytest

from infra.launcher.registry import RESIN, resin_runner


@pytest.mark.parametrize("gpu", ["B200", "B300"])
def test_gpt_oss_is_offered_on_blackwell_with_its_standins_named(gpu):
    r = resin_runner("openai/gpt-oss-20b", gpu, 1)
    assert r["supported"] is True, r
    assert [s["op"] for s in r["standins"]] == ["moe"]
    assert "stand-ins: moe (torch" in r["reason"] and "lever" in r["reason"], r["reason"]


@pytest.mark.parametrize("gpu", ["H100", "H200"])
def test_hopper_runs_native_kernels_only(gpu):
    r = resin_runner("openai/gpt-oss-20b", gpu, 1)
    assert r["supported"] is True and r["standins"] == [] and "stand-in" not in r["reason"], r


def test_a_gpu_without_kernels_still_needs_a_port_lane():
    r = resin_runner("openai/gpt-oss-20b", "A100-80GB", 1)
    assert r["supported"] is False and "port lane" in r["reason"], r


@pytest.fixture
def resin_deploy(monkeypatch):
    """engine/resin's `deploy` package importable, as the container's sys.path makes it; restored afterwards."""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "deploy" or k.startswith("deploy.")}
    monkeypatch.syspath_prepend(str(RESIN))
    yield
    for k in [k for k in sys.modules if k == "deploy" or k.startswith("deploy.")]:
        sys.modules.pop(k)
    sys.modules.update(saved)


def test_engine_container_compiles_for_the_gpu_it_got(resin_deploy):
    from infra.launcher import resin_app

    hopper = resin_app._arch_env(["NVIDIA H200"])
    baked = resin_app._runtime_env()
    assert {k: v for k, v in hopper.items() if k in baked} == {k: baked[k] for k in hopper if k in baked}
    blackwell = resin_app._arch_env(["NVIDIA B200", "NVIDIA B200"])
    abi = blackwell["RESIN_KERNEL_CACHE_ABI"]
    assert "sm100a" in abi and blackwell["TORCH_CUDA_ARCH_LIST"] == "10.0a"
    assert blackwell["FLASH_ATTENTION_ARCH"] == blackwell["CUTE_DSL_ARCH"] == "sm_100a"
    for key in ("TRITON_CACHE_DIR", "CUTE_DSL_CACHE_DIR", "HUMMING_CACHE_DIR"):
        assert f"/{abi}/" in blackwell[key], key
    assert resin_app._arch_env(["NVIDIA A100-SXM4-80GB"]) == {}
    assert resin_app._arch_env([]) == {}
