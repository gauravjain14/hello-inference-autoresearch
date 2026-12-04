"""CPU contracts of the opt-in vLLM routed-expert backend on Hopper (ARC_HOPPER_MOE=vllm): its selection is agreed
across ranks before any expert weights are prepared, and the agreed setting reaches every MoE layer."""

from types import SimpleNamespace

import pytest
from test_deepseek_v41 import _ranks_agree


def _agree(selected, available, deterministic, all_reduce_min):
    from resin_models_cuda.deepseek_v41.cuda import agree_hopper_moe

    return agree_hopper_moe(
        all_reduce_min,
        selected=bool(selected),
        available=bool(available),
        deterministic=bool(deterministic),
    )


@pytest.mark.parametrize("deterministic", [0, 1])
def test_vllm_moe_runs_when_every_rank_selects_and_imports_it(deterministic):
    ranks = [(1, 1, deterministic)] * 4
    assert _ranks_agree(ranks, _agree) == [(True, bool(deterministic))] * 4
    assert _ranks_agree([(0, 0, 0)] * 4, _agree) == [(False, False)] * 4
    assert _agree(1, 1, deterministic, None) == (True, bool(deterministic))  # one rank


def test_deterministic_flag_is_ignored_when_no_rank_selects_the_backend():
    """With the vLLM backend off the flag has no effect, so ranks that differ on it still start."""
    ranks = [(0, 0, 1), (0, 0, 0), (0, 0, 1), (0, 0, 0)]
    assert _ranks_agree(ranks, _agree) == [(False, False)] * 4


@pytest.mark.parametrize(
    "ranks,message",
    [
        ([(1, 1, 0), (0, 0, 0), (1, 1, 0), (1, 1, 0)], "disagree"),  # one rank did not select it
        ([(1, 1, 1), (1, 1, 0), (1, 1, 1), (1, 1, 1)], "disagree"),  # vllm, one rank not deterministic
        ([(1, 1, 0), (1, 1, 0), (1, 0, 0), (1, 1, 0)], "does not import"),  # one rank's import failed
    ],
)
def test_vllm_moe_mismatch_raises_on_every_rank(ranks, message):
    results = _ranks_agree(ranks, _agree)
    assert all(isinstance(error, RuntimeError) and message in str(error) for error in results)


def test_runner_prepares_experts_with_the_agreed_backend():
    from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

    calls = []
    runner = object.__new__(DeepSeekV41CudaRunner)
    runner._model = SimpleNamespace(prepare_weights=lambda *args, **kwargs: calls.append(kwargs))
    runner.tensor_parallel = SimpleNamespace(sum=None)
    runner.expert_backend = "flashinfer"
    runner.prefill_chunk_size, runner.max_batch_size, runner.speculative_draft_tokens = 2048, 4, 5
    runner._prepare_model_weights()
    assert calls[-1]["vllm_moe"] is False and calls[-1]["vllm_moe_deterministic"] is False
    runner.vllm_moe, runner.vllm_moe_deterministic = True, True
    runner._prepare_model_weights()
    assert calls[-1]["vllm_moe"] is True and calls[-1]["vllm_moe_deterministic"] is True


def test_selection_reads_the_environment(monkeypatch):
    from resin_models_cuda.deepseek_v41 import vllm_moe

    monkeypatch.delenv("ARC_HOPPER_MOE", raising=False)
    monkeypatch.delenv("ARC_HOPPER_MOE_DETERMINISTIC", raising=False)
    assert not vllm_moe.selected()
    assert vllm_moe.deterministic()  # captured decode graphs need repeatable kernels
    monkeypatch.setenv("ARC_HOPPER_MOE", "vllm")
    assert vllm_moe.selected()
    monkeypatch.setenv("ARC_HOPPER_MOE_DETERMINISTIC", "0")
    assert not vllm_moe.deterministic()


def test_activation_follows_vllm_with_and_without_a_swiglu_limit():
    from resin_models_cuda.deepseek_v41.vllm_moe import humming_activation

    clamped = humming_activation(10.0)["activation_impl"]
    assert "fminf(a, (10.0f))" in clamped and "fminf(b, (10.0f)), -(10.0f)" in clamped
    plain = {"activation_type": "binary_split", "activation_impl": "(a / (1.f + expf(-a))) * b"}
    assert humming_activation(0) == plain and humming_activation(None) == plain
