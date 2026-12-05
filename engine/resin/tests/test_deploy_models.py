"""Shared serving/benchmark configuration preserves runner and checkpoint contracts."""

import importlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from deploy.models import (
    MODEL_SPECS,
    create_recipe,
    create_runner,
    download_checkpoint,
    get_model,
    image_environment,
    prepare_runtime,
    require_checkpoint,
    validate_gpu,
)


def test_model_preset_names_are_hyphenated_identifiers():
    for key, spec in MODEL_SPECS.items():
        assert key == spec.name
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key), key


@pytest.mark.parametrize("spec", MODEL_SPECS.values(), ids=lambda spec: spec.name)
def test_cuda_scorer_cache_is_persisted_for_every_deployment(spec):
    env = image_environment(spec)
    if spec.backend != "cuda":
        assert env == {}
        return
    assert spec.kernel_volume is not None and spec.kernel_mount is not None
    assert env["QUACK_CACHE_ENABLED"] == "1"
    for key in ("QUACK_CACHE_DIR", "CUTE_DSL_CACHE_DIR"):
        assert Path(env[key]).is_relative_to(spec.kernel_mount)


@pytest.mark.parametrize("name", ["gemma4-31b", "gemma4-e2b", "deepseek-v41"])
def test_runtime_prepares_persistent_cute_cache(tmp_path, name):
    spec = replace(get_model(name), kernel_mount=str(tmp_path))
    prepare_runtime(spec)
    env = image_environment(spec)
    assert Path(env["QUACK_CACHE_DIR"]).is_dir()
    assert Path(env["CUTE_DSL_CACHE_DIR"]).is_dir()


@pytest.mark.parametrize(
    "name,module_name,runner_name",
    [
        ("ornith10-35b-mlx", "qwen3_5", "Qwen35MlxRunner"),
        ("qwen35-08b-mlx", "qwen3_5", "Qwen35MlxRunner"),
        ("qwen35-08b-mtp-mlx", "qwen3_5", "Qwen35MlxRunner"),
        ("qwen38-27b-mlx", "qwen3_5", "Qwen35MlxRunner"),
        ("inkling2-mini-mlx", "inkling2", "Inkling2MlxRunner"),
    ],
)
def test_mlx_factory_constructs_single_device_runner(
    monkeypatch, tmp_path, name, module_name, runner_name
):
    spec = get_model(name)
    calls = []

    def record(*args, **kwargs):
        calls.append((args, kwargs))

    module = SimpleNamespace(**{runner_name: record})
    monkeypatch.setitem(sys.modules, f"resin_models_mlx.{module_name}", module)

    def create(model=spec, **overrides):
        options: dict[str, Any] = dict(
            device="mps",
            context_length=8192,
            max_batch_size=8,
            prefill_chunk_size=spec.prefill_chunk_size,
            draft_tokens=spec.draft_tokens,
        )
        return create_runner(model, checkpoint, **(options | overrides))

    checkpoint = tmp_path / spec.name
    create()
    draft_options = (
        {"speculative_draft_tokens": spec.draft_tokens}
        if module_name == "qwen3_5"
        else {}
    )
    assert calls == [
        (
            (checkpoint,),
            {
                "memory_utilization": spec.gpu_memory_utilization,
                "max_seq_len": 8192,
                "max_batch_size": 8,
                "prefill_chunk_size": 8192,
                "include_vision": not spec.text_only,
                **draft_options,
            },
        )
    ]
    create(model=replace(spec, text_only=True))
    assert calls[-1][1]["include_vision"] is False
    if module_name == "inkling2":
        with pytest.raises(ValueError, match="requires draft_tokens=0"):
            create(draft_tokens=4)
    else:
        create(draft_tokens=0)
        assert calls[-1][1]["speculative_draft_tokens"] == 0
    with pytest.raises(ValueError, match="no separate assistant checkpoint"):
        create(draft_tokens=1, assistant_checkpoint=tmp_path / "mtp")
    with pytest.raises(ValueError, match="one Apple Silicon device"):
        create(groups=object())
    create(prefill_chunk_size=4096)
    assert calls[-1][1]["prefill_chunk_size"] == 4096
    with pytest.raises(ValueError, match="expert_backend"):
        create(expert_backend="flashinfer")
    # MLX presets have no managed volume; their checkpoint is always explicit.
    with pytest.raises(ValueError, match="no managed checkpoint volume"):
        create_runner(
            spec,
            device="mps",
            context_length=8192,
            max_batch_size=8,
            prefill_chunk_size=spec.prefill_chunk_size,
            draft_tokens=0,
        )


@pytest.mark.parametrize(
    "name,expected_recipe",
    [("ornith10-35b-mlx", "ornith"), ("qwen35-08b-mlx", "qwen3_5")],
)
def test_mlx_presets_use_matching_media_capabilities(
    monkeypatch, tmp_path, name, expected_recipe
):
    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    import resin.recipe
    from resin.recipe import Image, Media, Message, Role, Text

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(
        [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ]
    )
    processor = SimpleNamespace(tokenizer=tokenizer)
    monkeypatch.setattr(
        "transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: processor
    )
    native_recipe = resin.recipe.get_native_recipe
    calls = []

    def create(recipe_name, owner, **kwargs):
        calls.append((recipe_name, owner, kwargs))
        return native_recipe(recipe_name, owner, **kwargs)

    monkeypatch.setattr(resin.recipe, "get_native_recipe", create)
    recipe = create_recipe(name, tmp_path)
    text_only = get_model(name).text_only
    assert calls == [(expected_recipe, processor, {"text_only": text_only})]
    recipe.render([Message(Role.USER, [Text("hello")])])
    image = Image.from_rgb(np.zeros((2, 2, 3), dtype=np.float32))
    if text_only:
        with pytest.raises(ValueError, match="does not support media"):
            recipe.render([Message(Role.USER, [image])])
    else:
        items = recipe.render([Message(Role.USER, [image])]).media
        assert items and isinstance(items[0], Media)


def make_checkpoint(path, required_files):
    path.mkdir(parents=True)
    for name in required_files:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        contents = (
            {"weight_map": {"weight": "model.safetensors"}}
            if name == "model.safetensors.index.json"
            else {}
        )
        target.write_text(json.dumps(contents))
    (path / "model.safetensors").write_bytes(b"weights")


@pytest.mark.parametrize("name", MODEL_SPECS)
def test_existing_complete_cache_adoption_never_downloads(monkeypatch, tmp_path, name):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    spec = replace(get_model(name), model_mount=str(tmp_path))
    make_checkpoint(spec.path, spec.checkpoint.required_files)
    if spec.assistant:
        make_checkpoint(spec.assistant_path, spec.assistant.required_files)

    def no_download(*args, **kwargs):
        raise AssertionError("unexpected download")

    monkeypatch.setattr("huggingface_hub.snapshot_download", no_download)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        require_checkpoint(spec)
    report = download_checkpoint(spec, metadata_only=True)
    assert report["cache_hit"] and report["metadata_only"]
    assert require_checkpoint(spec) == spec.path
    (spec.path / "model.safetensors").write_bytes(b"changed size")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        require_checkpoint(spec)


def test_local_checkpoint_override_needs_no_volume_marker(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    spec = get_model("gpt-oss-20b")
    make_checkpoint(tmp_path / "local", spec.checkpoint.required_files)
    assert require_checkpoint(spec, checkpoint=tmp_path / "local") == tmp_path / "local"


@pytest.mark.parametrize(
    "draft,groups",
    [(1, None), (5, None), (8, None)],
)
def test_inkling2_rejects_unsupported_runtime_options(draft, groups):
    with pytest.raises(ValueError, match="target-only or seven-token"):
        create_runner(
            "inkling2-small",
            device="cuda:0",
            groups=groups,
            context_length=1024,
            max_batch_size=1,
            prefill_chunk_size=4096,
            draft_tokens=draft,
        )


def test_inkling2_factory_enables_qualified_attention_prologue(monkeypatch):
    from resin_models_cuda.inkling2 import cuda

    monkeypatch.setattr(cuda, "Inkling2CudaRunner", lambda *args, **kwargs: kwargs)
    options = create_runner(
        "inkling2-small",
        device="cuda:0",
        context_length=1024,
        max_batch_size=1,
        prefill_chunk_size=4096,
        draft_tokens=7,
        expert_backend="cute-dsl",
    )
    assert options["fused_attention_prologue"] is True
    assert options["expert_backend"] == "cute-dsl"


@pytest.mark.parametrize(
    "name", ["inkling2-small", "inkling2-mini", "inkling2-mini-mlx"]
)
def test_inkling2_recipe_uses_checkpoint_tokenizer_and_image_settings(tmp_path, name):
    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from resin.recipe import Image, Message, Role, Text

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(
        [
            "<|message_system|>",
            "<|message_user|>",
            "<|message_model|>",
            "<|content_text|>",
            "<|content_image|>",
            "<|content_thinking|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
            "<|unused_200054|>",
        ]
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "processor_config.json").write_text(
        json.dumps({"image_processor": {"size": {"height": 8, "width": 8}}})
    )

    recipe = create_recipe(name, tmp_path)
    assert recipe.input_modalities == ["text", "image"]
    image = Image.from_rgb(np.zeros((9, 2, 3), dtype=np.float32))
    prompt = recipe.render([Message(Role.USER, [image, Text("Describe this.")])])
    image_token = tokenizer.token_to_id("<|unused_200054|>")
    assert prompt.token_ids.tolist().count(image_token) == 2
    assert len(prompt.media) == 1
    assert prompt.media[0].image.shape == (16, 8, 3)
    if name == "inkling2-mini-mlx":
        text_only = create_recipe(replace(get_model(name), text_only=True), tmp_path)
        assert text_only.input_modalities == ["text"]
        text_only.render([Message(Role.USER, [Text("hello")])])
        with pytest.raises(ValueError, match="does not support media"):
            text_only.render([Message(Role.USER, [image])])


@pytest.mark.parametrize(
    "model,gpu",
    [
        ("gemma4-31b", "B200"),
        ("qwen38-27b", "B300"),
        ("inkling2-small", "H200"),
        ("deepseek-v41", "H100"),
    ],
)
def test_gpu_override_cannot_reuse_incompatible_kernel_cache(model, gpu):
    with pytest.raises(ValueError, match="GPU-specific kernel configuration"):
        validate_gpu(model, gpu)
    assert validate_gpu(model) == get_model(model).gpu


@pytest.mark.parametrize("gpu", ["H100", "H200"])
def test_gpt_gpu_override_preserves_sm90_kernel_architecture(gpu):
    assert validate_gpu("gpt-oss-120b", gpu) == gpu


@pytest.mark.parametrize(
    "gpu,torch_arch,sm_arch",
    [(None, "10.3a", "sm_103a"), ("H200", "9.0a", "sm_90a")],
)
def test_alternate_gpu_compiles_for_its_own_architecture(gpu, torch_arch, sm_arch):
    spec = replace(get_model("inkling2-mini"), alternate_gpus=("H200",))
    assert validate_gpu(spec, gpu) == (gpu or "B300")
    env = image_environment(spec, gpu)
    assert env["TORCH_CUDA_ARCH_LIST"] == env["FLASHINFER_CUDA_ARCH_LIST"] == torch_arch
    assert env["CUTE_DSL_ARCH"] == env["FLASH_ATTENTION_ARCH"] == sm_arch
    with pytest.raises(ValueError, match="GPU-specific kernel configuration"):
        image_environment(spec, "B200")


def test_inkling2_mini_on_h200_is_offered_only_by_its_measured_quality(monkeypatch):
    from deploy import models

    assert validate_gpu("inkling2-mini", "H200") == "H200"
    record = models.QUALIFICATIONS["inkling2-mini", "H200"]
    assert record.passed and record.engine_commit and record.reference
    # One score more than one point below the reference closes the door again.
    worse = models._score("gsm8k", 1270 - 14, 1270, 1319)  # -1.06 points
    assert not worse.passed
    monkeypatch.setitem(
        models.QUALIFICATIONS,
        ("inkling2-mini", "H200"),
        replace(record, deciding=(*record.deciding, worse)),
    )
    with pytest.raises(ValueError, match="GPU-specific kernel configuration"):
        validate_gpu("inkling2-mini", "H200")


def test_inkling2_mini_is_not_offered_on_an_h100_that_nobody_measured():
    with pytest.raises(ValueError, match="GPU-specific kernel configuration"):
        validate_gpu("inkling2-mini", "H100")


def test_the_one_point_rule():
    """The owner, 2026-12-04 01:54: "let's loosen the error to -1%. -0.5% is too tight." """
    from deploy.models import Qualification, _score

    assert _score("b", 990, 1000, 1000).passed  # exactly 1.0 below
    assert _score("b", 994, 1000, 1000).passed  # 0.6 below: failed under the half-point rule
    assert not _score("b", 989, 1000, 1000).passed  # 1.1 below
    assert _score("b", 1000, 900, 1000).passed  # above the reference always passes
    empty = Qualification(engine_commit="a", reference="b", record="c", deciding=())
    assert not empty.passed  # no scores is not a pass


def test_presets_list_no_alternate_gpu():
    # GPUs a preset was not built for are opened by a passed Qualification, never by a list.
    assert {k: s.alternate_gpus for k, s in MODEL_SPECS.items() if s.alternate_gpus} == {}


@pytest.mark.parametrize("gpu", ["B200", "B300"])
def test_gpt_oss_runs_on_blackwell_with_labelled_standins(gpu):
    """FA4, TinyGEMM and QuACK have SM100 kernels; the SM90 MXFP4 MoE does not,
    so Blackwell runs the torch stand-in, and the plan names it as a lever."""
    from deploy.models import kernel_plan

    assert validate_gpu("gpt-oss-20b", gpu) == gpu
    plan = kernel_plan("gpt-oss-20b", gpu)
    assert plan["arch"] == "sm100" and plan["missing"] == []
    assert [s["op"] for s in plan["standins"]] == ["moe"]
    standin = plan["standins"][0]
    assert "torch" in standin["standin"] and standin["lever"]
    assert {n["op"] for n in plan["native"]} >= {"attention", "router", "norm_rope"}


@pytest.mark.parametrize("gpu", ["H100", "H200"])
def test_gpt_oss_on_hopper_needs_no_standin(gpu):
    from deploy.models import kernel_plan

    plan = kernel_plan("gpt-oss-120b", gpu)
    assert (plan["arch"], plan["standins"], plan["missing"]) == ("sm90", [], [])


def test_gpu_without_a_compile_target_is_refused_with_the_reason():
    from deploy.models import kernel_plan

    plan = kernel_plan("gpt-oss-20b", "A100-80GB")
    assert plan["arch"] is None and {m["op"] for m in plan["missing"]} >= {"attention"}
    with pytest.raises(ValueError, match="GPU-specific kernel configuration.*A100"):
        validate_gpu("gpt-oss-20b", "A100-80GB")


def test_family_without_a_kernel_table_keeps_its_qualified_gpus():
    from deploy.models import kernel_plan

    plan = kernel_plan("qwen38-27b", "B300")
    assert plan["declared"] is False
    with pytest.raises(ValueError, match="GPU-specific kernel configuration"):
        validate_gpu("qwen38-27b", "B300")


def test_failed_qualification_is_refused_even_when_kernels_exist(monkeypatch):
    from deploy import models

    monkeypatch.setitem(
        models.FAILED_QUALIFICATIONS, ("gpt-oss-20b", "B200"), "test record"
    )
    with pytest.raises(
        ValueError, match="GPU-specific kernel configuration.*test record"
    ):
        validate_gpu("gpt-oss-20b", "B200")


@pytest.mark.parametrize(
    "gpu,arch", [(None, "9.0a"), ("H100", "9.0a"), ("B200", "10.0a"), ("B300", "10.3a")]
)
def test_gpt_oss_image_compiles_for_the_selected_gpu(gpu, arch):
    from deploy.jit_cache import kernel_cache_env

    env = image_environment("gpt-oss-20b", gpu)
    assert env == {
        **kernel_cache_env(arch),
        "MAX_JOBS": "12",
        "CMAKE_BUILD_PARALLEL_LEVEL": "12",
    }


def test_gpt_oss_image_refuses_a_gpu_without_kernels():
    with pytest.raises(ValueError, match="GPU-specific kernel configuration"):
        image_environment("gpt-oss-20b", "A100-80GB")


def test_device_names_select_a_gpu():
    from deploy.models import gpu_from_device_name

    assert gpu_from_device_name("NVIDIA H200") == "H200"
    assert gpu_from_device_name("NVIDIA H100 80GB HBM3") == "H100"
    assert gpu_from_device_name("NVIDIA B300 SXM6 AC") == "B300"
    assert gpu_from_device_name("NVIDIA A100-SXM4-80GB") is None


@pytest.mark.parametrize(
    "maximum,expected",
    [
        (3, (1, 2, 3)),
        (8, (1, 2, 3, 4, 6, 8)),
        (17, (1, 2, 3, 4, 6, 8, 12, 16, 17)),
    ],
)
def test_glm_default_target_and_mtp_catalogs_match_physical_batches(
    monkeypatch, maximum, expected
):
    module = importlib.import_module("resin_models_cuda.glm5_3_flash.cuda")
    calls = []

    class Runner:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(module, "Glm53FlashCudaRunner", Runner)
    for drafts in (0, 1, 3, 7):
        create_runner(
            "glm53-flash",
            device="cuda:0",
            context_length=4096,
            max_batch_size=maximum,
            prefill_chunk_size=512,
            draft_tokens=drafts,
        )
    shapes = tuple((batch, 4096) for batch in expected)
    assert all(call["cuda_graph_decode_shapes"] == shapes for call in calls)
    for active in range(1, maximum + 1):
        selected = [
            next(
                shape
                for shape in call["cuda_graph_decode_shapes"]
                if shape[0] >= active
            )
            for call in calls
        ]
        assert selected == [selected[0]] * len(calls)


def test_qwen4_decode_catalog_crosses_batches_with_width_buckets(monkeypatch):
    module = importlib.import_module("resin_models_cuda.qwen4.cuda")
    calls = []

    class Runner:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs["cuda_graph_decode_shapes"])

    monkeypatch.setattr(module, "Qwen4CudaRunner", Runner)
    for catalog in (None, (1, 16)):
        create_runner(
            "qwen4-35b-a3b-fp8",
            device="cuda:0",
            context_length=40960,
            max_batch_size=16,
            prefill_chunk_size=8192,
            draft_tokens=0,
            decode_batch_sizes=catalog,
        )
    widths = (2560, 5120, 10240, 20480, 40960)
    batches = (1, 2, 3, 4, 6, 8, 12, 16)
    assert calls[0] == tuple((b, w) for b in batches for w in widths)
    assert calls[1] == tuple((b, w) for b in (1, 16) for w in widths)


@pytest.mark.parametrize(
    "policy,catalog,expected",
    [
        ("full", (3, 5, 8), ((3, 4096), (5, 4096), (8, 4096))),
        ("full", (), ()),
        ("disabled", None, ()),
    ],
)
def test_glm_explicit_catalog_and_disabled_override_remain_authoritative(
    monkeypatch, policy, catalog, expected
):
    module = importlib.import_module("resin_models_cuda.glm5_3_flash.cuda")
    calls = []

    class Runner:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs["cuda_graph_decode_shapes"])

    monkeypatch.setattr(module, "Glm53FlashCudaRunner", Runner)
    for drafts in (0, 3):
        create_runner(
            "glm53-flash",
            device="cuda:0",
            context_length=4096,
            max_batch_size=8,
            prefill_chunk_size=512,
            draft_tokens=drafts,
            decode_graph=policy,
            decode_batch_sizes=catalog,
        )
    assert calls == [expected, expected]


@pytest.mark.parametrize("include_mtp", [False, True])
@pytest.mark.parametrize("checkpoint", ["serving", "full-window"])
def test_glm_serving_checkpoints_allow_real_engine_prefix_reuse(
    include_mtp, checkpoint
):
    from output_helpers import forward_output

    from resin import (
        Engine,
        RunnerConfig,
        SamplingParams,
        SchedulerConfig,
    )
    from resin.models.glm5_3_flash.config import Glm53Config
    from resin_models_cuda.glm5_3_flash.cache import CacheGeometry

    spec = get_model("glm53-flash")
    chunk = spec.prefill_chunk_size if checkpoint == "serving" else spec.context_length
    geometry = CacheGeometry.from_config(
        Glm53Config(), state_tokens=chunk, include_mtp=include_mtp
    )

    class Runner:
        # Actual model geometry and native Engine ownership, without allocating
        # cache tensors or model weights. Only publication/lookup is tested.
        runner_config = RunnerConfig(
            cache_layout=geometry.layout(128),
            max_batch_tokens=chunk,
            prefill_chunk_size=chunk,
            continuation_prefill=True,
            max_accepted_per_step=4 if include_mtp else 1,
        )

        def __init__(self):
            self.plans = []

        def bind_resources(self, binding):
            self.binding = binding

        def forward(self, plan):
            self.plans.append(plan)
            output = forward_output(
                [int(plan.token_ids[end - 1]) + 1 for end in plan.token_indptr[1:]]
            )
            receipts = {}
            for group in plan.cache_groups:
                if group.state is None:
                    continue
                for reservation_id, row, prefix, _, _ in group.state.checkpoint_slots:
                    start, end = plan.token_range(row)
                    if int(plan.context_lengths[row]) + end - start == prefix:
                        receipts[reservation_id] = None
            return output.with_state_checkpoints(tuple(receipts))

    runner = Runner()
    with Engine(
        runner,
        context_length=spec.context_length,
        max_running_requests=spec.max_batch_size,
        prefix_cache=True,
        scheduler_config=SchedulerConfig(
            max_batch_tokens=chunk, prefill_chunk_size=chunk
        ),
    ) as engine:
        prompt = list(range(spec.prefill_chunk_size + 256))
        first = engine.submit(
            prompt, sampling_params=SamplingParams(max_output_tokens=1)
        )
        while engine.has_work():
            engine.step()
        assert first.take_result() == [len(prompt)]
        runner.plans.clear()
        second = engine.submit(
            prompt, sampling_params=SamplingParams(max_output_tokens=1)
        )
        expected = spec.prefill_chunk_size if checkpoint == "serving" else 0
        assert second.cached_tokens == expected
        while engine.has_work():
            engine.step()
        assert runner.plans[0].context_lengths.tolist() == [expected]
        assert sum(plan.num_tokens for plan in runner.plans) == len(prompt) - expected
        assert second.take_result() == [len(prompt)]


@pytest.mark.parametrize(
    "name", ["ornith10-35b-mlx", "qwen35-08b-mlx", "inkling2-mini-mlx"]
)
def test_local_presets_require_an_explicit_checkpoint(tmp_path, name):
    spec = get_model(name)
    with pytest.raises(ValueError, match="runs locally"):
        require_checkpoint(spec)
    with pytest.raises(ValueError, match="no managed volume"):
        download_checkpoint(spec, metadata_only=True)
    checkpoint = tmp_path / name
    make_checkpoint(checkpoint, spec.checkpoint.required_files)
    assert require_checkpoint(spec, checkpoint=checkpoint) == checkpoint


@pytest.mark.parametrize(
    "name,ceiling",
    [
        ("ornith10-35b-mlx", 262_144),
        ("qwen35-08b-mlx", 262_144),
        ("inkling2-mini-mlx", 1_048_576),
    ],
)
def test_mlx_presets_use_checkpoint_context_ceiling(name, ceiling):
    assert get_model(name).context_length == ceiling


def test_qwen_cuda_numerics_change_only_when_a_deployment_asks(monkeypatch, tmp_path):
    calls = []
    module = SimpleNamespace(
        Qwen3_5CudaRunner=lambda *args, **kwargs: calls.append(kwargs)
    )
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen3_5.cuda", module)

    def create(model="qwen38-27b", **overrides):
        return create_runner(
            model,
            tmp_path,
            device="cuda:0",
            context_length=1024,
            max_batch_size=1,
            prefill_chunk_size=4096,
            draft_tokens=0,
            decode_batch_sizes=[1],
            **overrides,
        )

    create()
    assert calls[-1]["kv_cache_dtype"] == "fp8"  # the family default, unchanged
    assert calls[-1]["weight_quantization"] is None
    create(weight_quantization="fp8", kv_cache_dtype="bfloat16")
    assert calls[-1]["weight_quantization"] == "fp8"
    assert calls[-1]["kv_cache_dtype"] == "bfloat16"
    preset = replace(get_model("qwen38-27b"), weight_quantization="fp8")
    create(preset)
    assert calls[-1]["weight_quantization"] == "fp8"
    with pytest.raises(ValueError, match="weight_quantization"):
        create("gpt-oss-20b", weight_quantization="fp8")
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        create("gpt-oss-20b", kv_cache_dtype="bfloat16")
