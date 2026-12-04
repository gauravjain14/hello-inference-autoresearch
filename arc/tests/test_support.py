"""What the app says is missing when Resin can't run a model (arc/support.py)."""
from arc import support

QWEN3_MOE = {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "num_attention_heads": 32,
             "num_key_value_heads": 4, "num_experts": 128, "num_experts_per_tok": 8, "num_hidden_layers": 48,
             "torch_dtype": "bfloat16"}
GPT_OSS = {"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"], "num_attention_heads": 64,
           "num_key_value_heads": 8, "num_local_experts": 32, "num_experts_per_tok": 4, "sliding_window": 128,
           "layer_types": ["sliding_attention", "full_attention"], "quantization_config": {"quant_method": "mxfp4"}}


def _status(r):
    return {p["part"].split(" (")[0]: p["status"] for p in r["parts"]}


def test_a_new_family_names_each_missing_part():
    r = support.gaps(QWEN3_MOE, "H200", qualified={"inkling2-mini": ["B300", "H200"]})
    s = _status(r)
    assert s["model family"] == "missing" and s["mixture of experts"] == "missing"
    assert s["attention"] == "available"  # GQA has an SM90 kernel in other families: the port's starting point
    assert "gpt-oss-20b (H200)" in next(p["resin"] for p in r["parts"] if p["part"] == "attention")  # sliding covers full
    assert s["kernels for this GPU"] == "available"
    assert "qwen3_moe" in r["summary"] and "128 experts" in r["summary"]
    weights = next(p["resin"] for p in r["parts"] if p["part"] == "weight format")
    assert weights.count("gemma4-e2b (A100-80GB)") == 1  # a preset's own GPU listed as qualified too is named once


def test_a_family_resin_runs_has_nothing_missing():
    r = support.gaps(GPT_OSS, "H200")
    assert r["missing"] == [] and r["summary"].startswith("nothing")


def test_a_gpu_without_any_preset_is_named():
    r = support.gaps(GPT_OSS, "L40S")
    assert {p["part"].split(" (")[0] for p in r["missing"]} >= {"model family", "kernels for this GPU"}


def test_a_qualified_gpu_counts():
    inkling = {"model_type": "inkling2_loop", "architectures": ["Inkling2LoopForConditionalGeneration"], "num_attention_heads": 24,
               "num_key_value_heads": 8, "num_experts": 128, "num_experts_per_tok": 8, "torch_dtype": "bfloat16",
               "quantization_config": {"quant_method": "modelopt"}}
    assert _status(support.gaps(inkling, "H200"))["model family"] == "other_gpu"
    assert _status(support.gaps(inkling, "H200", qualified={"inkling2-mini": ["B300", "H200"]}))["model family"] == "available"
