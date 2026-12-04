"""The Hugging Face Transformers reference (infra/launcher/hf_ref.py), on a tiny random Llama on CPU: its scores follow
vLLM's prompt-logprob convention, padding in pass B changes nothing but numerics, and its CPU check loads only what
Transformers itself knows.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_hf_reference.py
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from arc.tests.test_acceptance_dsv41 import home  # noqa: F401 (the clone fixture)
from infra.launcher import hf_ref

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
# This workstation's flash-attn build does not match its torch; these tests run on CPU and never use it, so the model
# modules must not import it (Transformers imports it whenever it finds the package and a GPU).
import transformers.utils as _tu  # noqa: E402
_tu.is_flash_attn_2_available = _tu.import_utils.is_flash_attn_2_available = lambda: False


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return transformers.LlamaForCausalLM(cfg).eval()


def test_scores_follow_vllms_prompt_logprob_positions(tiny):
    seq = [5, 17, 3, 88, 42, 7, 7, 19]
    (tid, lps, actual), = hf_ref.score(tiny, [seq], k=5, pad_id=0, chunk=3)  # chunks smaller than the row
    with torch.no_grad():
        ref = torch.log_softmax(tiny(torch.tensor([seq])).logits[0].float(), -1)
    assert (tid[0] == -1).all() and np.isnan(actual[0])  # nothing predicts the first token
    for t in range(1, len(seq)):  # position t: the distribution of token t given the tokens before it
        assert actual[t] == pytest.approx(ref[t - 1, seq[t]].item(), abs=1e-5)
        assert tid[t, 0] == ref[t - 1].argmax().item() and lps[t, 0] == pytest.approx(ref[t - 1].max().item(), abs=1e-5)


def test_pass_b_pads_rows_together_and_only_numerics_move(tiny):
    seqs = [[5, 17, 3, 88, 42], [9, 9, 1], [60, 2, 33, 4, 4, 4, 70]]
    a = [hf_ref.score(tiny, [s], k=4, pad_id=0)[0] for s in seqs]
    groups = hf_ref.batches([len(s) for s in seqs], budget=16)
    assert sorted(i for g in groups for i in g) == [0, 1, 2] and any(len(g) > 1 for g in groups)
    for g in groups:
        for i, b in zip(g, hf_ref.score(tiny, [seqs[i] for i in g], k=4, pad_id=0)):
            np.testing.assert_allclose(a[i][2][1:], b[2][1:], atol=1e-4)
    assert hf_ref.batches([100, 3000, 3000], budget=4096) == [[0], [1], [2]]  # too long to pair: alone


def test_greedy_continuations_stop_at_end_of_sequence(tiny):
    prompts = [[5, 17, 3], [9, 9, 1, 2, 3]]
    for (gen, finish), p in zip(hf_ref.generate(tiny, prompts, max_new=6, pad_id=0, eos_ids=set()), prompts):
        assert finish == "length" and len(gen) == 6
        ref = tiny.generate(torch.tensor([p]), max_new_tokens=6, do_sample=False, pad_token_id=0)[0, len(p):].tolist()
        assert gen == ref
    first = hf_ref.generate(tiny, [prompts[0]], max_new=6, pad_id=0, eos_ids=set())[0][0][0]
    gen, finish = hf_ref.generate(tiny, [prompts[0]], max_new=6, pad_id=0, eos_ids={first})[0]
    assert gen == [first] and finish == "stop"


def test_the_cpu_check_takes_what_transformers_knows_and_nothing_else(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    transformers.LlamaConfig(vocab_size=97, hidden_size=32, num_hidden_layers=1,
                             num_attention_heads=4).save_pretrained(good)
    (bad / "config.json").write_text(json.dumps({"model_type": "inkling2_loop", "architectures": ["X"]}))
    ok = hf_ref.servable(str(good))
    assert ok["ok"] and ok["engine"] == "transformers" and ok["model_type"] == "llama"
    assert ok["model_class"] == "LlamaForCausalLM"
    no = hf_ref.servable(str(bad))
    assert not no["ok"] and no["stage"] == "config" and "inkling2_loop" in no["cause"]


TRANSFORMERS_ONLY = r'''
import arc.orchestrator as om
from arc import ledger, reference_engine as R
R.recipe_images = lambda repo, timeout=20: {"url": "https://recipes.vllm.ai/x/y", "images": []}
R.digest = lambda ref, timeout=20: ref if "@" in ref else ref + "@sha256:" + "b" * 64
om.kb.load = lambda *a, **k: []
o._model_type = lambda: "newarch"
calls = []
def job(name, params, tag, gpu=True):
    calls.append([name, params.get("engine"), gpu])
    if params.get("engine") == "transformers":
        return {"ok": True, "engine": "transformers", "version": "4.60.0", "model_type": "newarch",
                "architectures": ["NewArchForCausalLM"], "cause": None}
    return {"ok": False, "version": "0.33.0", "cause": "vLLM 0.33.0 loads the config but has no model class"}
o.job = job
sel = o.resolve_reference()
cal, summary = o.p_calibration()
o.rec("phases", "phase_done", phase="calibration", result=cal, summary=summary)
pt = {"tput_per_gpu": 900.0, "p90_intvty": 80.0}
report = o._report_result([], {2: pt}, {2: pt}, {"verdict": "timeline", "reason": "timeline reached"})
out = {"report": report, "sel": sel, "calls": calls, "ref": o.ref_params("reference", {}), "bar": o.ref_params("agentx", {}),
       "cal": cal, "summary": summary, "decisions": [r["summary"] for r in ledger.read(o.rid, "decisions")]}
print(json.dumps(out))
'''


def test_a_model_no_vllm_serves_gets_a_transformers_reference_and_no_bar(home):  # noqa: F811
    from arc.tests.test_acceptance_dsv41 import _script
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "acme/newarch-1b", "dry_run": False, "workload": {"conc": [2]}})
    res = _script(home, rid, TRANSFORMERS_ONLY)
    assert [c[1] for c in res["calls"]] == ["vllm", "vllm", "transformers"] and not any(c[2] for c in res["calls"])
    sel = res["sel"]
    assert sel["engine"] == "transformers" and sel["version"] == "4.60.0" and sel["bar_serve_args"] == []
    assert res["ref"] == {"ref_image": sel["image"], "ref_engine": "transformers"}  # the oracle job runs hf_ref
    assert res["cal"] == {"points": [], "no_bar": res["cal"]["no_bar"]} and "not a serving engine" in res["summary"]
    assert any("Reference engine for newarch: Transformers 4.60.0" in d for d in res["decisions"])
    assert any(d.startswith("Calibration: no performance bar.") for d in res["decisions"])
    assert "| 2 | - | 900 tok/s/GPU at 80 tok/s/user | 900 tok/s/GPU at 80 tok/s/user | - | - | no bar |" in res["report"]
    assert any(line.startswith("No performance bar: the reference is Hugging Face Transformers") for line in res["report"])


def test_every_reference_engine_takes_the_same_oracle_rows():
    from infra.launcher import vllm_app

    class Tok:  # a chat template that is the last message, ids one per character
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            return messages[-1]["content"]

        def __call__(self, text, add_special_tokens):
            return {"input_ids": [ord(c) for c in text]}

    prompts = [{"id": "a", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4},
               {"id": "dup", "messages": [{"role": "user", "content": "hello"}]},
               {"id": "long", "text": "x" * 20, "max_tokens": 1},
               {"id": "b", "text": "abc"}]
    todo, skipped = vllm_app._oracle_inputs(prompts, Tok(), limit=12)
    assert [(p["id"], len(ids), mt) for p, ids, mt in todo] == [("a", 5, 4)]  # "dup" renders to the same ids
    assert [s["id"] for s in skipped] == ["long", "b"] and "over the limit of 12 tokens" in skipped[0]["why"]


def test_a_short_context_caps_the_gsm8k_output_budget(tmp_path, monkeypatch):
    """TinyLlama serves 2,048 tokens: a GSM8K prompt plus the default 2,048-token budget would be refused."""
    from pathlib import Path

    from infra.launcher import vllm_app
    monkeypatch.syspath_prepend(str(Path(vllm_app.__file__).parent))  # gsm8k, as the container imports it
    rows = [{"question": "q" * n, "answer": "#### 4"} for n in (100, 300)]
    f = tmp_path / "gsm8k_test.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(vllm_app, "GSM8K_FILE", str(f))

    class Tok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            return messages[-1]["content"]

        def __call__(self, text, add_special_tokens):
            return {"input_ids": [0] * len(text)}

    gsm, ids, golds, budget = vllm_app._gsm_inputs(Tok(), 2, ctx=2048, max_tokens=2048)
    assert len(gsm) == 2 and golds == ["4", "4"] and budget == 2048 - max(map(len, ids)) and budget < 2048 - 300
    assert vllm_app._gsm_inputs(Tok(), 2, ctx=131072, max_tokens=2048)[3] == 2048  # a long context: unchanged
