"""Tests for the knowledge base (arc/kb): the seed's schema and evidence, provenance, the append-only store and its
chain, priors (most recent applicable result, exact lever ids, conditions), and the planner reading it. CPU only.
Every test that writes runs against a temporary ARC_HOME; the seed's evidence is verified against the shared checkout.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kb.py
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from arc import kb, ledger
from arc.kb import store
from arc.ledger import GENESIS, _canon

SHARED = ledger.ROOT  # the shared checkout (docs, runs, code the seed cites)
REPO = Path(__file__).resolve().parents[2]  # this commit's own tree (a merge train runs it from an archive)
SCOPE = {"family": "deepseek_v41", "hardware": "H200", "workload": "agentx", "engine": "resin", "regime": "prefill",
         "conc": [16]}
CAP = "Cap max_batch_tokens at 4,096-8,192 under attention DP (stand-in for vLLM's long-prefill-token-threshold)"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A temporary ARC_HOME with the doc a test finding cites."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("measured: it helps\n")
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    return tmp_path


def _finding(**kw) -> kb.Finding:
    base = dict(id="t/one", claim="a measured thing", kind="lever_result", scope=dict(SCOPE),
                evidence=[{"kind": "doc", "path": "docs/note.md", "quote": "it helps"}], date="2026-12-02",
                confidence="medium", measured_by="test", levers=[kb.lever_id(CAP)],
                effect={"verdict": "confirmed", "metric": "tput_per_gpu", "delta_pct": 12.0})
    return kb.Finding(**{**base, **kw})


# ---- the seed ----------------------------------------------------------------------------------------------------
def test_seed_is_valid_and_ids_are_unique():
    seed = kb.load(include_store=False)
    assert len(seed) >= 20
    for f in seed:
        assert kb.validate(f) == [], f.id
    ids = [json.loads(ln)["id"] for ln in kb.SEED.read_text().splitlines() if ln.strip()]
    assert len(ids) == len(set(ids))


def test_seed_covers_lesson_20():
    loaded = kb.load(include_store=False)
    # a superseded fact is covered by the record that replaced it (its successor states what changed)
    ids = {f.id for f in loaded} | {s for f in loaded for s in f.supersedes}
    for need in ("resin-dsv41-runner-blackwell-only", "resin-inkling2-attention-sm100", "vllm-h200-indexer-fp8-cache",
                 "vllm-h200-bf16-wo-a", "vllm-h200-moe-act-fp8-128", "vllm-h200-replay-128",
                 "agentx-dsv41-4xh200-prefill-bound", "prefill-cap-8192-before-mixed-step"):
        assert need in ids


def test_every_seed_evidence_link_resolves_or_is_uncheckable_here():
    """A link resolves in this commit's own tree (code and docs a change brings with it, such as a new engine switch's
    capability entry citing its own source) or in the shared checkout (data/ and runs/, not in git). Before 2026-12-04
    every link was read from the shared checkout only, so a seed entry citing code not yet on main failed in the merge
    train's workstation run of the very commit that adds that code."""
    seeds = kb.load(include_store=False)
    here, shared = kb.verify(seeds, root=REPO), kb.verify(seeds, root=SHARED)
    broken = [(fid, why) for fid, links in shared.items() for (ok, why), (ok_here, _) in zip(links, here[fid])
              if ok is False and ok_here is not True]
    assert broken == []


# ---- provenance ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("link", [
    {"kind": "doc", "path": "../Neon/x.md"},
    {"kind": "doc", "path": "Compilers//Neon/x.md"},
    {"kind": "doc", "path": "/etc/hostname"},
    {"kind": "artifact", "path": "../autoresearch-studio/runs/x/result.json"},
    {"kind": "artifact", "path": "runs/ArStudio/x.json"},
    {"kind": "public", "url": "https://localhost:8420/x"},
    {"kind": "public", "url": "http://github.com/x"},
    {"kind": "public", "url": "https://github.com.evil.example/x"},
    {"kind": "ledger", "run": "../../Neon", "stream": "points", "sha": "a" * 64},
])
def test_provenance_refuses_outside_paths_other_teams_and_unlisted_hosts(home, link):
    assert kb.provenance(link)
    assert any("provenance" in e for e in kb.validate(_finding(evidence=[link])))
    with pytest.raises(ValueError):
        kb.add(_finding(evidence=[link]))
    assert not kb.store_path().exists()


def test_provenance_allows_repo_paths_and_public_hosts(home):
    assert kb.provenance({"kind": "doc", "path": "docs/note.md"}) is None
    assert kb.provenance({"kind": "public", "url": "https://github.com/SemiAnalysisAI/InferenceX"}) is None
    assert kb.provenance({"kind": "public", "url": "https://docs.vllm.ai/en/latest/"}) is None
    assert kb.provenance({"kind": "public", "url": "https://www.baseten.co/blog/"}) is None  # the ultrafast write-up


def test_the_deny_list_is_an_operator_setting(home):
    (home / "state").mkdir()
    (home / "state" / "operator.json").write_text(json.dumps({"kb": {"deny": ["docs"]}}))
    assert kb.provenance({"kind": "doc", "path": "docs/note.md"})
    assert kb.provenance({"kind": "doc", "path": "Compilers/Neon/x.md"}) is None  # the setting replaced the default


# ---- evidence -----------------------------------------------------------------------------------------------------
def test_ledger_links_need_a_long_unique_sha(home):
    sha = ledger.append("r1", "points", {"kind": "p", "v": 1})
    ledger.append("r1", "points", {"kind": "p", "v": 2})
    assert kb.verify_link({"kind": "ledger", "run": "r1", "stream": "points", "sha": sha[:12]})[0] is True
    assert kb.verify_link({"kind": "ledger", "run": "r1", "stream": "points", "sha": sha[:8]})[0] is False
    assert kb.verify_link({"kind": "ledger", "run": "r1", "stream": "points", "sha": "f" * 12})[0] is False
    assert kb.verify_link({"kind": "ledger", "run": "r1", "stream": "points", "sha": sha, "index": 1})[0] is False


def test_add_refuses_evidence_that_does_not_resolve(home):
    with pytest.raises(ValueError, match="quote not found"):
        kb.add(_finding(evidence=[{"kind": "doc", "path": "docs/note.md", "quote": "never written"}]))
    with pytest.raises(ValueError, match="missing"):
        kb.add(_finding(evidence=[{"kind": "doc", "path": "docs/absent.md"}]))
    assert not kb.store_path().exists()


def test_sample_findings_never_enter_the_shared_store(home):
    with pytest.raises(ValueError):
        kb.add(_finding(sample=True))
    assert not kb.store_path().exists()


# ---- the store ------------------------------------------------------------------------------------------------------
def test_store_is_hash_chained_and_append_only(home):
    kb.add(_finding(id="t/a"))
    kb.add(_finding(id="t/b"))
    prev = GENESIS
    for ln in kb.store_path().read_text().splitlines():
        row = json.loads(ln)
        assert row["prev"] == prev
        assert row["sha"] == hashlib.sha256((prev + _canon(row["rec"])).encode()).hexdigest()
        prev = row["sha"]
    assert kb.chain()["ok"] and len(kb.chain()["records"]) == 2


def test_a_torn_or_tampered_store_is_trusted_only_up_to_the_break(home):
    kb.add(_finding(id="t/a"))
    kb.add(_finding(id="t/b"))
    p = kb.store_path()
    lines = p.read_text().splitlines()
    row = json.loads(lines[0])
    row["rec"]["claim"] = "edited later"
    p.write_text("\n".join([json.dumps(row)] + lines[1:]) + "\n")  # (a scratch store under tmp_path)
    st = kb.chain()
    assert not st["ok"] and st["bad_at"] == 0 and st["records"] == []
    assert "t/a" not in {f.id for f in kb.load()}
    p.write_text("\n".join(lines) + "\n{\"rec\": {\"id\": \"t/c\"")  # a write in progress
    st = kb.chain()
    assert st["bad_at"] == 2 and len(st["records"]) == 2 and st["why"] == "torn or unparseable line"


# ---- priors ---------------------------------------------------------------------------------------------------------
def test_the_seed_prior_applies_in_its_scope_only():
    f, why = kb.lever_prior(CAP, **SCOPE)
    assert f == pytest.approx(0.3) and why[0]["id"] == "prefill-cap-8192-before-mixed-step"
    assert why[0]["condition"]["until"] == "mixed_prefill_decode_step"
    assert kb.lever_prior(CAP, family="qwen3", hardware="B200")[0] == 1.0
    assert kb.lever_prior(CAP, **{**SCOPE, "conc": [64]})[0] == 1.0  # measured at c16 only


def test_levers_match_by_exact_id_not_substring():
    assert kb.lever_prior("Cap max_batch_tokens at 8,192", **SCOPE)[0] == 1.0
    assert kb.lever_prior("Fused all-reduce; " + CAP, **SCOPE)[0] == 1.0
    assert kb.lever_prior("  " + CAP.upper() + " ", **SCOPE)[0] == pytest.approx(0.3)  # case, spacing normalized


def test_most_recent_result_wins_never_a_product(home):
    for i in range(3):
        kb.add(_finding(id=f"t/rej{i}", date=f"2026-12-0{i + 3}",
                        effect={"verdict": "rejected", "metric": "tput_per_gpu", "delta_pct": -5.0}))
    f, why = kb.lever_prior(CAP, **SCOPE)
    assert f == pytest.approx(0.3) and why[0]["id"] == "t/rej2"  # not 0.3^4
    kb.add(_finding(id="t/conf", date="2026-12-07"))
    f, why = kb.lever_prior(CAP, **SCOPE)
    assert f == pytest.approx(1.5) and why[0]["id"] == "t/conf" and "t/rej2" in why[0]["older"]


def test_an_ended_condition_drops_the_prior(home):
    assert kb.lever_prior(CAP, have={"mixed_prefill_decode_step"}, **SCOPE)[0] == 1.0
    kb.add(_finding(id="t/l2-landed", kind="fact", levers=[], effect=None, claim="the mixed step merged",
                    structured={"capability": "mixed_prefill_decode_step"}))
    f, why = kb.lever_prior(CAP, **SCOPE)
    assert f == 1.0 and "condition ended" in why[0]["skipped"][0]["why"]


def test_relevant_puts_the_most_specific_findings_first():
    fs = kb.relevant(limit=50, family="deepseek_v41", hardware="H200", workload="agentx", engine="resin")
    spec = [sum(1 for v in f.scope.values() if v not in ("*", None)) for f in fs]
    assert spec == sorted(spec, reverse=True)


def test_finding_scope_matching():
    f = _finding(scope={"family": "deepseek_v41", "arch": ["hopper", "cdna3"], "conc": [1, 16]})
    assert f.matches(family="deepseek_v41", arch="cdna3", hardware="MI300X", conc=[16, 64])
    assert not f.matches(arch="blackwell") and not f.matches(conc=[64])
    assert replace(f, scope={}).matches(family="anything")


def test_lever_results_must_name_exact_lever_ids():
    assert any("levers" in e for e in kb.validate(_finding(levers=["Not Normalized  "])))
    assert any("condition" in e for e in kb.validate(_finding(condition={"until": "x"})))  # no text: when?
    assert any("condition" in e for e in kb.validate(_finding(condition={"text": "when x", "other": 1})))
    assert kb.validate(_finding(condition={"text": "when the model has prefix state"})) == []  # `until` is optional


# ---- the planner -----------------------------------------------------------------------------------------------------
def test_planner_reads_dequant_maturity_from_the_kb(monkeypatch):
    from arc.planner import model
    assert model.from_fixture("gpt-oss-20b").dequant == "mature"
    assert model.from_fixture("DeepSeek-V4.1-Flash").dequant == "fallback"
    seed = kb.load(include_store=False)
    monkeypatch.setattr(store, "load", lambda include_store=True: [f for f in seed if f.id !=
                                                                    "gpt-oss-mxfp4-hopper-dequant-mature"])
    assert model.from_fixture("gpt-oss-20b").dequant == "fallback"


def test_plan_carries_the_kb_findings_for_its_scope():
    from arc.planner import api
    j = api.plan(api.PlanRequest(model="deepseek-ai/DeepSeek-V4.1-Flash", hardware={"gpu": "H200", "count": 4}))
    ids = [k["id"] for k in j["knowledge"]]
    assert "agentx-dsv41-4xh200-prefill-bound" in ids
    assert all(k["evidence"] for k in j["knowledge"])


# ---- a broken store: refused appends, explicit recovery ----------------------------------------------------------------
def test_a_torn_last_line_stops_appends_until_an_operator_recovers(home):
    kb.add(_finding(id="t/a"))
    p = kb.store_path()
    p.write_text(p.read_text() + '{"rec": {"id": "t/half"')  # a write cut off mid-line (scratch store)
    before = p.read_bytes()
    with pytest.raises(ValueError, match="recover"):
        kb.add(_finding(id="t/b"))
    assert p.read_bytes() == before  # nothing chained onto the torn line
    with pytest.raises(ValueError):
        kb.recover("", "")
    r = kb.recover("operator", "a crash during a write")
    assert r["recovered"] and r["skipped"] == [1]
    assert p.read_bytes().startswith(before)  # appended only: nothing rewritten or removed
    kb.add(_finding(id="t/b"))
    st = kb.chain()
    assert st["ok"] and [x["id"] for x in st["records"]] == ["t/a", "t/b"] and st["recoveries"][0]["by"] == "operator"
    assert kb.recover("operator", "again")["recovered"] is False  # a whole chain needs none


def test_a_recovery_must_name_exactly_what_it_skips(home):
    kb.add(_finding(id="t/a"))
    p = kb.store_path()
    p.write_text(p.read_text() + "garbage line\n")
    kb.recover("operator", "bad line")
    lines = p.read_text().splitlines()
    rec = json.loads(lines[-1])
    rec["rec"]["skipped_sha256"] = ["0" * 64]  # a recovery that doesn't match the skipped text
    p.write_text("\n".join(lines[:-1] + [json.dumps(rec)]) + "\n")
    assert not kb.chain()["ok"]


def test_add_refuses_a_ledger_link_to_a_run_not_here(home):
    link = {"kind": "ledger", "run": "elsewhere", "stream": "points", "sha": "a" * 64}
    with pytest.raises(ValueError, match="not in this checkout"):
        kb.add(_finding(evidence=[link]))
    with pytest.raises(ValueError):
        kb.add(_finding(evidence=[{"kind": "artifact", "path": "runs/elsewhere/result.json"}]))
    kb.add(_finding(id="t/pub", evidence=[{"kind": "public", "url": "https://github.com/SemiAnalysisAI/InferenceX",
                                            "what": "InferenceX"}]))  # only a public URL may stay unchecked


# ---- the capability registry (arc/kb/registry.py) ---------------------------------------------------------------
GPT_OSS = {"model_type": "gpt_oss", "num_attention_heads": 64, "num_key_value_heads": 8, "num_local_experts": 32,
           "num_experts_per_tok": 4, "sliding_window": 128, "layer_types": ["sliding_attention", "full_attention"],
           "quantization_config": {"quant_method": "mxfp4"}, "num_hidden_layers": 24}
DSV41 = {"model_type": "deepseek_v41", "num_attention_heads": 64, "kv_lora_rank": 512, "index_topk": 2048,
         "n_routed_experts": 256, "num_experts_per_tok": 8, "sliding_window": 128,
         "quantization_config": {"quant_method": "fp8"}, "num_hidden_layers": 61}
# Inkling-2-Mini @ ed40e7da: a looped multimodal checkpoint whose text config carries the model
INKLING2_MINI = {"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt"},
                 "text_config": {"model_type": "inkling2_loop_text", "num_attention_heads": 24,
                                 "num_key_value_heads": 8, "n_routed_experts": 128, "num_experts_per_tok": 8,
                                 "num_hidden_layers": 24, "sliding_window_size": 1024}}


def test_the_seed_capabilities_are_valid():
    from arc import kb
    caps = [f for f in kb.load(include_store=False) if f.kind == "capability"]
    assert len(caps) >= 11 and all(not kb.validate(f) for f in caps)


def test_model_features():
    from arc.kb import registry
    g, d = registry.model_features(GPT_OSS), registry.model_features(DSV41)
    assert (g["family"], g["attention"], g["moe"], g["quant"], g["sliding_window"]) == ("gpt_oss", "gqa", True, "mxfp4", True)
    assert (d["attention"], d["indexer"], d["experts"]) == ("sparse_mla", True, 256)


def test_nothing_lane_p_seeded_is_turned_on_without_proof():
    from arc.kb import registry
    for cfg in (GPT_OSS, DSV41):
        m = registry.match(registry.model_features(cfg), arch="hopper", hardware="H200")
        assert not m["enabled"] and m["switch"] == {"env": {}, "config": {}}


@pytest.mark.parametrize("family,gpu", [("gpt_oss", "H200"), ("deepseek_v41", "H200"), ("inkling2_loop", "B300")])
@pytest.mark.parametrize("status", ["passed", "PASSED", "pass", "confirmed", True, None, ["passed"], "pending", "failed"])
def test_a_signed_verdict_alone_turns_nothing_on(home, family, gpu, status):
    """A signed gate verdict that names the feature, model and GPU is not proof by itself (arc/kb/proof.py; the full
    rule is tested in test_registry_attacks.py): whatever the entry says, nothing is turned on. Only "passed" with a
    cited record, "pending" and "failed" are valid, and an entry that says "passed" is skipped with the reason."""
    from arc import signing
    from arc.kb import registry
    signing.key(create=True)
    verdict = signing.sign({"kind": "gate_verdict", "pass": True, "verdict": "passed", "capability": "scheduler.overlap",
                            "family": family, "gpu": gpu, "engine": "resin", "fidelity": {"status": "passed"}})
    assert signing.verify(verdict)
    sha = ledger.append("q", "gate", verdict)
    (home / "runs" / "q" / "spec.json").write_text(json.dumps({"dry_run": False, "hardware": {"gpu": gpu}}))
    link = {"kind": "ledger", "run": "q", "stream": "gate", "index": 0, "sha": sha}
    f = next(f for f in kb.load(include_store=False) if (f.structured or {}).get("capability") == "scheduler.overlap")
    f.structured["fidelity"] = {"status": status, "proof": link}
    f.evidence.append(link)
    f.id = "said-to-be-passed"
    assert bool([e for e in registry.validate(f.structured) if e.startswith("fidelity")]) == (
        status not in registry.FIDELITY)
    if status not in registry.FIDELITY:
        with pytest.raises(ValueError):
            kb.add(f)
    m = registry.match({"family": family}, arch=None, hardware=gpu, findings=[f], model="m/M", gpus=1)
    assert not m["enabled"] and m["switch"] == {"env": {}, "config": {}} and len(m["skipped"]) == 1
    if status == "passed":
        off = m["skipped"][0]
        assert off["proof"]["state"] == "unproven" and off["why"].startswith("fidelity passed, not proven: "), off


def test_passed_needs_a_cited_record():
    from arc.kb import registry
    f = next(f for f in kb.load(include_store=False) if (f.structured or {}).get("capability") == "scheduler.overlap")
    for proof in (None, {}, {"run": "q", "stream": "gate", "sha": "a" * 64}):
        f.structured["fidelity"] = {"status": "passed", **({"proof": proof} if proof is not None else {})}
        assert [e for e in registry.validate(f.structured) if e.startswith("fidelity: passed cites proof")]


@pytest.mark.parametrize("fidelity", ["passed", ["passed"], None, 1, True, {}])
def test_an_odd_fidelity_value_is_refused_and_does_not_crash(fidelity):
    from arc.kb import registry
    f = next(f for f in kb.load(include_store=False) if (f.structured or {}).get("capability") == "scheduler.overlap")
    f.structured["fidelity"] = fidelity
    assert [e for e in registry.validate(f.structured) if e.startswith("fidelity.status")]
    assert not registry.match({"family": "gpt_oss"}, arch=None, hardware="H200", findings=[f])["enabled"]


def test_no_seed_entry_says_passed():
    """No run has written a gate verdict that carries the engine's report of what ran, so nothing can be proven yet."""
    assert not [f.id for f in kb.load(include_store=False) if f.kind == "capability"
                and f.structured["fidelity"]["status"] not in ("pending", "failed")]


def test_inkling2_minis_hopper_kernels_stay_off_the_registry_until_fidelity_passes():
    from arc import kb
    from arc.kb import registry
    feats = registry.model_features(INKLING2_MINI)
    assert (feats["family"], feats["attention"], feats["moe"], feats["quant"]) == ("inkling2_loop", "gqa", True,
                                                                                  "modelopt")
    m = registry.match(feats, arch="hopper", hardware="H200", findings=kb.load(include_store=False))
    why = {c["capability"]: c["why"] for c in m["skipped"]}
    for cap in ("attention.relative_bias.vllm_sm90", "moe.humming_w4a16"):
        assert why[cap].startswith("fidelity failed"), cap


def test_the_registry_does_not_offer_inkling2_mini_on_a_hopper_gpu_nobody_qualified():
    from infra.launcher.registry import resin_runner
    r = resin_runner("thinkingmachines/Inkling-2-Mini", "H100", 1)
    assert r["supported"] is False and "port lane" in r["reason"], r


def test_the_registry_offers_inkling2_mini_on_h200_by_its_measured_quality():
    """deploy.models.QUALIFICATIONS: its benchmark scores pass the half-point rule (arc/tests/test_qualification.py checks
    the counts against the run's records)."""
    from infra.launcher.registry import resin_runner
    r = resin_runner("thinkingmachines/Inkling-2-Mini", "H200", 1)
    assert r["supported"] is True and r["name"] == "inkling2-mini", r


def test_a_covered_lever_is_recognized_and_a_real_gap_is_not():
    from arc.kb import registry
    on = [f.structured for f in kb.load(include_store=False) if f.kind == "capability"
          and f.structured["capability"] in ("cache.prefix", "scheduler.overlap", "decode.cuda_graphs")]
    assert registry.covered("Enable the prefix cache", on)["capability"] == "cache.prefix"
    assert registry.covered("Overlap scheduling of CPU and GPU work", on)["capability"] == "scheduler.overlap"
    for gap in ("Host (CPU) KV tier for evicted prefixes", "Full-step CUDA graphs for prefill/mixed steps",
                "Prefix cache completeness for agent sessions: store sliding-window tails",
                "Rust step driver: zero-sync overlap scheduling (runtime rewrite)"):
        assert registry.covered(gap, on) is None, gap


def test_a_capability_without_a_valid_switch_is_refused():
    from arc import kb
    f = kb.Finding(id="x", claim="c", kind="capability", scope={"engine": "resin"},
                   evidence=[{"kind": "commit", "commit": "c618978"}], date="2026-12-02", confidence="low",
                   measured_by="t", structured={"capability": "Bad Id", "switch": {"env": {"A": 1}}, "origin": "x",
                                                "status": "maybe", "fidelity": {}})
    errs = " ".join(kb.validate(f))
    for part in ("dotted id", "switch.env", "origin", "status", "fidelity.status"):
        assert part in errs, (part, errs)


def test_kar_guard_keeps_author_code_out_of_the_driver(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    author = tmp_path / "run" / "task"
    author.mkdir(parents=True)
    (author / "spec.py").write_text("SCORE = 'rigged'\n")
    script = tmp_path / "driver.py"
    script.write_text(f"import sys, json\nsys.path.insert(0, {str(author)!r})\nout = {{}}\n"
                      "try:\n    import spec\n    out['import'] = 'done'\nexcept ImportError as e:\n    out['import'] = 'refused'\n"
                      f"try:\n    exec(compile(open({str(author / 'spec.py')!r}).read(), {str(author / 'spec.py')!r}, 'exec'))\n"
                      "    out['compile'] = 'done'\nexcept PermissionError:\n    out['compile'] = 'refused'\n"
                      "import json as j2\nout['stdlib'] = 'ok'\n"
                      "from collections import namedtuple\nnamedtuple('P', 'a b')\nexec(compile('x = 1', '<kar lint>', 'exec'))\n"
                      "import sys as s2\nfree = [m for m in s2.builtin_module_names if m not in s2.modules]\n"
                      "__import__(free[0]) if free else None\nimport zipimport\nout['pseudo'] = 'ok'\n"
                      "print(json.dumps(out))\n")
    guard = Path(__file__).resolve().parents[1] / "kar_guard.py"
    import json
    # from outside the run folder, and from inside it (run_kar starts the driver there): the standard library's own
    # pseudo-file compiles (namedtuple's `<string>`) and built-in or frozen modules still load
    for cwd in (tmp_path, tmp_path / "run"):
        p = subprocess.run([sys.executable, "-I", str(guard), "--forbid", str(tmp_path / "run"), "--", str(script)],
                           capture_output=True, text=True, timeout=60, cwd=str(cwd))
        assert p.returncode == 0, (cwd, p.stderr[-500:])
        assert json.loads(p.stdout) == {"import": "refused", "compile": "refused", "stdlib": "ok", "pseudo": "ok"}, cwd
