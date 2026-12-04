"""release-combined (the lead, 2026-12-03): decode turns and short-first on one GPU, with the far loop, as a named setting
that waits for its quality gate; the bench harness runs that gate with the setting's own switches."""
import json
from pathlib import Path

from infra.bench.launch import HE32, setting
from infra.launcher import named_settings

ROOT = Path(__file__).resolve().parents[2]
INK = "thinkingmachines/Inkling-2-Mini"


def test_the_combined_setting_waits_for_its_gate_and_names_how_it_differs():
    d = named_settings.find(INK, "H200", 1)
    s = d["settings"]["release-combined"]
    assert s["gate"] == "failed" and "differs_from_that_engine" in s["gate_facts"]
    assert s["gate_facts"]["scores"]["trace32k (68 long prompts)"]["difference_points"] == -1.47
    for name in ("release-turns", "release-farloop"):  # each gated once on its own commit, the luck of many variants said
        assert "1.47 points" in d["settings"][name]["gate_facts"]["multiple_variants"]
    turns = d["settings"]["release-turns"]
    assert turns["gate"] == "failed" and turns["gate_facts"]["scores"]["trace32k (68 long prompts)"]["difference_points"] == -2.94
    far = d["settings"]["release-farloop"]
    assert far["gate"] == "failed" and far["gate_facts"]["scores"]["trace32k (68 long prompts)"]["difference_points"] == -1.47
    assert "RESIN_STACK_SHORT_FIRST" not in d["settings"]["release-turns"]["env"] and d["settings"]["release-turns"]["decode_turns"] == [4, True]
    assert s["env"] == {"RESIN_INKLING_FAR_LOOP": "1", "RESIN_STACK_SHORT_FIRST": "1"} and s["decode_turns"] == [4, True]
    assert s["engine"] == d["settings"]["release"]["engine"] and d["default"] == "release"  # off unless named
    try:
        named_settings.launch(INK, "H200", 1, {"attn_dp": 1, "cp": 1, "ep": 1, "attn_tp": 1}, name="release-combined")
        raise AssertionError("an ungated setting started")
    except named_settings.SettingError as e:
        assert "has not passed its gate" in str(e)


def test_the_bench_harness_runs_a_setting_with_its_turns_and_switches():
    """Its whole serving config, not only its turns (the lead, 2026-12-03 20:10: a gate is valid only for the exact
    config it ran; until then gates ran the harness's own max_batch 64 and context 131,072)."""
    over, env = setting("release-combined")
    assert over["decode_turns"] == [4, True] and env == {"RESIN_INKLING_FAR_LOOP": "1", "RESIN_STACK_SHORT_FIRST": "1"}
    assert {k: over[k] for k in ("context", "max_batch")} == {k: setting("release")[0][k] for k in ("context", "max_batch")}
    assert setting("release")[1] == {} and setting("") == ({}, {})
    assert HE32[0]["max_tokens"] == 32768 and HE32[0]["as"] == "humaneval32k"


def test_one_gpu_engines_wrap_decode_turns_in_the_product_and_the_harness():
    for f in ("infra/launcher/resin_worker.py", "infra/bench/inkling_worker.py"):
        src = (ROOT / f).read_text()
        assert "EngineTurns(engine, DecodeTurns(" in src, f
    src = (ROOT / "infra/bench/inkling_resin.py").read_text()
    assert "**{k: str(v) for k, v in (env or {}).items()}" in src  # the switches reach the worker before the engine starts
    # main's engine reads short-first from its environment at start (engine.rs), the far loop at each call
    assert 'std::env::var("RESIN_STACK_SHORT_FIRST")' in (ROOT / "engine/resin/crates/resin-core/src/engine.rs").read_text()
    assert 'os.environ.get(FAR_LOOP) == "1"' in (ROOT / "engine/resin/models/cuda/resin_models_cuda/inkling2/attention_sm90.py").read_text()


def test_a_seeded_order_submits_the_same_questions_in_another_order():
    import sys
    sys.path.insert(0, str(ROOT / "infra/bench"))
    import client
    suite = {"long": [{"id": f"q{i}", "ids": [i], "meta": {"task": "trace"}} for i in range(20)]}
    p = {"bench": "long", "task": "trace", "max_tokens": 32768}
    base = client.pick(suite, p)
    a, b = client.pick(suite, {**p, "order_seed": 1}), client.pick(suite, {**p, "order_seed": 1})
    assert [r["id"] for r in a] == [r["id"] for r in b] != [r["id"] for r in base]  # seeded: repeatable, and reordered
    assert sorted(r["id"] for r in a) == sorted(r["id"] for r in base) and all(r["max_tokens"] == 32768 for r in a)
    assert [r["id"] for r in suite["long"]] == [f"q{i}" for i in range(20)]  # the suite itself is not reordered


def test_a_setting_can_be_gated_on_its_own_serving_config():
    """release-farloop's gate runs its own serving config (main's rule: always), checked key by key against the read-back."""
    from infra.bench.launch import config_check
    over, env = setting("release-farloop")
    want = {"context": 1048576, "max_batch": 32, "chunk": 8192, "gmu": 0.9, "draft_tokens": 7, "prefix_cache": True}
    assert {k: over[k] for k in want} == want and "decode_turns" not in over
    assert env == {"RESIN_INKLING_FAR_LOOP": "1"}
    assert setting("release-turns")[0]["decode_turns"] == [4, True]
    assert config_check(over, dict(over))["ok"] is True
    assert config_check(over, {**over, "max_batch": 64})["differs"] == {"max_batch": {"setting": 32, "ran": 64}}


def test_vllm_runs_the_long_prompts_in_the_same_seeded_orders(monkeypatch, tmp_path):
    """The order-seed comparison pairs each order across engines: vLLM's session gets the same order_seed plan entries."""
    import sys
    from infra.bench import launch
    (tmp_path / "suite-inkling.json").write_text(json.dumps({"stop_token": 200006}))  # a stand-in for the untracked suite
    monkeypatch.setattr(launch, "OUT", tmp_path)
    seen = {}
    monkeypatch.setattr(launch, "session", lambda app, fn, args, gpus, tag, info: seen.update(tag=tag, plan=args[1], info=info))
    import types
    fake = types.SimpleNamespace(app=None, vllm_inkling=None, NIGHTLY="img")
    monkeypatch.setitem(sys.modules, "infra.bench.apps", fake)
    monkeypatch.setattr(sys, "argv", ["launch", "trace-vllm", "--order-seed", "4"])
    launch.main()
    assert seen["tag"].startswith("trace-vllm-o4-") and seen["plan"][0]["order_seed"] == 4 and seen["info"]["order_seed"] == 4
    assert seen["plan"][0]["as"] == "trace32k" and seen["plan"][0]["max_tokens"] == 32768


def test_a_bench_session_can_queue_at_lane_class(monkeypatch):
    """The order comparison's sessions queue at lane class (the lead): below launch-class gates, with a FIFO place."""
    from arc import gpu_lease as g
    from infra.bench import launch
    assert g.class_of({"label": "lane-bench-trace-ours-x"}) == "launch"  # the label's default
    assert g.class_of({"label": "lane-bench-trace-ours-x", "priority": "lane"}) == "lane"
    seen = {}

    class Stop(Exception):
        pass

    def fake_lease(gpus, label, **kw):
        seen.update(label=label, **kw)
        raise Stop
    monkeypatch.setattr(g, "gpu_lease", fake_lease)
    monkeypatch.setattr(launch, "PRIORITY", "lane")
    try:
        launch.session(type("A", (), {"name": "x"})(), None, (), 1, "t", {})
    except Stop:
        pass
    assert seen["priority"] == "lane" and seen["label"] == "lane-bench-t"


def test_vllm_runs_humaneval_32k_in_the_same_seeded_orders(monkeypatch, tmp_path):
    """The launch gate pairs HumanEval-32k by order too: vLLM's session gets the same order_seed plan entries."""
    import sys
    import types
    from infra.bench import launch
    (tmp_path / "suite-inkling.json").write_text(json.dumps({"stop_token": 200006}))
    monkeypatch.setattr(launch, "OUT", tmp_path)
    seen = {}
    monkeypatch.setattr(launch, "session", lambda app, fn, args, gpus, tag, info: seen.update(tag=tag, args=args, info=info))
    monkeypatch.setitem(sys.modules, "infra.bench.apps", types.SimpleNamespace(app=None, vllm_inkling=None, NIGHTLY="img"))
    monkeypatch.setattr(sys, "argv", ["launch", "he32-vllm", "--order-seed", "2", "--priority", "launch"])
    launch.main()
    assert seen["tag"].startswith("he32-vllm-o2-") and seen["args"][1][0]["order_seed"] == 2
    assert seen["args"][1][0]["as"] == "humaneval32k" and len(seen["args"]) == 3  # the reference's own context (131,072)
