"""The quality gate on small benchmarks by paired question orders (infra/bench/order_gate.py; the owner's rule, decided by the
lead, 2026-12-04): ours against the reference on the same orders, a loss only when the one-sided 90% upper bound of the
mean difference is below -1.0 point (-0.5 until the owner's word of 2026-12-04 01:54), at least 4 orders, settled once
the bounds clear the line or at 10 orders."""
import json

import pytest

from infra.bench import order_gate as og


def _graded(d, name, tag, right, of=68, bench="trace32k"):
    rows = [[f"q{i}", i < right, "stop" if i < right else "length", 100, 0] for i in range(of)]
    (d / name).write_text(json.dumps({f"{tag}|{bench}|1": {"rows": rows, "n": of, "acc": right / of}}))


def _rec(d, tag, ok=True):
    (d / f"{tag}.json").write_text(json.dumps({"tag": tag, "config_check": {"ok": ok, "differs": {}}}))


def _arms(tmp_path, ours, ref, prefix="trace-ours-release-farloop"):
    for k, (o, r) in enumerate(zip(ours, ref)):
        ot = f"{prefix}{'' if k == 0 else f'-o{k}'}-1204-0{k:05d}"
        rt = f"trace-vllm{'' if k == 0 else f'-o{k}'}-1204-0{k:05d}"
        _graded(tmp_path, f"graded-inkling-1204-1{k:05d}.json", ot, o)
        _graded(tmp_path, f"graded-inkling-1204-2{k:05d}.json", rt, r)
        _rec(tmp_path, ot)
    return og.gate([tmp_path], "trace32k", prefix, "trace-vllm", 68)


def test_the_rule_applies_where_one_question_is_worth_more_than_half_a_point():
    assert og.applies(68) and og.applies(164) and not og.applies(500) and not og.applies(1319)


def test_fewer_than_four_paired_orders_give_no_verdict(tmp_path):
    g = _arms(tmp_path, [59, 57, 60], [61, 60, 61])
    assert g["verdict"] == "no verdict" and g["n"] == 3 and not g["settled"]


def test_a_clear_loss(tmp_path):
    g = _arms(tmp_path, [55, 56, 55, 56, 55], [61, 61, 62, 61, 62])  # about -8.5 points every order
    assert g["verdict"] == "loss" and g["settled"] and g["upper90"] < -0.5
    assert [p["order"] for p in g["pairs"]] == [0, 1, 2, 3, 4] and g["pairs"][0]["d_points"] == pytest.approx(-8.824, abs=1e-3)


def test_a_clear_pass_and_a_straddle_that_asks_for_more_orders(tmp_path):
    g = _arms(tmp_path, [61, 61, 62, 61], [61, 61, 61, 61])
    assert g["verdict"] == "pass" and g["settled"] and g["lower90"] >= -0.5
    (tmp_path / "b").mkdir()
    g2 = _arms(tmp_path / "b", [59, 61, 64, 59], [61, 60, 61, 62])  # noisy: the bounds straddle -0.5
    assert g2["verdict"] == "pass" and not g2["settled"] and "run more orders" in g2["why"]


def test_our_sessions_without_a_config_check_never_count(tmp_path):
    _graded(tmp_path, "graded-a.json", "trace-ours-release-farloop-1203-182256", 68)  # the harness's own sizes: no check
    _graded(tmp_path, "graded-b.json", "trace-ours-release-farloop-o1-1203-182257", 68)
    _rec(tmp_path, "trace-ours-release-farloop-o1-1203-182257", ok=False)
    ours, left = og.sessions([tmp_path], "trace32k", "trace-ours-release-farloop", need_config_check=True)
    assert ours == {} and len(left) == 2 and all("config_check" in x["why"] for x in left)


def test_a_prefix_never_takes_another_settings_sessions(tmp_path):
    _graded(tmp_path, "graded-a.json", "trace-ours-release-farloop-o1-1204-000001", 60)
    _rec(tmp_path, "trace-ours-release-farloop-o1-1204-000001")
    ours, _ = og.sessions([tmp_path], "trace32k", "trace-ours-release", need_config_check=True)
    assert ours == {}


def test_one_verdict_judges_one_engine(tmp_path):
    for k, (eng, o, r) in enumerate([("aaaa1111", 61, 61), ("aaaa1111", 60, 60), ("bbbb2222", 62, 61), ("aaaa1111", 61, 61),
                                     ("aaaa1111", 60, 61)]):
        ot, rt = f"trace-ours-release{'' if k == 0 else f'-o{k}'}-1204-0{k:05d}", f"trace-vllm{'' if k == 0 else f'-o{k}'}-1204-0{k:05d}"
        _graded(tmp_path, f"graded-o{k}.json", ot, o)
        _graded(tmp_path, f"graded-r{k}.json", rt, r)
        (tmp_path / f"{ot}.json").write_text(json.dumps({"engine_commit": eng, "config_check": {"ok": True}}))
    mixed = og.gate([tmp_path], "trace32k", "trace-ours-release", "trace-vllm", 68)
    assert mixed["our_engines"] == ["aaaa1111", "bbbb2222"] and "mixes our engines" in mixed["why"]  # unresolvable: by commit
    one = og.gate([tmp_path], "trace32k", "trace-ours-release", "trace-vllm", 68, engines=["aaaa1111"])
    assert one["our_engines"] == ["aaaa1111"] and one["n"] == 4 and 2 not in [p["order"] for p in one["pairs"]]


def test_commits_with_the_same_engine_code_are_one_engine(tmp_path):
    """Commits that differ outside engine/ only are one engine (the git tree of engine/); a change in engine/ is another
    (as 1166c84b and 10145cb6 against 7a127b3f). Built in a repository of its own, so no history is needed."""
    import subprocess
    repo = tmp_path / "repo"
    (repo / "engine").mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    def commit(path, text):
        (repo / path).write_text(text)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", path], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    a = commit("engine/kernel.py", "x = 1\n")
    b = commit("notes.md", "docs only\n")
    c = commit("engine/kernel.py", "x = 2\n")
    assert og.engine_tree(a, repo) == og.engine_tree(b, repo) != og.engine_tree(c, repo)
    assert og.engine_tree("0123456789ab", repo) == "0123456789ab"  # unresolvable: the commit itself


def test_the_loss_line_is_one_point_since_the_owners_word(tmp_path):
    """The owner, 2026-12-04 01:54: "let's loosen the error to -1%. -0.5% is too tight." An upper bound of about -0.75 points
    was a loss under the half-point line and is not one now; the rule still applies where one question is over 0.5 points."""
    assert og.LOSS_POINTS == 1.0 and og.QUESTION_POINTS == 0.5 and og.applies(164)
    g = og.verdict({k: {"right": r} for k, r in enumerate([152, 152, 152, 153])},
                   {k: {"right": r} for k, r in enumerate([153, 154, 154, 154])}, 164)
    assert -1.0 < g["upper90"] < -0.5 and g["verdict"] == "pass" and g["loss_points"] == 1.0
