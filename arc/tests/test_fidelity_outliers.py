"""k3 outliers on teacher-forced prompt text (Inkling v2 run inkling-2-mini-h200x1-1203-233733): a handful of positions
where the reference gives the document's own token almost no mass and the candidate some took the long-prompt k3 mean
to 3.1e4. Each class reports a clipped mean, its p99 and its worst positions; the band check compares clipped means."""
import numpy as np

from infra.launcher import fidelity


def _pair(n=40000, n_prompt=39000, outlier_at=1746, seed=0):
    rng = np.random.default_rng(seed)
    k = 4
    tokens = rng.integers(0, 1000, n)
    ref_lp = np.full(n, -1.0)
    ours_lp = ref_lp + rng.normal(0, 0.01, n)
    ref_lp[outlier_at], ours_lp[outlier_at] = -21.38, -0.41  # the measured worst position's two logprobs
    ids = np.tile(np.arange(k), (n, 1))
    lps = np.tile(np.log([0.5, 0.2, 0.1, 0.05]), (n, 1))
    ref = {"tokens": tokens, "n_prompt": n_prompt, "actual": ref_lp, "ids": ids, "lps": lps}
    ours = {"actual": ours_lp, "top_ids": ids, "tgt_lps": lps}
    return ref, ours


def test_one_outlier_position_moves_the_raw_mean_but_not_the_clipped_one_and_is_named():
    ref, ours = _pair()
    c = fidelity.by_class([(ref, ours)], None, ["long-doc"])["long_prompt"]
    assert c["kl_k3_mean"] > 10  # e^21 / 39,000 positions
    assert c["kl_k3_clipped_mean"] < 0.01 and c["k3_over_clip"] == 1 and c["k3_clip"] == fidelity.K3_CLIP
    w = c["worst"][0]
    assert (w["row"], w["pos"], round(w["ref_lp"], 2), round(w["ours_lp"], 2)) == ("long-doc", 1746, -21.38, -0.41)
    assert len(c["worst"]) == fidelity.WORST and c["kl_k3_p99"] < 1
    s = fidelity.summarize([(ref, ours)], 1e-5)
    assert s["kl_k3_mean"] > 10 and s["kl_k3_clipped_mean"] < 0.01


def test_the_band_check_compares_clipped_means_and_names_the_worst_position():
    from arc.orchestrator import band_check
    ref, ours = _pair()
    cand = fidelity.by_class([(ref, ours)], None, ["long-doc"])
    band = {"long_prompt": {"n": 39000, "kl_k3_mean": 1.5e-3, "kl_k3_clipped_mean": 1.5e-3, "kl_topk_mean": 1e-3,
                            "top1_agree": 1.0}}
    ok, why = band_check(cand, band)
    assert ok and "long_prompt kl_k3_clipped" in why and "raw mean" in why
    # a candidate whose typical positions are off fails on the clipped mean too
    ours_bad = {**ours, "actual": ref["actual"] - 0.5}
    ok, why = band_check(fidelity.by_class([(ref, ours_bad)], None, ["long-doc"]), band)
    assert not ok and "raw mean" in why and "p99" in why and "worst row long-doc" in why


def test_a_band_recorded_before_the_clip_is_compared_raw_against_raw():
    """Like for like (the merge train's review): a clipped mean is never above a raw one, so against an older band with no
    clipped mean the check stays raw against raw, the clipped figures and the worst position reported beside it."""
    from arc.orchestrator import band_check
    ref, ours = _pair()
    band = {"long_prompt": {"n": 39000, "kl_k3_mean": 1.5e-3, "kl_topk_mean": 1e-3, "top1_agree": 1.0}}
    ok, why = band_check(fidelity.by_class([(ref, ours)], None, ["long-doc"]), band)
    assert not ok and "long_prompt kl_k3 " in why and "the band has no clipped mean" in why and "worst row long-doc" in why


def test_an_older_band_gets_its_clipped_means_from_its_stored_rows(tmp_path):
    """When the reference's rows (oracle/ and oracle_b/) are on disk, a band recorded before the clip is recomputed with
    clipped means, so the check is clipped against clipped; without them it stays raw against raw (never clipped vs raw)."""
    import json
    from arc.orchestrator import band_check, band_of
    ref, ours = _pair()
    d = tmp_path / "runs" / "r" / "artifacts" / "reference"
    (d / "oracle").mkdir(parents=True)
    (d / "oracle_b").mkdir()
    np.savez(d / "oracle" / "row0.npz", **ref)
    np.savez(d / "oracle_b" / "row0.npz", ids=ref["ids"], lps=ref["lps"], actual=ref["actual"], tokens=ref["tokens"],
             n_prompt=ref["n_prompt"])
    (d / "oracle.json").write_text(json.dumps({"rows": [{"index": 0, "id": "long-doc"}], "base_vocab": None}))
    old = {"ab_band": {"by_class": {"long_prompt": {"n": 39000, "kl_k3_mean": 1.5e-3, "kl_topk_mean": 1e-3, "top1_agree": 1.0}}},
           "oracle_file": "runs/r/artifacts/reference/oracle.json"}
    band = band_of(old, tmp_path)
    assert band["long_prompt"]["kl_k3_clipped_mean"] is not None  # recomputed from the rows
    ok, why = band_check(fidelity.by_class([(ref, ours)], None, ["long-doc"]), band)
    assert "long_prompt kl_k3_clipped" in why and "raw mean" in why
    gone = {**old, "oracle_file": "runs/missing/oracle.json"}
    assert band_of(gone, tmp_path) == old["ab_band"]["by_class"]  # no rows: as recorded
    ok, why = band_check(fidelity.by_class([(ref, ours)], None, ["long-doc"]), band_of(gone, tmp_path))
    assert "long_prompt kl_k3 " in why and "kl_k3_clipped" not in why.split("(")[0]
