"""arc.sched_account on the two loads of 2026-12-03/04 (release b49eb730 and release-hosttier db2ff59f, fixed benchmark,
16 users; their server CSVs and their measured requests' usage, trimmed): the host tier raised the hit rate and lost
4.7%, and the accounting says why."""
from pathlib import Path

from arc import sched_account as sa

F = Path(__file__).parent / "fixtures" / "sched_account"


def test_the_terms_come_from_each_loads_own_counters():
    got = sa.explain(F / "release", F / "hosttier", F / "chunk_bench_8192.json")
    b, n = got["base"], got["now"]
    assert (b["uncached"], b["computed"], b["re_read"]) == (14_485_219, 17_298_222, 2_813_003)
    assert (n["uncached"], n["computed"], n["re_read"]) == (10_938_154, 16_263_972, 5_325_818)
    assert (b["retractions"], n["retractions"]) == (25, 69)
    assert n["cached_host"] == 2_151_168 and b["cached_host"] == 0
    assert round(b["prefill_s"], 1) == 3180.6 and round(n["prefill_s"], 1) == 3148.6
    assert b["records"] == 184 and n["records"] == 172


def test_the_gain_went_to_re_reads_after_retraction_then_the_depth_mix():
    got = sa.explain(F / "release", F / "hosttier", F / "chunk_bench_8192.json")
    t = got["terms"]
    assert t["prefill_change_s"] == -31.9  # the 24.5% fewer uncached tokens saved 1% of prefill time
    assert t["depth_mix_s"] > 0  # the hits saved shallow (cheap) tokens
    assert got["ate_the_gain"] == "excess_over_depth_model_s"
    assert got["excess_explained_by_re_read_s"] >= t["excess_over_depth_model_s"]  # re-reads cover the excess


def test_a_load_without_an_export_is_not_measured(tmp_path):
    got = sa.explain(tmp_path, F / "hosttier", None)
    assert got["base"]["source"] == "not measured" and got["ate_the_gain"] == "not measured"
