"""resin_app.host_tier_counters: the live worker's host-tier copy counters reach each load's point and the job result
(release-farfa-fsl-tier's load, 2026-12-04, recorded host_tier null: the worker wrote them, the job never read them)."""
import json
import types

from infra.launcher import resin_app


def test_the_counters_come_from_the_live_workers_result_file(tmp_path):
    f = tmp_path / "result.json"
    f.write_text(json.dumps({"read_back": {}, "host_tier": {"store": {"ops": 4, "bytes": 400}, "queued_max": 1}}))
    fleet = types.SimpleNamespace(cfgs=[{"result": str(f)}])
    assert resin_app.host_tier_counters(fleet) == {"store": {"ops": 4, "bytes": 400}, "queued_max": 1}


def test_no_file_or_no_tier_is_none(tmp_path):
    assert resin_app.host_tier_counters(types.SimpleNamespace(cfgs=[{"result": str(tmp_path / "missing.json")}])) is None
    f = tmp_path / "result.json"
    f.write_text("{}")
    assert resin_app.host_tier_counters(types.SimpleNamespace(cfgs=[{"result": str(f)}])) is None
