"""A full disk can't lose a job's numbers (infra/launcher/job.py _keep): the result without the harness files is written
first as result.summary.json, then the files; a failure to write the files is an error in a result that is still
written, with the container's own points."""
from __future__ import annotations

import errno
import json

from infra.launcher import job


def _res():
    return {"points": [{"conc": 16, "tput_per_gpu": 26702.1, "p90_itl": 0.01}], "app_id": "ap-x",
            "files": {"c16/aiperf_artifacts/profile_export.jsonl": b"x" * 10}}


def test_the_summary_is_written_before_the_harness_files(tmp_path, monkeypatch):
    order = []
    real = job._save_files

    def save(d, files):
        order.append(("files", (tmp_path / "result.summary.json").exists()))
        return real(d, files)
    monkeypatch.setattr(job, "SUMMARY", tmp_path / "result.summary.json")
    monkeypatch.setattr(job, "HOME", tmp_path)
    monkeypatch.setattr(job, "_save_files", save)
    res = job._keep(tmp_path / "art", _res())
    assert order == [("files", True)] and res["artifacts"] == ["art/c16/aiperf_artifacts/profile_export.jsonl"]
    summary = json.loads((tmp_path / "result.summary.json").read_text())
    assert "files" not in summary and summary["points"][0]["tput_per_gpu"] == 26702.1 and not res.get("error")


def test_a_full_disk_while_saving_the_files_keeps_the_numbers(tmp_path, monkeypatch):
    def full(d, files):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(job, "SUMMARY", tmp_path / "result.summary.json")
    monkeypatch.setattr(job, "_save_files", full)
    res = job._keep(tmp_path / "art", _res())
    assert "were not saved" in res["error"] and res["points"][0]["p90_itl"] == 0.01
    assert res["files_not_saved"] == ["c16/aiperf_artifacts/profile_export.jsonl"] and res["artifacts"] == []
    assert json.loads((tmp_path / "result.summary.json").read_text())["app_id"] == "ap-x"


def test_a_summary_that_cannot_be_written_does_not_stop_the_files(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "SUMMARY", tmp_path / "no" / "such" / "dir" / "x")
    monkeypatch.setattr(job, "HOME", tmp_path)
    monkeypatch.setattr(job.Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    res = job._keep(tmp_path / "art", _res())
    assert res["artifacts"] and not res.get("error")
