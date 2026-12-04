"""A note written to a run's quality ledger is read by the app's quality reader (arc/quality_app.scores), and a note that
the reader could not show is refused before it is written (2026-12-03 20:10: notes without text, with engine sizes in
measured_at, took the Inkling page down)."""
from __future__ import annotations

import pytest

from arc import bench_records, ledger, quality_app


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r" / "ledger").mkdir(parents=True)
    return tmp_path


def test_a_note_written_is_read_by_the_quality_reader(home):
    sizes = {"max_batch": 64, "context": 131072}
    bench_records.write_note("r", "config", "Measured at max_batch 64, context 131,072: valid for that config only.",
                             engine_config=sizes, setting="release", supersedes=["7a66d2b07b84"])
    notes = quality_app.scores("r")["notes"]
    assert notes["config"]["text"].startswith("Measured at max_batch 64")
    rec = ledger.read("r", "quality")[-1]
    assert rec["engine_config"] == sizes and rec["measured_at"][:2] == "20" and rec["supersedes"] == ["7a66d2b07b84"]


@pytest.mark.parametrize("kw,why", [({"text": ""}, "text"), ({"text": "x", "measured_at": "64"}, "ISO time")])
def test_a_note_the_page_could_not_show_is_refused(home, kw, why):
    with pytest.raises(ValueError, match=why):
        bench_records.write_note("r", "config", **kw)
    assert ledger.read("r", "quality") == []
