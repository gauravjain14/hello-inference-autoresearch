"""The pull of recorded traffic: incremental, checked, and never losing or trusting a damaged file (arc/live/pull.py)."""
from __future__ import annotations

import hashlib
import json

import pytest

from arc.live import pull, records


def lines(n, t0=1000.0, footer=True, count=None):
    recs = [{"kind": "header", "v": 1, "stream": "requests", "dropped_total": 0}]
    recs += [{"kind": "request", "v": 1, "request_hash": f"h{t0}-{i}", "arrived_at": t0 + i, "prompt_tokens": 10,
              "output_tokens": 5, "cached_tokens": 0, "e2e_s": 1.0, "in_flight_at_arrival": 0} for i in range(n)]
    if footer:
        recs.append({"kind": "footer", "v": 1, "records": n if count is None else count, "dropped_total": 0,
                     "closed_at": t0 + n})
    return ("\n".join(json.dumps(r) for r in recs) + "\n").encode()


class Store:
    def __init__(self, files):
        self.files, self.reads, self.broken, self.lie = files, [], None, {}

    def list(self, folder):
        if self.broken:
            raise OSError(self.broken)
        return [(p, len(d), 0) for p, d in self.files.items()]

    def read(self, path):
        self.reads.append(path)
        return self.lie.get(path, self.files[path])

    def hashes(self, paths):
        return {p: hashlib.sha256(self.files[p]).hexdigest() for p in paths}


def make(tmp_path, files):
    s = Store(files)
    return s, pull.Pull("line-1", tmp_path / "t", s, s.hashes)


def test_a_closed_file_is_copied_once_and_readable_as_a_window(tmp_path):
    s, p = make(tmp_path, {"line-1/requests/a.jsonl": lines(5)})
    assert p.sync().new == ["requests/a.jsonl"]
    assert p.sync().new == [] and s.reads == ["line-1/requests/a.jsonl"]
    assert len(records.read_window(tmp_path / "t", 0, 2000)) == 5
    again = pull.Pull("line-1", tmp_path / "t", s, s.hashes)  # a restart reads the manifest
    assert again.sync().new == [] and len(s.reads) == 1 and again.verify() == []


def test_an_open_file_is_copied_as_it_grows_and_its_closed_copy_wins(tmp_path):
    part = "line-1/requests/a.jsonl.part"
    s, p = make(tmp_path, {part: lines(3, footer=False)})
    assert p.sync().open_files == ["requests/a.jsonl.part"] and p.sync().open_files == []
    s.files[part] = lines(4, footer=False)
    assert p.sync().open_files == ["requests/a.jsonl.part"]
    del s.files[part]
    s.files["line-1/requests/a.jsonl"] = lines(6)
    assert p.sync().new == ["requests/a.jsonl"]
    assert len(records.read_window(tmp_path / "t", 0, 2000)) == 6  # the closed copy, each request once


def test_a_damaged_download_is_set_aside_and_tried_again(tmp_path):
    f = "line-1/requests/a.jsonl"
    s, p = make(tmp_path, {f: lines(5)})
    s.lie[f] = lines(5).replace(b"h1000.0-2", b"h1000.0-X")  # the same size, one byte flipped on the way
    got = p.sync()
    assert got.new == [] and "sha256" in got.bad[0]["why"]
    assert records.read_window(tmp_path / "t", 0, 2000) == []  # nothing unchecked is read
    s.lie.clear()
    assert p.sync().new == ["requests/a.jsonl"]
    assert (tmp_path / "t/requests/a.jsonl.rejected-1").exists()


def test_a_short_download_and_a_wrong_footer_are_refused(tmp_path):
    f = "line-1/requests/a.jsonl"
    s, p = make(tmp_path, {f: lines(5)})
    s.lie[f] = lines(5)[:-10]
    assert "the listing says" in p.sync().bad[0]["why"]
    s2, p2 = make(tmp_path / "2", {f: lines(5, count=6)})
    assert "its footer says 6" in p2.sync().bad[0]["why"]
    s3, p3 = make(tmp_path / "3", {f: lines(5, footer=False)})
    assert "no footer" in p3.sync().bad[0]["why"]


def test_a_closed_file_that_changes_later_is_reported_and_the_copy_kept(tmp_path):
    f = "line-1/requests/a.jsonl"
    s, p = make(tmp_path, {f: lines(5)})
    p.sync()
    s.files[f] = lines(9)
    assert p.sync().changed[0]["path"] == "requests/a.jsonl"
    assert len(records.read_window(tmp_path / "t", 0, 2000)) == 5


def test_a_volume_that_cannot_be_read_is_said_never_hidden(tmp_path):
    s, p = make(tmp_path, {})
    s.broken = "no network"
    with pytest.raises(pull.Unreadable, match="no network"):
        p.sync()
    s.broken = None
    p.sync()
    assert records.read_window(tmp_path / "t", 0, 2000) == []  # readable, and no traffic


def test_names_from_the_volume_are_data(tmp_path):
    s, p = make(tmp_path, {"line-1/requests/../../x.jsonl": lines(1), "line-2/requests/a.jsonl": lines(1),
                           "line-1/content/c.jsonl": lines(1), "line-1/requests/.a.jsonl": lines(1),
                           "line-1/requests/a.txt": b"x"})
    assert p.sync().new == [] and s.reads == []
    for bad in ("", "../x", ".hidden", "a/b"):
        with pytest.raises(ValueError):
            pull.Pull(bad, tmp_path, s, s.hashes)
