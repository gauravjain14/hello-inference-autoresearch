"""Request records from the serving engine (lane L1's telemetry schema v1, docs/telemetry_schema.md), validated.

A record that can't be trusted never reaches a profile: it is counted by reason, and the drift test reads the count
(a window that lost too much is untrusted, so lost records can never fake a shift). Requests that errored or were
aborted are real traffic but their lengths are cut short: they are counted apart (`excluded`) and left out of the
profile, never counted as garbage.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA_V = 1
# field -> (kind, required); kind "count" is a non-negative int, "secs" a non-negative finite float
FIELDS = {"arrived_at": ("time", True), "prompt_tokens": ("count", True), "output_tokens": ("count", True),
          "cached_tokens": ("count", True), "e2e_s": ("secs", True), "in_flight_at_arrival": ("count", True),
          "reused_prefix_tokens": ("count", False), "max_tokens": ("count", False), "ttft_s": ("secs", False),
          "queue_s": ("secs", False)}
CUT_SHORT = ("abort", "error")  # finish reasons whose output length is not the request's own
class Dropped(int):
    """Records the writer dropped (its queue was full), as read_window counts them from footers. Its own type, so no
    line read from a file can pass for one."""


@dataclass
class Clean:
    records: list = field(default_factory=list)  # valid request records, as given
    rejected: Counter = field(default_factory=Counter)  # reason -> count
    excluded: Counter = field(default_factory=Counter)  # valid but cut short (finish:abort, finish:error)
    other: int = 0  # headers, footers and steps: not requests

    @property
    def loss_share(self) -> float:
        """The share of request records this window could not use as data."""
        bad = sum(self.rejected.values())
        total = bad + len(self.records)
        return bad / total if total else 0.0


def _number_problem(name: str, kind: str, v) -> str | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return f"type:{name}"
    if not math.isfinite(v):
        return f"not_finite:{name}"
    if v < 0:
        return f"negative:{name}"
    if kind == "count" and v != int(v):
        return f"type:{name}"
    return None


def problem(r) -> str | None:
    """Why this request record can't be used, or None. Checks only what a profile or the latency test relies on."""
    if not isinstance(r, dict):
        return "not_a_record"
    if r.get("v") != SCHEMA_V:
        return "schema_version"
    if not isinstance(r.get("request_hash"), str) or not r["request_hash"]:
        return "missing:request_hash"
    for name, (kind, required) in FIELDS.items():
        v = r.get(name)
        if v is None:
            if required:
                return f"missing:{name}"
            continue
        why = _number_problem(name, kind, v)
        if why:
            return why
    if r["cached_tokens"] > r["prompt_tokens"]:
        return "cached_gt_prompt"
    if (r.get("reused_prefix_tokens") or 0) > r["prompt_tokens"]:
        return "reused_gt_prompt"
    if r.get("max_tokens") is not None and r["output_tokens"] > r["max_tokens"]:
        return "output_gt_max_tokens"
    itl = r.get("itl_ms")
    if itl is not None:
        if not isinstance(itl, dict):
            return "type:itl_ms"
        for k in ("mean", "p50", "p90"):
            if itl.get(k) is not None and _number_problem(f"itl_ms.{k}", "secs", itl[k]):
                return _number_problem(f"itl_ms.{k}", "secs", itl[k])
    if not isinstance(r.get("prefix_blocks", []), list):
        return "type:prefix_blocks"
    for k in ("session_hash", "parent_hash"):  # the engine's session links (schema v1, additive)
        if r.get(k) is not None and not isinstance(r[k], str):
            return f"type:{k}"
    return None


def clean(lines) -> Clean:
    """Validate a window's telemetry lines (parsed objects; a line that failed to parse is passed as None or a
    string). Duplicates of a request_hash already seen are rejected; the first stays."""
    out, seen = Clean(), set()
    for r in lines:
        if isinstance(r, dict) and r.get("kind") in ("header", "footer", "step"):
            out.other += 1
            continue
        if isinstance(r, Dropped):
            out.rejected["dropped_by_writer"] += int(r)
            continue
        if isinstance(r, dict) and r.get("kind") not in (None, "request"):
            out.rejected["unknown_kind"] += 1
            continue
        why = problem(r)
        if why is None and r["request_hash"] in seen:
            why = "duplicate"
        if why:
            out.rejected[why] += 1
            continue
        seen.add(r["request_hash"])
        if r.get("finish_reason") in CUT_SHORT:
            out.excluded[f"finish:{r['finish_reason']}"] += 1
            continue
        out.records.append(r)
    return out


def _file_lines(path: Path) -> list:
    """A telemetry file's lines, parsed (an unparseable line is kept as None, so it is counted). A file still being
    written (`.jsonl.part`) may end in a torn line: one without a newline is not a record yet and is skipped. A
    `.part` file renamed on close between listing and reading is read under its closed name."""
    try:
        text = path.read_text(errors="replace")
    except FileNotFoundError:
        if not path.name.endswith(".part"):
            raise
        path = path.with_name(path.name.removesuffix(".part"))
        text = path.read_text(errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    elif lines and path.name.endswith(".part"):
        lines.pop()  # still being written
    out = []
    for ln in lines:
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except ValueError:
            out.append(None)
    return out


def _dropped(head: dict, foot: dict) -> int:
    """Records the writer dropped while this file was open (its footer's count less its header's); a count that is
    not a sane number counts as one lost record (the footer itself is broken)."""
    a, b = head.get("dropped_total", 0), foot.get("dropped_total")
    ok = all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 2**53 for x in (a, b))
    return max(0, b - a) if ok else 1


def read_window(folder, t0: float, t1: float) -> list | None:
    """The request lines of one window from the engine's telemetry folder (docs/telemetry_schema.md: requests/*.jsonl
    and *.jsonl.part). A request belongs to the window of its arrival; the engine writes it when it finishes, so the
    caller reads a window only once its longest request can have finished (t1 + the longest e2e_s seen + the
    writer's rotation period). What can't be placed by arrival (torn or unparseable lines, a record without a numeric
    arrival, records the writer dropped) belongs to the window in which its file was closed (the footer's
    closed_at), so each loss is counted exactly once, when the file is complete. None when the folder can't be read:
    the caller reports `live_unreadable`, never an old profile."""
    d = Path(folder) / "requests"
    try:
        names = sorted((p for p in d.iterdir() if p.name.endswith((".jsonl", ".jsonl.part"))),
                       key=lambda p: (p.name.removesuffix(".part"), not p.name.endswith(".part")))
        files = sorted({p.name.removesuffix(".part"): p for p in names}.values())  # a closed file wins over its .part
    except OSError:
        return None
    out: list = []
    for f in files:
        try:
            lines = _file_lines(f)
        except OSError:
            return None
        head = lines[0] if lines and isinstance(lines[0], dict) and lines[0].get("kind") == "header" else {}
        foot = lines[-1] if lines and isinstance(lines[-1], dict) and lines[-1].get("kind") == "footer" else {}
        closed = foot.get("closed_at")
        mine = isinstance(closed, (int, float)) and not isinstance(closed, bool) and t0 <= closed < t1
        for r in lines:
            t = r.get("arrived_at") if isinstance(r, dict) else None
            if isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t):
                if t0 <= t < t1:
                    out.append(r)
            elif mine and not (isinstance(r, dict) and r.get("kind") in ("header", "footer")):
                out.append(r)
        if mine:
            n = _dropped(head, foot)
            if n:
                out.append(Dropped(n))
    return out


def read_all(folder) -> list | None:
    """Every request line of a telemetry folder (captured traffic handed over as a whole): unparseable lines are kept,
    so they are counted, and a closed file wins over its own `.part`. None when the folder can't be read."""
    d = Path(folder) / "requests"
    try:
        names = sorted(p for p in d.iterdir() if p.name.endswith((".jsonl", ".jsonl.part")))
        closed = {p.name for p in names if p.name.endswith(".jsonl")}
        out: list = []
        for p in names:
            if p.name.endswith(".part") and p.name.removesuffix(".part") in closed:
                continue
            lines = _file_lines(p)
            head, foot = (lines[0], lines[-1]) if lines else (None, None)
            out += lines
            if isinstance(foot, dict) and foot.get("kind") == "footer":
                n = _dropped(head if isinstance(head, dict) else {}, foot)
                out += [Dropped(n)] if n else []
        return out
    except OSError:
        return None
