"""The registry's proof rule (docs/registry_proof.md): whether a capability entry's "passed" holds here.

An entry's `fidelity: {"status": "passed", "proof": {"run", "stream", "index", "sha"}}` only points at a gate record.
check() reads that record, its run and every record that could withdraw it, each time it is asked, and answers:
  proven     the record proves the capability for this model and GPU: the registry turns it on, as a prior (the run's
             own gates still measure the engine)
  reverify   it proves the capability for another model, GPU or engine: a prior to re-verify, never turned on
  unproven   a piece is missing or contradicted; `why` names the first one found
Nothing here raises: a record that can't be read is never proof, and never stops planning.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from arc import anchor, ledger, signing
from arc.kb.settings import settings
from arc.ledger import _canon

KEYS = ("run", "stream", "index", "sha")
RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SHA = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
SHORT = 7  # a correction may name a record by this many characters of its hash (git's short form)
FOREIGN_EXEMPT = ("acceptance_requested", "review_accepted", "acceptance_refused")  # the review's own acceptances
DOUBT = ("simulated", "mock", "dry_run", "sample", "failures", "errors", "error")  # any of these set: not a real pass


class Corpus:
    """Every run's ledger lines, read once per match: the cited run's streams, and the text other runs could withdraw
    a record with. A line that can't be decoded is kept, as text, so a correction in it is still found."""

    def __init__(self, root: Path | None = None):
        self.runs = (root or ledger.ROOT) / "runs"
        self._rows: dict[tuple[str, str], list] = {}
        self._all: list[tuple[str, str, int, str, dict | None]] | None = None

    def rows(self, run: str, stream: str) -> list:
        """A stream's lines, each parsed ({"rec", "prev", "sha"}), or None where a line can't be read."""
        if (run, stream) not in self._rows:
            self._rows[(run, stream)] = [_parse(x) for x in _lines(self.runs / run / "ledger" / f"{stream}.jsonl")]
        return self._rows[(run, stream)]

    def everything(self) -> list[tuple[str, str, int, str, dict | None]]:
        """(run, stream, index, text in lower case, record or None) for every line of every run's ledger."""
        if self._all is None:
            self._all = []
            for path in sorted(self.runs.glob("*/ledger/*.jsonl")):
                for i, text in enumerate(_lines(path)):
                    row = _parse(text)
                    rec = row.get("rec") if isinstance(row, dict) and isinstance(row.get("rec"), dict) else None
                    self._all.append((path.parent.parent.name, path.stem, i, text.lower(), rec))
        return self._all


def _lines(path: Path) -> list[str]:
    try:
        return [x for x in path.read_bytes().decode("utf-8", "replace").splitlines() if x.strip()]
    except OSError:
        return []


def _parse(text: str):
    try:
        row = json.loads(text)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def cited(s: dict) -> dict | None:
    fid = s.get("fidelity")
    p = fid.get("proof") if isinstance(fid, dict) else None
    return p if isinstance(p, dict) and all(k in p for k in KEYS) else None


def check(s: dict, *, family: str | None, model: str | None, gpu: str | None, gpus: int | None = None,
          engine: str = "resin", engine_commit: str | None = None, corpus: Corpus | None = None) -> dict:
    """The proof state of one capability entry for a run of `model` (of `family`) on `gpus` x `gpu`, and why."""
    cite = cited(s) or {}
    try:
        why, rec = _verify(s, cite, engine, corpus or Corpus())
    except Exception as e:  # noqa: BLE001 - never proof, never a crash at plan time
        why, rec = f"its record could not be checked ({type(e).__name__})", None
    out = {"state": "unproven", "why": why, **{k: cite.get(k) for k in KEYS}}
    if why:
        return out
    out.update({k: rec.get(k) for k in ("commit", "model", "family", "gpu", "gpus", "ran")})
    held = (f"proven for {rec['model']} on {rec['gpus']}x {rec['gpu']} at engine commit {rec['commit'][:12]} "
            f"(run {cite['run']}, gate#{cite['index']})")
    here = [f"{what} {mine}" for what, mine, theirs in (("model", model, rec["model"]), ("family", family, rec["family"]),
                                                       ("GPU", gpu, rec["gpu"])) if mine != theirs]
    if gpus != rec["gpus"]:
        here.append(f"GPU count {gpus}")
    if here:
        return {**out, "state": "reverify",
                "why": f"{held}; this run has {', '.join(here)}: a prior to re-verify, not proof here"}
    if engine_commit and not _contains(engine_commit, rec["commit"]):
        return {**out, "state": "reverify",
                "why": f"{held}; this engine ({engine_commit[:12]}) does not contain that commit: a prior to re-verify"}
    return {**out, "state": "proven", "why": held}


def _verify(s: dict, cite: dict, engine: str, corpus: Corpus) -> tuple[str | None, dict | None]:
    """(why it is not proof, None), or (None, the record)."""
    if not cite:
        return "no proof cited", None
    run, stream, index, sha = (cite.get(k) for k in KEYS)
    if not (isinstance(run, str) and RUN.fullmatch(run)):
        return "its run is not a run folder of this repository", None
    if stream != "gate":
        return "it does not cite the run's gate stream", None
    if type(index) is not int or index < 0:
        return "its index is not a record number", None
    if not (isinstance(sha, str) and SHA.fullmatch(sha)):
        return "it does not cite a full record hash", None
    rows = corpus.rows(run, "gate")
    if index >= len(rows) or not isinstance(rows[index], dict) or rows[index].get("sha") != sha:
        return "its run has no such record at that position", None
    rec = rows[index].get("rec")
    if not isinstance(rec, dict):
        return "the cited line is not a record", None
    for step in (lambda: _real_run(run, rec, corpus), lambda: _untouched(run, index), lambda: _own(rec, run),
                 lambda: _passed(rec), lambda: _subject(s, rec, engine), lambda: _measured(rec),
                 lambda: _reviewed(rec, run), lambda: _standing(s, rec, run, index, sha, corpus)):
        why = step()
        if why:
            return why, None
    return None, rec


def _real_run(run: str, rec: dict, corpus: Corpus) -> str | None:
    """A real run, by its first hashed run_created record and its spec, which name the record's model and GPU."""
    created = next((r["rec"] for r in corpus.rows(run, "control") if isinstance(r, dict) and isinstance(r.get("rec"), dict)
                    and r["rec"].get("kind") == "run_created"), None)
    if created is None:
        return "its run has no run_created record"
    if created.get("dry_run") is not False:
        return "its run is a dry run (its run_created record)"
    try:
        spec = json.loads((corpus.runs / run / "spec.json").read_text())
    except (OSError, ValueError):
        spec = None
    if not isinstance(spec, dict):
        return "its run's spec cannot be read"
    if spec.get("dry_run"):
        return "its run's spec says it is a dry run"
    for where, said in (("run_created record", created), ("spec", spec)):
        hw = said.get("hardware") if isinstance(said.get("hardware"), dict) else {}
        for what, theirs, mine in (("model", said.get("model"), rec.get("model")), ("GPU", hw.get("gpu"), rec.get("gpu")),
                                   ("GPU count", hw.get("count"), rec.get("gpus"))):
            if theirs is None:
                return f"its run's {where} does not name the {what}"
            if theirs != mine:
                return f"the record's {what} ({mine}) is not its run's ({theirs}, {where})"
    return None


def _untouched(run: str, index: int) -> str | None:
    """Every stream's hash chain holds, and the files are what the orchestrator noted (arc/anchor.py): nothing
    appended, edited or cut after it wrote them. The anchor repository (the root of trust) must hold the run's heads,
    its last commit must include the cited record (the orchestrator commits after every gate verdict), and every
    commit it ever made for the run must still be a prefix of the files: a record cut off later is found even when
    state/heads and a later anchor commit were rewritten to match."""
    if not all(v["ok"] for v in ledger.verify(run).values()):
        return "its run's ledger does not verify"
    try:
        heads = json.loads((ledger.ROOT / "state" / "heads" / f"{run}.json").read_text())
    except (OSError, ValueError):
        return "its run has no anchored heads (state/heads)"
    if not isinstance(heads, dict) or "gate" not in heads:
        return "its run's anchored heads do not cover the gate stream"
    history = _anchor_history(run)
    if not history:
        return "the anchor repository holds no heads for its run"
    if not isinstance(history[-1].get("gate"), dict) or history[-1]["gate"].get("n", 0) <= index:
        return "the anchor repository's last commit for its run does not include the record"
    for committed in history:
        for stream, h in committed.items():
            n = h.get("n", 0) if isinstance(h, dict) else -1
            _, rows = anchor._scan(anchor._stream_file(run, stream))
            if (n < 0 or not isinstance(heads.get(stream), dict) or heads[stream].get("n", 0) < n or len(rows) < n
                    or (n and (not rows[n - 1] or rows[n - 1].get("sha") != h.get("head")))):
                return f"its {stream} stream no longer holds what the anchor repository committed for it"
    a = anchor.Anchor(run)
    a.heads = heads
    bad = a.problems()
    return f"its ledger is not as the orchestrator left it: {bad[0]}" if bad else None


def _anchor_history(run: str) -> list[dict]:
    """Every version of the run's heads the anchor repository committed, oldest first ([] when it has none)."""
    home, path = anchor.anchor_home(), f"heads/{run}.json"
    if not (home / ".git").is_dir():
        return []
    log = subprocess.run(["git", "-C", str(home), "log", "--format=%H", "--", path], capture_output=True, text=True)
    commits = log.stdout.split()[::-1]
    if log.returncode or not commits:
        return []
    out = subprocess.run(["git", "-C", str(home), "cat-file", "--batch"], capture_output=True,
                         input="".join(f"{c}:{path}\n" for c in commits).encode()).stdout
    versions, at = [], 0
    for _ in commits:
        nl = out.index(b"\n", at)
        size = int(out[at:nl].split()[2])  # "<sha> blob <size>"; a missing object fails here and is never proof
        versions.append(json.loads(out[nl + 1:nl + 1 + size]))
        at = nl + 1 + size + 1
    return versions


def _own(rec: dict, run: str) -> str | None:
    if not signing.verify(rec):
        return "the record is not signed by the orchestrator"
    if rec.get("rid") != run:
        return f"the record names run {rec.get('rid')!r}, not the run it is in"
    return None


def _passed(rec: dict) -> str | None:
    if rec.get("kind") != "gate_verdict":
        return "the record is not a gate verdict"
    if rec.get("pass") is not True or rec.get("verdict") != "confirmed":
        return f"the record is not a confirmed pass (pass {rec.get('pass')!r}, verdict {rec.get('verdict')!r})"
    for part, d in (("", rec), ("fidelity.", rec.get("fidelity")), ("accuracy.", rec.get("accuracy")),
                    ("perf.", rec.get("perf"))):
        d = d if isinstance(d, dict) else {}
        hit = next((k for k in DOUBT if d.get(k)), None)
        if hit:
            return f"the record says {part}{hit}: {str(d[hit])[:80]}"
        if "status" in d and d["status"] not in ("passed", "ok"):
            return f"the record says {part}status {str(d['status'])[:40]}"
    return None


def _subject(s: dict, rec: dict, engine: str) -> str | None:
    """This capability, from what the engine reported it ran, on this engine, at an exact commit with these settings."""
    if rec.get("capability") not in (None, s.get("capability")):
        return f"the record is for {rec.get('capability')!r}"
    if rec.get("engine") != engine:
        return f"the record is for engine {rec.get('engine')!r}, not {engine}"
    for k in ("model", "family", "gpu"):
        if not isinstance(rec.get(k), str) or not rec[k]:
            return f"the record does not name the {k}"
    if type(rec.get("gpus")) is not int or rec["gpus"] < 1:
        return "the record does not name the GPU count"
    why = ran(s.get("ran"), rec.get("ran"))
    if why:
        return why
    if not (isinstance(rec.get("commit"), str) and COMMIT.fullmatch(rec["commit"])):
        return "the record does not name the full engine commit it measured"
    if not isinstance(rec.get("switch"), dict):
        return "the record does not name the settings it measured"
    if _canon(_settings(rec.get("switch"))) != _canon(_settings(s.get("switch"))):
        return "the entry's switch is not the settings the record measured"
    return None


def _settings(sw) -> dict:
    """A switch with its empty parts dropped: {"config": {...}, "env": {}} is the same settings as {"config": {...}}.
    Anything that is not a switch stays as it is, and matches nothing but itself."""
    if not isinstance(sw, dict):
        return {"not a switch": sw}
    return {k: v for k, v in sw.items() if v != {}}


def ran(want, report) -> str | None:
    """Why the engine's own report of what ran (lane A's attention_used: {phase: kernel or [kernels]}) does not show
    the kernels the entry names, or None when every named phase ran exactly that kernel and nothing else."""
    if not isinstance(want, dict) or not want or not all(isinstance(v, str) and v for v in want.values()):
        return "the entry names no kernel the engine must report it ran (ran)"
    if not isinstance(report, dict):
        return f"the engine's report of what ran: {str(report or 'not recorded')[:80]}"
    for phase, kernel in sorted(want.items()):
        got = report.get(phase)
        got = got[0] if isinstance(got, list) and len(got) == 1 else got
        if got is None or (isinstance(got, str) and got.startswith("not recorded")):
            return f"the engine did not record which {phase} kernel ran"
        if isinstance(got, list) or (isinstance(got, str) and got.startswith("mixed")):
            return f"{phase} ran more than one kernel: {str(got)[:80]}"
        if isinstance(got, str) and got.startswith("ranks differ"):
            return f"{phase}: {got[:80]}"
        if got != kernel:
            return f"{phase} ran {str(got)[:40]}, not {kernel}"
    for phase, got in sorted(report.items()):  # any phase: the ranks ran different code, or a phase fell back
        if isinstance(got, str) and got.startswith("ranks differ"):
            return f"{phase}: {got[:80]} (the ranks did not run the same code)"
        if isinstance(got, list) and len(got) > 1 or isinstance(got, str) and got.startswith("mixed"):
            return f"{phase} ran more than one kernel: {str(got)[:80]}"
    return None


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _measured(rec: dict) -> str | None:
    """Fidelity, accuracy and speed measured, with nothing left unjudged."""
    from arc.runs import coverage
    fid, acc, perf = (rec.get(k) if isinstance(rec.get(k), dict) else {} for k in ("fidelity", "accuracy", "perf"))
    if fid.get("pass") is not True:
        return "fidelity did not pass"
    if not (_num(fid.get("kl_k3_mean")) or isinstance(fid.get("practical"), dict)):
        return "fidelity was not measured"
    gap = coverage(fid)
    if gap:
        return f"fidelity: {gap}"
    if acc.get("pass") is not True:
        return "accuracy did not pass"
    if not _num(acc.get("acc")):
        return "accuracy was not measured"
    if not (isinstance(perf.get("metric"), str) and _num(perf.get("delta_pct"))):
        return "speed was not measured"
    if perf.get("ttft_regression") is not False:
        return "the record does not say TTFT held"
    if not (rec.get("points") or _num(rec.get("step_c1_ms"))):
        return "the record has no measured points or step time"
    return None


def _reviewed(rec: dict, run: str) -> str | None:
    from arc import review
    rev = rec.get("review") if isinstance(rec.get("review"), dict) else {}
    if not rev.get("reviewer") or rev.get("reviewer") == rec.get("agent"):
        return "no independent reviewer is recorded"
    st = review.status(run, rec)
    if not st["clear"]:
        what = [f"{f.get('id')}: {str(f.get('issue'))[:60]}" for f in st["blocking"]]
        if st["negative_control"] in ("missing", "failed", "unknown (unsigned)", "unknown (not reviewed)"):
            what.append(f"negative control {st['negative_control']}")
        return "the review is not clear (" + "; ".join(what)[:200] + ")"
    return None


def _standing(s: dict, rec: dict, run: str, index: int, sha: str, corpus: Corpus) -> str | None:
    """Not withdrawn or overturned, anywhere: a later gate record or a revert in its run, a later failing verdict in
    another, or any record in any stream of any run that names this one (_names), unless it only uses or agrees with
    it."""
    rows = corpus.rows(run, "gate")
    for i in range(index + 1, len(rows)):
        later = rows[i].get("rec") if isinstance(rows[i], dict) else None
        if not isinstance(later, dict):
            return f"a later line of its gate stream (#{i}) cannot be read"
        kind = later.get("kind")
        if kind == "gate_started":
            continue
        if kind != "gate_verdict" or not signing.verify(later):
            return f"a later record of its gate stream (#{i}, {str(kind)[:40]}) may withdraw it"
        if _same(later, rec) and (later.get("pass") is not True or later.get("verdict") != "confirmed"):
            return f"a later verdict in its run (gate#{i}) does not pass it"
    citing = set(settings()["proof_citing_kinds"])
    for r, stream, i, text, other in corpus.everything():
        if r == run and other is not None and isinstance(other.get("reverted"), list) and rec.get("lever") \
                and rec["lever"] in other["reverted"] and str(other.get("t", "")) >= str(rec.get("t", "")):
            return f"its merge was reverted later in its run ({stream}#{i}, {str(other.get('kind'))[:40]})"
        if other is not None and other.get("kind") == "gate_verdict" and r != run and _same(other, rec) \
                and other.get("model") == rec.get("model") and other.get("gpu") == rec.get("gpu") \
                and str(other.get("t", "")) >= str(rec.get("t", "")) and signing.verify(other) \
                and (other.get("pass") is not True or other.get("verdict") != "confirmed"):
            return f"a later verdict in run {r} ({stream}#{i}) does not pass it"
        if (r, stream) == (run, "gate") or not _names(text, other, run=run, index=index, sha=sha, rec=rec,
                                                      same=r == run, foreign=stream in anchor.FOREIGN):
            continue
        if other is None:
            return f"a line that names it cannot be read (run {r}, {stream}#{i})"
        kind = other.get("kind")
        if kind in citing or _agrees(other) or r == run and kind in FOREIGN_EXEMPT:
            continue
        return f"run {r} names it in a record of kind {str(kind)[:40]} ({stream}#{i}): it may be withdrawn"
    return None


def _names(text: str, other: dict | None, *, run: str, index: int, sha: str, rec: dict, same: bool,
           foreign: bool) -> bool:
    """Whether a ledger line names the cited record: its hash (from SHORT characters, any case). In its own run also
    its position ("gate#<index>", or fields naming the gate stream and the index), and in the streams other processes
    write (control, acceptance: an owner's note) its request or commit. From another run, its run with "gate"
    ("<run> gate#0", "runs/<run>/ledger/gate.jsonl"), or fields that name its run and the gate stream."""
    if sha[:SHORT] in text:
        return True
    if same:
        req, commit = str(rec.get("request") or ""), str(rec.get("commit") or "")
        return bool(re.search(rf"gate\W{{0,3}}{index}(?!\d)", text)
                    or any(_at(d, index) for d in _dicts(other))
                    or foreign and req and re.search(rf"(?<![a-z0-9_-]){re.escape(req.lower())}(?![a-z0-9_-])", text)
                    or foreign and len(commit) >= SHORT and commit[:SHORT] in text)
    name = re.escape(run.lower())
    if re.search(rf"(?<![a-z0-9._-]){name}(?![a-z0-9._-])\W{{0,3}}(ledger\W{{1,3}})?gate", text):
        return True
    return any(_gate(d) and run.lower() in d.values() for d in _dicts(other))


POSITION = ("index", "position", "pos", "line", "record", "row")  # keys a citation may put a record number under


def _gate(d: dict) -> bool:
    return any(isinstance(v, str) and (v == "gate" or v.endswith(("/gate", "gate.jsonl"))) for v in d.values())


def _at(d: dict, index: int) -> bool:
    """A dict that names the gate stream and this record number: {"stream": "gate", "index": 0}."""
    return _gate(d) and any(k.lower() in POSITION and type(v) is int and v == index for k, v in d.items())


def _dicts(o) -> list[dict]:
    """Every dict in a record, at any depth, with its string values in lower case."""
    out = []
    if isinstance(o, dict):
        out.append({str(k): v.lower() if isinstance(v, str) else v for k, v in o.items()})
        for v in o.values():
            out += _dicts(v)
    elif isinstance(o, list):
        for v in o:
            out += _dicts(v)
    return out


def _agrees(other: dict) -> bool:
    """A KB finding that names the record without contradicting it: a confirmed lever result, or a capability that
    says passed. Any other finding that names it may withdraw it."""
    f = other.get("finding") if other.get("kind") == "finding" else None
    if not isinstance(f, dict):
        return False
    effect = f.get("effect") if isinstance(f.get("effect"), dict) else {}
    fid = (f.get("structured") or {}).get("fidelity") if isinstance(f.get("structured"), dict) else None
    return (f.get("kind") == "lever_result" and effect.get("verdict") == "confirmed"
            or f.get("kind") == "capability" and isinstance(fid, dict) and fid.get("status") == "passed")


def _same(a: dict, b: dict) -> bool:
    """Two verdicts about the same thing: the same capability named, or the same engine commit measured."""
    return bool(a.get("capability") and a.get("capability") == b.get("capability")
                or a.get("commit") and a.get("commit") == b.get("commit"))


def _contains(engine_commit: str, commit: str) -> bool:
    """Whether the engine here contains the proven commit (an ancestor of it, or it)."""
    r = subprocess.run(["git", "-C", str(ledger.ROOT), "merge-base", "--is-ancestor", commit, engine_commit],
                       capture_output=True)
    return r.returncode == 0
