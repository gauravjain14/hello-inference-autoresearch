"""Finding records: their schema, validation, the reviewed seed and the shared append-only store."""
from __future__ import annotations

import fcntl
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from arc import canonical, ledger
from arc.ledger import GENESIS, _canon

SEED = Path(__file__).resolve().parent / "seed.jsonl"
KINDS = ("fact", "measurement", "lever_result", "capability")  # capability: arc/kb/registry.py
CONFIDENCE = ("high", "medium", "low")  # high: repeated or read from code; medium: one measurement; low: inferred
VERDICTS = ("confirmed", "rejected", "neutral")
# conc: the concurrency points measured (a list); regime: the served workload's bound there ("prefill" | "decode");
# features: model and deployment features the finding needs (FEATURE_TAGS; see Finding.matches)
SCOPE_KEYS = ("family", "hardware", "arch", "engine", "workload", "regime", "conc", "features")
# What a run's features are read as (arc/kb/registry.py: model_features, feature_tags). An attention kind is one of
# mha, gqa, mla, sparse_mla; prefix_state: resuming a cached prefix needs a saved snapshot of per-sequence state.
FEATURE_TAGS = ("moe", "dense", "mha", "gqa", "mla", "sparse_mla", "sparse_attention", "sliding_window",
                "recurrent_state", "prefix_state", "drafter", "looped", "quantized", "single_gpu", "multi_gpu")


def lever_id(name: str) -> str:
    """A lever's identity: its name with case and whitespace normalized. Findings name levers by this exact id."""
    return re.sub(r"\s+", " ", str(name)).strip().casefold()


@dataclass
class Finding:
    id: str  # stable slug; a later record with the same id replaces the earlier one
    claim: str  # what was observed, in one or two sentences
    kind: str  # fact (code, model, hardware property) | measurement (a measured regime) | lever_result
    scope: dict  # SCOPE_KEYS; absent or "*" means any; arch and conc may be lists
    evidence: list  # links (see evidence.py); at least one
    date: str  # YYYY-MM-DD the evidence was produced
    confidence: str
    measured_by: str  # lane, agent or run that measured it; "public: <source>" for public facts
    source: str = "ours"  # ours | public
    topics: list = field(default_factory=list)  # e.g. prefill, decode, scheduling, precision, kernels
    levers: list = field(default_factory=list)  # lever_result: the exact lever ids (lever_id) it measured
    effect: dict | None = None  # lever_result: {verdict, metric, delta_pct, value, baseline}
    # when it holds: {"text": "when ...", "until": "<capability>"?}; with `until`, a fact with structured.capability
    # in the same scope (or a capability the caller reports) ends it
    condition: dict | None = None
    structured: dict = field(default_factory=dict)  # machine-readable facts (dequant maturity; capability)
    supersedes: list = field(default_factory=list)
    sample: bool = False  # written by a dry or mock run: never stored in the shared KB

    def matches(self, **scope) -> bool:
        """True when every given scope value is compatible: the finding says "*"/nothing, the same value, or (lists)
        a shared member; for `conc`, the measured points overlap. `features` is different: every entry of the
        finding's list must hold for the run's tags (an entry "a|b" holds when either does, "!a" when a is absent);
        a run whose features are unknown (None) is not filtered on them."""
        for k, v in scope.items():
            mine = self.scope.get(k, "*")
            if v is None or v == "*" or mine in ("*", None):
                continue
            if k == "features":
                if not all(feature_holds(req, {v} if isinstance(v, str) else set(v)) for req in mine):
                    return False
                continue
            want = set(v) if isinstance(v, (list, tuple, set)) else {v}
            have = set(mine) if isinstance(mine, (list, tuple, set)) else {mine}
            if not want & have:
                return False
        return True


def validate(f: Finding, root: Path | None = None) -> list[str]:
    """Problems with a finding (empty when it is valid): the schema and the provenance of every evidence link."""
    from arc.kb.evidence import provenance
    errs = []
    if not f.id or not f.claim:
        errs.append("id and claim are required")
    if f.kind not in KINDS:
        errs.append(f"kind {f.kind!r} not in {KINDS}")
    if f.confidence not in CONFIDENCE:
        errs.append(f"confidence {f.confidence!r} not in {CONFIDENCE}")
    if f.source not in ("ours", "public"):
        errs.append("source must be ours or public")
    if set(f.scope) - set(SCOPE_KEYS):
        errs.append(f"unknown scope keys {sorted(set(f.scope) - set(SCOPE_KEYS))}")
    feats = f.scope.get("features")
    if feats is not None:
        if not isinstance(feats, list) or not all(isinstance(x, str) and x for x in feats):
            errs.append("scope.features: a list of feature requirements")
        else:
            bad = sorted({t.lstrip("!") for x in feats for t in x.split("|")} - set(FEATURE_TAGS))
            if bad:  # a misspelt feature would silently never (or always) match
                errs.append(f"scope.features: unknown tags {bad} (known: {', '.join(FEATURE_TAGS)})")
    if not f.evidence:
        errs.append("at least one evidence link is required")
    for e in f.evidence:
        why = provenance(e, root=root)
        if why:
            errs.append(f"provenance: {why}")
    if f.kind == "lever_result":
        if not f.effect or f.effect.get("verdict") not in VERDICTS:
            errs.append(f"lever_result needs effect.verdict in {VERDICTS}")
        if not f.levers or any(lever_id(x) != x for x in f.levers):
            errs.append("lever_result needs `levers`: exact lever ids (lever_id)")
    if f.kind == "capability":
        from arc.kb import registry
        errs += [f"capability: {e}" for e in registry.validate(f.structured or {})]
    if f.condition is not None and not (isinstance(f.condition, dict) and isinstance(f.condition.get("text"), str)
                                        and f.condition["text"].strip()
                                        and set(f.condition) <= {"text", "until"}):
        errs.append("condition must be {'text': 'when it holds', 'until': '<capability>' (optional)}")
    if len(f.date) != 10:
        errs.append("date must be YYYY-MM-DD")
    return errs


def feature_holds(req: str, have: set) -> bool:
    """One entry of a finding's `features` scope against a run's tags: "a|b" holds when any alternative does; "!a"
    when a is absent."""
    return any((alt[1:] not in have) if alt.startswith("!") else (alt in have) for alt in req.split("|"))


def store_path() -> Path:
    """The one store every checkout shares: the canonical home's state/kb.jsonl (arc/canonical.py)."""
    return canonical.state("kb.jsonl", ledger.ROOT)


def _from_dict(d: dict) -> Finding:
    return Finding(**{k: v for k, v in d.items() if k in Finding.__dataclass_fields__})


def _row(ln: str) -> dict | None:
    try:
        row = json.loads(ln)
        return row if isinstance(row, dict) and isinstance(row.get("rec"), dict) and row.get("sha") else None
    except ValueError:
        return None


def _chains(row: dict, prev: str) -> bool:
    return row["prev"] == prev and row["sha"] == hashlib.sha256((prev + _canon(row["rec"])).encode()).hexdigest()


def _walk(lines: list[str]) -> dict:
    """The trusted part of the store's lines: each record must chain to the one before. A break (a torn line, or a
    record that doesn't chain) ends it, unless a later recovery record, chained to the last good record, names
    exactly the lines it skips (arc.kb recover); the walk then resumes after it."""
    out = {"ok": True, "records": [], "lines": len(lines), "head": GENESIS, "bad_at": None, "why": None,
           "recoveries": []}
    i, prev = 0, GENESIS
    while i < len(lines):
        row = _row(lines[i])
        if row is not None and _chains(row, prev):
            if row["rec"].get("kind") == "recovery":
                out["recoveries"].append(row["rec"])
            else:
                out["records"].append(row["rec"])
            prev = row["sha"]
            i += 1
            continue
        nxt = next((j for j in range(i + 1, len(lines)) if (r := _row(lines[j])) is not None
                    and r["rec"].get("kind") == "recovery" and _chains(r, prev)
                    and r["rec"].get("skipped") == list(range(i, j))
                    and r["rec"].get("skipped_sha256") == [hashlib.sha256(x.encode()).hexdigest()
                                                           for x in lines[i:j]]), None)
        if nxt is None:
            out.update(ok=False, bad_at=i, why="torn or unparseable line" if row is None else "hash chain broken")
            break
        i = nxt  # the recovery record itself chains to prev: the next pass takes it
    out["head"] = prev
    return out


def _lines(fh) -> list[str]:
    return [ln for ln in fh.read().splitlines() if ln.strip()]


def chain(path: Path | None = None) -> dict:
    """Re-walk the store's hash chain under a shared lock: the trusted records, the head sha, and where it broke."""
    path = path or store_path()
    if not path.exists():
        return _walk([])
    with open(path) as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        return _walk(_lines(fh))


def _append(fh, lines: list[str], rec: dict) -> str:
    st = _walk(lines)
    if not st["ok"]:
        raise ValueError(f"the KB store's chain breaks at line {st['bad_at']} ({st['why']}): nothing is appended "
                         f"after a break; an operator runs `python -m arc.kb recover` first")
    sha = hashlib.sha256((st["head"] + _canon(rec)).encode()).hexdigest()
    fh.write(json.dumps({"rec": rec, "prev": st["head"], "sha": sha}, default=str) + "\n")
    return sha


def recover(by: str, reason: str, path: Path | None = None) -> dict:
    """An operator's explicit recovery after a break: append one record, chained to the last trusted record, that
    names every line from the break to the end (and their hashes) as skipped. Nothing is rewritten or removed."""
    if not by or not reason:
        raise ValueError("a recovery names who runs it and why")
    path = path or store_path()
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        lines = _lines(fh)
        st = _walk(lines)
        if st["ok"]:
            return {"recovered": False, "why": "the chain is whole"}
        skipped = list(range(st["bad_at"], len(lines)))
        rec = {"kind": "recovery", "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "skipped": skipped,
               "skipped_sha256": [hashlib.sha256(x.encode()).hexdigest() for x in lines[st["bad_at"]:]],
               "why": st["why"], "by": by, "reason": reason}
        # a torn last line has no newline: start the recovery on a line of its own
        fh.seek(0, 2)
        size = fh.tell()
        if size:
            fh.seek(size - 1)
            last = fh.read(1)
            fh.seek(0, 2)
            if last != "\n":
                fh.write("\n")
        sha = hashlib.sha256((st["head"] + _canon(rec)).encode()).hexdigest()
        fh.write(json.dumps({"rec": rec, "prev": st["head"], "sha": sha}, default=str) + "\n")
    return {"recovered": True, "skipped": skipped, "sha": sha}


def load(include_store: bool = True) -> list[Finding]:
    """Active findings: the seed, then the store's valid prefix in order. A later record with the same id replaces
    the earlier one; a finding named in another's `supersedes` drops out."""
    recs = [_from_dict(json.loads(ln)) for ln in SEED.read_text().splitlines() if ln.strip()]
    if include_store:
        recs += [_from_dict(r) for r in chain()["records"]]
    latest: dict[str, Finding] = {}
    for f in recs:
        latest[f.id] = f
    gone = {s for f in latest.values() for s in f.supersedes}
    return [f for f in latest.values() if f.id not in gone]


def _check(f: Finding, root: Path | None = None) -> None:
    """Refuse sample findings, invalid ones, and any whose evidence doesn't resolve here (only a public URL may stay
    unchecked). `root` is the home the evidence lives in (default: this checkout's, ledger.ROOT)."""
    from arc.kb.evidence import verify_link
    if f.sample:
        raise ValueError("a dry or mock run's sample finding is recorded in its own ledger, never in the shared KB")
    errs = validate(f, root=root)
    for e in f.evidence:
        ok, why = verify_link(e, root)
        if ok is False or (ok is None and e.get("kind") != "public"):
            errs.append(f"evidence: {why}")
    if errs:
        raise ValueError(f"invalid finding {f.id!r}: {'; '.join(errs)}")


def seed_add(f: Finding, path: Path | None = None) -> None:
    """Add a reviewed finding to the seed (arc/kb/seed.jsonl, in git, so every checkout of the app has it), with the
    same checks as add(). An id already in the seed is refused: a correction is a new finding that names the old one
    in `supersedes`."""
    _check(f)
    path = path or SEED
    defaults = Finding(id="", claim="", kind="", scope={}, evidence=[], date="", confidence="", measured_by="")
    row = {k: v for k, v in asdict(f).items() if k in ("id", "claim", "kind", "scope", "evidence", "date",
                                                        "confidence", "measured_by", "source", "topics")
           or v != getattr(defaults, k)}
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        text = fh.read()
        if f.id in {json.loads(ln).get("id") for ln in text.splitlines() if ln.strip()}:
            raise ValueError(f"finding {f.id!r} is already in the seed; a correction supersedes it under a new id")
        fh.write(("" if not text or text.endswith("\n") else "\n") + json.dumps(row, ensure_ascii=False) + "\n")


def add(f: Finding, root: Path | None = None) -> str:
    """Append a finding to the shared store (hash-chained). Refuses sample findings, invalid ones, and any whose
    evidence doesn't resolve. Returns its sha."""
    _check(f, root=root)
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **asdict(f)}
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        return _append(fh, _lines(fh), rec)


def query(topic: str | None = None, lever: str | None = None, **scope) -> list[Finding]:
    """Active findings whose scope fits, optionally by topic or by exact lever id."""
    out = [f for f in load() if f.matches(**scope)]
    if topic:
        out = [f for f in out if topic in f.topics]
    if lever:
        out = [f for f in out if lever_id(lever) in f.levers]
    return out
