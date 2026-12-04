"""Evidence links: provenance (where a link may point) and verification (that it resolves).

Link kinds:
  ledger    {"run", "stream", "sha", "index"?}  a hash-chained ledger record; the sha (full, or a prefix of at least 12
                                               characters) must match exactly one record of the stream
  artifact  {"path"}                           a file under runs/ or data/
  doc       {"path", "quote"?, "commit"?}      a repository doc; `quote` must appear in it verbatim. With `commit` (at
                                               least 12 hex characters), the file as it is in that commit of this
                                               repository: a note on a lane's branch is cited without a copy
  code      {"path", "quote"?, "commit"?}      a source file; `quote` must appear in it
  commit    {"commit"}                         a commit in this repository
  public    {"url", "what"}                    a public source on an allowed host (not fetched here)

Paths are relative to the repository root (ARC_HOME). Provenance: a path must resolve inside the repository and no
component of it may be on the deny list; a URL must be https on an allowed public host (arc/kb/settings.py).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from arc import ledger
from arc.kb.settings import settings

MIN_SHA = 12


def _denied(parts: tuple[str, ...], deny: list[str]) -> str | None:
    low = [p.lower() for p in parts]
    for d in deny:
        seq = [x.lower() for x in Path(d).parts if x not in ("/", "")]
        n = len(seq)
        if n and any(low[i:i + n] == seq for i in range(len(low) - n + 1)):
            return d
    return None


def provenance(e: dict, root: Path | None = None) -> str | None:
    """Why this link breaks the provenance rule, or None when it is allowed."""
    root = (root or ledger.ROOT).resolve()
    cfg = settings()
    k = e.get("kind")
    if k in ("artifact", "doc", "code"):
        p = (root / str(e.get("path", ""))).resolve()  # an absolute path stays absolute; .. is resolved
        if p != root and root not in p.parents:
            return f"{e.get('path')!r} resolves outside the repository"
        bad = _denied(p.parts, cfg["deny"])
        return f"{e.get('path')!r} is in {bad!r} (another team's material)" if bad else None
    if k == "ledger":
        run, stream = str(e.get("run", "")), str(e.get("stream", ""))
        p = (root / "runs" / run / "ledger" / f"{stream}.jsonl").resolve()
        if "/" in run or "/" in stream or (root / "runs") not in p.parents:
            return f"ledger {run}/{stream} is not a run of this repository"
        bad = _denied(p.parts, cfg["deny"])
        return f"ledger {run}/{stream} is in {bad!r}" if bad else None
    if k == "public":
        u = urlparse(str(e.get("url", "")))
        host = (u.hostname or "").lower()
        if u.scheme != "https" or not any(host == h or host.endswith("." + h) for h in cfg["public_hosts"]):
            return f"{e.get('url')!r} is not https on an allowed public host"
        return None
    if k == "commit":
        return None
    return f"unknown evidence kind {k!r}"


def verify_link(e: dict, root: Path | None = None) -> tuple[bool | None, str]:
    """(ok, why). ok is None when the link can't be checked here (a public URL, or a run ledger absent from this
    checkout), False when it is broken."""
    root = root or ledger.ROOT
    k = e.get("kind")
    if k == "ledger":
        sha = str(e.get("sha", ""))
        if len(sha) < MIN_SHA:
            return False, f"ledger sha {sha!r} is shorter than {MIN_SHA} characters"
        p = root / "runs" / e["run"] / "ledger" / f"{e['stream']}.jsonl"
        if not p.exists():
            return None, f"ledger {e['run']}/{e['stream']} not in this checkout"
        shas = []
        for ln in p.read_text().splitlines():
            try:
                shas.append(json.loads(ln)["sha"])
            except (ValueError, KeyError):
                continue
        hit = [i for i, s in enumerate(shas) if s.startswith(sha)]
        if len(hit) != 1:
            return False, f"{len(hit)} records match {sha[:12]} in {e['run']}/{e['stream']} (need exactly one)"
        if "index" in e and e["index"] != hit[0]:
            return False, f"record {sha[:12]} is #{hit[0]}, not #{e['index']}"
        return True, f"{e['run']}/{e['stream']}#{hit[0]}"
    if k in ("doc", "code") and e.get("commit"):
        c = str(e["commit"])
        if len(c) < MIN_SHA or not all(ch in "0123456789abcdef" for ch in c):
            return False, f"commit {c!r} is not a sha of at least {MIN_SHA} hex characters"
        r = subprocess.run(["git", "-C", str(root), "show", f"{c}:{e['path']}"], capture_output=True)
        if r.returncode != 0:
            return False, f"no {e['path']} in commit {c[:12]}"
        if e.get("quote") and e["quote"] not in r.stdout.decode(errors="replace"):
            return False, f"quote not found in {e['path']} at {c[:12]}"
        return True, f"{e['path']}@{c[:12]}"
    if k in ("artifact", "doc", "code"):
        p = root / e["path"]
        if not p.exists():
            return (None if e["path"].startswith("runs/") else False), f"{e['path']} missing"
        if e.get("quote") and e["quote"] not in p.read_text(errors="replace"):
            return False, f"quote not found in {e['path']}"
        return True, e["path"]
    if k == "commit":
        r = subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{e['commit']}^{{commit}}"],
                           capture_output=True)
        return (True, e["commit"]) if r.returncode == 0 else (False, f"no commit {e['commit']}")
    if k == "public":
        return None, e.get("url", "")
    return False, f"unknown evidence kind {k!r}"


def verify(findings: list, root: Path | None = None) -> dict:
    """Every link of every finding: {finding id: [(ok, why), ...]}."""
    return {f.id: [verify_link(e, root) for e in f.evidence] for f in findings}
