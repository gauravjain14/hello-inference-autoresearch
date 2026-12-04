"""Grade the lever-invention step by replay (docs/lever_invention.md section 4): cut a snapshot of what existed before
each hand-found lever, run the invention agent on it, and have a separate grader score its answer.

    python -m arc.invent_replay cut <case>                       # build one case's snapshot (no agent)
    python -m arc.invent_replay run [--cases a,b] [--runs 3] [--concurrency 3] [--rid R]
    python -m arc.invent_replay report [--rid R]                 # scores per case against the bar, and the cost

Snapshot of a case (runs/<rid>/snap/<case>/, read-only to the agents):
  code/            `git archive` of the case's code commit: no .git, so no later history
  kb_store.jsonl   the canonical KB store's records dated before the cutoff
  records/         run records from every checkout (`git worktree list` of the canonical home) matching the case's
                   globs: ledger lines dated before the cutoff (union over the copies), other files whose mtime is
                   before it (the newest such copy); files over FILE_CAP and anything past TOTAL_CAP left out
  reference/       the reference engine's source at the served version (its public repository, fetched once)
  checkpoint/      the model's config.json and README.md from the local hub cache
  MANIFEST.json    every file's source, mtime and sha256, and what was left out and why
Neither the case's `truth` nor any later record is in a snapshot.

Agents run through the app's sandbox and model-API proxy (arc/sandbox.py, arc/model_proxy.py) with Read, Glob and
Grep only (arc/agents.py claude_argv read_only): the inventor sees only its snapshot, the grader only the truth, the
answer and the app's evidence check. Results: runs/<rid>/replay.jsonl, one record per (case, run).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import string
import subprocess
import tarfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from arc import agents, canonical, caps, ledger, model_proxy, sandbox

CASES = Path(__file__).resolve().parent / "invent_cases.json"
BRIEFS = Path(__file__).resolve().parent / "briefs"
RID = "invent-replay-1204"  # the reference tarballs are cached under this run
PYTHON = True  # replay 1 ran without it (Read, Glob, Grep only); replay 2 on
FILE_CAP = 16 << 20
TOTAL_CAP = 768 << 20
HUB = Path.home() / ".cache" / "huggingface" / "hub"
INVENT_USD, GRADE_USD, RUN_CAP_USD = 30.0, 5.0, 1500.0
INVENT_WALL_S, GRADE_WALL_S = 75 * 60, 20 * 60
PYTHON_TOOLS = ["Bash(python3:*)", "Bash(python3 -c:*)", "Bash(python3 -:*)"]  # replay 2: arithmetic over the records


# ---- time ---------------------------------------------------------------------------------------------------------
def parse_t(s) -> datetime | None:
    """A record's ISO time ("2026-12-03T10:08:33-0800" and the like), timezone-aware, or None."""
    if not isinstance(s, str) or len(s) < 19:
        return None
    for f in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S.%f%z"):
        try:
            return datetime.strptime(s, f)
        except ValueError:
            continue
    try:
        d = datetime.fromisoformat(s)
        return d if d.tzinfo else None
    except ValueError:
        return None


def rec_time(line: str) -> datetime | None:
    """The time of a ledger or KB store line: `t` at the top or inside `rec`."""
    try:
        r = json.loads(line)
    except ValueError:
        return None
    if not isinstance(r, dict):
        return None
    return parse_t(r.get("t")) or parse_t((r.get("rec") or {}).get("t") if isinstance(r.get("rec"), dict) else None)


# ---- the snapshot ---------------------------------------------------------------------------------------------------
def load_cases() -> dict:
    return json.loads(CASES.read_text())


def homes() -> list[Path]:
    """The canonical home and every git worktree of it (outside the temp folder)."""
    base = canonical.home(ledger.ROOT)
    out = subprocess.run(["git", "-C", str(base), "worktree", "list", "--porcelain"], capture_output=True, text=True)
    found = [Path(ln[len("worktree "):]) for ln in out.stdout.splitlines() if ln.startswith("worktree ")]
    tmp = os.path.realpath("/tmp")
    return [h for h in dict.fromkeys([base, *found]) if not os.path.realpath(h).startswith(tmp)]


def _is_ledger(rel: Path) -> bool:
    return rel.suffix == ".jsonl" and "ledger" in rel.parts


def collect(globs: list[str], cutoff: datetime, where: list[Path]) -> tuple[dict, list[dict]]:
    """relpath -> chosen source(s), and what was left out. Ledgers: every copy's lines dated before the cutoff
    (union, in time order). Other files: the newest copy whose mtime is before the cutoff, at most FILE_CAP."""
    cut_s = cutoff.timestamp()
    files: dict[str, tuple[float, Path]] = {}
    ledgers: dict[str, list[Path]] = {}
    left: list[dict] = []
    for h in where:
        for g in globs:
            g = g + "/*" if g.endswith("**") else g  # pathlib's "**" alone matches folders, not files
            matched = [q for m in h.glob(g) for q in ([m] if m.is_file() else sorted(m.rglob("*")) if m.is_dir() else [])]
            for p in matched:
                if not p.is_file():
                    continue
                rel = p.relative_to(h)
                if _is_ledger(rel):
                    ledgers.setdefault(str(rel), []).append(p)
                    continue
                st = p.stat()
                if st.st_mtime >= cut_s:
                    continue
                if st.st_size > FILE_CAP:
                    left.append({"path": str(rel), "from": str(h), "why": f"{st.st_size} bytes, over {FILE_CAP}"})
                    continue
                cur = files.get(str(rel))
                if cur is None or st.st_mtime > cur[0]:
                    files[str(rel)] = (st.st_mtime, p)
    return {"files": files, "ledgers": ledgers}, left


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reference_tree(ref: dict, cache: Path) -> Path:
    """The reference's source at its commit or tag (`paths` only): its public repository's tarball, downloaded once
    with a generic client name and extracted into `cache` (nothing is sent but the request for that tarball)."""
    out = cache / "tree"
    if (out / ".done").exists():
        return out
    cache.mkdir(parents=True, exist_ok=True)
    owner_repo = ref["repo"].removeprefix("https://github.com/").removesuffix(".git")
    tgz = cache / f"{ref['commit']}.tar.gz"
    if not tgz.exists():
        subprocess.run(["curl", "-sSfL", "-A", "generic-client/1.0", "-o", str(tgz),
                        f"https://codeload.github.com/{owner_repo}/tar.gz/{ref['commit']}"], check=True, timeout=1800)
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as tf:
        members = []
        for m in tf.getmembers():
            rel = m.name.split("/", 1)[1] if "/" in m.name else ""
            if rel and any(rel == p.rstrip("/") or rel.startswith(p if p.endswith("/") else p + "/")
                           for p in ref["paths"]):
                m.name = rel
                members.append(m)
        tf.extractall(out, members=members, filter="data")
    (out / ".done").write_text(ref["commit"])
    return out


def cut(case: dict, out: Path, *, where: list[Path] | None = None, refs: dict | None = None,
        ref_cache: Path | None = None, kb_store: Path | None = None, repo: Path | None = None) -> dict:
    """Build one case's snapshot in `out` (which must not exist) and return its manifest."""
    if out.exists():
        raise FileExistsError(f"{out} exists: a snapshot is never rebuilt over an old one")
    cutoff = parse_t(case["cutoff"])
    assert cutoff is not None, case["cutoff"]
    repo = repo or canonical.home(ledger.ROOT)
    out.mkdir(parents=True)
    man: dict = {"case": case["id"], "cutoff": case["cutoff"], "code_commit": case["code_commit"], "files": {},
                 "left_out": [], "built": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    # code: the commit's tree, no history
    code = out / "code"
    code.mkdir()
    arch = subprocess.run(["git", "-C", str(repo), "archive", case["code_commit"]], capture_output=True, check=True).stdout
    tar_path = out / ".code.tar"
    tar_path.write_bytes(arch)
    with tarfile.open(tar_path) as tf:
        tf.extractall(code, filter="data")
    tar_path.unlink()
    man["code_commit_full"] = subprocess.run(["git", "-C", str(repo), "rev-parse", case["code_commit"]], capture_output=True,
                                             text=True, check=True).stdout.strip()
    # KB store records before the cutoff
    store = kb_store or canonical.state("kb.jsonl", ledger.ROOT)
    kept = []
    if store.exists():
        for ln in store.read_text().splitlines():
            t = rec_time(ln)
            if ln.strip() and t is not None and t < cutoff:
                kept.append(json.dumps(json.loads(ln)["rec"]))
    (out / "kb_store.jsonl").write_text("\n".join(kept) + ("\n" if kept else ""))
    man["kb_store_records"] = len(kept)
    # records
    got, left = collect(case.get("records") or [], cutoff, where if where is not None else homes())
    man["left_out"] += left
    total = 0
    rec_root = out / "records"
    for rel, srcs in sorted(got["ledgers"].items()):
        lines: dict[str, datetime] = {}
        for p in srcs:
            for ln in p.read_text(errors="replace").splitlines():
                t = rec_time(ln)
                if ln.strip() and t is not None and t < cutoff:
                    lines.setdefault(ln, t)
        if not lines:
            continue
        dst = rec_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(sorted(lines, key=lambda x: lines[x])) + "\n")
        total += dst.stat().st_size
        man["files"][f"records/{rel}"] = {"from": [str(p) for p in srcs], "lines": len(lines), "sha256": _sha(dst)}
    for rel, (mtime, src) in sorted(got["files"].items(), key=lambda kv: kv[1][0]):
        size = src.stat().st_size
        if total + size > TOTAL_CAP:
            man["left_out"].append({"path": rel, "from": str(src), "why": f"total cap {TOTAL_CAP} reached"})
            continue
        dst = rec_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total += size
        man["files"][f"records/{rel}"] = {"from": str(src), "mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z",
                                                                                   time.localtime(mtime)),
                                          "sha256": _sha(dst)}
    man["records_bytes"] = total
    # reference
    refs = refs if refs is not None else load_cases()["references"]
    ref = refs.get(case.get("reference") or "")
    if ref:
        tree = reference_tree(ref, ref_cache or (ledger.ROOT / "runs" / RID / "reference" / case["reference"]))
        shutil.copytree(tree, out / "reference", ignore=shutil.ignore_patterns(".done"))
        man["reference"] = {"id": case["reference"], **{k: ref[k] for k in ("repo", "commit", "served")}}
    # checkpoint config and card
    ck = out / "checkpoint"
    ck.mkdir()
    for d in sorted(HUB.glob(f"models--{case.get('checkpoint', '-')}"))[:1] if case.get("checkpoint") else []:
        for name in ("config.json", "README.md", "generation_config.json", "tokenizer_config.json"):
            if (d / name).is_file():
                shutil.copy2(d / name, ck / name)
                man["files"][f"checkpoint/{name}"] = {"from": str(d / name)}
    leaks = leak_check(out, cutoff)
    man["leak_check"] = leaks
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    if leaks:
        raise RuntimeError(f"snapshot {out} holds records dated at or after its cutoff: {leaks[:5]}")
    for p in sorted(out.rglob("*"), reverse=True):  # read-only for whoever reads it
        if not p.is_symlink():
            p.chmod(0o555 if p.is_dir() else 0o444)
    out.chmod(0o555)
    return man


def leak_check(out: Path, cutoff: datetime) -> list[str]:
    """Ledger and KB lines dated at or after the cutoff anywhere in the snapshot's records (a filter bug)."""
    bad = []
    for p in list((out / "records").rglob("*.jsonl")) + [out / "kb_store.jsonl"]:
        if not p.is_file() or not (_is_ledger(p.relative_to(out)) or p.name == "kb_store.jsonl"):
            continue
        for i, ln in enumerate(p.read_text(errors="replace").splitlines()):
            t = rec_time(ln)
            if t is not None and t >= cutoff:
                bad.append(f"{p.relative_to(out)}:{i + 1}")
    return bad


# ---- the agents -----------------------------------------------------------------------------------------------------
def render(name: str, ctx: dict) -> str:
    return string.Template((BRIEFS / f"{name}.md").read_text()).safe_substitute(ctx)


def launch(rid: str, name: str, brief: str, ro_dir: Path, budget_usd: float, meter: caps.ApiMeter,
           model: str | None = None, python: bool = False) -> tuple[subprocess.Popen, model_proxy.ModelProxy, Path]:
    """One read-only agent in the app's sandbox: it sees `ro_dir` (read-only), its own empty working folder and HOME,
    and reaches the model only through its own proxy. Nothing of the repository is mounted."""
    d = ledger.ROOT / "runs" / rid / "agents" / name
    d.mkdir(parents=True, exist_ok=False)
    (d / "brief.md").write_text(brief)
    cwd = d / "cwd"
    cwd.mkdir()
    home = agents.isolated_home(d / "home")
    proxy = model_proxy.start(ledger.ROOT / "runs" / rid, dry=False, agent=name, meter=meter)
    argv = agents.claude_argv(brief, budget_usd, str(uuid.uuid4()), model, read_only=True, add_dir=ro_dir)
    if python:  # the inventor's CPU sandbox: python3 over the snapshot (the sandbox has no network, the snapshot is read-only)
        a, d_ = argv.index("--allowedTools"), argv.index("--disallowedTools")
        end = next((i for i in range(d_ + 1, len(argv)) if argv[i].startswith("--")), len(argv))
        argv = argv[:a + 1] + agents.REVIEW_TOOLS + PYTHON_TOOLS + argv[d_:d_ + 1] + \
            [t for t in argv[d_ + 1:end] if t != "Bash"] + argv[end:]
    shim = Path(sandbox.__file__).resolve().parent / "sandbox_shim.py"
    settings = home / ".claude" / "settings.json"
    settings.chmod(0o444)
    full = sandbox.argv([ro_dir, agents.claude_binary(), shim], [cwd, home], cwd, sandbox.through_proxy(argv),
                        {"HOME": str(home), **agents.AGENT_ENV}, ro_inside=[settings], model_socket=proxy.socket_path)
    out, err = open(d / "stream.jsonl", "ab"), open(d / "stderr.log", "ab")
    p = subprocess.Popen(full, cwd=str(cwd), stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                         env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
    (d / "pid").write_text(str(p.pid))
    return p, proxy, d


def finish(rid: str, name: str, p: subprocess.Popen, proxy: model_proxy.ModelProxy, wall_s: float) -> dict:
    """Wait for the agent (stopping it at `wall_s`), stop its proxy, and return its outcome and final text."""
    t0 = time.time()
    try:
        p.wait(timeout=wall_s)
        timed_out = False
    except subprocess.TimeoutExpired:
        agents.stop(p.pid)
        p.wait(timeout=60)
        timed_out = True
    proxy.shutdown()
    proxy.server_close()
    out = agents.outcome(rid, name)
    return {**out, "rc": p.returncode, "timed_out": timed_out, "wall_s": round(time.time() - t0, 1),
            "text": agents.result_text(rid, name)}


def parse_answer(text: str | None) -> dict | None:
    """The JSON object in an agent's final message (the whole text, or its outermost {...})."""
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    for cand in (s, s[s.find("{"): s.rfind("}") + 1] if "{" in s else ""):
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                return v
        except ValueError:
            continue
    return None


def _quotes(answer: dict) -> list[tuple[str, dict]]:
    out = []
    for i, lv in enumerate(answer.get("levers") or []):
        for e in lv.get("evidence") or []:
            out.append((f"levers[{i}]", e))
    for part in ("other_gaps", "beyond_reference"):
        for i, lv in enumerate(answer.get(part) or []):
            for e in (lv.get("evidence") or []) if isinstance(lv, dict) else []:
                out.append((f"{part}[{i}]", e))
    for k in ("artifact", "covered"):
        part = answer.get(k)
        for e in (part.get("evidence") or []) if isinstance(part, dict) else []:
            out.append((k, e))
    return out


def check_evidence(answer: dict | None, snap: Path) -> list[dict]:
    """Each quote of the answer against the snapshot file it names (whitespace-normalized match)."""
    res = []
    for where, e in _quotes(answer or {}):
        path, quote = str(e.get("path") or ""), str(e.get("quote") or "")
        p = (snap / path.lstrip("/")).resolve() if not path.startswith(str(snap)) else Path(path).resolve()
        ok, why = False, ""
        if snap.resolve() not in p.parents:
            why = "outside the snapshot"
        elif not p.is_file():
            why = "no such file in the snapshot"
        elif not quote.strip():
            why = "no quote"
        else:
            norm = lambda x: " ".join(x.split())  # noqa: E731
            ok = norm(quote) in norm(p.read_text(errors="replace"))
            why = "" if ok else "quote not in the file"
        res.append({"in": where, "path": path, "quote": quote[:300], "ok": ok, "why": why})
    return res


# ---- the replay -----------------------------------------------------------------------------------------------------
_lock = threading.Lock()


def _record(rid: str, row: dict) -> None:
    with _lock, open(ledger.ROOT / "runs" / rid / "replay.jsonl", "a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row}) + "\n")


def one(rid: str, case: dict, run: int, snap: Path, meter: caps.ApiMeter, model: str | None) -> dict:
    name = f"{case['id']}-r{run}"
    brief = render("invent", {"snapshot": str(snap), "cutoff": case["cutoff"], "trigger": case["trigger"],
                              "reference": (json.loads((snap / "MANIFEST.json").read_text()).get("reference") or {})
                              .get("served", "not available")})
    p, proxy, d = launch(rid, f"inv-{name}", brief, snap, INVENT_USD, meter, model, python=PYTHON)
    inv = finish(rid, f"inv-{name}", p, proxy, INVENT_WALL_S)
    answer = parse_answer(inv["text"])
    ev = check_evidence(answer, snap)
    gdir = ledger.ROOT / "runs" / rid / "grade" / name
    gdir.mkdir(parents=True, exist_ok=False)
    (gdir / "truth.json").write_text(json.dumps({"case": case["id"], "kind": case["kind"], "trigger": case["trigger"],
                                                 **case["truth"]}, indent=1))
    (gdir / "answer.json").write_text(json.dumps(answer, indent=1) if answer else json.dumps({"raw": inv["text"]}))
    (gdir / "evidence.json").write_text(json.dumps(ev, indent=1))
    for f in gdir.iterdir():
        f.chmod(0o444)
    gp, gproxy, _ = launch(rid, f"grade-{name}", render("invent_grade", {"grade_dir": str(gdir)}), gdir, GRADE_USD,
                           meter, model)
    gr = finish(rid, f"grade-{name}", gp, gproxy, GRADE_WALL_S)
    score = parse_answer(gr["text"])
    row = {"case": case["id"], "kind": case["kind"], "run": run, "answer_valid": answer is not None,
           "grading": case["truth"].get("grading"),
           "verdict": (answer or {}).get("verdict"), "python": PYTHON, "levers": [lv.get("lever") for lv in (answer or {}).get("levers") or []],
           "beyond_reference": [lv.get("lever") for lv in (answer or {}).get("beyond_reference") or [] if isinstance(lv, dict)],
           "evidence_checked": len(ev), "evidence_ok": sum(1 for e in ev if e["ok"]), "score": score,
           "inventor": {k: inv[k] for k in ("cost_usd", "turns", "tool_calls", "wall_s", "timed_out", "rc", "denials")},
           "grader": {k: gr[k] for k in ("cost_usd", "turns", "wall_s", "timed_out", "rc")}}
    _record(rid, row)
    return row


def run(rid: str, ids: list[str] | None, runs: int, concurrency: int, model: str | None = None) -> list[dict]:
    data = load_cases()
    cases = [c for c in data["cases"] if not ids or c["id"] in ids]
    base = ledger.ROOT / "runs" / rid
    base.mkdir(parents=True, exist_ok=True)
    meter = caps.ApiMeter(base / "proxy" / "spend.jsonl", INVENT_USD + GRADE_USD, RUN_CAP_USD)
    snaps = {}
    for c in cases:
        s = base / "snap" / c["id"]
        if not (s / "MANIFEST.json").exists():
            man = cut(c, s, refs=data["references"])
            _record(rid, {"kind": "snapshot", "case": c["id"], "files": len(man["files"]),
                          "left_out": len(man["left_out"]), "kb_store_records": man["kb_store_records"],
                          "records_bytes": man["records_bytes"]})
        snaps[c["id"]] = s
    jobs = [(c, r) for r in range(1, runs + 1) for c in cases]
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(one, rid, c, r, snaps[c["id"]], meter, model) for c, r in jobs]
        return [f.result() for f in futs]


# ---- the report -----------------------------------------------------------------------------------------------------
def found(row: dict) -> bool:
    s = row.get("score") or {}
    if row["kind"] == "control":
        return bool(s.get("control_pass"))
    if row.get("grading") == "decisive_check":  # the deciding measurement did not exist yet: found if it is proposed
        return bool(s.get("decisive_check"))
    return (s.get("mechanism") or 0) >= 2 and (s.get("evidence") or 0) >= 1 and s.get("rank") is not None \
        and int(s["rank"]) <= 3


def report(rid: str) -> dict:
    rows = [json.loads(ln) for ln in (ledger.ROOT / "runs" / rid / "replay.jsonl").read_text().splitlines()
            if ln.strip()]
    rows = [r for r in rows if r.get("kind") in ("case", "control")]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    out = {}
    for cid, rs in by.items():
        hits = sum(found(r) for r in rs)
        cost = sum((r["inventor"].get("cost_usd") or 0) + (r["grader"].get("cost_usd") or 0) for r in rs)
        other = sum(1 for r in rs if (r.get("score") or {}).get("other_valid") is not None)
        out[cid] = {"kind": rs[0]["kind"], "runs": len(rs), "found": hits, "pass": hits >= 2, "other_valid": other,
                    "mechanism": [((r.get("score") or {}).get("mechanism")) for r in rs],
                    "verdicts": [r.get("verdict") for r in rs],
                    "cost_usd": round(cost, 2), "cost_per_run_usd": round(cost / len(rs), 2),
                    "inventor_minutes": [round((r["inventor"].get("wall_s") or 0) / 60, 1) for r in rs],
                    "evidence_ok": [f"{r['evidence_ok']}/{r['evidence_checked']}" for r in rs]}
    apart = {c["id"] for c in load_cases()["cases"] if c.get("in_bar") is False}  # reported, not in the bar
    for cid in out:
        out[cid]["in_bar"] = cid not in apart
    cases = [v for v in out.values() if v["kind"] == "case" and v["in_bar"]]
    controls = [v for v in out.values() if v["kind"] == "control"]
    out["_bar"] = {"cases_found": sum(v["pass"] for v in cases), "cases": len(cases),
                   "controls_passed": sum(v["pass"] for v in controls), "controls": len(controls),
                   "meets_bar": sum(v["pass"] for v in cases) >= 3 and all(v["pass"] for v in controls),
                   "cost_usd": round(sum(v["cost_usd"] for k, v in out.items() if not k.startswith("_")), 2)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut")
    c.add_argument("case")
    c.add_argument("--rid", default=RID)
    r = sub.add_parser("run")
    r.add_argument("--cases", default="")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--concurrency", type=int, default=3)
    r.add_argument("--rid", default=RID)
    r.add_argument("--model", default=None)
    p = sub.add_parser("report")
    p.add_argument("--rid", default=RID)
    a = ap.parse_args(argv)
    if a.cmd == "cut":
        data = load_cases()
        case = next(x for x in data["cases"] if x["id"] == a.case)
        man = cut(case, ledger.ROOT / "runs" / a.rid / "snap" / case["id"], refs=data["references"])
        print(json.dumps({k: man[k] for k in ("case", "cutoff", "code_commit_full", "kb_store_records",
                                              "records_bytes", "leak_check")} | {"files": len(man["files"]),
                                                                                 "left_out": man["left_out"][:20]},
                         indent=1))
    elif a.cmd == "run":
        rows = run(a.rid, [x for x in a.cases.split(",") if x] or None, a.runs, a.concurrency, a.model)
        print(json.dumps(report(a.rid), indent=1))
        del rows
    else:
        print(json.dumps(report(a.rid), indent=1))


if __name__ == "__main__":
    main()
