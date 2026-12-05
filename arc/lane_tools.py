"""The lane tool: the only command a lane agent may run (see arc/agents.py's allowlist). It runs inside the agent's
sandbox: it reads the ledger, runs a vetted subset of git in the agent's own clone, and writes requests only to the
agent's spool (runs/<rid>/spool/<agent>/requests.jsonl), which the orchestrator validates into the ledger.

Run by absolute path, so every agent uses the canonical copy whatever its clone's commit:
    /home/gaurav/anaconda3/bin/python /home/gaurav/Work/Compilers/autoresearch-claude/arc/lane_tools.py <cmd> ...

  context  --run R --agent A                         the run's spec, measurements, time accounting, levers, your history
  git      --run R --agent A <status|diff|log|show|add|commit> [args]
                                                     git in your clone, vetted: no --output, --no-index, -F/--file,
                                                     -c/-C, --git-dir, external diff or textconv; paths stay in the clone
  check    --run R --agent A                         byte-compile what you changed (free, CPU)
  gate     --run R --agent A --lever "..." [--note]  queue your committed HEAD for the gate; prints a request id
  kar      --run R --agent A --task DIR --cmd init|run|gap|profile [--minutes N]
                                                     queue a kar job on your task folder (the run's kar HOME and app)
  negctl   --run R --agent A --test T --plant P      register a negative control for HEAD: test T passes as committed
                                                     and fails with patch P (planting the bug in non-test code of your
                                                     change) applied; needed before a change touching the KV cache or
                                                     captured graphs can merge
  job      --run R --agent A --spec FILE             a GPU job (docs/gpu_jobs.md): FILE is the request's JSON args;
                                                     with inputs_from "commit" (the default) your clean HEAD is used
  cancel   --run R --agent A --request j-...         cancel one of your GPU jobs
  budget   --run R --agent A                         your model-API and GPU-job spend against your caps
  wait     --run R --request ID [--timeout 540]      block until the request has a verdict or a refusal; repeat
  propose  --run R --agent A --file levers.json      (winner pass) add levers: [{lever, lane, phase, regime,
                                                     est_gain_pct, evidence, provides?}]; lane is one of
                                                     kernels, step, sched, runtime, specdec, arith, quant
  done     --run R --agent A --summary "..."         your final report
  steering --run R --agent A [--wait]                the owner's direction for you, and whether the run is paused
                                                     (--wait: hold up to ~9 min while it is)

The owner can steer a run while it works (arc/steering.py). Every command first holds while the run is paused (up to
~100 s, then it exits 3 saying so: run it again), and prints on stderr any direction from the owner you have not been
shown yet, under "operator direction"; the orchestrator records that you were shown it.

Agents never start Modal jobs and never write the ledger: the orchestrator runs every request under the GPU lease and
the run's budget, and writes the verdicts.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arc import ledger  # noqa: E402
from arc.gpu_lease import ROOT  # noqa: E402

KINDS = ("gate", "kar", "negctl")
LEVER_LANES = ("kernels", "step", "sched", "runtime", "specdec", "arith", "quant")  # lanes a proposal may name
PREFIX = {"gate": "g", "kar": "k", "negctl": "n", "job": "j", "cancel": "c"}
# request prefix: (stream, verdict kind, started kind)
WAIT = {"g-": ("gate", "gate_verdict", "gate_started"), "k-": ("kar", "kar_verdict", "kar_started"),
        "n-": ("negctl", "negctl_verdict", "negctl_started"), "j-": ("jobs", "job_verdict", "job_started")}

# ---- git, vetted ------------------------------------------------------------------------------------------------
GIT_FLAGS = {
    "status": {"-s", "--short", "--porcelain", "-b", "--branch", "-uno", "-unormal", "-uall",
               "--untracked-files=no", "--untracked-files=normal", "--untracked-files=all"},
    "diff": {"--stat", "--cached", "--staged", "--name-only", "--name-status", "--numstat", "--shortstat", "-p",
             "--patch", "-w", "--ignore-all-space", "-b", "--no-color", "--color=never", "-M", "--find-renames",
             "--summary", "--quiet", "--exit-code", "--word-diff"},
    "log": {"--oneline", "-p", "--patch", "--stat", "--name-only", "--name-status", "--no-color", "--graph",
            "--decorate", "--no-decorate", "--reverse", "--first-parent"},
    "show": {"--stat", "-p", "--patch", "--name-only", "--name-status", "--no-color", "--oneline", "-s"},
    "add": {"-A", "--all", "-u", "--update", "-v", "--verbose"},
    "commit": {"-q", "--quiet", "-a", "--all", "-v"},
}
VALUE_FLAGS = {"log": ("--format=", "--pretty=", "--max-count=", "--since=", "--until=", "--author=", "--grep="),
               "show": ("--format=", "--pretty="), "diff": ("--unified=",), "commit": ("--message=",)}
REV = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/~^@{}+-]*(\.\.\.?[A-Za-z0-9._/~^@{}+-]*)?$")
SAFE_GIT = ["-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", "-c", "core.pager=cat",
            "-c", "diff.external=", "-c", "core.sshCommand=false", "-c", "protocol.allow=never",
            "-c", "core.editor=false", "-c", "credential.helper="]


def _inside(clone: Path, arg: str) -> bool:
    p = (clone / arg).resolve()
    return p == clone.resolve() or clone.resolve() in p.parents


def vet_git(clone: Path, sub: str, args: list[str]) -> tuple[list[str] | None, str]:
    """(git arguments to run, "") or (None, why refused). Only listed flags; revisions by name; paths in the clone."""
    if sub not in GIT_FLAGS:
        return None, f"git {sub} is not available to lanes (status, diff, log, show, add, commit)"
    out, paths_only, i = [], False, 0
    while i < len(args):
        a = args[i]
        if paths_only or (not a.startswith("-") and sub in ("add",)):
            if not _inside(clone, a) or a.startswith("/"):
                return None, f"{a!r}: paths must stay inside your clone"
            out.append(a)
        elif a == "--":
            paths_only = True
            out.append(a)
        elif a.startswith("-"):
            if a in GIT_FLAGS[sub] or a.startswith(VALUE_FLAGS.get(sub, ())) \
                    or (sub == "log" and re.fullmatch(r"-n?\d+", a)) or (sub in ("diff", "show") and re.fullmatch(r"-U\d+", a)):
                out.append(a)
            elif sub == "commit" and a in ("-m", "--message") and i + 1 < len(args):
                out += [a, args[i + 1]]
                i += 1
            elif sub == "log" and a in ("-n", "--max-count") and i + 1 < len(args) and args[i + 1].isdigit():
                out += [a, args[i + 1]]
                i += 1
            else:
                return None, f"{a!r} is not an allowed flag for git {sub}"
        elif sub == "commit":
            return None, f"{a!r}: git commit takes only -m <message> and the listed flags"
        elif ":" in a and sub == "show":
            rev, _, path = a.partition(":")
            if not REV.fullmatch(rev) or path.startswith("/") or ".." in Path(path).parts:
                return None, f"{a!r}: <revision>:<path inside the repository> only"
            out.append(a)
        elif (clone / a).exists() and _inside(clone, a):
            out.append(a)
        elif REV.fullmatch(a):
            out.append(a)
        else:
            return None, f"{a!r} is neither a revision nor a path in your clone"
        i += 1
    if sub in ("diff", "log", "show"):
        out = ["--no-ext-diff", "--no-textconv"] + out
    return out, ""


def git_env(clone: Path) -> dict:
    """A clean environment for git: no GIT_* from the caller, no global or system config."""
    return {"PATH": "/usr/bin:/bin", "HOME": str(clone), "LANG": "C.UTF-8", "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0"}


def run_git(clone: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *SAFE_GIT, *args], cwd=clone, env=git_env(clone), capture_output=True, text=True)


def _clone_ok(rec: dict) -> Path:
    """The agent's clone, refused if its .git/config is not the one the orchestrator wrote."""
    clone = Path(rec["worktree"])
    want = rec.get("git_config_sha")
    have = hashlib.sha256((clone / ".git" / "config").read_bytes()).hexdigest() \
        if (clone / ".git" / "config").is_file() else None
    if not want or have != want:
        _refuse("your clone's .git/config is not the one the orchestrator wrote; git is refused")
    return clone


def _refuse(why: str) -> None:
    print(json.dumps({"refused": True, "why": why}))
    sys.exit(2)


def cmd_git(a) -> None:
    rec = _agent(a.run, a.agent)
    clone = _clone_ok(rec)
    if not a.args:
        _refuse("git needs a subcommand")
    args, why = vet_git(clone, a.args[0], a.args[1:])
    if args is None:
        _refuse(why)
    p = run_git(clone, [a.args[0], *args])
    sys.stdout.write(p.stdout)
    sys.stderr.write(p.stderr)
    sys.exit(p.returncode)


# ---- the spool --------------------------------------------------------------------------------------------------
def spool(rid: str, agent: str, cmd: str, args: dict) -> int:
    """Append a request to the agent's spool; returns its sequence number (line number, from 1)."""
    f = ROOT / "runs" / rid / "spool" / agent / "requests.jsonl"
    with open(f, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        seq = sum(1 for ln in fh.read().splitlines() if ln.strip()) + 1
        fh.write(json.dumps({"seq": seq, "cmd": cmd, "args": args, "t": time.time()}) + "\n")
    return seq


def _agent(rid: str, agent: str) -> dict:
    for r in reversed(ledger.read(rid, "agents")):
        if r.get("kind") == "agent_start" and r.get("agent") == agent:
            return r
    sys.exit(f"unknown agent {agent!r} in run {rid!r}")


def _check_cwd(rec: dict) -> str:
    """The commit a request names: your clone's HEAD, with nothing uncommitted."""
    clone = _clone_ok(rec)
    if run_git(clone, ["status", "--porcelain", "--untracked-files=no"]).stdout.strip():
        sys.exit("commit your changes first (lane tool git add + commit); the gate measures a commit, not a dirty tree")
    return run_git(clone, ["rev-parse", "HEAD"]).stdout.strip()


def _pt(p: dict) -> dict:
    return {k: p.get(k) for k in ("engine", "conc", "p90_intvty", "tput_per_gpu", "p90_ttft", "role", "round", "tag")}


def cmd_context(a) -> None:
    """Compact by default (it lands in the agent's context): ~8 KB. --full prints every record."""
    run = ROOT / "runs" / a.run
    spec = json.loads((run / "spec.json").read_text())
    out = {"spec": {k: spec[k] for k in ("model", "hardware", "workload", "goal", "reference", "fidelity")}}
    phases = {r["phase"]: r.get("result") for r in ledger.read(a.run, "phases") if r.get("kind") == "phase_done"}
    ref = phases.get("reference") or {}
    out["reference"] = {"engine": ref.get("engine"), "accuracy": ref.get("accuracy"), "prompts": ref.get("prompts")}
    pts = ledger.read(a.run, "points")
    out["points"] = [_pt(p) for p in pts if p.get("role") in ("bar", "ours")][-12:]
    eng = phases.get("engine") or {}
    out["engine"] = {"runner": eng.get("runner"), "fidelity": eng.get("fidelity"), "accuracy": eng.get("accuracy"),
                     "engine_config": eng.get("engine_config"),
                     "c1_itl_p50_ms": (eng.get("step") or {}).get("c1_itl_p50_ms")}
    acc = [r for r in ledger.read(a.run, "accounting") if r.get("kind") == "accounting"]
    if acc:
        out["time_accounting"] = [{k: r.get(k) for k in ("regime", "phase", "measured_ms", "floor_ms", "gap_ms",
                                                          "at_floor")} for r in acc[-1]["rows"]]
    sig = [r for r in ledger.read(a.run, "accounting") if r.get("kind") == "signals"]
    if sig:
        out["inference_observe"] = {"signals": sig[-1].get("signals"),
                                    "advisor_notes": [n.get("title") for n in sig[-1].get("notes") or []]}
    lv: dict[str, dict] = {}
    for r in ledger.read(a.run, "levers"):
        lv.setdefault(r["lever"], {}).update({k: v for k, v in r.items() if k not in ("t", "kind")})
    out["levers"] = [{"lever": k[:140], "lane": v.get("lane"), "status": v.get("status"),
                      "evidence": str(v.get("evidence") or "")[:160]} for k, v in lv.items()][:60]
    if a.agent:
        rec = _agent(a.run, a.agent)
        out["you"] = {k: rec.get(k) for k in ("agent", "lane", "lever", "phase", "regime", "worktree", "branch")}
        out["your_gates"] = [{k: r.get(k) for k in ("kind", "request", "lever", "verdict", "reason", "perf", "fidelity",
                                                    "accuracy")} for r in ledger.read(a.run, "gate")
                             if r.get("agent") == a.agent]
    if a.full:
        out["records"] = {s: ledger.read(a.run, s) for s in ("phases", "points", "accounting", "levers", "gate", "kar")}
        print(json.dumps(out, indent=1, default=str))
        return
    txt = json.dumps(out, separators=(",", ":"), default=str)
    print(txt[:12_000] + ("..." if len(txt) > 12_000 else ""))


def cmd_check(a) -> None:
    """CPU-only, free: byte-compile every Python file changed since the agent's branch point (and parse
    arc_engine.json), so syntax errors never reach a paid GPU gate."""
    rec = _agent(a.run, a.agent)
    wt = _clone_ok(rec)
    changed = run_git(wt, ["diff", "--no-ext-diff", "--no-textconv", "--name-only", "HEAD"]).stdout.split()
    changed += run_git(wt, ["diff", "--no-ext-diff", "--no-textconv", "--name-only",
                            rec.get("base_commit") or "HEAD", "HEAD"]).stdout.split()
    out = {"checked": [], "errors": []}
    for f in sorted(set(changed)):
        p = wt / f
        if not p.exists():
            continue
        if f.endswith(".py"):
            r = subprocess.run([sys.executable, "-m", "py_compile", str(p)], capture_output=True, text=True)
            out["checked"].append(f)
            if r.returncode:
                out["errors"].append({"file": f, "error": r.stderr.strip()[-600:]})
        elif f.endswith(".json"):
            out["checked"].append(f)
            try:
                json.loads(p.read_text())
            except json.JSONDecodeError as e:
                out["errors"].append({"file": f, "error": str(e)})
    out["ok"] = not out["errors"]
    print(json.dumps(out, indent=1))


def _request(a, cmd: str, args: dict) -> None:
    seq = spool(a.run, a.agent, cmd, args)
    rid = f"{PREFIX[cmd]}-{a.agent}-{seq}" if cmd in PREFIX else None
    print(json.dumps({"request": rid, "spool_seq": seq, **({"commit": args["commit"]} if "commit" in args else {}),
                      "next": f"wait --run {a.run} --request {rid}" if rid else "the orchestrator reads it next"}))


def cmd_gate(a) -> None:
    rec = _agent(a.run, a.agent)
    _request(a, "gate", {"lever": str(a.lever)[:600], "note": str(a.note)[:2000] if a.note is not None else None,
                         "commit": _check_cwd(rec)})


def cmd_kar(a) -> None:
    rec = _agent(a.run, a.agent)
    commit = _check_cwd(rec)
    task = (Path(rec["worktree"]) / a.task).resolve()
    if not (task / "task.toml").exists() or Path(rec["worktree"]).resolve() not in task.parents:
        sys.exit(f"{a.task}: no task.toml inside your clone")
    _request(a, "kar", {"task": str(task.relative_to(Path(rec["worktree"]).resolve())), "cmd": a.cmd,
                        "minutes": a.minutes, "commit": commit})


def cmd_negctl(a) -> None:
    """Register a negative control for your committed HEAD: `test` must pass as committed and fail once `plant` (a
    patch file in your clone that plants the bug in non-test code of your change) is applied. Needed before a change
    that touches the KV cache or captured graphs can merge."""
    rec = _agent(a.run, a.agent)
    commit = _check_cwd(rec)
    if not (Path(rec["worktree"]) / a.plant).is_file():
        sys.exit(f"{a.plant}: no such patch file in your clone")
    _request(a, "negctl", {"test": a.test, "plant": a.plant, "commit": commit})


def cmd_job(a) -> None:
    """A GPU job request (docs/gpu_jobs.md). The orchestrator checks every field; this only fills in the commit."""
    rec = _agent(a.run, a.agent)
    args = json.loads(Path(a.spec).read_text()) if a.spec else json.loads(a.json)
    if not isinstance(args, dict):
        sys.exit("the job spec is a JSON object (docs/gpu_jobs.md)")
    if args.get("inputs_from", "commit") == "commit":
        args["commit"] = _check_cwd(rec)
    _request(a, "job", args)


def cmd_cancel(a) -> None:
    _agent(a.run, a.agent)
    print(json.dumps({"ok": True, "cancel": a.request,
                      "spool_seq": spool(a.run, a.agent, "cancel", {"request": a.request})}))


def cmd_budget(a) -> None:
    """API spend from the agent's own proxy; GPU-job spend and reservations from the ledger."""
    import socket
    spec = json.loads((ROOT / "runs" / a.run / "spec.json").read_text())
    lanes = spec.get("lanes") or {}
    api = None
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect("/run/arc/model.sock")
        s.sendall(b"GET /arc/budget HTTP/1.0\r\n\r\n")
        raw = b""
        while chunk := s.recv(65536):
            raw += chunk
        api = json.loads(raw.split(b"\r\n\r\n", 1)[1]).get("api")
    except (OSError, ValueError, IndexError):
        pass
    recs = ledger.read(a.run, "jobs")
    done = {r["request"]: float(r.get("usd") or 0) for r in recs
            if r.get("kind") == "job_verdict" and r.get("agent") == a.agent}
    open_ = [r for r in recs if r.get("kind") == "job_requested" and r.get("agent") == a.agent
             and r["request"] not in done]
    print(json.dumps({"api": api, "jobs": {"spent_usd": round(sum(done.values()), 4),
                                           "reserved_usd": round(sum(float(r["job"]["max_usd"]) for r in open_), 4),
                                           "cap_usd": lanes.get("max_job_usd"), "open": [r["request"] for r in open_]},
                      "run_budget_usd": spec.get("budget_usd")}, indent=1))


def cmd_wait(a) -> None:
    stream, verdict, started_kind = WAIT.get(a.request[:2], WAIT["g-"])
    deadline = time.time() + min(a.timeout, 570)
    while True:
        recs = ledger.read(a.run, stream)
        done = [r for r in recs if r.get("request") == a.request and r.get("kind") == verdict]
        if done:
            text = json.dumps(done[-1], indent=1, default=str)
            print(text if stream == "jobs" else text[:20_000])  # a job verdict whole: its signature covers all of it
            return
        refused = [r for r in ledger.read(a.run, "spool") if r.get("kind") == "spool_refused"
                   and r.get("request") == a.request]
        if refused:
            print(json.dumps({"kind": "refused", "request": a.request, "why": refused[-1].get("why")}))
            return
        if time.time() > deadline:
            started = any(r.get("request") == a.request and r.get("kind") == started_kind for r in recs)
            known = any(r.get("request") == a.request for r in recs)
            print(json.dumps({"request": a.request, "state": "running" if started else "queued" if known else
                              "spooled (not yet read by the orchestrator)", "next": "run wait again"}))
            return
        time.sleep(3)


def cmd_propose(a) -> None:
    _agent(a.run, a.agent)
    items = json.loads(Path(a.file).read_text()) if a.file else json.loads(a.json)
    if not isinstance(items, list):
        sys.exit("propose takes a JSON list of levers")
    refused = [{"lever": str(it.get("lever"))[:200], "lane": it.get("lane"),
                "why": f"lane must be one of {LEVER_LANES}"} for it in items
               if not isinstance(it, dict) or it.get("lane") not in LEVER_LANES]
    ok = []
    for it in items:
        if not isinstance(it, dict) or it.get("lane") not in LEVER_LANES:
            continue
        norm = dict(it)
        if isinstance(norm.get("lever"), str):
            norm["lever"] = norm["lever"].strip()[:600]
        if isinstance(norm.get("phase"), str):
            norm["phase"] = norm["phase"].strip()[:100]
        if isinstance(norm.get("regime"), str):
            norm["regime"] = norm["regime"].strip()[:100]
        if isinstance(norm.get("evidence"), str):
            norm["evidence"] = norm["evidence"].strip()[:4000]
        if isinstance(norm.get("provides"), list):
            norm["provides"] = [str(x)[:80] for x in norm["provides"][:5]]
        ok.append(norm)
    seq = spool(a.run, a.agent, "propose", {"items": ok})
    print(json.dumps({"spooled": len(ok), "refused": refused, "spool_seq": seq}))


def cmd_done(a) -> None:
    _agent(a.run, a.agent)
    print(json.dumps({"ok": True, "spool_seq": spool(a.run, a.agent, "done", {"summary": a.summary[:4000]})}))


# ---- the owner's steering (arc/steering.py) ---------------------------------------------------------------------
HOLD_S = 100  # a paused run holds a lane-tool call this long: under the agent's default Bash tool timeout (2 min)
PAUSED_RC = 3


def _hold_while_paused(rid: str, limit_s: float) -> dict | None:
    """Wait while the owner has the run paused; the pause still in force after `limit_s`, else None."""
    from arc import steering
    end = time.time() + limit_s
    st = steering.pause_state(rid, verify=False)  # the orchestrator's key is masked here; the ledger is read-only
    while st and time.time() < end:
        time.sleep(2)
        st = steering.pause_state(rid, verify=False)
    return st


def _paused(st: dict) -> None:
    print(json.dumps({"paused": True, "by": st.get("by"), "why": st.get("why"), "since": st.get("since"),
                      "next": "the owner paused the run; nothing you have is lost. Wait with `steering --run <run> "
                              "--agent <you> --wait` (Bash timeout 600000: it holds up to ~9 min, run it again while "
                              "it says paused), then run your command again. Don't spend turns on anything else"}))
    sys.exit(PAUSED_RC)


def _direction_for(rid: str, agent: str) -> tuple[dict | None, list[dict]]:
    from arc import steering
    rec = next((r for r in reversed(ledger.read(rid, "agents")) if r.get("kind") == "agent_start" and r.get("agent") == agent),
               None)
    return rec, [n for n in steering.nudges(rid, verify=False) if rec and steering.reaches(n, rec)]


def show_new_direction(rid: str, agent: str | None) -> None:
    """Print the owner's direction this agent has not been shown (given after its brief was written) on stderr, so
    every command's own output stays as it is, and acknowledge it in the spool (the orchestrator records it)."""
    if not agent:
        return
    from arc import steering
    rec, items = _direction_for(rid, agent)
    f = ROOT / "runs" / rid / "spool" / agent / "requests.jsonl"
    shown = set()
    if f.is_file():
        for ln in f.read_text(errors="replace").splitlines():
            try:
                it = json.loads(ln)
            except ValueError:
                continue
            if isinstance(it, dict) and it.get("cmd") == "seen":
                shown |= set((it.get("args") or {}).get("nudges") or [])
    new = [n for n in items if n["id"] not in shown and str(n.get("t") or "") >= str(rec.get("t") or "")]
    if not new:
        return
    print("=== operator direction (new: it outranks your brief where they disagree, never the gates) ===\n"
          + steering.direction_text(new) + "\n=== end of operator direction ===", file=sys.stderr)
    try:
        spool(rid, agent, "seen", {"nudges": [n["id"] for n in new]})
    except OSError:  # not this sandbox's spool (a wait on another agent's request): shown, not acknowledged
        pass


def cmd_steering(a) -> None:
    """The owner's direction for you (all of it), and whether the run is paused."""
    st = _hold_while_paused(a.run, 540) if a.wait else None
    from arc import steering
    _, items = _direction_for(a.run, a.agent)
    st = st or steering.pause_state(a.run, verify=False)
    print(json.dumps({"paused": bool(st), "pause": st,
                      "direction": [{k: n.get(k) for k in ("id", "t", "by", "text", "target", "redirect")}
                                    for n in items]}, indent=1))


def before(rid: str, agent: str | None, command: str) -> None:
    """Every lane-tool call: hold while the run is paused, then show new direction."""
    if command != "steering":
        st = _hold_while_paused(rid, HOLD_S)
        if st:
            _paused(st)
    show_new_direction(rid, agent)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["git"]:  # git's own arguments must all reach the vetting (argparse would eat leading flags)
        opts, i = {}, 1
        while i + 1 < len(argv) and argv[i] in ("--run", "--agent") and argv[i] not in opts:
            opts[argv[i]] = argv[i + 1]
            i += 2
        if set(opts) != {"--run", "--agent"}:
            sys.exit("usage: lane_tools git --run R --agent A <status|diff|log|show|add|commit> [args]")
        before(opts["--run"], opts["--agent"], "git")
        cmd_git(argparse.Namespace(run=opts["--run"], agent=opts["--agent"], args=argv[i:]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("context", "check", "git", "gate", "kar", "negctl", "wait", "propose", "done", "job", "cancel",
                 "budget", "steering"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        if name != "wait":
            p.add_argument("--agent", required=name != "context")
    sub.choices["context"].add_argument("--full", action="store_true")
    sub.choices["git"].add_argument("args", nargs=argparse.REMAINDER, help="status|diff|log|show|add|commit ...")
    sub.choices["gate"].add_argument("--lever", required=True)
    sub.choices["gate"].add_argument("--note")
    sub.choices["kar"].add_argument("--task", required=True)
    sub.choices["kar"].add_argument("--cmd", default="run", choices=["init", "run", "gap", "profile", "eval"])
    sub.choices["kar"].add_argument("--minutes", type=int, default=60)
    sub.choices["negctl"].add_argument("--test", required=True, help="pytest node or path in your clone")
    sub.choices["negctl"].add_argument("--plant", required=True, help="patch file (in your clone) planting the bug")
    sub.choices["wait"].add_argument("--request", required=True)
    sub.choices["wait"].add_argument("--timeout", type=float, default=540)
    sub.choices["propose"].add_argument("--file")
    sub.choices["propose"].add_argument("--json")
    sub.choices["done"].add_argument("--summary", required=True)
    sub.choices["job"].add_argument("--spec", help="a JSON file with the job request's args")
    sub.choices["job"].add_argument("--json", help="the args inline")
    sub.choices["cancel"].add_argument("--request", required=True)
    sub.choices["steering"].add_argument("--wait", action="store_true")
    a = ap.parse_args(argv)
    agent = getattr(a, "agent", None)
    if a.command == "wait":  # `wait` names a request, and the request names its agent (g-<agent>-<n>)
        m = re.fullmatch(r"[a-z]-(.+)-\d+", a.request)
        agent = m.group(1) if m else None
    before(a.run, agent, a.command)
    {"context": cmd_context, "check": cmd_check, "git": cmd_git, "gate": cmd_gate, "kar": cmd_kar,
     "negctl": cmd_negctl, "wait": cmd_wait, "propose": cmd_propose, "done": cmd_done, "job": cmd_job,
     "cancel": cmd_cancel, "budget": cmd_budget, "steering": cmd_steering}[a.command](a)


if __name__ == "__main__":
    main()
