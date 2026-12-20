#!/usr/bin/env python3
"""Export a compact, scrubbed Orchestrator -> Subagents live communication tree JSON.

Reads a run's hash-chained ledger streams, active gate live counters (result.live.json),
and sanitized tail summaries of subagent streams to build a ~20-50 KB tree snapshot
showing what the orchestrator assigned, what each subagent is doing, what it returned,
gate measurements, code-review outcomes, and integration merges.

Stdlib only. Aborts on any credential/secret match before writing or pushing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SECRET_PATTERNS = {
    "Anthropic key": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "OpenAI-style key": r"\bsk-[A-Za-z0-9]{32,}",
    "Google API key": r"AIza[0-9A-Za-z_-]{35}",
    "GitHub token": r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "Modal token": r"\b(?:ak|as)-[A-Za-z0-9]{20,}",
    "AWS key id": r"\bAKIA[0-9A-Z]{16}\b",
    "Private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Slack token": r"\bxox[baprs]-[A-Za-z0-9-]{10,}",
    "Bearer token": r"(?i)authorization['\"]?\s*[:=]\s*['\"]?bearer\s+[A-Za-z0-9._-]{20,}",
    "JWT": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
}
_PRIVATE_V4 = re.compile(r"^(?:127\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|0\.)")


def _public_ip(m: re.Match) -> str:
    ip = m.group(0)
    if _PRIVATE_V4.match(ip) or any(int(o) > 255 for o in ip.split(".")):
        return ip
    return "<ip>"


def scrub(text: str, arc_home: Path) -> str:
    home = os.path.expanduser("~")
    for path, label in (
        (str(arc_home), "<arc>"),
        (str(arc_home.parent / "arc-neon-autoevolve-runs"), "<worktrees>"),
        (str(arc_home.parent / "arc-neon-runs"), "<worktrees>"),
        (home, "~"),
    ):
        if path and len(path) > 1:
            text = text.replace(path, label)
    text = re.sub(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", _public_ip, text)
    text = re.sub(r"https?://[A-Za-z0-9-]+--[A-Za-z0-9.-]+\.modal\.(?:direct|run)[^\s\"']*", "<modal-endpoint>", text)
    text = re.sub(r"modal\.com/apps/[A-Za-z0-9_-]+", "modal.com/apps/<workspace>", text)
    return text


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out: list[dict] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            row = json.loads(ln)
            out.append(row.get("rec", row))
        except ValueError:
            continue
    return out


def rel_repo_path(p: str) -> str:
    if not p:
        return ""
    for marker in ("/engine/resin/", "/arc/", "/infra/", "/kar/", "/bench/", "/docs/"):
        idx = p.find(marker)
        if idx >= 0:
            return p[idx + 1:]
    return Path(p).name


def short_text(s: str | None, limit: int = 180) -> str:
    if not s:
        return ""
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def parse_agent_stream_tail(stream_path: Path) -> dict | None:
    """Extract sanitized step count and latest human-readable tool action from an agent's stream.jsonl."""
    if not stream_path.is_file():
        return None
    try:
        size = stream_path.stat().st_size
        with stream_path.open("rb") as f:
            if size > 131072:
                f.seek(size - 131072)
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None

    lines = [ln for ln in tail.splitlines() if ln.strip()]
    max_step = 0
    last_action = None
    last_file = None
    recent_actions: list[str] = []

    for ln in lines[-80:]:
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        su = ev.get("step_update")
        if isinstance(su, dict):
            idx = su.get("step_index")
            if isinstance(idx, int) and idx > max_step:
                max_step = idx
            tname = su.get("tool_name") or (su.get("tool_info") or {}).get("name")
            params = (su.get("tool_info") or {}).get("parameters") or {}
            if tname in ("read_file", "edit_file", "write_file"):
                fp = rel_repo_path(str(params.get("Path") or params.get("file_path") or ""))
                verb = {"read_file": "Reading", "edit_file": "Editing", "write_file": "Writing"}[tname]
                act = f"{verb} {fp}" if fp else verb
                last_action = act
                if fp:
                    last_file = fp
                if not recent_actions or recent_actions[-1] != act:
                    recent_actions.append(act)
            elif tname in ("run_command", "Bash"):
                cmd = str(params.get("CommandLine") or params.get("command") or "")
                if "lane_tools.py" in cmd:
                    m = re.search(r"lane_tools\.py\s+([a-z0-9_-]+)", cmd)
                    sub = m.group(1) if m else "tool"
                    act = f"Calling lane_tools {sub}"
                elif "pytest" in cmd or "cargo test" in cmd:
                    act = "Running unit tests"
                elif "git commit" in cmd:
                    act = "Committing candidate patch"
                elif "git diff" in cmd or "git status" in cmd:
                    act = "Inspecting git diff"
                else:
                    act = "Running shell check"
                last_action = act
                if not recent_actions or recent_actions[-1] != act:
                    recent_actions.append(act)
            elif su.get("step_type") == "thought":
                last_action = last_action or "Analyzing profiler & code"
        # Codex exec --json format (GPT-6 / GPT-6.3 Astra)
        elif ev.get("type") in ("item.completed", "item.started") and isinstance(ev.get("item"), dict):
            it = ev["item"]
            it_type = str(it.get("type") or "")
            max_step += 1
            if it_type == "command_execution":
                cmd = str(it.get("command") or "")
                if "lane_tools.py" in cmd:
                    m = re.search(r"lane_tools\.py\s+([a-z0-9_-]+)", cmd)
                    act = f"Calling lane_tools {m.group(1) if m else 'tool'}"
                elif "pytest" in cmd or "cargo test" in cmd:
                    act = "Running unit tests"
                elif "git commit" in cmd:
                    act = "Committing candidate patch"
                elif "git diff" in cmd or "git status" in cmd:
                    act = "Inspecting git diff"
                else:
                    act = "Running shell check"
                last_action = act
                if not recent_actions or recent_actions[-1] != act:
                    recent_actions.append(act)
            elif it_type == "file_change":
                changes = it.get("changes") or []
                fp = rel_repo_path(str((changes[0] or {}).get("path") or "")) if changes else ""
                act = f"Editing {fp}" if fp else "Editing files"
                last_action = act
                if fp:
                    last_file = fp
                if not recent_actions or recent_actions[-1] != act:
                    recent_actions.append(act)
            elif it_type == "reasoning":
                last_action = last_action or "Analyzing profiler & kernels"
            elif it_type == "agent_message" and it.get("text"):
                last_action = short_text(it["text"], 96)
        # Also handle Claude stream-json tool_use format if ever used
        elif ev.get("type") == "assistant":
            msg = ev.get("message") or {}
            for block in msg.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = block.get("name", "")
                    inp = block.get("input") or {}
                    fp = rel_repo_path(str(inp.get("file_path") or inp.get("path") or ""))
                    act = f"{name} {fp}".strip() if fp else name
                    if act:
                        last_action = act
                        if not recent_actions or recent_actions[-1] != act:
                            recent_actions.append(act)

    mtime = datetime.fromtimestamp(stream_path.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
    return {
        "steps": max_step or len(lines),
        "last_action": last_action or "Working in isolated clone",
        "last_file": last_file,
        "recent": recent_actions[-5:],
        "updated_at": mtime,
    }


def read_live_job(run_dir: Path, tag: str) -> dict | None:
    """Read result.live.json (or startup phase from job.log) for an in-flight official H200 gate or integration job."""
    job_dir = run_dir / "jobs" / tag
    p = job_dir / "result.live.json"
    if not p.is_file():
        log_p = job_dir / "job.log"
        if not log_p.is_file():
            return None
        try:
            tail = log_p.read_text(encoding="utf-8", errors="replace")[-4096:]
        except OSError:
            return None
        stage = "starting H200 container"
        for line in reversed(tail.splitlines()):
            s = line.strip()
            if s.startswith("[resin] worker:"):
                stage = s.replace("[resin] worker:", "Engine").strip()
                break
            if s.startswith("[harness]"):
                stage = s.replace("[harness]", "Harness:").strip()
                break
            if "Building image" in s or "Built image" in s:
                stage = "Building H200 container image"
                break
        mtime = datetime.fromtimestamp(log_p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
        return {
            "conc": None,
            "elapsed_s": 0,
            "phase": short_text(stage, 72),
            "returned": None,
            "total": None,
            "requests_done": 0,
            "cache_hit_rate": None,
            "accept_length": None,
            "mean_itl_ms": None,
            "kv_slab_use": None,
            "updated_at": mtime,
        }
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    m = d.get("metrics") or {}
    h = d.get("harness") or {}
    spec = m.get("spec") or {}
    fam = d.get("families") or {}
    itl_n = float(fam.get("resin:inter_token_latency_seconds_count") or 0)
    itl_s = float(fam.get("resin:inter_token_latency_seconds_sum") or 0)
    mean_itl_ms = round((itl_s / itl_n) * 1000.0, 2) if itl_n > 0 else None
    updated_at = None
    if d.get("t"):
        try:
            updated_at = datetime.fromtimestamp(float(d["t"]), tz=timezone.utc).isoformat(timespec="seconds")
        except (TypeError, ValueError):
            pass
    return {
        "conc": d.get("conc"),
        "elapsed_s": int(d.get("load_elapsed_s") or 0),
        "phase": h.get("phase") or "running",
        "returned": h.get("returned"),
        "total": h.get("total"),
        "requests_done": int(m.get("requests_done") or 0),
        "cache_hit_rate": round(float(m["cached_token_share"]), 4) if m.get("cached_token_share") is not None else None,
        "accept_length": round(float(spec["accept_length"]), 3) if spec.get("accept_length") is not None else None,
        "mean_itl_ms": mean_itl_ms,
        "kv_slab_use": round(float(m["kv_slab_use"]), 3) if m.get("kv_slab_use") is not None else None,
        "updated_at": updated_at,
    }


def parse_delta_pct(reason: str | None) -> float | None:
    if not reason:
        return None
    m = re.search(r"([+-]\d+(?:\.\d+)?)%", reason)
    return float(m.group(1)) if m else None


def extract_points_map(pts_list: list[dict] | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in pts_list or []:
        c = p.get("conc")
        if c is None:
            continue
        if p.get("valid") is False and p.get("tput_per_gpu") is None:
            out[str(c)] = {"valid": False, "error": short_text(p.get("invalid_reason") or p.get("error") or "invalid", 100)}
            continue
        out[str(c)] = {
            "valid": p.get("valid") is not False,
            "tput": round(float(p["tput_per_gpu"]), 1) if p.get("tput_per_gpu") is not None else None,
            "p50i": round(float(p["p50_intvty"]), 1) if p.get("p50_intvty") is not None else None,
            "p90i": round(float(p["p90_intvty"]), 1) if p.get("p90_intvty") is not None else None,
            "p90_ttft": round(float(p["p90_ttft"]), 3) if p.get("p90_ttft") is not None else None,
            "hit": round(float(p.get("cache_hit_rate") or p.get("prefix_cache_hit_rate")), 4)
            if (p.get("cache_hit_rate") is not None or p.get("prefix_cache_hit_rate") is not None) else None,
            "al": round(float(p["acceptance_length"]), 3) if p.get("acceptance_length") is not None else None,
            "err": int(p.get("errors") or 0),
        }
    return out


def build_live_tree(run_dir: Path, max_rounds: int = 6) -> dict:
    arc_home = run_dir.parent.parent
    rid = run_dir.name
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    ledger_dir = run_dir / "ledger"

    loop_recs = read_jsonl(ledger_dir / "loop.jsonl")
    agent_recs = read_jsonl(ledger_dir / "agents.jsonl")
    gate_recs = read_jsonl(ledger_dir / "gate.jsonl")
    job_recs = read_jsonl(ledger_dir / "jobs.jsonl")
    dec_recs = read_jsonl(ledger_dir / "decisions.jsonl")
    pts_recs = read_jsonl(ledger_dir / "points.jsonl")
    phase_recs = read_jsonl(ledger_dir / "phases.jsonl")
    ctrl_recs = read_jsonl(ledger_dir / "control.jsonl")

    # Determine live run status from lifecycle control records (ignoring alert/heartbeat events)
    _LIFECYCLE = {"orchestrator_start", "resumed", "run_stopped", "run_halted", "run_done", "run_failed", "refused", "stopped", "done", "halted"}
    life_ctrls = [c for c in ctrl_recs if c.get("kind") in _LIFECYCLE]
    last_ctrl = life_ctrls[-1] if life_ctrls else (ctrl_recs[-1] if ctrl_recs else {})
    run_status = "running" if last_ctrl.get("kind") in ("orchestrator_start", "resumed") else str(last_ctrl.get("kind") or "idle")
    pid = last_ctrl.get("pid")
    if run_status == "running" and pid:
        try:
            os.kill(int(pid), 0)
        except PermissionError:
            pass  # alive in another uid
        except OSError:
            # In a PID-namespaced container, check if a job.log, live file, or agent stream moved within 10 min
            now_ts = datetime.now(timezone.utc).timestamp()
            recent = any(
                now_ts - f.stat().st_mtime < 600
                for pat in ("jobs/*/result.live.json", "jobs/*/job.log", "agents/*/stream.jsonl")
                for f in run_dir.glob(pat)
            )
            if not recent:
                run_status = "stopped"

    # Group round starts, round_done, integration events
    round_starts: dict[int, dict] = {}
    round_dones: dict[int, dict] = {}
    integ_starts: dict[int, dict] = {}
    integ_merges: dict[int, list[dict]] = {}
    integ_done: dict[int, dict] = {}
    for r in loop_recs:
        k = r.get("kind")
        rn = r.get("round")
        if rn is None:
            continue
        rn = int(rn)
        if k == "round_start":
            round_starts[rn] = r  # keep latest start if round restarted
        elif k == "round_done":
            round_dones[rn] = r
        elif k == "integration_started":
            integ_starts[rn] = r
        elif k == "integration_merge":
            integ_merges.setdefault(rn, []).append(r)
        elif k in ("integration", "integration_verified"):
            integ_done[rn] = r

    # Index points by base tag (newest wins per conc)
    points_by_tag: dict[str, dict[int, dict]] = {}
    for p in pts_recs:
        tag = p.get("tag")
        c = p.get("conc")
        if not tag or c is None:
            continue
        base = re.sub(r"-c\d+$", "", str(tag))
        points_by_tag.setdefault(base, {})[int(c)] = p

    # Index agents (lane workers and reviewers)
    lane_agents: dict[tuple[int, str], dict] = {}
    agent_done_at: dict[str, str] = {}
    agent_reports: dict[str, str] = {}
    reviewers_by_req: dict[str, dict] = {}
    for r in agent_recs:
        k = r.get("kind")
        ag = str(r.get("agent") or "")
        if not ag:
            continue
        if k == "agent_start":
            if ag.startswith("review-"):
                req_id = ag[len("review-"):]
                reviewers_by_req[req_id] = {
                    "reviewer": ag,
                    "started_at": r.get("t"),
                    "done_at": None,
                    "backend": r.get("mode") or "agy",
                }
            elif r.get("round") is not None:
                rn = int(r["round"])
                lane_agents[(rn, ag)] = r  # latest start wins if restarted
        elif k == "agent_done":
            agent_done_at[ag] = str(r.get("t") or "")
            if ag.startswith("review-"):
                req_id = ag[len("review-"):]
                if req_id in reviewers_by_req:
                    reviewers_by_req[req_id]["done_at"] = r.get("t")
        elif k == "agent_report":
            agent_reports[ag] = short_text(r.get("summary") or r.get("text") or "", 240)

    # Index gates by agent & request
    gates_by_req: dict[str, dict] = {}
    for r in gate_recs:
        req = r.get("request")
        if not req:
            continue
        req = str(req)
        g = gates_by_req.setdefault(req, {"request": req})
        k = r.get("kind")
        if k == "gate_requested":
            g["agent"] = r.get("agent")
            g["lane"] = r.get("lane")
            g["lever"] = r.get("lever")
            g["change"] = r.get("change")
            g["commit"] = str(r.get("commit") or "")[:8]
            g["requested_at"] = r.get("t")
        elif k == "gate_started":
            g["started_at"] = r.get("t")
            g.setdefault("agent", r.get("agent"))
        elif k == "gate_verdict":
            g["agent"] = g.get("agent") or r.get("agent")
            g["lane"] = g.get("lane") or r.get("lane")
            g["lever"] = g.get("lever") or r.get("lever")
            g["change"] = g.get("change") or r.get("change")
            if r.get("commit"):
                g["commit"] = str(r["commit"])[:8]
            g["verdict"] = r.get("verdict")
            g["verdict_at"] = r.get("t")
            g["reason"] = r.get("reason")
            g["step_c1_ms"] = r.get("step_c1_ms")
            acc = (r.get("accuracy") or {}).get("acc")
            if acc is not None:
                g["gsm8k"] = round(float(acc) * 100.0, 2)
            if r.get("points"):
                g["points"] = r["points"]
            if r.get("review"):
                g["review"] = r["review"]

    # Index microbenchmarks (j-<agent>-*) and active engine jobs
    micro_by_agent: dict[str, dict] = {}
    active_job_tags: set[str] = set()
    for r in job_recs:
        k = r.get("kind")
        if k == "job_start" and r.get("tag"):
            active_job_tags.add(str(r["tag"]))
        elif k in ("job_done", "job_end_confirmed"):
            tag = r.get("tag")
            if tag:
                active_job_tags.discard(str(tag))
            jid = str(r.get("job_id") or "")
            if "/" in jid:
                active_job_tags.discard(jid.split("/", 1)[1])
        elif k == "job_requested":
            ag = str(r.get("agent") or "")
            if ag:
                mb = micro_by_agent.setdefault(ag, {"total": 0, "ok": 0, "failed": 0, "usd": 0.0, "last_name": None, "running": None})
                mb["total"] += 1
                jname = (r.get("job") or {}).get("name")
                mb["last_name"] = jname
                mb["running"] = jname
        elif k == "job_verdict":
            ag = str(r.get("agent") or "")
            if ag:
                mb = micro_by_agent.setdefault(ag, {"total": 0, "ok": 0, "failed": 0, "usd": 0.0, "last_name": None, "running": None})
                if r.get("status") == "ok":
                    mb["ok"] += 1
                else:
                    mb["failed"] += 1
                mb["usd"] = round(mb["usd"] + float(r.get("usd") or 0.0), 2)
                mb["running"] = None

    # All known rounds, newest first
    all_rounds = sorted(set(round_starts) | set(round_dones) | set(integ_done) | {rn for rn, _ in lane_agents}, reverse=True)
    selected_rounds = all_rounds[:max_rounds]
    current_round = selected_rounds[0] if selected_rounds else 0

    # Latest Chief Architect / Meta-Learner notes
    arch_notes = [
        {"t": r.get("t"), "summary": short_text(r.get("summary"), 280), "triggers": r.get("triggers") or []}
        for r in dec_recs
        if r.get("architect_mode") or "Meta-Learner" in str(r.get("summary") or "") or "Chief Architect" in str(r.get("summary") or "")
    ]

    rounds_out: list[dict] = []
    active_gpus = 0

    for rn in selected_rounds:
        rs = round_starts.get(rn) or {}
        rd = round_dones.get(rn)
        ist = integ_starts.get(rn)
        imerges = integ_merges.get(rn) or []
        idone = integ_done.get(rn)
        merged_levers_set = {m.get("lever") for m in imerges if m.get("lever")}
        if idone and idone.get("merged"):
            merged_levers_set.update(idone["merged"])

        # Top SoL gaps reported at round_start
        top_gaps = []
        for g in (rs.get("gaps") or [])[:3]:
            if g.get("measured_ms") is not None:
                top_gaps.append({
                    "regime": g.get("regime"),
                    "phase": g.get("phase"),
                    "measured_ms": round(float(g["measured_ms"]), 2),
                    "floor_ms": round(float(g.get("floor_ms") or 0.0), 2),
                    "lane": g.get("lane"),
                })

        # Pick nearest architect note at or before round end
        rs_t = str(rs.get("t") or "")
        rd_t = str((rd or {}).get("t") or "9999")
        round_arch = None
        for an in reversed(arch_notes):
            at = str(an.get("t") or "")
            if at <= rd_t:
                round_arch = an
                break

        # Build lane nodes for this round
        round_lanes = sorted(
            [(ag, rec) for (r_no, ag), rec in lane_agents.items() if r_no == rn],
            key=lambda x: x[0],
        )
        lanes_out: list[dict] = []
        any_lane_active = False

        for ag, arec in round_lanes:
            ag_start_t = str(arec.get("t") or "")
            # Filter gates belonging to this agent & started on/after this agent_start (avoids cancelled fast-r25 duplicates)
            ag_gates_raw = [
                g for g in gates_by_req.values()
                if g.get("agent") == ag and str(g.get("requested_at") or g.get("started_at") or g.get("verdict_at") or "") >= ag_start_t
            ]
            ag_gates_raw.sort(key=lambda g: str(g.get("requested_at") or g.get("started_at") or ""))

            gates_out: list[dict] = []
            for g in ag_gates_raw:
                req_id = g["request"]
                verdict = g.get("verdict")
                rev_raw = g.get("review")
                rev_agent = reviewers_by_req.get(req_id)

                # Build review object
                rev_out = None
                if isinstance(rev_raw, dict):
                    findings = rev_raw.get("findings") or []
                    n_block = sum(1 for f in findings if f.get("severity") == "blocking")
                    n_minor = len(findings) - n_block
                    ok = rev_raw.get("ok") is not False and n_block == 0
                    rev_out = {
                        "reviewer": rev_raw.get("reviewer") or f"review-{req_id}",
                        "status": "approved" if ok else "changes_requested",
                        "blocking": n_block,
                        "minor": n_minor,
                        "summary": short_text(rev_raw.get("summary"), 240),
                        "findings": [
                            {
                                "id": f.get("id"),
                                "severity": f.get("severity"),
                                "file": rel_repo_path(str(f.get("file") or "")),
                                "issue": short_text(f.get("issue"), 180),
                            }
                            for f in findings[:4]
                        ],
                    }
                elif rev_agent:
                    rev_stream = parse_agent_stream_tail(run_dir / "agents" / rev_agent["reviewer"] / "stream.jsonl")
                    rev_out = {
                        "reviewer": rev_agent["reviewer"],
                        "status": "running" if not rev_agent.get("done_at") else "done",
                        "blocking": 0,
                        "minor": 0,
                        "summary": (rev_stream or {}).get("last_action") or "Reviewing candidate diff and tests",
                        "steps": (rev_stream or {}).get("steps"),
                        "findings": [],
                    }

                # Determine gate status
                is_gate_running = verdict is None and g.get("started_at") is not None
                live_info = None
                if is_gate_running:
                    live_info = read_live_job(run_dir, req_id)
                    if rn == current_round and run_status == "running":
                        active_gpus += int((spec.get("hardware") or {}).get("count") or 1)
                if is_gate_running and rev_out and rev_out["status"] == "running":
                    g_status = "reviewing"
                elif is_gate_running:
                    g_status = "running"
                elif verdict == "confirmed":
                    if rev_out and rev_out["status"] == "changes_requested":
                        g_status = "review_fix"
                    elif rev_out and rev_out["status"] == "running":
                        g_status = "reviewing"
                    else:
                        g_status = "confirmed"
                elif verdict in ("neutral", "rejected", "failed", "valley_staged"):
                    g_status = str(verdict)
                else:
                    g_status = "pending"

                # Points from verdict or points.jsonl
                pts_list = g.get("points")
                if not pts_list and req_id in points_by_tag:
                    pts_list = [points_by_tag[req_id][c] for c in sorted(points_by_tag[req_id])]
                pts_map = extract_points_map(pts_list)

                step_b1 = g.get("step_c1_ms")
                if step_b1 is None:
                    rj = run_dir / "jobs" / req_id / "result.json"
                    if rj.is_file():
                        try:
                            jdoc = json.loads(rj.read_text(encoding="utf-8"))
                            regs = (jdoc.get("step") or {}).get("regimes") or []
                            if regs:
                                step_b1 = regs[0].get("wall_ms_mean") or regs[0].get("wall_ms")
                        except (OSError, ValueError):
                            pass

                gates_out.append({
                    "request": req_id,
                    "commit": g.get("commit") or "",
                    "change": short_text(g.get("change"), 200),
                    "started_at": g.get("started_at") or g.get("requested_at"),
                    "verdict_at": g.get("verdict_at"),
                    "status": g_status,
                    "delta_p90i_pct": parse_delta_pct(g.get("reason")),
                    "reason": short_text(g.get("reason"), 200),
                    "gsm8k": g.get("gsm8k"),
                    "step_b1_ms": round(float(step_b1), 2) if step_b1 is not None else None,
                    "points": pts_map,
                    "live": live_info,
                    "review": rev_out,
                })

            done_t = agent_done_at.get(ag)
            is_agent_done = bool(done_t and done_t >= ag_start_t)
            # Determine overall lane status
            lever = str(arec.get("lever") or "")
            if lever in merged_levers_set:
                l_status = "merged"
            elif any(g["status"] == "reviewing" for g in gates_out):
                l_status = "reviewing"
            elif any(g["status"] == "running" for g in gates_out):
                l_status = "gating"
            elif any(g["status"] == "confirmed" for g in gates_out):
                l_status = "ready"
            elif any(g["status"] == "review_fix" for g in gates_out):
                l_status = "review_fix"
            elif not is_agent_done and rn == current_round and run_status == "running" and not ist and not rd:
                l_status = "coding"
            elif gates_out:
                l_status = gates_out[-1]["status"]
            else:
                l_status = "done"

            if l_status in ("coding", "gating", "reviewing"):
                any_lane_active = True

            stream_tail = parse_agent_stream_tail(run_dir / "agents" / ag / "stream.jsonl")
            mb = micro_by_agent.get(ag) or {"total": 0, "ok": 0, "failed": 0, "usd": 0.0, "last_name": None, "running": None}

            def _fmt_backend(rec: dict) -> str:
                m = str(rec.get("mode") or "agy")
                if m == "agy":
                    return "Neon (agy)"
                if m == "codex":
                    bm = str(rec.get("backend_model") or "gpt-6-astra")
                    ef = str(rec.get("backend_effort") or "xhigh")
                    pretty = bm.replace("gpt-", "GPT-").replace("-astra", " Astra")
                    return f"{pretty} ({ef})"
                return m

            lanes_out.append({
                "agent": ag,
                "lane": arec.get("lane") or ag.split("-")[0],
                "backend": _fmt_backend(arec),
                "status": l_status,
                "lever": lever,
                "short_lever": short_text(lever, 86),
                "phase": arec.get("phase") or "decode",
                "base_commit": str(arec.get("base_commit") or "")[:8],
                "started_at": ag_start_t,
                "done_at": done_t if is_agent_done else None,
                "report": agent_reports.get(ag),
                "live_activity": stream_tail,
                "microbenchmarks": mb,
                "gates": gates_out,
            })

        # Integration node for this round
        integ_out = None
        if ist or imerges or idone:
            # Find integration job live progress if currently running
            integ_live = None
            integ_tag = f"integration-r{rn}"
            if ist and not idone:
                integ_live = read_live_job(run_dir, integ_tag)
                if integ_live is None:
                    # Also check any newest job dir matching integration-r{rn}* or cleared-r{rn}*
                    for cand in sorted((run_dir / "jobs").glob(f"*r{rn}*"), key=lambda p: p.stat().st_mtime, reverse=True):
                        if cand.name.startswith(("integration-", "cleared-")) and (cand / "result.live.json").is_file():
                            integ_tag = cand.name
                            integ_live = read_live_job(run_dir, cand.name)
                            break
                if rn == current_round and run_status == "running":
                    active_gpus += int((spec.get("hardware") or {}).get("count") or 1)

            integ_pts = {}
            if idone:
                integ_pts = extract_points_map((idone.get("result") or {}).get("points"))
                if not integ_pts and f"integration-r{rn}" in points_by_tag:
                    integ_pts = extract_points_map([points_by_tag[f"integration-r{rn}"][c] for c in sorted(points_by_tag[f"integration-r{rn}"])])

            integ_commit = str((idone or {}).get("commit") or (imerges[-1].get("commit") if imerges else "") or "")[:8]
            integ_status = "running" if (ist and not idone) else str((idone or {}).get("verdict") or ("merged" if imerges else "done"))
            integ_out = {
                "tag": integ_tag,
                "status": integ_status,
                "started_at": (ist or idone or {}).get("t"),
                "commit": integ_commit,
                "merged_levers": sorted(merged_levers_set),
                "reason": short_text((idone or {}).get("reason"), 220),
                "live": integ_live,
                "points": integ_pts,
            }

        # Overall round status
        if integ_out and integ_out["status"] == "running":
            r_status = "integrating"
        elif any_lane_active:
            r_status = "running"
        elif integ_out and integ_out["status"] in ("confirmed", "merged"):
            r_status = "merged"
        elif rd:
            r_status = "completed"
        else:
            r_status = "running" if rn == current_round and run_status == "running" else "completed"

        rounds_out.append({
            "round": rn,
            "started_at": rs.get("t") or (lanes_out[0]["started_at"] if lanes_out else (idone or {}).get("t")),
            "ended_at": (rd or {}).get("t"),
            "status": r_status,
            "orchestrator": {
                "summary": short_text(rs.get("summary") or (f"Round {rn} · {len(lanes_out)} lane(s)"), 180),
                "architect_note": round_arch,
                "top_gaps": top_gaps,
                "staffed_count": len(lanes_out),
            },
            "lanes": lanes_out,
            "integration": integ_out,
        })

    wl = spec.get("workload") or {}
    hw = spec.get("hardware") or {}
    concs = ", ".join(str(c) for c in (wl.get("conc") or []))
    wl_label = f"{str(wl.get('mode') or 'official').title()} {wl.get('duration_s') or 3600:,} s · c={concs}"
    last_phase = phase_recs[-1] if phase_recs else {}

    seen_modes = {str(r.get("mode") or "agy") for r in lane_agents.values()}
    if "codex" in seen_modes and "agy" in seen_modes:
        top_backend = "2× Neon + 1× Astra"
    elif "codex" in seen_modes:
        top_backend = "GPT Astra (codex)"
    else:
        top_backend = "Neon (agy)"

    if active_gpus == 0 and run_status == "running":
        leases_f = arc_home / "state" / "gpu_leases.jsonl"
        if leases_f.exists():
            held: dict[str, int] = {}
            for ln in leases_f.read_text(errors="replace").splitlines():
                try:
                    ev = json.loads(ln)
                except Exception:
                    continue
                lid = str(ev.get("id") or "")
                op = ev.get("op")
                if op == "acquire" and ev.get("place") == rid:
                    held[lid] = int(ev.get("gpus") or 0)
                elif op == "release" and lid in held:
                    held.pop(lid, None)
            active_gpus = sum(held.values())

    doc = {
        "version": 1,
        "run_id": rid,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": spec.get("model"),
        "hardware": f"{hw.get('count', 1)}× {hw.get('gpu', 'H200')}",
        "workload": wl_label,
        "status": run_status,
        "phase": last_phase.get("phase") or "loop",
        "phase_summary": short_text(last_phase.get("summary"), 160),
        "current_round": current_round,
        "active_gpus": active_gpus,
        "backend": top_backend,
        "rounds": rounds_out,
    }

    raw = scrub(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), arc_home)
    leaks = [kind for kind, pat in SECRET_PATTERNS.items() if re.search(pat, raw)]
    if leaks:
        raise RuntimeError(f"Refusing to export live tree: credential pattern matched ({', '.join(leaks)})")
    return json.loads(raw)


def push_to_worker(payload_str: str, worker_url: str, run_id: str, token: str) -> dict:
    url = f"{worker_url.rstrip('/')}/v1/admin/live/{run_id}"
    req = urllib.request.Request(
        url,
        data=payload_str.encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "arc-live-tree-streamer/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="Path to runs/<run_id>")
    ap.add_argument("--out", help="Optional path to write JSON file")
    ap.add_argument("--push-url", help="Optional Cloudflare Worker base URL to POST /v1/admin/live/<run_id>")
    ap.add_argument("--token-file", default=str(Path.home() / ".arc-requests-admin-token"), help="Bearer token file")
    ap.add_argument("--max-rounds", type=int, default=6)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    tree = build_live_tree(run_dir, max_rounds=args.max_rounds)
    payload = json.dumps(tree, separators=(",", ":"), ensure_ascii=False)

    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
        print(f"[live-tree] wrote {len(payload) / 1024:.1f} KB ({len(tree['rounds'])} rounds) -> {out_p}")

    if args.push_url:
        token = os.environ.get("ARC_ADMIN_TOKEN", "").strip()
        if not token and Path(args.token_file).is_file():
            token = Path(args.token_file).read_text(encoding="utf-8").strip()
        if not token:
            print(f"[live-tree] no admin token found at {args.token_file}", file=sys.stderr)
            return 2
        res = push_to_worker(payload, args.push_url, tree["run_id"], token)
        print(f"[live-tree] pushed {len(payload) / 1024:.1f} KB -> {args.push_url}/v1/live/{tree['run_id']} ({res})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
