"""Step structure from a profile trace (the lead, 2026-12-04 02:47): per step, the GPU idle between consecutive kernels
(next start - previous end on the GPU's merged timeline: every gap, not only the host's), launches per step, and which
kernel-to-kernel edges carry programmatic dependent launch (PDL). Edges without PDL that carry measurable idle are a
lever for the step lane, sized in ms per step and in seconds per hour of the profiled phase.

    python -m arc.step_structure nsys REPORT.sqlite --steps 20 [--device 0] [--out F]   # from an nsys SQLite export
    python -m arc.step_structure check --model M [--setting S]                          # the model's profiles, covered?

Which edges carry PDL:
  the trace, when it records it: a kernel row's `pdl` flag (a recorder that reads the launch attributes), or nsys's
  qmdPreexitDone, which is set only when a programmatic pre-exit trigger fired;
  else the engine: the kernels it launches with PDL under the profiled setting's switches (declared_pdl: Triton kernels
  launched through a helper that passes launch_pdl=True when its switch is on).
Overlap of two kernels on one stream id is not evidence: a CUDA graph's side branches report the launching stream (the
shared expert on its captured side stream overlaps the main chain with no PDL at all).
The idle at an edge is a lower bound of what PDL removes there: the overlap of the next kernel's prologue (weight and
descriptor loads before griddepcontrol.wait) with the previous kernel's tail is inside the kernels' own durations.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

REST = "(rest)"
EDGES_KEPT = 200
MIN_IDLE_MS, MIN_IDLE_SHARE = 0.05, 0.02  # an uncovered idle a lever is raised for: at least this per step and share
LEVER = "programmatic dependent launch across the step's kernel chain (uncovered edges)"


def structure(rec: dict, steps: float) -> dict:
    """One GPU's recording ({names, kernels: [[start_ns, dur_ns, name_index, stream, ...]], optional pdl: [bool per
    kernel]}) as a step's structure: launches, span, busy and idle per step, and every edge (previous kernel on the merged
    timeline -> next kernel) with the idle in front of the next kernel."""
    names = rec.get("names") or []
    flags = rec.get("pdl")
    ks = sorted((k[0], k[1], k[2], i) for i, k in enumerate(rec.get("kernels") or []) if k[1] >= 0)
    if not ks or not steps or steps <= 0:
        return {"kernels": 0, "steps": steps}
    edges: dict[tuple, list] = {}  # (prev, next) -> [idle ns, adjacencies, adjacencies with idle, adjacencies with PDL]
    end, last, idle, n_idle = None, None, 0, 0
    for s, d, ni, i in ks:
        if end is not None:
            e = edges.setdefault((names[last], names[ni]), [0, 0, 0, 0])
            e[1] += 1
            if flags is not None and i < len(flags) and flags[i]:
                e[3] += 1
            if s > end:
                e[0] += s - end
                e[2] += 1
                idle += s - end
                n_idle += 1
        if end is None or s + d > end:
            end, last = s + d, ni
    span = end - ks[0][0]
    per = lambda ns: round(ns / 1e6 / steps, 4)  # noqa: E731
    rows = sorted(edges.items(), key=lambda kv: -kv[1][0])
    kept = [{"prev": a, "next": b, "idle_ms_per_step": per(v[0]), "per_step": round(v[1] / steps, 2),
             "idle_per_step": round(v[2] / steps, 2), "mean_idle_us": round(v[0] / v[2] / 1e3, 2) if v[2] else 0.0,
             **({"pdl_per_step": round(v[3] / steps, 2)} if flags is not None else {})}
            for (a, b), v in rows[:EDGES_KEPT]]
    rest = rows[EDGES_KEPT:]
    if rest:
        kept.append({"prev": REST, "next": REST, "idle_ms_per_step": per(sum(v[0] for _, v in rest)),
                     "per_step": round(sum(v[1] for _, v in rest) / steps, 2),
                     "idle_per_step": round(sum(v[2] for _, v in rest) / steps, 2), "mean_idle_us": None,
                     "edges": len(rest)})
    return {"steps": steps, "kernels": len(ks), "launches_per_step": round(len(ks) / steps, 1),
            "span_ms_per_step": per(span), "busy_ms_per_step": per(span - idle), "idle_ms_per_step": per(idle),
            "idle_intervals_per_step": round(n_idle / steps, 1), "idle_share": round(idle / span, 4) if span else None,
            "pdl_in_trace": flags is not None, "edges": kept}


def from_nsys(path: str | Path, steps: float, device: int = 0) -> dict:
    """The structure of one GPU of an nsys SQLite export, with nsys's pre-exit timestamp as the trace's PDL flag when the
    report collected it (a programmatic pre-exit trigger fired), else no flag."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    cols = {r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    pre = "qmdPreexitDone" if "qmdPreexitDone" in cols else "NULL"
    rows = db.execute(f"SELECT start, end, streamId, shortName, {pre}, launchType FROM CUPTI_ACTIVITY_KIND_KERNEL "
                      "WHERE deviceId = ? ORDER BY start", (device,)).fetchall()
    names: list[str] = []
    index: dict[str, int] = {}
    kernels, flags = [], []
    for start, stop, stream, name, preexit, _lt in rows:
        text = strings.get(name, str(name))
        i = index.setdefault(text, len(names))
        if i == len(names):
            names.append(text)
        kernels.append([start, stop - start, i, stream])
        flags.append(preexit is not None)
    rec = {"names": names, "kernels": kernels}
    if any(flags):
        rec["pdl"] = flags
    out = structure(rec, steps)
    out["source"] = {"file": str(path), "device": device, "pdl_column": pre if pre != "NULL" else None,
                     "pdl_recorded": any(flags),
                     "launch_types": sorted({r[5] for r in rows}) if rows else []}
    return out


# ---- which kernels the engine launches with PDL, under which switch ------------------------------------------------
DEF = re.compile(r"^def (\w+)\(([^)\n]*)\)[^:\n]*:\n(.*?)(?=^\S|\Z)", re.M | re.S)  # a top-level function
RET_PDL = re.compile(r"return kernel\[grid\]\(\*args, launch_pdl=True")
GATED = re.compile(r"if (\w+)\(\):")
KW_PDL = re.compile(r"return \{\"launch_pdl\": True\} if (\w+)\(\) else \{\}")
LOCAL = re.compile(r"(\w+) = \{\"launch_pdl\": True\} if ([^\n]+?) else \{\}")
LAUNCH = re.compile(r"(?:cast\(Any, )?(\w+)\)?\[[^\[\]\n]*(?:\[[^\]]*\][^\[\]\n]*)*\]\(")


def _call_body(text: str, open_at: int) -> str:
    depth, i = 0, open_at
    while i < len(text):
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[open_at:i + 1]
        i += 1
    return text[open_at:]


def _gate_switch(gate: str, files: dict) -> tuple[str | None, str | None]:
    """The env switch behind a gate function (`def pdl_enabled(): ... flag("pdl")` with `"pdl": ("RESIN_X", "0")`)."""
    for text in files.values():
        m = re.search(rf"def {re.escape(gate)}\([^)]*\)[^:]*:\s*\n(.*?)(?=\ndef |\Z)", text, re.S)
        if not m:
            continue
        k = re.search(r'flag\("(\w+)"\)', m.group(1))
        if k:
            sw = re.search(rf'"{re.escape(k.group(1))}":\s*\("(RESIN_\w+)",\s*"(\w*)"\)', text)
            if sw:
                return sw.group(1), sw.group(2)
        e = re.search(r'environ\.get\("(RESIN_\w+)",\s*"(\w*)"\)', m.group(1))
        if e:
            return e.group(1), e.group(2)
    return None, None


def declared_pdl(engine: Path) -> list[dict]:
    """Kernels the engine launches with PDL, and under what: [{kernel, switch, default, condition, file}]. A launch
    through a helper that adds launch_pdl=True when a gate passes (`_launch(kernel, grid, ...)`), with a kwargs helper
    (`**_launch_options()`), or with a local `{"launch_pdl": True} if <condition> else {}`; the gate's env switch is
    resolved where the gate reads it. CUDA model code only."""
    engine = Path(engine)
    files = {f: f.read_text(errors="replace") for f in sorted((engine / "models" / "cuda").rglob("*.py"))
             if f.is_file()}
    helpers: dict[str, tuple[str, Path]] = {}  # name -> (gate, defining file): launch(kernel, grid, ...) helpers
    kwhelp: dict[str, str] = {}  # name -> gate: helpers returning {"launch_pdl": True} if gate() else {}
    for f, text in files.items():
        for m in DEF.finditer(text):
            name, args, body = m.groups()
            g = GATED.search(body)
            if args.startswith("kernel, grid") and RET_PDL.search(body) and g:
                helpers[name] = (g.group(1), f)
            k = KW_PDL.search(body)
            if k:
                kwhelp[name] = k.group(1)
    out: dict[str, dict] = {}

    def add(kernel, gate, cond, f):
        sw, d = _gate_switch(gate, files) if gate else (None, None)
        out.setdefault(kernel, {"kernel": kernel, "switch": sw, "default": d, "condition": cond,
                                "file": str(f.relative_to(engine.parent.parent)) if engine.parent.parent in f.parents
                                else str(f)})
    for f, text in files.items():
        for h, (gate, home) in helpers.items():
            mod = ".".join(home.with_suffix("").parts[-2:])  # e.g. deepseek_v41.lane_m
            imports = re.search(rf"from [\w.]*{re.escape(mod)} import (\([^)]*\)|[^\n]*)", text)
            if f != home and not (imports and re.search(rf"\b{re.escape(h)}\b", imports.group(1))):
                continue
            for c in re.finditer(rf"\b{re.escape(h)}\(\s*(\w+)\s*,", text):
                if c.group(1) != "kernel":
                    add(c.group(1), gate, f"{gate}()", f)
        local = {m.group(1): m.group(2) for m in LOCAL.finditer(text)}
        for m in LAUNCH.finditer(text):
            body = _call_body(text, m.end() - 1)
            if "launch_pdl=True" in body and m.group(1) != "kernel":
                add(m.group(1), None, "always", f)
            for kw, gate in kwhelp.items():
                if f"**{kw}()" in body:
                    add(m.group(1), gate, f"{gate}()", f)
            for var, cond in local.items():
                if f"**{var}" in body:
                    add(m.group(1), None, cond.strip(), f)
    return list(out.values())


def _on(v) -> bool:
    return str(v).lower() not in ("0", "", "false", "off", "none")


def coverage(st: dict, pdl_kernels: set[str]) -> dict:
    """Which of a structure's edges carry PDL: the trace's flags when it has them, else the next kernel is one the engine
    launches with PDL under the setting (`pdl_kernels`). Uncovered idle per step, and its share of the step."""
    cov = unc = 0.0
    n_cov = n_unc = 0.0
    top = []
    for e in st.get("edges") or []:
        if st.get("pdl_in_trace"):
            covered = (e.get("pdl_per_step") or 0) >= 0.5 * (e.get("per_step") or 0) and e["next"] != REST
        else:
            covered = e["next"] in pdl_kernels
        if covered:
            cov += e["idle_ms_per_step"]
            n_cov += e["per_step"]
        else:
            unc += e["idle_ms_per_step"]
            n_unc += e["per_step"]
            if len(top) < 10 and e["idle_ms_per_step"] > 0:
                top.append(e)
    span = st.get("span_ms_per_step") or 0
    return {"covered_idle_ms_per_step": round(cov, 4), "uncovered_idle_ms_per_step": round(unc, 4),
            "covered_edges_per_step": round(n_cov, 1), "uncovered_edges_per_step": round(n_unc, 1),
            "uncovered_share": round(unc / span, 4) if span else None,
            "uncovered_s_per_hour": round(3600 * unc / span, 1) if span else None, "top_uncovered": top,
            "pdl_from": "the trace's launch records" if st.get("pdl_in_trace") else
            "the engine's PDL launches under the setting (the trace records no programmatic launch)"}


def setting_env(model: str, setting: str | None, root: Path) -> dict:
    """The env a named setting runs with (infra/launcher/<model>.json), and its gate."""
    for f in sorted((root / "infra" / "launcher").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("model") != model or not setting:
            continue
        s = (d.get("settings") or {}).get(setting)
        if s is not None:
            return {"env": dict(s.get("env") or {}), "gate": s.get("gate"), "file": str(f.relative_to(root))}
    return {"env": {}, "gate": None, "file": None}


def check(st: dict, model: str, setting: str | None, root: Path) -> dict:
    """A structure against the engine's PDL launches under `setting`: covered and uncovered edges, and whether the
    uncovered idle is a lever (at least MIN_IDLE_MS per step and MIN_IDLE_SHARE of the step)."""
    env = setting_env(model, setting, root)
    decl = declared_pdl(root / "engine" / "resin")
    on = {x["kernel"] for x in decl if (_on(env["env"].get(x["switch"], x["default"])) if x["switch"] else True)}
    c = coverage(st, on)
    switches = sorted({(x["switch"], x["default"]) for x in decl if x["switch"]})
    fires = c["uncovered_idle_ms_per_step"] >= MIN_IDLE_MS and (c["uncovered_share"] or 0) >= MIN_IDLE_SHARE
    return {**c, "fires": fires, "setting": setting, "gate": env["gate"], "settings_file": env["file"],
            "pdl_switches": [{"switch": s, "default": d, "in_setting": env["env"].get(s, "not set")} for s, d in switches],
            "pdl_kernels_declared": len(decl), "pdl_kernels_on": sorted(on)}


def evidence_text(st: dict, c: dict, where: str, model: str) -> str:
    top = "; ".join(f"{e['prev'][:48]} -> {e['next'][:48]}: {e['idle_ms_per_step']} ms/step over "
                    f"{e['idle_per_step']} gaps (mean {e['mean_idle_us']} us)" for e in c["top_uncovered"][:6])
    sw = ", ".join(f"{s['switch']} (default {s['default']}, setting: {s['in_setting']})" for s in c["pdl_switches"])
    return (f"{model}, {where}: {st['launches_per_step']} kernel launches per step; span {st['span_ms_per_step']} ms per "
            f"step, GPU idle between consecutive kernels {st['idle_ms_per_step']} ms per step over "
            f"{st['idle_intervals_per_step']} gaps ({100 * (st['idle_share'] or 0):.1f}% of the step). Programmatic "
            f"launch from {c['pdl_from']}: {c['covered_edges_per_step']} edges per step covered, "
            f"{c['uncovered_edges_per_step']} not; uncovered idle {c['uncovered_idle_ms_per_step']} ms per step "
            f"({100 * (c['uncovered_share'] or 0):.1f}%, {c['uncovered_s_per_hour']} s per hour of this phase). "
            f"PDL switches: {sw or 'none declared'}. Largest uncovered edges: {top}.")


def profile_structures(model: str, homes: list[Path]) -> list[dict]:
    """Every step structure recorded for `model`: a window's ranks in runs/profile-*/profile/<job>/<shape>.json
    (profile_phase.split adds it), and step_structure.json files made from a trace export (this module's CLI)."""
    out = []
    for h in homes:
        for f in sorted(Path(h).glob("runs/profile-*/profile/*/*.json")):
            job = f.parent.parent.parent / "jobs" / f"{f.parent.name}.json"
            try:
                spec = json.loads(job.read_text())
            except (OSError, ValueError):
                continue
            if (spec.get("spec") or {}).get("model") != model:
                continue
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if f.name == "step_structure.json" and rec.get("launches_per_step"):
                out.append({"file": str(f), "setting": spec.get("setting"), "structure": rec,
                            "where": f"profile {f.parent.name} ({rec.get('what', 'decode')})"})
                continue
            for w in rec.get("windows") or []:
                for r in ((w.get("recorded") or {}).get("ranks") or [])[:1]:
                    if (r.get("step_structure") or {}).get("launches_per_step"):
                        out.append({"file": str(f), "setting": spec.get("setting"), "structure": r["step_structure"],
                                    "where": f"profile {f.parent.name} {f.stem} ({w.get('what')})"})
    return out


def propose(model: str, record, read, root: Path, homes: list[Path]) -> list[dict]:
    """The step lane's lever when a profile of `model` shows uncovered edges with measurable idle (once per lever and
    profile; the largest uncovered idle is its evidence)."""
    best = None
    for p in profile_structures(model, homes):
        c = check(p["structure"], model, p["setting"], root)
        if c["fires"] and (best is None or c["uncovered_idle_ms_per_step"] > best[1]["uncovered_idle_ms_per_step"]):
            best = (p, c)
    if not best:
        return []
    p, c = best
    have = {r.get("lever"): r for r in read("levers") if r.get("kind") == "lever_proposed"}
    if LEVER in have and (have[LEVER].get("structure_file") == p["file"]):
        return []
    ev = evidence_text(p["structure"], c, p["where"], model)
    rec = {"kind": "lever_proposed" if LEVER not in have else "lever_diagnosed", "lever": LEVER, "lane": "step",
           "phase": "decode", "regime": None, "est_gain_pct": round(100 * (c["uncovered_share"] or 0), 1),
           "evidence": ev, "rule": f"uncovered idle at least {MIN_IDLE_MS} ms and {MIN_IDLE_SHARE:.0%} of the step",
           "targets": {"idle_ms_per_step": "down", "config:pdl": ""}, "status": "proposed",
           "source": f"step_structure:{p['file']}", "structure_file": p["file"],
           "step_structure": {k: v for k, v in c.items() if k != "top_uncovered"}}
    if LEVER in have:
        rec.pop("status")
    record("levers", rec)
    return [{"lever": LEVER, "uncovered_idle_ms_per_step": c["uncovered_idle_ms_per_step"],
             "s_per_hour": c["uncovered_s_per_hour"], "file": p["file"]}]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("nsys")
    n.add_argument("report")
    n.add_argument("--steps", type=float, required=True)
    n.add_argument("--device", type=int, default=0)
    n.add_argument("--what", default="decode")
    n.add_argument("--out")
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if a.cmd == "nsys":
        st = {**from_nsys(a.report, a.steps, a.device), "what": a.what}
        text = json.dumps(st, indent=1)
        if a.out:
            Path(a.out).write_text(text)
        print(json.dumps({k: v for k, v in st.items() if k != "edges"}, indent=1))
    else:
        from arc import invent_replay as ir
        for p in profile_structures(a.model, ir.homes()):
            ck = check(p["structure"], a.model, p["setting"], root)
            print(json.dumps({"file": p["file"], "where": p["where"], **{k: v for k, v in ck.items()
                                                                       if k != "top_uncovered"}}, indent=1))
            print(evidence_text(p["structure"], ck, p["where"], a.model))


if __name__ == "__main__":
    main()


# ---- T5: the step against the hardware (the lead, 2026-12-04: not a gap to the reference) ---------------------------
def layers_of(model: str) -> int | None:
    """The model's decoder layers, from its config in the local hub cache."""
    hub = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + model.replace("/", "--")) / "snapshots"
    for cfg in sorted(hub.glob("*/config.json")) if hub.is_dir() else []:
        try:
            c = json.loads(cfg.read_text())
        except (OSError, ValueError):
            continue
        t = c.get("text_config") if isinstance(c.get("text_config"), dict) else c
        if t.get("num_hidden_layers"):
            return int(t["num_hidden_layers"])
    return None


def hardware_text(st: dict, c: dict, where: str, model: str, layers: int | None = None) -> str:
    """A T5 trigger: the step's distance to the hardware's bounds, each with its number: GPU idle per step against 0,
    launches per step against the fused minimum (one persistent kernel per step), PDL coverage against the whole
    chain. No reference in it."""
    edges = (c["covered_edges_per_step"] or 0) + (c["uncovered_edges_per_step"] or 0)
    top = "; ".join(f"{e['prev'][:48]} -> {e['next'][:48]}: {e['idle_ms_per_step']} ms/step over "
                    f"{e['idle_per_step']} gaps (mean {e['mean_idle_us']} us)" for e in c["top_uncovered"][:6])
    sw = ", ".join(f"{s['switch']} (default {s['default']}, setting: {s['in_setting']})" for s in c["pdl_switches"])
    per_layer = f" ({st['launches_per_step'] / layers:.1f} per layer over {layers} layers)" if layers else ""
    return (f"T5, the step against the hardware, computed. {model}, {where}. Three distances, each against the GPU's "
            f"bound, with no reference in them: (1) GPU idle between consecutive kernels {st['idle_ms_per_step']} ms per "
            f"step over {st['idle_intervals_per_step']} gaps, against 0: {100 * (st['idle_share'] or 0):.1f}% of the "
            f"{st['span_ms_per_step']} ms step, {round(3600 * (st['idle_ms_per_step'] or 0) / (st['span_ms_per_step'] or 1), 1)} "
            f"s per hour of this phase; (2) {st['launches_per_step']} kernel launches per step{per_layer}, against the "
            f"fused minimum of 1 (one persistent kernel per step); (3) programmatic dependent launch on "
            f"{c['covered_edges_per_step']} of {round(edges, 1)} kernel-to-kernel edges per step, against all of them "
            f"(coverage from {c['pdl_from']}); the uncovered edges hold {c['uncovered_idle_ms_per_step']} ms of the idle "
            f"per step. PDL switches the engine declares: {sw or 'none'}. Largest idle edges: {top}. The idle at an edge "
            f"is a lower bound of what launch overlap removes: a kernel's prologue (weight and descriptor loads) is "
            f"inside its own duration.")


COMM_T5_MS = 0.5  # per step: exposed transfer + waiting for the slowest rank, at least this much ...
COMM_T5_SHARE = 0.03  # ... and this share of the step, for the comm T5 trigger


def comm_structures(model: str, homes: list[Path]) -> list[dict]:
    """Every profile window of `model` with its comm accounting (arc/comm_accounting.py, recorded by the profile phase's
    analysis for every multi-GPU window): per step, skew and exposed transfer against the step's span on rank 0."""
    out = []
    for h in homes:
        for f in sorted(Path(h).glob("runs/profile-*/profile/*/*.json")):
            job = f.parent.parent.parent / "jobs" / f"{f.parent.name}.json"
            try:
                spec = json.loads(job.read_text())
                rec = json.loads(f.read_text()) if (spec.get("spec") or {}).get("model") == model else {}
            except (OSError, ValueError):
                continue
            for w in rec.get("windows") or []:
                got = w.get("recorded") or {}
                acc = (got.get("comm_split") or {}).get("accounting") or {}
                ps = acc.get("per_step") or {}
                ranks = [r for r in got.get("ranks") or [] if r.get("span_ms")]
                if not ps or not ranks:
                    continue
                out.append({"file": str(f), "setting": spec.get("setting"), "where": f"profile {f.parent.name} {f.stem} "
                            f"({w.get('what')})", "per_step": ps, "span_ms": float(ranks[0]["span_ms"]),
                            "by_kind": acc.get("by_kind") or {}, "world": acc.get("world")})
    return out


def comm_t5_triggers(model: str, homes: list[Path]) -> list[dict]:
    """T5 on collectives: a profiled step whose exposed transfer plus waiting for the slowest rank is at least
    COMM_T5_MS and COMM_T5_SHARE of the step (the owner, 2026-12-04: exposed comm must reach the invention path too)."""
    out = []
    for c in comm_structures(model, homes):
        ps = c["per_step"]
        lost = float(ps.get("exposed_transfer_ms") or 0) + float(ps.get("skew_ms") or 0)
        share = lost / c["span_ms"] if c["span_ms"] else 0.0
        if lost < COMM_T5_MS or share < COMM_T5_SHARE:
            continue
        top = max(c["by_kind"].items(), key=lambda kv: kv[1].get("exposed_transfer_ms", 0) + kv[1].get("skew_ms", 0),
                  default=(None, {}))
        out.append({"type": "T5", "text": (
            f"{model} on {c['world']} GPUs, {c['where']}, setting {c['setting']}: {lost:.2f} ms of each {c['span_ms']:.2f} ms "
            f"step ({100 * share:.1f}%) is collective time the step waits for: {float(ps.get('skew_ms') or 0):.2f} ms "
            f"waiting for the slowest rank and {float(ps.get('exposed_transfer_ms') or 0):.2f} ms of transfer no compute "
            f"hides; the largest is {top[0]}"),
            "numbers": {"file": c["file"], "comm_exposed_ms_per_step": round(lost, 4), "share": round(share, 4),
                        "skew_ms": ps.get("skew_ms"), "exposed_transfer_ms": ps.get("exposed_transfer_ms"),
                        "span_ms": c["span_ms"], "by_kind": c["by_kind"]},
            "signatures": [{"sig": f"{model}|profile|{Path(c['file']).parent.name}|{Path(c['file']).stem}|comm|exposed",
                            "value": round(lost, 4)}],
            "explained_by": [], "loads": {}, "profile": c["file"]})
    return out


def t5_triggers(model: str, root: Path, homes: list[Path]) -> list[dict]:
    """The T5 trigger of each profile of `model` whose uncovered idle is measurable (check()'s rule), and of each whose
    exposed collective time is (comm_t5_triggers)."""
    out = comm_t5_triggers(model, homes)
    layers = layers_of(model)
    for p in profile_structures(model, homes):
        c = check(p["structure"], model, p["setting"], root)
        if not c["fires"]:
            continue
        out.append({"type": "T5", "text": hardware_text(p["structure"], c, p["where"] + f", setting {p['setting']}",
                                                       model, layers),
                    "numbers": {"structure_file": p["file"], **{k: v for k, v in c.items() if k != "top_uncovered"},
                                "launches_per_step": p["structure"].get("launches_per_step"),
                                "idle_ms_per_step": p["structure"].get("idle_ms_per_step"), "layers": layers},
                    "signatures": [{"sig": f"{model}|profile|{Path(p['file']).parent.name}|step_structure|uncovered",
                                    "value": c["uncovered_idle_ms_per_step"]}],
                    "explained_by": [], "loads": {}, "profile": p["file"]})
    return out
