"""The profile phase (docs/profile_phase.md): what each measured situation's time went to, against its calculated limit.

Pure code: no GPU, no Modal, no model name. It holds the scenario list, the readers of recordings, the split of a step
by kernel group, the comparison with the v0.5 limits (arc.accounting.floors) and the ranking by milliseconds lost.

A recording (one GPU, one window) is a dict:
  kernels      [[start_ns, duration_ns, name index, stream], ...]  in start order
  names        the kernel names
  host_calls   {CUDA API call: [times, nanoseconds]}
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import sqlite3
from pathlib import Path

GROUPS_FILE = Path(__file__).parent / "profile_groups.json"
OTHER = "other"
COVERAGE = 0.98  # the share of kernel time that must fall in a named group
AGREE = 0.10     # how far two ranks' step time may differ before the record says so
FIXTURE_TOLERANCE = 0.10  # reproducing a fixture: 10% per row ...
SMALL_MS, SMALL_TOLERANCE_MS = 0.1, 0.02  # ... or 0.02 ms for rows below 0.1 ms

SHORT_TOKENS, LONG_TOKENS = 512, 100_000


# --------------------------------------------------------------------------------------------- the situations


def scenarios(context: int, max_batch: int, dtypes: list[str] | None = None, long_tokens: int | None = None,
              loads: list[int] | None = None) -> list[dict]:
    """The situations to profile for one model and engine: id, kind, batch and prompt length.

    `context`: the engine's context length; `max_batch`: how many requests it runs at once; `dtypes`: the number formats
    the user named (None: the model's own, once); `long_tokens`: the long prompt, default 100,000 or 90% of the context;
    `loads`: more decode batches to measure (the workload's loads, e.g. 16), each as D3-<n> with short prompts."""
    if context < SHORT_TOKENS * 2:
        raise ValueError(f"a context of {context} tokens is too short to profile: it needs {SHORT_TOKENS * 2}")
    long = int(long_tokens or min(LONG_TOKENS, 0.9 * context))
    if long > context:
        raise ValueError(f"a long prompt of {long} tokens does not fit in a context of {context}")
    short, out = SHORT_TOKENS, []

    def add(id_, kind, batch, prompt, **more):
        out.append({"id": id_, "kind": kind, "batch": batch, "prompt_tokens": prompt, **more})

    add("D1", "decode", 1, short)
    add("D2", "decode", 1, long)
    add("D3", "decode", max_batch, short)
    for n in sorted({int(x) for x in loads or []} - {1, max_batch}):
        if not 1 < n < max_batch:
            raise ValueError(f"a load of {n} is not between 1 and the max batch {max_batch}")
        add(f"D3-{n}", "decode", n, short)
    add("D4", "decode", max_batch, long)
    add("P1", "prefill", 1, short)
    add("P2", "prefill", 1, long, windows=3)
    add("P3", "prefill", min(4, max_batch), long)
    add("M1", "mixed", min(4, max_batch), long, note="replies while one long prompt is read")
    add("Q1", "queue", 2 * max_batch, short)
    for dtype in (dtypes or [None]):
        add("T1" if dtype is None else f"T1-{dtype}", "decode", 1, short, dtype=dtype or "the model's own")
    return out


# -------------------------------------------------------------------------------------------- reading recordings


def read_recording(path: str | Path) -> dict:
    """Our own recorder's file (gzip or plain JSON)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def read_nsys(path: str | Path, device: int | None = None) -> list[dict]:
    """One recording per GPU from an nsys report exported to SQLite (`nsys export --type sqlite`).

    Reads kernel and API rows only. A report without kernel rows (nsys saw no CUDA work) is an empty list."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return []
    strings = dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
    rows = db.execute("SELECT start, end, deviceId, streamId, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                      "ORDER BY start").fetchall()
    host: dict[str, list[int]] = {}
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        for start, end, name in db.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            entry = host.setdefault(strings.get(name, str(name)), [0, 0])
            entry[0] += 1
            entry[1] += end - start
    out: dict[int, dict] = {}
    for start, end, dev, stream, name in rows:
        if device is not None and dev != device:
            continue
        rec = out.setdefault(dev, {"device": dev, "kernels": [], "names": [], "host_calls": host, "_index": {}})
        text = strings.get(name, str(name))
        i = rec["_index"].setdefault(text, len(rec["names"]))
        if i == len(rec["names"]):
            rec["names"].append(text)
        rec["kernels"].append([start, end - start, i, stream])
    for rec in out.values():
        rec.pop("_index")
    return [out[d] for d in sorted(out)]


# ------------------------------------------------------------------------------------------------- splitting a step


def load_groups(path: str | Path = GROUPS_FILE) -> list[dict]:
    groups = json.loads(Path(path).read_text())["groups"]
    for g in groups:
        re.compile(g["pattern"])  # a broken pattern is an error now, not a kernel in the wrong group later
    if len({g["name"] for g in groups}) != len(groups):
        raise ValueError("two kernel groups have the same name")
    return groups


def group_of(name: str, groups: list[dict]) -> str:
    for g in groups:
        if re.search(g["pattern"], name):
            return g["name"]
    return OTHER


def _busy_and_gaps(kernels: list) -> tuple[int, list[int]]:
    """Time with at least one kernel running (kernels on different streams overlap), and the gaps between, in ns."""
    busy, end, gaps = 0, None, []
    for start, dur, *_ in kernels:
        stop = start + dur
        if end is None or start > end:
            if end is not None:
                gaps.append(start - end)
            busy += dur
            end = stop
        elif stop > end:
            busy += stop - end
            end = stop
    return busy, gaps


def steps_of(recording: dict) -> float | None:
    """Decode steps in a recording: CUDA graph launches, one per step. None if the recorder saw none (then the caller must
    pass the engine's own count)."""
    launches = recording.get("host_calls", {}).get("cudaGraphLaunch")
    return float(launches[0]) if launches else None


def split(recording: dict, steps: float, groups: list[dict] | None = None, trim_before_ns: int | None = None) -> dict:
    """One GPU's recording as milliseconds per step: by group, busy, gaps between kernels, span, kernels per step.
    `trim_before_ns`: kernels that start before it belong to the window's settle steps and are left out."""
    groups = groups or load_groups()
    kernels = [k for k in recording["kernels"] if k[1] >= 0 and (trim_before_ns is None or k[0] >= trim_before_ns)]
    if not kernels or steps <= 0:
        return {"kernels": 0, "steps": steps}
    names = recording["names"]
    ms: dict[str, float] = {}
    calls: dict[str, float] = {}
    unnamed: dict[str, float] = {}
    by_name: dict[str, list] = {}
    total = 0
    for _, dur, index, *_ in kernels:
        n = by_name.setdefault(names[index], [0, 0])
        n[0] += dur
        n[1] += 1
        group = group_of(names[index], groups)
        ms[group] = ms.get(group, 0) + dur
        calls[group] = calls.get(group, 0) + 1
        total += dur
        if group == OTHER:
            unnamed[names[index]] = unnamed.get(names[index], 0) + dur
    busy, gaps = _busy_and_gaps(kernels)
    span = max(s + d for s, d, *_ in kernels) - kernels[0][0]
    per = lambda ns: ns / 1e6 / steps  # noqa: E731
    fam = {g["name"]: g["limit"] for g in groups}
    return {
        "steps": steps, "kernels": len(kernels), "kernels_per_step": len(kernels) / steps,
        "ms_per_step": {k: per(v) for k, v in sorted(ms.items(), key=lambda x: -x[1])},
        # each group's kind of work, fixed when the record is made: a later rename in the groups file can't move it
        "family_of": {k: fam.get(k, "none") for k in ms},
        "calls_per_step": {k: v / steps for k, v in calls.items()},
        "kernel_sum_ms": per(total), "busy_ms": per(busy), "gap_ms": per(sum(gaps)), "span_ms": per(span),
        "largest_gaps_ms": [round(g / 1e6, 3) for g in sorted(gaps, reverse=True)[:5]],
        "streams": len({k[3] for k in kernels}),
        "host_calls_per_step": {k: [v[0] / steps, v[1] / 1e6 / steps] for k, v in recording.get("host_calls", {}).items()},
        "coverage": 1 - unnamed_share(unnamed, total),
        "other_names": sorted(((n, per(v)) for n, v in unnamed.items()), key=lambda x: -x[1])[:10],
        # every kernel name's own time and launches per step (top NAMES_KEPT by time, the rest summed under REST), so
        # per-kernel measurements (ncu's bytes and tensor instructions, sites) join by name: groups are labels only
        "names_ms_per_step": _top_names(by_name, per, steps),
        # per step: launches, the GPU idle between consecutive kernels and at which edge (arc/step_structure.py)
        "step_structure": _step_structure(names, kernels, steps),
    }


def _step_structure(names: list, kernels: list, steps: float) -> dict:
    try:  # inside the profile job's image the module sits beside this one; in the repository it is arc.step_structure
        try:
            import step_structure as ss  # type: ignore[import-not-found]
        except ImportError:
            from arc import step_structure as ss
        return ss.structure({"names": names, "kernels": kernels}, steps)
    except Exception as e:  # noqa: BLE001 - the split stands without it
        return {"error": f"{type(e).__name__}: {e}"[:200]}


NAMES_KEPT = 200
REST = "(rest)"


def _top_names(by_name: dict, per, steps: float) -> dict:
    ranked = sorted(by_name.items(), key=lambda x: -x[1][0])
    out = {n: {"ms": per(v[0]), "launches": v[1] / steps} for n, v in ranked[:NAMES_KEPT]}
    rest = ranked[NAMES_KEPT:]
    if rest:
        out[REST] = {"ms": per(sum(v[0] for _, v in rest)), "launches": sum(v[1] for _, v in rest) / steps,
                     "names": len(rest)}
    return out


def unnamed_share(unnamed: dict, total: float) -> float:
    return sum(unnamed.values()) / total if total else 0.0


def compare_ranks(splits: list[dict]) -> list[str]:
    """What the ranks disagree about by more than AGREE, in their step's kernel time (empty: they agree)."""
    out = []
    ref = [s for s in splits if s.get("kernels")]
    if len(ref) < len(splits):
        out.append(f"{len(splits) - len(ref)} of {len(splits)} ranks recorded no kernels")
    for key in ("kernel_sum_ms", "busy_ms"):
        values = [s[key] for s in ref]
        if len(values) > 1 and min(values) > 0 and (max(values) - min(values)) / min(values) > AGREE:
            out.append(f"{key} differs by {100 * (max(values) - min(values)) / min(values):.0f}% between ranks")
    return out


def coverage_failures(s: dict) -> list[str]:
    if not s.get("kernels"):
        return ["no kernels recorded"]
    if s["coverage"] < COVERAGE:
        names = ", ".join(f"{n[:60]} ({ms:.3f} ms)" for n, ms in s["other_names"][:5])
        return [f"{100 * (1 - s['coverage']):.1f}% of kernel time is in kernels no group names: {names}"]
    return []


# ----------------------------------------------------------------------------- against the limit, and the ranking


def roofline_row(path: str | Path, split: dict, phase: str, size: int) -> dict | None:
    """The row of v0.5's roofline file (schema arc.roofline/1) for this layout, phase and size (users for decode, prompt
    tokens for prefill), with the file's sha256; None when the file has no such row."""
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != "arc.roofline/1":
        raise ValueError(f"{path}: schema {data.get('schema')!r}, not arc.roofline/1")
    keys = ("attn_dp", "cp", "tp", "chunk")
    for row in data["rows"]:
        same = all(int(row["split"].get(k) or 1) == int(split.get(k) or 1) for k in keys)
        if same and row["phase"] == phase and (row.get("users") if phase == "decode" else row.get("tokens")) == size:
            return {**row, "file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "schema": data["schema"]}
    return None


# The context each decode row of v0.5's file is calculated at (the file does not say it; the v0.5 agent did, 2026-12-03).
CONTEXT_OF = {"decode_short": 1000, "decode": 100_000}


def parallelism_row(path: str | Path, split: dict, phase: str, size: int, prompt_tokens: int | None = None) -> dict | None:
    """The row of v0.5's parallelism file (schema arc.parallelism/1, its first analysis) for this layout, phase and size,
    shaped like a roofline row: {id, bounds_ms {memory, compute, network: {value, label}}, file, sha256}. Our layout
    {attn_dp, cp, tp, ep} is the file's {dp, sp, tp, ep}, and with cp above 1 its "CP" rows (decode copied). Decode uses the file's "decode_short" for prompts up to
    SHORT_TOKENS and "decode" for longer ones. None when the file has no such row or size."""
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != "arc.parallelism/1":
        raise ValueError(f"{path}: schema {data.get('schema')!r}, not arc.parallelism/1")
    want = {"dp": int(split.get("attn_dp") or 1), "sp": int(split.get("cp") or 1), "tp": int(split.get("tp") or 1),
            "ep": int(split.get("ep") or 1)}
    key = phase
    if phase == "decode":
        key = "decode_short" if (prompt_tokens or 0) <= SHORT_TOKENS else "decode"
    for analysis in data.get("analyses") or []:
        for row in analysis.get("rows") or []:
            got = {k: int(row["split"].get(k) or 1) for k in want}
            # Resin's context parallelism reads prompts split over the GPUs and copies decode to each of them: the file's
            # "CP" rows (cp_copy), not its "SP" rows
            copy = bool(row["split"].get("cp_copy"))
            if got != want or copy != (want["sp"] > 1) or row["split"].get("deep_ep") or row["split"].get("pp", 1) != 1:
                continue
            cell = (row.get(key) or {}).get(str(size))
            if not cell:
                return None
            labels = {q: (analysis.get("hardware") or {}).get(h, {}).get("label") for q, h in
                      (("memory", "hbm_read_tbs"), ("compute", "fp8_tflops"), ("network", "link_in_gbs"))}
            return {"id": f"{row['id']}/{key}/{size}", "context_tokens": CONTEXT_OF.get(key),
                    "context_source": "the v0.5 agent's words, 2026-12-03 (through the lead)", "bounds_ms": {q: {"value": v, "formula": f"v0.5 {q} bound",
                                                                          "inputs_label": labels.get(q)}
                                                                      for q, v in cell["bounds_ms"].items()},
                    "projected_ms": cell.get("projected_ms"), "file": str(path),
                    "sha256": hashlib.sha256(raw).hexdigest(), "schema": data["schema"]}
    return None


def limits_row(path: str | Path, split: dict, phase: str, size: int, prompt_tokens: int | None = None) -> dict | None:
    """The bound row from whichever v0.5 file `path` is (arc.parallelism/1, else arc.roofline/1)."""
    schema = json.loads(Path(path).read_bytes()).get("schema")
    if schema == "arc.parallelism/1":
        return parallelism_row(path, split, phase, size, prompt_tokens)
    return roofline_row(path, split, phase, size)


def compare_with_limit(ms_per_step: dict[str, float], row: dict | None, groups: list[dict] | None = None,
                       extra: dict[str, float] | None = None, family_of: dict[str, str] | None = None) -> list[dict]:
    """Measured milliseconds per step against v0.5's bounds, by family: memory (the groups that read weights, experts
    and KV), network (messages between GPUs), none (work the roofline counts as zero), and `extra` rows that are also
    zero-bound (gaps between kernels, CPU time). Lost is measured minus bound, never below 0. Without a roofline row
    every limit is "not calculated"."""
    groups = groups or load_groups()
    family = {g["name"]: g["limit"] for g in groups}
    family.update(family_of or {})  # the record's own mapping wins
    unknown = sorted(g for g in ms_per_step if g not in family and g != OTHER)
    if unknown:  # never a silent "none": a group the file and the record don't know is an error
        raise ValueError(f"kernel groups with no kind of work: {unknown}; regroup the record (resplit)")
    rows: dict[str, dict] = {}
    for group, ms in list(ms_per_step.items()) + list((extra or {}).items()):
        fam = family.get(group, "none")  # OTHER (unnamed kernels) and the extra rows (gaps, CPU) are zero-bound
        r = rows.setdefault(fam, {"limit_row": fam, "groups": [], "measured_ms": 0.0})
        r["groups"].append(group)
        r["measured_ms"] += ms
    bounds = (row or {}).get("bounds_ms") or {}
    out = []
    for fam, r in rows.items():
        if row is None:
            limit = None
        elif fam == "none":
            limit = 0.0
        else:
            limit = (bounds.get(fam) or {}).get("value")
        r["limit_ms"] = None if limit is None else float(limit)
        r["lost_ms"] = None if limit is None else max(0.0, r["measured_ms"] - float(limit))
        r["limit"] = "not calculated" if limit is None else "calculated"
        r["basis"] = (f"{row['file']} row {row['id']} (sha256 {row['sha256'][:12]}): "
                      + ((bounds.get(fam) or {}).get("formula") or "the roofline counts this work as zero")) if row else             "no roofline row for this layout, phase and size"
        out.append(r)
    return out


def ranking(rows: list[dict]) -> dict:
    """The rows with a limit, by lost milliseconds; and the names of rows that have none."""
    known = sorted((r for r in rows if r["lost_ms"] is not None), key=lambda r: -r["lost_ms"])
    return {"ranked": [{"limit_row": r["limit_row"], "measured_ms": round(r["measured_ms"], 4),
                        "limit_ms": round(r["limit_ms"], 4), "lost_ms": round(r["lost_ms"], 4)} for r in known],
            "not_calculated": [{"limit_row": r["limit_row"], "measured_ms": round(r["measured_ms"], 4)}
                               for r in rows if r["lost_ms"] is None]}


# ------------------------------------------------------------------------------------------- reproducing a fixture


def fixture_failures(table: dict[str, float], reference: dict[str, float]) -> list[str]:
    """Rows of `reference` (ms per step) that `table` does not reproduce: within FIXTURE_TOLERANCE, or within
    SMALL_TOLERANCE_MS for rows below SMALL_MS."""
    out = []
    for row, ref in reference.items():
        if row not in table:
            out.append(f"{row}: missing")
            continue
        got = table[row]
        ok = abs(got - ref) <= SMALL_TOLERANCE_MS if ref < SMALL_MS else abs(got - ref) <= FIXTURE_TOLERANCE * ref
        if not ok:
            out.append(f"{row}: {got:.3f} ms, reference {ref:.3f} ms ({100 * (got - ref) / ref:+.1f}%)")
    return out


# ------------------------------------------------------------------------- what the owner asked for, and the job plan

# The owner's words (docs/researcher_spec.md, v1): each is a test of the scenario list, so a list that lost one is refused.
OWNER_SITUATIONS = {
    "max batch size": lambda s: any(x["kind"] == "decode" and x["batch"] > 1 for x in s),
    "single user performance": lambda s: any(x["kind"] == "decode" and x["batch"] == 1 for x in s),
    "short context": lambda s: any(x["kind"] == "decode" and x["prompt_tokens"] <= SHORT_TOKENS for x in s)
    and any(x["kind"] == "prefill" and x["prompt_tokens"] <= SHORT_TOKENS for x in s),
    "long context": lambda s: any(x["kind"] == "decode" and x["prompt_tokens"] > SHORT_TOKENS for x in s)
    and any(x["kind"] == "prefill" and x["prompt_tokens"] > SHORT_TOKENS for x in s),
    "the dtype the user named, or the model's own": lambda s: any(x["id"].startswith("T1") for x in s),
    "prefill and decode on their own": lambda s: {"decode", "prefill"} <= {x["kind"] for x in s},
    "scheduling": lambda s: any(x["kind"] == "mixed" for x in s) and any(x["kind"] == "queue" for x in s),
}

# The profilers the owner named, and the parts of a run that must each get a number or a written reason.
PROFILERS = ("nsys", "ncu", "torch profiler", "our recorder", "engine counters")
SECTIONS = ("gpu_kernels", "gpu_gaps", "cpu", "cpu_gpu_sync", "collectives", "scheduling_and_queueing", "memory")
MAX_JOB_MINUTES = 30

# Which scenarios go in which job, and which extra tools run there (the recorder and the engine counters always run).
JOB_PLAN = (
    ("A", ("D1", "D2", "D3", "D4"), ("nsys",)),
    ("B", ("P1", "P2", "P3"), ("torch profiler",)),
    ("C", ("M1", "Q1", "T1"), ()),
    ("D", ("D1",), ("ncu",)),
)


class PlanError(ValueError):
    """The plan leaves out something the owner asked for; no GPU job may start."""


def check_plan(scens: list[dict], plan=JOB_PLAN) -> None:
    """Raise PlanError if an owner's situation or profiler is missing, if a scenario is in no job, or a job has none."""
    missing = [name for name, test in OWNER_SITUATIONS.items() if not test(scens)]
    if missing:
        raise PlanError("the scenario list leaves out: " + "; ".join(missing))
    ids = [s["id"] for s in scens]
    planned = {i for _, scenario_ids, _ in plan for i in scenario_ids}
    # a scenario per data type (T1-fp8) runs where T1 runs
    left = [i for i in ids if i not in planned and i.split("-")[0] not in planned]
    if left:
        raise PlanError("scenarios in no job: " + ", ".join(left))
    unknown = sorted(planned - set(ids) - {i.split("-")[0] for i in ids})
    if unknown:
        raise PlanError("jobs name scenarios that do not exist: " + ", ".join(unknown))
    tools = {t for _, _, extra in plan for t in extra} | {"our recorder", "engine counters"}
    absent = [p for p in PROFILERS if p not in tools]
    if absent:
        raise PlanError("no job uses: " + ", ".join(absent))


def missing_sections(record: dict) -> list[str]:
    """Sections of a saved record with neither a measured number nor a written reason."""
    split_ = record.get("split") or {}
    return [s for s in SECTIONS if not (s in split_ and (split_[s].get("ms") is not None or split_[s].get("not_measured")))]


# ------------------------------------------------------------------------------------- a saved record, against v0.5


def window_limits(rec: dict, limits_file: str | Path | None, split: dict) -> list[dict]:
    """Each window's slowest GPU against v0.5's bound row for this layout, phase, size and prompt length."""
    s = rec["scenario"]
    phase = "prefill" if s["kind"] == "prefill" else "decode"
    size = s["batch"] if phase == "decode" else s["prompt_tokens"]
    row, why = None, "no file of v0.5 bounds was given"
    if limits_file is not None:
        limits_file = Path(limits_file)
        if limits_file.exists():
            row = limits_row(limits_file, split, phase, size, s["prompt_tokens"])
            why = f"{limits_file} has no row for {split}, {phase}, size {size}, prompt {s['prompt_tokens']}"
        else:
            why = f"{limits_file} does not exist"
    out = []
    for w in rec.get("windows") or []:
        ranks = [r for r in ((w or {}).get("recorded") or {}).get("ranks") or [] if r.get("kernels")]
        if not ranks:
            out.append({"k": (w or {}).get("k"), "not_measured": "no GPU recorded kernels in this window"})
            continue
        slow = max(ranks, key=lambda r: r["busy_ms"])
        rows = compare_with_limit(slow["ms_per_step"], row, extra={"gaps between kernels": slow["gap_ms"]},
                                  family_of=slow.get("family_of"))
        out.append({"k": w.get("k"), "rank": slow["rank"], "rows": rows, "ranking": ranking(rows),
                    "limits_row": row and row["id"], "limits_file": row and row["file"], "limits_sha256": row and row["sha256"],
                    "bound_at_context_tokens": row and row.get("context_tokens"),
                    "measured_at_prompt_tokens": s["prompt_tokens"],
                    "why_no_limit": None if row else why})
    return out


def resplit(folder: str | Path, recordings: str | Path, groups: list[dict] | None = None) -> list[str]:
    """Split every window of the saved records in `folder` again from the raw recordings in `recordings` (the files the
    recorders wrote, prof_<k>_rank<r>.json.gz), with the current kernel groups. Used when the groups file learns a kernel
    name: the measurements are the same files, only their grouping changes. Returns the records rewritten."""
    groups = groups or load_groups()
    recordings, done = Path(recordings), []
    for path in sorted(Path(folder).glob("*.json")):
        rec = json.loads(path.read_text())
        if "scenario" not in rec:
            continue
        for w in rec.get("windows") or []:
            ranks = ((w or {}).get("recorded") or {}).get("ranks") or []
            steps = float((w or {}).get("steps") or 0)
            for i, r in enumerate(ranks):
                raw = recordings / f"prof_{w['k']}_rank{r['rank']}.json.gz"
                if not raw.exists() or not steps:
                    continue
                sp = split(read_recording(raw), steps, groups, (w or {}).get("trim_before_ns"))
                ranks[i] = {**r, **sp, "coverage_failures": coverage_failures(sp)}
            if ranks:
                w["recorded"]["rank_disagreement"] = compare_ranks([x for x in ranks if x.get("kernels")])
        path.write_text(json.dumps(rec, indent=1, default=str))
        done.append(path.name)
    return done


def relimit(folder: str | Path, limits_file: str | Path) -> list[str]:
    """Compare every saved scenario record in `folder` with v0.5's file again (the job's own records: job_result.json
    names the layout). Returns the records rewritten. Measurements are untouched; only the "limits" field changes."""
    folder = Path(folder)
    job = json.loads((folder / "job_result.json").read_text())
    dep = job.get("deployment") or {}
    split = {"attn_dp": dep.get("attn_dp"), "cp": dep.get("cp"), "tp": dep.get("attn_tp"), "ep": dep.get("ep"),
             "chunk": (dep.get("settings") or {}).get("chunk")}
    done = []
    for path in sorted(folder.glob("*.json")):
        if path.name in ("job_result.json", "tool_outputs.json"):
            continue
        rec = json.loads(path.read_text())
        if "scenario" not in rec:
            continue
        rec["limits"] = window_limits(rec, limits_file, split)
        path.write_text(json.dumps(rec, indent=1, default=str))
        done.append(path.name)
    return done


if __name__ == "__main__":  # python -m arc.profile_phase relimit <record folder> <v0.5 file>
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "relimit":
        print("\n".join(relimit(sys.argv[2], sys.argv[3])))
    elif len(sys.argv) == 4 and sys.argv[1] == "resplit":
        print("\n".join(resplit(sys.argv[2], sys.argv[3])))
    else:
        raise SystemExit("usage: python -m arc.profile_phase relimit <record folder> <v0.5 parallelism or roofline file>\n"
                         "       python -m arc.profile_phase resplit <record folder> <folder of raw recordings>")


# ---- ncu: per-kernel bytes and FLOPs --------------------------------------------------------------------------------
# Measured by the probe (infra/launcher/ncu_probe_app.py, run 2, 1x H200, 120 GB held): time and DRAM bytes take ONE
# pass, so ncu backs nothing up for replay; tensor ops and FFMA take 3 passes and back up everything the kernel can reach
# (128.9 GB), which failed inside the engine (D-ncu-2). So the default is the one-pass set; tensor ops are a second,
# opt-in set ("ncu-tensor").
# Run 3 (1x H200, 120 GB held): time, DRAM bytes and the tensor-pipe instruction counts together still take one pass.
NCU_METRICS = ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
               "sm__inst_executed_pipe_tensor_op_gmma.sum", "sm__inst_executed_pipe_tensor_op_hmma.sum")
NCU_TENSOR_METRICS = ("sm__ops_path_tensor_src_bf16_dst_fp32.sum", "sm__ops_path_tensor_src_fp8.sum",
                      "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum")
NCU_FIELDS = {"gpu__time_duration.sum": "duration_ns", "dram__bytes_read.sum": "dram_read_bytes",
              "dram__bytes_write.sum": "dram_write_bytes", "sm__ops_path_tensor_src_bf16_dst_fp32.sum": "tensor_ops_bf16",
              "sm__ops_path_tensor_src_fp8.sum": "tensor_ops_fp8",
              "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": "ffma_inst",
              "sm__inst_executed_pipe_tensor_op_gmma.sum": "tensor_inst_gmma",
              "sm__inst_executed_pipe_tensor_op_hmma.sum": "tensor_inst_hmma",
              "nvlrx__bytes.sum": "nvlink_rx_bytes", "nvltx__bytes.sum": "nvlink_tx_bytes"}
_SCALE = {"": 1, "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12, "KB": 1e3, "MB": 1e6, "GB": 1e9,
          "nsecond": 1, "usecond": 1e3, "msecond": 1e6, "second": 1e9, "ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9,
          "inst": 1, "Kinst": 1e3, "Minst": 1e6, "Ginst": 1e9}


TOOL_ERRORS = re.compile(r"Allocation failed|==ERROR==|Failed to (?:find|profile|save|restore)|out of memory", re.I)


def tool_problems(kernels: list[dict], tool_outputs: dict) -> dict:
    """What a tool's measurement left unmeasured: kernel rows with a missing number (NaN, as ncu leaves a kernel whose
    replay failed) and the error lines of the tool's own logs. {"good": rows with every number, "missing": the names
    with none, "errors": up to 5 log lines}; Inkling run 3's D-ncu-tensor: ncu could not allocate its replay backup
    ('Allocation failed!') and left its one kernel with NaN, and the job counted as done."""
    import math

    def bad(k):
        return any(isinstance(v, float) and math.isnan(v) for v in k.values())
    lines = [ln.strip() for log in (tool_outputs.get("ncu_logs") or {}).values() for ln in str(log).splitlines()
             if TOOL_ERRORS.search(ln)]
    lines += [str(tool_outputs[k])[:300] for k in ("kernels_error", "error") if tool_outputs.get(k)]
    return {"good": [k for k in kernels if not bad(k)], "missing": [k.get("name") for k in kernels if bad(k)],
            "errors": lines[:5]}


def read_ncu_csv(text: str) -> list[dict]:
    """ncu's raw page as CSV (`ncu --import r.ncu-rep --page raw --csv`; a header row, a units row, one row per
    profiled launch) summed by kernel name: launches, each measured metric in base units (bytes, ns, ops,
    instructions), and the launch shapes seen (block and grid). Names are labels; nothing here depends on the model."""
    import csv

    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if r and not r[0].startswith("==")]  # ncu's own messages
    if len(rows) < 2:
        return []
    head, units = rows[0], rows[1]
    col = {h: i for i, h in enumerate(head)}
    if "Kernel Name" not in col:
        raise ValueError("not ncu's raw page: no 'Kernel Name' column")
    out: dict[str, dict] = {}
    for r in rows[2:]:
        if len(r) != len(head):
            continue
        k = out.setdefault(r[col["Kernel Name"]], {"name": r[col["Kernel Name"]], "launches": 0, "block": [], "grid": []})
        k["launches"] += 1
        for shape, c in (("block", "Block Size"), ("grid", "Grid Size")):
            if c in col and r[col[c]] not in k[shape]:
                k[shape].append(r[col[c]])
        for metric, field in NCU_FIELDS.items():
            if metric not in col:
                continue
            raw = r[col[metric]].replace(",", "").strip()
            unit = units[col[metric]].strip()
            if unit not in _SCALE:
                raise ValueError(f"{metric}: unit {unit!r} not known")
            try:
                v = float(raw) * _SCALE[unit]
            except ValueError:  # "n/a": not measured for this launch
                continue
            k[field] = k.get(field, 0.0) + v
    return sorted(out.values(), key=lambda k: -k.get("duration_ns", 0.0))


# ---- sites: the code that launches each kernel -----------------------------------------------------------------------
# One decode window with CUDA graphs off, recorded by the torch profiler with Python stacks, names the model-code
# function each kernel is launched from (its site). Kernels that only prepare another kernel's operands share its site.
# Sites only: the window's own times never enter the per-step numbers (graphs off changes the timing). Guard (lead,
# from the KB: kernels can take different paths inside and outside a graph): a kernel name's launches per step must be
# the same in that window and in the graphed window of the same scenario, or it stays unattributed, and is listed.
_SITE = (re.compile(r"^(?:.*/)?(resin_models_\w+/[^()]*\.py)\(\d+\): (.+)$"),  # greedy prefix: the last package
         re.compile(r"^(?:.*/)?(resin/[^()]*\.py)\(\d+\): (.+)$"))
_LAUNCH = re.compile(r"LaunchKernel|LaunchCooperativeKernel|cudaGraphLaunch|cuGraphLaunch")


def site_frame(python_function: str) -> str | None:
    """'…/resin_models_cuda/deepseek_v41/sm90/k3_fp8_gemm.py(576): _dequant_path' ->
    'resin_models_cuda/deepseek_v41/sm90/k3_fp8_gemm.py:_dequant_path' (relative to the engine's packages, without the
    line, so it stays the same across checkouts); None for code outside the engine (torch, triton, libraries)."""
    for pat in _SITE:
        m = pat.search(python_function)
        if m:
            return f"{m.group(1)}:{m.group(2)}"
    return None


def sites_from_trace(trace: dict, depth: int = 4) -> dict:
    """A torch profiler Chrome trace (with_stack=True) -> per kernel name: launches, and per site (innermost engine frame
    around the launch call) its launches, time and the engine frames, innermost first (up to `depth`)."""
    ev = trace.get("traceEvents", trace) if isinstance(trace, dict) else trace
    py: dict = {}
    launch: dict = {}
    kernels = []
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat == "python_function":
            py.setdefault((e.get("pid"), e.get("tid")), []).append((float(e["ts"]), float(e["ts"]) + float(e["dur"]), e["name"]))
        elif cat in ("cuda_runtime", "cuda_driver") and _LAUNCH.search(e.get("name", "")):
            c = (e.get("args") or {}).get("correlation")
            if c is not None:
                launch[c] = (e.get("pid"), e.get("tid"), float(e["ts"]))
        elif cat == "kernel":
            kernels.append(e)
    for v in py.values():
        v.sort(key=lambda x: (x[0], -x[1]))

    import bisect
    starts = {key: [x[0] for x in v] for key, v in py.items()}

    def frames_at(pid, tid, t):
        v = py.get((pid, tid)) or []
        i = bisect.bisect_right(starts.get((pid, tid), []), t)
        open_ = [x for x in v[:i] if x[1] >= t]  # every python call open at t, outermost first
        out = []
        for x in reversed(open_):
            f = site_frame(x[2])
            if f and f not in out:
                out.append(f)
            if len(out) >= depth:
                break
        return out

    cache: dict = {}
    names: dict = {}
    for e in kernels:
        name = e["name"]
        c = (e.get("args") or {}).get("correlation")
        where = launch.get(c)
        if where not in cache:
            cache[where] = frames_at(*where) if where else []
        fr = cache[where]
        site = fr[0] if fr else None
        n = names.setdefault(name, {"launches": 0, "ns": 0.0, "sites": {}})
        n["launches"] += 1
        n["ns"] += float(e.get("dur", 0)) * 1000
        s = n["sites"].setdefault(site or "(no engine frame)", {"launches": 0, "ns": 0.0, "frames": fr})
        s["launches"] += 1
        s["ns"] += float(e.get("dur", 0)) * 1000
    return {"names": names}


def site_guard(sites: dict, eager_steps: float, graph_names: dict, graph_steps: float) -> dict:
    """Join the graphs-off window's sites to the graphed window of the same scenario. A name is attributed only when its
    launches per step match (exactly) in both; each site gets its share of the name's launches and of its time.
    `graph_names`: name -> launches in the graphed window."""
    out = {"eager_steps": eager_steps, "graph_steps": graph_steps, "kernels": [], "unattributed": []}
    if not eager_steps or not graph_steps:
        out["error"] = "a window without steps"
        return out
    for name in sorted(set(sites.get("names", {})) | set(graph_names)):
        e = sites.get("names", {}).get(name, {"launches": 0, "ns": 0.0, "sites": {}})
        a, b = e["launches"] / eager_steps, graph_names.get(name, 0) / graph_steps
        if abs(a - b) > 1e-9:
            out["unattributed"].append({"name": name, "per_step_graphs_off": round(a, 4), "per_step_graphed": round(b, 4)})
            continue
        ns = e["ns"] or 1.0
        out["kernels"].append({"name": name, "per_step": round(b, 4), "sites": sorted(
            ({"site": s, "frames": v["frames"], "launches": v["launches"], "share_of_launches": round(v["launches"] / e["launches"], 4),
              "share_of_time": round(v["ns"] / ns, 4)} for s, v in e["sites"].items()), key=lambda x: -x["share_of_time"])})
    return out


# ---- host work while the GPU waits ----------------------------------------------------------------------------------
# nsys can't sample the host on Modal (gVisor: no perf_event_open; runs/profile-dsv41-h200x4-1203/nsys_host_sampling_check.json),
# so the recorder samples every Python thread's stack in-process (sys._current_frames, about 1 kHz, wall-clock ns like
# the kernel times). Only Python frames are seen: time in native code shows as the Python call that entered it.
def idle_intervals(kernels: list, min_ns: int = 0) -> list[tuple[int, int]]:
    """GPU-idle intervals (start, end) in ns between kernels (kernels on several streams overlap: merged first), at
    least `min_ns` long, inside the recorded span."""
    out, end = [], None
    for start, dur, *_ in sorted(kernels):
        if end is not None and start > end and start - end >= min_ns:
            out.append((end, start))
        end = max(end or 0, start + dur)
    return out


def host_during_idle(kernels: list, samples: list, stacks: list, steps: float, min_gap_ms: float = 0.5,
                     top: int = 12) -> dict:
    """Which host code ran while the GPU was idle: `samples` [[t_ns, thread_index, stack_index]], `stacks` [[frame,
    ...] innermost first]. Counts each sampled stack whose time falls in an idle interval of at least `min_gap_ms`;
    returns the idle time per step, the largest intervals, and the top stacks with their share of the idle samples."""
    gaps = idle_intervals(kernels, int(min_gap_ms * 1e6))
    idle_ns = sum(b - a for a, b in gaps)
    starts = [a for a, _ in gaps]
    import bisect

    count: dict = {}
    n_idle = 0
    for t, _thread, si in samples:
        i = bisect.bisect_right(starts, t) - 1
        if i >= 0 and t < gaps[i][1]:
            n_idle += 1
            count[si] = count.get(si, 0) + 1
    ranked = sorted(count.items(), key=lambda x: -x[1])[:top]
    return {"min_gap_ms": min_gap_ms, "idle_intervals": len(gaps),
            "idle_ms_per_step": round(idle_ns / 1e6 / steps, 3) if steps else None,
            "largest_ms": [round((b - a) / 1e6, 3) for a, b in sorted(gaps, key=lambda g: g[0] - g[1])[:5]],
            "samples": len(samples), "samples_in_idle": n_idle,
            "stacks": [{"frames": stacks[si][:8], "samples": c, "share_of_idle_samples": round(c / n_idle, 4)}
                       for si, c in ranked]}


def idle_split(kernels: list, launches: list, steps: float, min_gap_ms: float = 0.5, names: list | None = None) -> dict:
    """Each GPU-idle interval (at least `min_gap_ms`) split at the host's call that put the work ending it on the GPU (a
    launch or a copy, matched by correlation id; kernels [start, dur, name, stream, correlation], launches [[t_ns,
    correlation]]): before the call the host had not launched the next work; after it the work was launched but had not
    started (queued behind a launch, a graph, or another GPU). Per step, in ms. With `names`, the GPU work that ended the
    idle of each kind, largest first (a copy of the next step's inputs, a graph's first kernel)."""
    gaps = idle_intervals(kernels, int(min_gap_ms * 1e6))
    first_at: dict = {}
    for k in kernels:
        if len(k) > 4 and k[4] is not None:
            first_at.setdefault(k[0], (k[4], k[2]))
    when = {c: t for t, c in launches}
    host = queued = unknown = 0
    ended: dict = {"before_launch": {}, "not_matched": {}}
    for a, b in gaps:
        corr, name = first_at.get(b, (None, None))
        t = when.get(corr)
        if t is None:
            unknown += b - a
            ended["not_matched"][name] = ended["not_matched"].get(name, 0) + b - a
        elif t <= a:
            queued += b - a
        else:
            host += min(t, b) - a
            queued += b - min(t, b)
            ended["before_launch"][name] = ended["before_launch"].get(name, 0) + min(t, b) - a
    per = (lambda ns: round(ns / 1e6 / steps, 3)) if steps else (lambda ns: None)
    out = {"min_gap_ms": min_gap_ms, "idle_intervals": len(gaps), "before_launch_ms_per_step": per(host),
           "launched_not_started_ms_per_step": per(queued), "not_matched_ms_per_step": per(unknown)}
    if names is not None:
        for kind, by in ended.items():
            out[f"{kind}_ended_by"] = [[names[i] if isinstance(i, int) and 0 <= i < len(names) else None, per(ns)]
                                       for i, ns in sorted(by.items(), key=lambda x: -x[1])[:3]]
    return out
