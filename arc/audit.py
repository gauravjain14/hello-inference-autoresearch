"""Completeness audit of what the app shows against every record the app holds (the lead, 2026-12-03 19:30).

    python3 -m arc.audit [--base http://127.0.0.1:8450] [--strict] [--out DIR]

An independent check of the pages, written apart from them: for every run the data service lists (/app/stage-runs and
/app/runs), it

1. indexes every record held anywhere for that run's model and hardware, in every home (the main checkout and every
   worktree with a runs/ folder): measured load points (TTFT, ITL, throughput), quality scores and gates, rooflines and
   parallelism tables, v1 profile records (steps, kernels, host time), kernel-loop and overhead-loop records, named
   setting variants and their gates, knowledge-base findings, interventions and targets, plus the benchmark sessions
   in runs/bench-*;
2. reads what the service serves for the run (/app/runs/<rid>/stages: each stage's key number and findings, the fixed
   points and the targets);
3. reports, with the records that prove it:
   - empty:     a field shown empty or "not measured" while a record of that quantity exists for the model + hardware;
   - stale:     a field sourced from a file when a newer valid record of the same kind exists;
   - unsourced: a number shown with no source;
   - order:     a stage done out of order (v1 without a v0 baseline for the model + hardware, v2 or v3 without v1);
   - older_shown: another run's older value shown while a newer measurement of the same quantity (and the same
                scenario file) exists, the run's own first;
   - no_reference: a rate of ours (tok/s) shown without the reference engine's number from the same test (same users);
   - reference_other_test: ours shown with the reference of another test (field `test` against `reference.test`),
                unless the note says it is a different test;
   - no_scenario: a per-step time shown without its scenario (how many users, how long the context);
   - not_measured_but_exists: a stage shown with nothing while kernel measurements or gated variants exist for it;
   - route_error: a GET route of the data service (its OpenAPI list, for every run where it takes one) answering a 5xx
                or nothing. A 4xx is the route's own declared answer. Page layout (a page wider than 390 px) is lane
                U's page tests' check, not this one's.
   The same checks (empty, stale, older_shown) run on the older run pages too: every run the data service and the
   launcher list (/app/runs/<rid>, /v1/runs/<rid>, the RunDetail the Results, Overview, Performance and Correctness pages
   render): the standard result (a fixed-benchmark point of ours, "No standard result yet" when none), the Overview
   tiles (best tok/s/GPU, interactivity and TTFT of ours, each needing the reference's number from the same test and
   load: no_reference), the released engine, and the quality table (the newest row per benchmark and engine), each as
   a field (page_fields()).
   Every class compares a shown number with records through one definition, comparable(): the same model and
   hardware, the same engine (ours or the reference) and engine commit or setting where the field names one, the same
   test (the fixed benchmark, stage v0's metrics, a development run; for a score the benchmark and its answer limit),
   the same load or scenario, the same metric, and a real measurement (not a summary of records, not a baseline a later
   record restates, not the same session graded again).
   Lane U's schema is read as met: a stage box that shows another run's evidence carries key.from (the run's own key
   in own_key); a finding filled from another run carries from.

Writes logs/audit/<time>.json (every finding, every record it found, what it read) and logs/audit/<time>.md (a short
summary), and logs/audit/latest.json. Exit status: 0, or 1 with --strict when there is a finding. Findings get a
stable id (kind, run, stage, field), so a later audit can say which are new (--since the previous file, the default).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]
MAX_FILE = 20_000_000  # bytes; a larger file is listed, not read
# Quantities the pages show, the keys that measure them in any record, and the stage that owns them
QUANTITIES = {
    "latency": {"keys": re.compile(r"^(p\d\d_|mean_|median_)?(ttft|itl)(_ms|_s)?$", re.I),
                "titles": re.compile(r"TTFT|ITL|interactivity", re.I), "stage": "v0"},
    "host_step": {"keys": re.compile(r"^(host_gap_ms|host_ms|host_time_ms|gap_ms|idle_ms)$", re.I),
                  "titles": re.compile(r"host time|GPU idle|not GPU work", re.I), "stage": "v3"},
    "profile": {"keys": re.compile(r"gpu_busy_ms|kernel_sum_ms|driver_step_ms", re.I),
                "titles": re.compile(r"^decode step|per decode step|work per token|biggest gap", re.I), "stage": "v1"},
    "quality": {"keys": re.compile(r"^(acc|candidate_right|reference_right)$", re.I),
                "titles": re.compile(r"GSM8K|HumanEval|MATH|MMLU|quality", re.I), "stage": "v4"},
}
SHORT = {"thinkingmachines/Inkling-2-Mini": ("inkling", "he32", "trace", "ispeed"),
         "deepseek-ai/DeepSeek-V4.1-Flash": ("dsv41", "deepseek"),
         "deepseek-ai/DeepSeek-V4.1-Flash-1214": ("dsv41-1214", "deepseek-v41-flash-1214", "deepseek")}


def _get(base: str, path: str) -> dict | None:
    try:
        return json.loads(urllib.request.urlopen(base + path, timeout=120).read())
    except Exception as e:  # noqa: BLE001 - a page that can't be read is itself a finding
        return {"_error": f"{type(e).__name__}: {e}"[:300]}


def _status(base: str, path: str) -> int:
    """The HTTP status a GET of the route answers (the body read and dropped); 599 when nothing answered."""
    try:
        with urllib.request.urlopen(base + path, timeout=60) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:  # noqa: BLE001 - no answer at all
        return 599


# routes that stream or follow outside services are not fetched whole; any other parameter than the run's is skipped
SKIP_ROUTE = re.compile(r"stream|events|sse|/live$", re.I)


def routes(base: str, run_ids: list[str], get, status) -> list[dict]:
    """Every GET route of the data service (its OpenAPI list), for every run where the route takes one: a 5xx (or no
    answer) is a finding; a 4xx is the route's own answer (declared), never a finding."""
    from concurrent.futures import ThreadPoolExecutor
    spec = get(base, "/openapi.json") or {}
    paths = sorted(p for p, m in (spec.get("paths") or {}).items() if isinstance(m, dict) and "get" in m)
    calls = []
    for p in paths:
        params = re.findall(r"{(\w+)}", p)
        if SKIP_ROUTE.search(p) or any(x not in ("rid", "run_id", "id") for x in params):
            continue
        calls += [(p, re.sub(r"{(rid|run_id|id)}", rid, p)) for rid in run_ids] if params else [(p, p)]
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda c: status(base, c[1]), calls))
    return [{"kind": "route_error", "run": next((r for r in run_ids if f"/{r}" in url), None), "stage": None,
             "field": route, "shown": {"url": url, "status": code}, "evidence": []}
            for (route, url), code in zip(calls, codes) if code >= 500]


def service(base: str) -> dict:
    """Which process served the audit: the one listening on the base URL's port (pid, start time, working folder and its
    commit), so a claim about \"the live pages\" names the code it read. Best effort (Linux: ss and /proc)."""
    m = re.search(r":(\d+)", base.split("//")[-1])
    out: dict = {"base": base}
    if not m:
        return out
    ss = subprocess.run(["ss", "-ltnpH", f"sport = :{m.group(1)}"], capture_output=True, text=True).stdout
    pid = re.search(r"pid=(\d+)", ss)
    if not pid:
        return out
    pid = pid.group(1)
    ps = subprocess.run(["ps", "-o", "lstart=,args=", "-p", pid], capture_output=True, text=True).stdout.strip()
    try:
        cwd = str(Path(f"/proc/{pid}/cwd").resolve())
    except OSError:
        cwd = None
    head = subprocess.run(["git", "-C", cwd, "rev-parse", "--short=8", "HEAD"], capture_output=True,
                          text=True).stdout.strip() if cwd else None
    return {**out, "pid": int(pid), "started": ps[:24], "command": ps[25:200], "cwd": cwd, "head": head}


def homes() -> list[Path]:
    out = subprocess.run(["git", "-C", str(MAIN), "worktree", "list", "--porcelain"], capture_output=True,
                         text=True).stdout
    paths = [Path(ln.split(" ", 1)[1]) for ln in out.splitlines() if ln.startswith("worktree ")]
    return [p for p in dict.fromkeys([MAIN, *paths]) if (p / "runs").is_dir()]


def _hw(spec: dict) -> tuple | None:
    h = spec.get("hardware") or {}
    return (spec.get("model"), h.get("gpu"), h.get("count")) if spec.get("model") and h.get("gpu") else None


def _walk(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x[:2000]):
            yield from _walk(v, f"{path}[{i}]")
    else:
        yield path, x


# a value under one of these is a goal, a prediction or a simulated number, not a measurement
NOT_MEASURED = re.compile(r"slo|predict|target|calibration|bound|budget|gain|wrong_if|expect|plan", re.I)


def _measures(obj, cap: int = 5) -> dict[str, list[str]]:
    """Which quantities a record measures: the paths of numeric values under keys of each quantity."""
    out: dict[str, list[str]] = defaultdict(list)
    for p, v in _walk(obj):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or NOT_MEASURED.search(p):
            continue
        leaf = re.split(r"[.\[]", p)[-1] if p else ""
        for q, spec in QUANTITIES.items():
            if spec["keys"].search(leaf) and len(out[q]) < cap:
                out[q].append(p)
    return out


def _by_session(paths: list[str], default: str) -> dict[tuple, list[str]]:
    """A record's paths grouped by engine and by the session each names: a graded file holds sessions of ours and of
    the reference, measured at different times, each its own record."""
    out: dict[tuple, list[str]] = defaultdict(list)
    for p in paths:
        m = SESSION.search(p)
        out[(_engine_of_path(p, default), m.group(0) if m else None)].append(p)
    return out


def _engine_of_path(path: str, default: str) -> str:
    """Whose number a path in a file holds, when the path names a session (`<model>-vllm-...`, `<model>-ours-...`)."""
    if re.search(r"vllm", path, re.I):
        return "reference"
    if re.search(r"(^|[-_|.])(ours|resin)([-_|.]|$)", path, re.I):
        return "ours"
    return default


class Index:
    """Every record held for a (model, gpu, count): quantity -> [{home, run, file, t, where}]."""

    def __init__(self) -> None:
        self.runs: dict[str, dict] = {}  # "home|rid" -> {spec, hw, home, rid, created}
        self.evidence: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        self.stage_records: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        self.files_skipped: list[str] = []
        self.seen: set[tuple] = set()  # (path under the home, size): a tracked file is in every worktree; read once

    def _first(self, home: Path, f: Path) -> bool:
        key = (str(f.relative_to(home)), f.stat().st_size)
        if key in self.seen:
            return False
        self.seen.add(key)
        return True

    def add(self, hw: tuple, q: str, rec: dict) -> None:
        self.evidence[hw][q].append({**rec, "q": q, "hw": hw})

    def stage(self, hw: tuple, sid: str, rec: dict) -> None:
        self.stage_records[hw][sid].append({**rec, "hw": hw})

    def scan(self, home: Path) -> None:
        for rd in sorted((home / "runs").iterdir()):
            if not rd.is_dir():
                continue
            spec = {}
            try:
                spec = json.loads((rd / "spec.json").read_text())
            except (OSError, ValueError):
                pass
            hw = _hw(spec) or self._hw_from_name(rd.name)
            if hw is None or spec.get("dry_run") or rd.name.endswith("-dry"):
                continue  # a dry run's numbers are simulated
            created = (rd / "spec.json").stat().st_mtime if (rd / "spec.json").exists() else rd.stat().st_mtime
            self.runs[f"{home}|{rd.name}"] = {"home": str(home), "rid": rd.name, "hw": hw, "spec": spec,
                                              "created": created}
            for f in sorted((rd / "ledger").glob("*.jsonl")) if (rd / "ledger").is_dir() else []:
                self._ledger(home, rd.name, hw, f)
            for pattern, stage in (("profile/*/*.json", "v1"), ("analysis/*.json", "v0.5"),
                                   ("artifacts/parallelism.json", "v0.5"), ("artifacts/scenario_bounds.json", "v0.5"),
                                   ("artifacts/profile_summary.json", "v1")):
                for f in rd.glob(pattern):
                    self._file(home, rd.name, hw, f, stage)
            if spec.get("targets"):
                self.add(hw, "targets", {"home": str(home), "run": rd.name, "file": str(rd / "spec.json"),
                                         "t": created, "where": f"spec.targets ({len(spec['targets'])})"})
        for settings in sorted((home / "infra" / "launcher").glob("*.json")) if home == MAIN else []:
            self._variants(settings)
        for bench in sorted((home / "runs").glob("bench-*")):
            for f in sorted(bench.glob("*.json")):
                hw = self._hw_from_name(f.name)
                if hw:
                    self._file(home, bench.name, hw, f, None)

    def _variants(self, f: Path) -> None:
        """A model's named settings with a quality gate verdict (infra/launcher/<model>.json): gated variants."""
        try:
            d = json.loads(f.read_text())
        except ValueError:
            return
        if not isinstance(d, dict) or not isinstance(d.get("settings"), dict) or not d.get("model"):
            return
        hw = (d["model"], d.get("gpu"), d.get("count"))
        rel = d["settings"].get("release") if isinstance(d["settings"].get("release"), dict) else {}
        m = re.search(r"\bengine ([0-9a-f]{7,8})\b", str(rel.get("from") or ""))
        if m:  # the released engine, as the registry names it (the setting "release": its `from`)
            self.add(hw, "release", {"home": str(MAIN), "run": None, "file": f"{f}#release", "t": f.stat().st_mtime,
                                     "where": ["settings.release.from"], "engine": "ours", "value": m.group(1)})
        for name, st in d["settings"].items():
            if isinstance(st, dict) and st.get("gate"):
                self.stage(hw, "v4", {"home": str(MAIN), "run": None, "file": f"{f}#{name}",
                                                     "t": f.stat().st_mtime, "kind": f"variant gate {st.get('gate')}"})

    @staticmethod
    def _hw_from_name(name: str) -> tuple | None:
        n = name.lower()
        for model, words in SHORT.items():
            if any(w in n for w in words):
                return (model, "H200", 1 if "inkling" in model.lower() else 4)
        return None

    def _ledger(self, home: Path, rid: str, hw: tuple, f: Path) -> None:
        if f.stem in ("predictions", "proposals") or not self._first(home, f):
            return  # predictions are written before a measurement; proposals are options
        if f.stat().st_size > MAX_FILE:
            self.files_skipped.append(str(f))
            return
        stream = f.stem
        for n, ln in enumerate(f.read_text(errors="replace").splitlines()):
            try:
                rec = json.loads(ln).get("rec") or {}
            except (ValueError, AttributeError):
                continue
            if not isinstance(rec, dict):
                continue
            kind = str(rec.get("kind") or "")
            base = {"home": str(home), "run": rid, "file": f"{f}:{n + 1}", "t": rec.get("t"), "kind": kind,
                    "stream": stream}
            if (rec.get("error") and not rec.get("points")) or "predict" in kind:
                continue  # a failed job's record measures nothing; a prediction is not a measurement
            first = (rec.get("points") or [rec])[0] if isinstance(rec.get("points") or [rec], list) else rec
            engine = "reference" if _is_reference(rec, first if isinstance(first, dict) else rec) else "ours"
            # a published reference (InferenceX's own measurement, recorded with its source: kind reference_published)
            # is the fixed benchmark's test only when its recorded config is the fixed benchmark's
            # (fixed_benchmark.published_differs); otherwise it is compared on its own basis, never as the same test's
            pub = kind == "reference_published"
            if pub and isinstance(rec.get("users"), int) and "conc" not in rec:
                rec = {**rec, "conc": rec["users"]}
            test = ("published" if pub and _published_differs(rec, hw) else
                    "fixed" if pub or rec.get("benchmark") == "fixed" or rid.startswith("fixedbench-") else
                    "v0" if kind.startswith("v0") or rec.get("benchmark") == "v0" else "dev")
            pts = [x for x in [rec, *(rec.get("points") or [])] if isinstance(x, dict)] \
                if isinstance(rec.get("points") or [], list) else [rec]
            concs = sorted({x["conc"] for x in pts if isinstance(x.get("conc"), int)})
            for q, paths in _measures(rec, cap=60).items():
                for (eng, _session), ps in _by_session(paths, engine).items():
                    self.add(hw, q, {**base, "where": ps[:3], "engine": eng, "test": test, "conc": concs,
                                     "setting": rec.get("setting")})
                if q == "latency" and test == "fixed":
                    self.add(hw, "fixed", {**base, "where": paths[:3], "engine": engine, "test": "fixed",
                                           "conc": concs})  # the fixed benchmark's own points
            for pt in [rec, *(rec.get("points") or [])] if isinstance(rec.get("points") or [], list) else [rec]:
                if isinstance(pt, dict) and pt.get("tput_per_gpu") is not None and _is_reference(rec, pt):
                    self.add(hw, "reference", {**base, "conc": pt.get("conc"), "value": pt.get("tput_per_gpu"),
                                               "where": ["tput_per_gpu"], "engine": "reference", "test": test})
            stage = {"profile": "v1", "kloop": "v2", "kar": "v2", "overhead": "v3", "oloop": "v3",
                     "benchmark": "v4", "quality": "v4", "plan": "v0.5", "hardware": "v0.5"}.get(stream)
            if stage and kind and not kind.endswith(("_refused", "_failed", "_started", "_start", "_requested")):
                self.stage(hw, stage, base)
            if "intervention" in kind or stream == "control":
                self.add(hw, "interventions", base)
            if kind == "targets_set":
                self.add(hw, "targets", base)

    def _file(self, home: Path, rid: str, hw: tuple, f: Path, stage: str | None) -> None:
        if f.name.startswith("prediction") or not self._first(home, f):
            return
        if f.name == "kernels.json" or f.name.startswith(("ispeed-", "kernel")):
            self.stage(hw, "v2", {"home": str(home), "run": rid, "file": str(f),
                                                 "t": f.stat().st_mtime, "kind": "kernel measurement"})
        if f.stat().st_size > MAX_FILE:
            self.files_skipped.append(str(f))
            return
        try:
            d = json.loads(f.read_text(errors="replace"))
        except ValueError:
            return
        if isinstance(d, dict) and d.get("error") and not d.get("result"):
            return
        default = "reference" if "vllm" in f.name.lower() else "ours"
        base = {"home": str(home), "run": rid, "file": str(f), "t": f.stat().st_mtime, "engine": default}
        for q, paths in _measures(d, cap=60).items():
            for (eng, _session), ps in _by_session(paths, default).items():
                self.add(hw, q, {**base, "engine": eng, "where": ps[:3]})
        if stage:
            self.stage(hw, stage, base)


BENCH = re.compile(r"gsm8k|humaneval|math|mmlu|long|trace|tetris", re.I)


def _same_test(title: str, e: dict) -> bool:
    """A newer score measures the same test: the benchmark the title names, and the same engine (vLLM or ours)."""
    where = " ".join(str(w) for w in (e.get("where") or [])) + " " + str(e.get("file") or "")
    bench = BENCH.search(title)
    if bench and bench.group(0).lower() not in where.lower():
        return False
    if re.search(r"vllm", title, re.I) and not re.search(r"vllm", where, re.I):
        return False
    if re.search(r"resin|ours", title, re.I) and re.search(r"vllm", where, re.I) and not re.search(r"ours|resin", where, re.I):
        return False
    return True


def comparable(f: dict | None, e: dict, hw: tuple | None = None, *, engine: str | None = None,
               shown_text: str = "", shown_keys: set[str] | None = None) -> tuple[bool, str]:
    """Whether record `e` measures the same thing as the shown field `f`: the one definition every class uses (stale,
    older_shown, empty, no_reference; with f None, a stage: stage_elsewhere, not_measured_but_exists). Returns (yes, why
    not). The same:
      - model and hardware (GPU type and count);
      - engine: ours or the reference (`engine` asks for the other one: no_reference wants the reference's number for
        a field of ours); the engine commit and the named setting, when the field names them;
      - test: for a latency or a rate the fixed benchmark, stage v0's metrics or a development run; for a score the
        benchmark and its answer limit;
      - load (users) and scenario (the scenario file: D1.json against D1.json);
      - metric: the quantity (by the index) and, when the shown value's own record says which key holds it
        (`shown_keys`: driver_step_ms_median), a record of that key (not kernel_sum_ms beside it);
    and a real measurement: not a summary of records, not a baseline a later record restates, not the same session
    graded again (`shown_text`: the shown value's own record)."""
    if hw is not None and e.get("hw") not in (None, hw):
        return False, "another model or hardware"
    if f is None:
        return True, ""
    title = f.get("title") or f.get("label") or ""
    text = " ".join(str(f.get(k) or "") for k in ("title", "label", "note", "context"))
    where = " ".join(str(w) for w in (e.get("where") or [])) + " " + str(e.get("file") or "")
    q = e.get("q")
    if "summary" in Path(_file_of(e)).name:
        return False, "a summary of records"
    if _restated(e):
        return False, "a baseline a later record restates"
    want = engine or _engine_shown(f)
    if e.get("engine") and e["engine"] != want:
        return False, "another engine"
    if engine is None:  # like with like: the field's own engine commit and setting
        commit = re.search(r"\b[0-9a-f]{7,8}\b", title)
        if commit and commit.group(0) not in _text(e.get("file")):
            return False, "another engine commit"
        sf, se = _setting_shown(f), _settings_of(e, where)
        if sf and se and sf not in se:
            return False, "another setting"
    if q == "quality":
        bench = BENCH.search(title)
        if bench and bench.group(0).lower() not in where.lower():
            return False, "another benchmark"
        lf, le = _limit(title), _limit(where)
        if lf and le and lf != le:
            return False, "another answer limit"
        kf, ke = _bench_keys(shown_text, title), _bench_keys(where, title)
        if kf and ke and not kf & ke:  # humaneval32k (32k answers) against the suite's humaneval
            return False, "another variant of the benchmark"
    elif q in ("latency", "reference", "fixed"):
        t = _test_shown(f)
        if t and t != e.get("test"):
            return False, "another test"
    users = _users(text)
    concs = e.get("conc")
    concs = [concs] if isinstance(concs, int) else [c for c in (concs or []) if isinstance(c, int)]
    if users is not None and (users not in concs if concs else q == "reference"):
        return False, "another load"
    if not _same_scenario(f, e):
        return False, "another scenario"
    leaves = {re.split(r"[.\[]", str(w))[-1] for w in (e.get("where") or [])}
    if shown_keys and leaves and not leaves & shown_keys:
        return False, "another metric"
    if shown_text and _same_sessions(title, e, shown_text):
        return False, "the same session graded again"
    return True, ""


def _shown_keys(text: str, value) -> set[str]:
    """The keys of the shown value's own record that hold it (within 0.5%, as shown rounded): its metric."""
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not text:
        return set()
    try:
        d = json.loads(text)
    except ValueError:
        return set()
    d = d.get("rec", d) if isinstance(d, dict) else d
    tol = max(1e-9, 0.005 * abs(value))
    return {re.split(r"[.\[]", p)[-1] for p, v in _walk(d) if isinstance(v, (int, float)) and not isinstance(v, bool)
            and abs(v - value) <= tol}


def _setting_shown(f: dict) -> str | None:
    frm = f.get("from") if isinstance(f.get("from"), dict) else {}
    return f.get("setting") or frm.get("setting") or None


def _settings_of(e: dict, where: str) -> set[str]:
    """The named settings a record measures: its own `setting`, or the sessions its paths name (<model>-ours-<setting>-
    <MMDD>-<HHMMSS>)."""
    out = set(re.findall(r"-ours-([a-z0-9-]+?)-\d{4}-\d{6}", where))
    return out | ({e["setting"]} if e.get("setting") else set())


def _limit(text: str) -> int | None:
    """An answer limit a title or a record names (32k, limit16384), in tokens; GSM8K is a name, not a limit."""
    t = re.sub(r"gsm8k", "", text, flags=re.I)
    m = re.search(r"(?<![\d.])(\d{1,3})\s*k\b", t, re.I)
    if m:
        return int(m.group(1)) * 1024
    m = re.search(r"limit[-_ ]?(\d{4,6})", t, re.I)
    return int(m.group(1)) if m else None


SESSION = re.compile(r"[a-z0-9]+-(?:ours|vllm)[a-z0-9-]*-\d{4}-\d{6}")


def _same_sessions(title: str, e: dict, shown_text: str) -> bool:
    """A newer file that grades the same session(s) as the shown value (for the benchmark and engine the title names) is
    the same measurement, not a newer one."""
    tags = [m.group(0) for w in (e.get("where") or []) for m in [SESSION.search(str(w))] if m
            and _same_test(title, {"where": [w], "file": ""})]
    return bool(tags) and all(t in shown_text for t in tags)


def _resolve(home: str | None, file: str | None) -> str | None:
    if not file:
        return None
    p = Path(file)
    return str(p if p.is_absolute() else Path(home or MAIN) / p)


def _restated(e: dict) -> bool:
    """Every place the record holds the value is under a `baseline` key: it restates an earlier measurement."""
    where = [str(w) for w in (e.get("where") or [])]
    return bool(where) and all("baseline" in re.split(r"[.\[\]]", w) for w in where)


def _zone():
    """The zone the records' naive times and session stamps (MMDD-HHMMSS, "YYYY-MM-DD HH:MM:SS") are written in: the
    workstation's, America/Los_Angeles (ARC_RECORDS_TZ overrides), so an audit run elsewhere (a suite's container,
    in UTC) reads them as the workstation does."""
    import os
    from zoneinfo import ZoneInfo
    try:
        return ZoneInfo(os.environ.get("ARC_RECORDS_TZ") or "America/Los_Angeles")
    except Exception:  # noqa: BLE001 - no zone database: local time
        return None


def _when(e: dict) -> float | None:
    """When a record was measured: the time its session names (<...>-MMDD-HHMMSS: a file written later can grade an
    earlier session), else the record's own time."""
    t = _t(e.get("t"))
    times = []
    for w in e.get("where") or []:
        m = re.search(r"-(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})(?=\||$)", str(w).split("|")[0])
        if m:
            from datetime import datetime
            year = time.localtime(t).tm_year if t else time.localtime().tm_year
            mo, d, hh, mm, ss = (int(x) for x in m.groups())
            try:
                times.append(datetime(year, mo, d, hh, mm, ss, tzinfo=_zone()).timestamp())
            except (OverflowError, ValueError):
                continue
    return max(times) if times else t


def _bench_keys(text: str, title: str) -> set[str]:
    """The benchmark keys (`|humaneval32k|`) a text names for the benchmark the title names."""
    bench = BENCH.search(title)
    if not bench:
        return set()
    return {k.lower() for k in re.findall(r"\|([A-Za-z0-9_]+)\|", text) if bench.group(0).lower() in k.lower()}


def _file_of(e: dict) -> str:
    return str(e.get("file") or "").split(":")[0]


def _reference_stated(f: dict) -> bool:
    """A field of ours states its reference: the reference's number, or a recorded "none" with the reason (a one-off
    scenario test nobody else ran: reference {"value": None, "none_because": ...}). A bare None is not a statement."""
    r = f.get("ref") or f.get("reference")
    if isinstance(r, dict):
        return r.get("value") is not None or bool(str(r.get("none_because") or "").strip())
    return bool(r)


def _test_shown(f: dict) -> str | None:
    """Which test a shown latency comes from: the fixed benchmark, stage v0's metrics, or a development run (None:
    unsaid). A latency is newer only than one of the same test."""
    if f.get("test"):  # the field says which test (lane U's schema; a named one-off test, e.g. the Tetris prompt, too)
        return {"gate": "dev"}.get(f["test"], f["test"])
    frm = f.get("from") if isinstance(f.get("from"), dict) else {}
    src = (f.get("source") or {}).get("file") if isinstance(f.get("source"), dict) else None
    text = " ".join(str(f.get(k) or "") for k in ("title", "label", "note")).lower()
    said_fixed = "fixed benchmark" in text and not re.search(r"\bnot (?:the )?fixed benchmark", text)
    if str(frm.get("run") or "").startswith("fixedbench-") or "fixedbench-" in str(src or "") or said_fixed:
        return "fixed"
    if "v0 metrics" in text or "v0_point" in str(f.get("source") or ""):
        return "v0"
    if "development" in text or "dev run" in text:
        return "dev"
    return None


def _engine_shown(f: dict) -> str:
    """Whose number a field shows: the reference engine's when its title or the first clause of its note says so (vLLM,
    the reference), else ours. A field that carries the reference's number beside it (its `reference`) shows ours."""
    if isinstance(f.get("reference"), dict):
        return "ours"
    text = " ".join([str(f.get("title") or ""), str(f.get("label") or ""), str(f.get("note") or "").split(";")[0]])
    return "reference" if re.search(r"vllm|reference|\bref\b", text, re.I) and not re.search(r"\bours\b", text, re.I) \
        else "ours"


def _users(text: str) -> int | None:
    m = re.search(r"\b(\d+)\s*users?\b", text)
    return int(m.group(1)) if m else None


def _same_scenario(f: dict, e: dict) -> bool:
    """A newer record is the same measurement when it names the same scenario file (D1.json) as the shown source, or
    when the shown value names no scenario file."""
    src = (f.get("source") or {}).get("file") if isinstance(f.get("source"), dict) else None
    name = Path(str(src)).name if src else None
    return not name or not re.match(r"^[A-Z]\d", name) or Path(str(e.get("file") or "").split(":")[0]).name == name


def _published_differs(rec: dict, hw: tuple | None) -> list[str]:
    """Why a published row is not the fixed benchmark's test for this model (fixed_benchmark.published_differs)."""
    from arc import fixed_benchmark as fb
    try:
        return fb.published_differs(rec, hw[0]) if hw and hw[0] else ["no model"]
    except Exception as e:  # noqa: BLE001 - a row the check cannot read is another test
        return [repr(e)]


def _is_reference(rec: dict, pt: dict) -> bool:
    """A point of the reference engine (vLLM), not ours."""
    for x in (pt, rec):
        role, eng = str(x.get("role") or ""), str(x.get("engine") or "")
        if role in ("reference", "bar", "ref") or eng.startswith("vllm"):
            return True
    return False


# a per-step number's scenario: how many users (or a batch), and how long each context is
USERS = re.compile(r"\b\d[\d,]*\s*(users?|requests?|rows?)\b|\bbatch\b|\bc\d+\b", re.I)
CONTEXT = re.compile(r"\b\d[\d,.]*\s*k?\s*(tokens?|k\b)|context|prompt|history", re.I)
PER_STEP = re.compile(r"\bstep\b|per step", re.I)
OURS_RATE = re.compile(r"tok/s", re.I)


def _text(file: str | None) -> str:
    """The text of a record's file (its line, for a ledger line), for matching an engine commit."""
    if not file:
        return ""
    path, _, line = str(file).partition(":")
    try:
        txt = Path(path).read_text(errors="replace")
    except OSError:
        return ""
    return txt.splitlines()[int(line) - 1] if line.isdigit() and int(line) <= len(txt.splitlines()) else txt


def _t(x) -> float | None:
    """A record's time as epoch seconds: a number as is; ISO 8601 with or without its UTC offset ("-0800", "-08:00",
    "Z"), or "YYYY-MM-DD HH:MM:SS" (local time). Lane U, 2026-12-04 00:37: "2026-12-04T00:08:45-08:00" read as None
    ranked newer quality rows as the oldest."""
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str) and x.strip():
        from datetime import datetime
        s = x.strip().replace("Z", "+00:00")
        try:
            d = datetime.fromisoformat(s)  # an offset counts; without one, the records' zone (_zone)
            return (d if d.tzinfo else d.replace(tzinfo=_zone())).timestamp()
        except ValueError:
            pass
        try:
            return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=_zone()).timestamp()
        except ValueError:
            return None
    return None


def page_fields(d: dict) -> list[dict]:
    """The number and state fields an older run page shows (the RunDetail of /app/runs/<rid> or /v1/runs/<rid>, as
    app/src/model.ts and the pages render it), each as a field of the same shape as a stage box's: `q` names the
    quantity its records are indexed under, `page` where it shows."""
    out: list[dict] = []
    p = d.get("pareto") if isinstance(d.get("pareto"), dict) else {}
    ours = p.get("ours")
    pts = ([x for k in ("latest", "history", "first") for x in (ours.get(k) or []) if isinstance(x, dict)]
           if isinstance(ours, dict) else [x for x in (ours or []) if isinstance(x, dict)])
    official = [x for x in pts if str(x.get("mode") or "").startswith("official")]  # model.ts isStandard
    refp = p.get("reference") if isinstance(p.get("reference"), dict) else {}
    ref_official = [x for x in (refp.get("points") or []) if isinstance(x, dict)
                    and str(x.get("mode") or "").startswith("official")]
    # the Overview tiles (app/src/pages/parts.ts keyFigures): the best official point of ours per metric, each with the
    # reference's newest official point at the same load and mode beside it when the page has one
    for label, key, unit, best in (("Best total tok/s/GPU", "tput_per_gpu", "tok/s/GPU", max),
                                   ("Best interactivity", "p90_intvty", "tok/s/user", max),
                                   ("Best TTFT", "p90_ttft", "s", min)):
        have = [x for x in official if isinstance(x.get(key), (int, float))]
        if not have:
            continue
        x = best(have, key=lambda y: y[key])
        same = [r for r in ref_official if r.get("conc") == x.get("conc") and r.get("mode") == x.get("mode")
                and isinstance(r.get(key), (int, float))]
        ref = max(same, key=lambda r: _when({"where": [str(r.get("tag"))]}) or 0) if same else None
        out.append({"page": "overview", "q": "tile", "title": f"{label}, ours, {x.get('conc')} users", "unit": unit,
                    "value": x[key], "test": "fixed",
                    "reference": {"engine": "vllm", "value": ref[key], "tag": ref.get("tag")} if ref else None})
    if not official:
        out.append({"page": "results", "q": "fixed", "title": "Standard result (fixed benchmark), ours", "value": None,
                    "note": "No standard result yet", "test": "fixed"})
    for conc in sorted({x.get("conc") for x in official if isinstance(x.get("conc"), int)}):
        x = max((y for y in official if y.get("conc") == conc), key=lambda y: _when({"where": [str(y.get("tag"))]}) or 0)
        out.append({"page": "results", "q": "fixed", "title": f"Standard result, ours, {conc} users", "test": "fixed",
                    "value": x.get("tput_per_gpu"), "from": {"run": x.get("tag"),
                                                             "t": _when({"where": [str(x.get("tag"))]})}})
    ex = d.get("extras") if isinstance(d.get("extras"), dict) else {}
    rel = ex.get("release") if isinstance(ex.get("release"), dict) else {}
    if rel.get("commit"):
        out.append({"page": "overview", "q": "release", "title": "Released engine", "value": rel["commit"],
                    "from": {"t": _t(rel.get("t"))}})
    rows = [r for r in ((ex.get("quality") or {}).get("rows") or []) if isinstance(r, dict)]
    for side, who in (("ours", "ours"), ("ref", "reference engine")):
        for bench in dict.fromkeys(str(r.get("bench")) for r in rows):
            got = [r for r in rows if str(r.get("bench")) == bench and isinstance(r.get(side), dict)
                   and r[side].get("measured_at")]
            if not got:
                continue
            r = max(got, key=lambda r: _t(r[side]["measured_at"]) or 0)
            out.append({"page": "correctness", "q": "quality", "title": f"{bench}, {who}",
                        "value": r[side].get("right"), "from": {"run": r[side].get("tag"), "t": _t(r[side]["measured_at"])},
                        # every session the rows show, an order-judged row's paired sessions too (rows[].ours.sessions)
                        "shown_text": " ".join(f"{t}|{bench}|" for x in got
                                               for t in [x[side].get("tag"), *(x[side].get("sessions") or [])] if t)})
    return out


def page_findings(rid: str, d: dict, hw: tuple | None, ev: dict) -> list[dict]:
    """empty and older_shown for an older run page's fields (page_fields), through comparable(). A model's page (the
    data service's own runs, source app_api: the Results page of a model) answers for every record of the model and
    hardware; a launcher run's page answers for the run's own records."""
    out = []
    model_page = d.get("source") == "app_api"
    ev = ev if model_page else {q: [e for e in rows if e.get("run") == rid] for q, rows in ev.items()}
    for f in page_fields(d):
        q, frm, where = f["q"], f.get("from") or {}, f"page {f['page']}"
        if q == "tile":  # ours shown without the reference's number from the same test, load and mode
            if f.get("reference") is None:
                refs = [e for e in ev.get("reference", []) + ev.get("fixed", [])
                        if comparable(f, e, hw, engine="reference")[0]]
                if refs:
                    rows = sorted(refs, key=lambda e: _when(e) or 0, reverse=True)
                    out.append({"kind": "no_reference", "run": rid, "stage": where, "field": f["title"],
                                "shown": {"value": f.get("value"), "unit": f.get("unit")}, "evidence_count": len(refs),
                                "evidence": [{k: e.get(k) for k in ("home", "run", "file", "t", "where", "conc")}
                                             for e in rows[:3]]})
            continue
        if f.get("value") in (None, ""):
            same = [e for e in ev.get(q, []) if comparable(f, e, hw)[0]]
            if same:
                rows = sorted(same, key=lambda e: _when(e) or 0, reverse=True)
                out.append({"kind": "empty", "run": rid, "stage": where, "field": f["title"],
                            "shown": {"value": None, "note": f.get("note")}, "evidence_count": len(same),
                            "evidence": [{k: e.get(k) for k in ("home", "run", "file", "t", "where")} for e in rows[:3]]})
            continue
        if not frm.get("t"):
            continue
        newer = [e for e in ev.get(q, []) if (_when(e) or 0) > float(frm["t"]) + 60
                 and (not frm.get("run") or e.get("run") != frm["run"])
                 and (q != "release" or e.get("value") != f["value"])
                 and comparable(f, e, hw, shown_text=f.get("shown_text", ""))[0]]
        if newer:
            out.append({"kind": "older_shown", "run": rid, "stage": where, "field": f["title"],
                        "shown": {"value": f.get("value"), "from": frm}, "evidence_count": len(newer),
                        "evidence": sorted(newer, key=lambda e: -(_when(e) or 0))[:3]})
    return out


def audit(base: str, home_list: list[Path] | None = None, get=None, status=None, launcher: str | None = None) -> dict:
    get = get or _get
    status = status or _status
    idx = Index()
    hs = home_list if home_list is not None else homes()
    for h in hs:
        idx.scan(h)
    listed = (get(base, "/app/stage-runs") or {}).get("runs") or []
    flag = (get(base, "/app/runs") or {}).get("runs") or []
    runs = {r["id"]: r for r in [*listed, *flag] if r.get("id")}
    findings, read = [], {}
    for rid, r in sorted(runs.items()):
        d = get(base, f"/app/runs/{rid}/stages")
        read[rid] = {"keys": sorted(d) if isinstance(d, dict) else None, "error": (d or {}).get("_error")}
        if not isinstance(d, dict) or d.get("_error"):
            findings.append({"kind": "unreadable", "run": rid, "stage": None, "field": "/stages",
                             "shown": (d or {}).get("_error"), "evidence": []})
            continue
        hwd = r.get("hardware") or d.get("hardware_spec") or {}
        run_d = d.get("run") if isinstance(d.get("run"), dict) else {}
        model = r.get("model") or run_d.get("model")
        hw = (model, (hwd or {}).get("gpu"), (hwd or {}).get("count")) if model and isinstance(hwd, dict) else None
        if hw is None or hw[1] is None:
            hw = Index._hw_from_name(rid)
        ev = idx.evidence.get(hw, {}) if hw else {}
        st = idx.stage_records.get(hw, {}) if hw else {}

        def proof(q: str, n: int = 5) -> list[dict]:
            rows = sorted(ev.get(q, []), key=lambda e: _t(e.get("t")) or 0, reverse=True)
            return [{k: e.get(k) for k in ("home", "run", "file", "t", "where")} for e in rows[:n]]

        shown_files = {_resolve(r.get("home"), (f.get("source") or {}).get("file"))
                       for s in d.get("stages") or [] for f in [s.get("key") or {}, *(s.get("findings") or [])]
                       if isinstance(f, dict) and isinstance(f.get("source"), dict) and f["source"].get("file")}
        for s in d.get("stages") or []:
            sid = s.get("id")
            shown = [("key", s.get("key"))] + [(f"finding:{f.get('title')}", f) for f in s.get("findings") or []]
            for field, f in shown:
                if not isinstance(f, dict):
                    continue
                title = f.get("title") or f.get("label") or ""
                empty = f.get("value") in (None, "", "not yet") or "not measured" in str(f.get("note") or "").lower()
                qs = [q for q, spec in QUANTITIES.items() if spec["titles"].search(title)]
                frm = f.get("from") if isinstance(f.get("from"), dict) else None
                text = " ".join(str(f.get(k) or "") for k in ("title", "label", "note", "context"))
                if not empty:
                    # (1) an older run's value shown while a newer measurement of the same quantity exists (the run's
                    # own first): from.t is when the shown value was measured
                    if frm and frm.get("t") and qs:
                        newer = [e for q in qs for e in ev.get(q, []) if (_when(e) or 0) > float(frm["t"]) + 60
                                 and e.get("run") != frm.get("run") and comparable(f, e, hw)[0]]
                        own = [e for e in newer if e.get("run") == rid]
                        if newer:
                            findings.append({"kind": "older_shown", "run": rid, "home": r.get("home"), "stage": sid,
                                             "field": title, "shown": {"value": f.get("value"), "from": frm},
                                             "own_run": bool(own), "evidence_count": len(newer),
                                             "evidence": sorted(own or newer, key=lambda e: -(_t(e.get("t")) or 0))[:3]})
                    # (2) a rate of ours shown without the reference engine's number from the same test
                    if OURS_RATE.search(str(f.get("unit") or "")) and not _reference_stated(f):
                        refs = [e for e in ev.get("reference", []) if comparable(f, e, hw, engine="reference")[0]]
                        same = [e for e in refs if (frm or {}).get("run") in (e.get("run"), None)] or refs
                        if same:
                            findings.append({"kind": "no_reference", "run": rid, "home": r.get("home"), "stage": sid,
                                             "field": title, "shown": {"value": f.get("value"), "unit": f.get("unit")},
                                             "evidence_count": len(same), "evidence": same[:3]})
                    # (2b) ours paired with the reference of another test, unless the field says it is another test
                    ref = f.get("reference") if isinstance(f.get("reference"), dict) else None
                    if ref and f.get("test") and ref.get("test") and ref["test"] != f["test"] and \
                            "different test" not in str(f.get("note") or "").lower():
                        findings.append({"kind": "reference_other_test", "run": rid, "home": r.get("home"),
                                         "stage": sid, "field": title,
                                         "shown": {"test": f["test"], "reference_test": ref["test"]}, "evidence": []})
                    # (3) a per-step time shown without its scenario (users and context length)
                    if str(f.get("unit") or "") in ("ms", "s") and PER_STEP.search(text) and not (
                            USERS.search(text) and CONTEXT.search(text)):
                        findings.append({"kind": "no_scenario", "run": rid, "home": r.get("home"), "stage": sid,
                                         "field": title, "shown": {"value": f.get("value"), "note": f.get("note")},
                                         "missing": [w for w, rx in (("users", USERS), ("context", CONTEXT))
                                                     if not rx.search(text)], "evidence": []})
                if empty:
                    for q in qs:
                        same = [e for e in ev.get(q, []) if comparable(f, e, hw)[0]]
                        if same:
                            own = [e for e in same if e.get("run") == rid]
                            rows = sorted(same, key=lambda e: _t(e.get("t")) or 0, reverse=True)
                            findings.append({"kind": "empty", "run": rid, "home": r.get("home"), "stage": sid,
                                             "field": title, "shown": {k: f.get(k) for k in ("value", "note")},
                                             "own_run": bool(own), "evidence_count": len(same),
                                             "evidence": [{k: e.get(k) for k in ("home", "run", "file", "t", "where")}
                                                          for e in (own[:3] + rows)[:5]]})
                    continue
                src = f.get("source") or {}
                if not src and f.get("kind") in ("measured", "calculated"):
                    findings.append({"kind": "unsourced", "run": rid, "home": r.get("home"), "stage": sid,
                                     "field": title, "shown": f.get("value"), "evidence": []})
                sf = src.get("file") if isinstance(src, dict) else None
                if sf and qs and f"runs/{rid}/" not in str(sf):  # a run's own measurement on its own page is not stale
                    home = Path(r.get("home") or MAIN)
                    p = Path(sf) if Path(sf).is_absolute() else home / sf
                    mt = p.stat().st_mtime if p.exists() else None
                    newer = [e for q in qs for e in ev.get(q, []) if mt and (_when(e) or 0) > mt + 60
                             and str(p) not in str(e.get("file"))
                             and _file_of(e) not in shown_files]  # a newer record shown beside it, labelled: met
                    shown_text = _text(str(p)) if newer else ""
                    keys = _shown_keys(shown_text, f.get("value")) if newer else set()
                    newer = [e for e in newer if comparable(f, e, hw, shown_text=shown_text, shown_keys=keys)[0]]
                    if newer:
                        findings.append({"kind": "stale", "run": rid, "home": r.get("home"), "stage": sid,
                                         "field": title, "shown": {"value": f.get("value"), "file": sf},
                                         "evidence_count": len(newer),
                                         "evidence": sorted(newer, key=lambda e: -(_t(e.get("t")) or 0))[:3]})
            key = s.get("key") if isinstance(s.get("key"), dict) else {}
            shows = key.get("value") not in (None, "") or any(
                isinstance(f, dict) and f.get("value") not in (None, "") for f in s.get("findings") or [])
            if s.get("state") in ("skipped", "not_started", "waiting") and st.get(sid) and not (shows and (
                    key.get("from") or s.get("own_key") is not None or key.get("source"))):
                # lane U's schema: a stage that shows the model's evidence carries key.from (the run's own key moves to
                # own_key); a stage that shows nothing while records exist is a gap
                others = [e for e in st[sid] if e.get("run") != rid and comparable(None, e, hw)[0]]
                if others:
                    findings.append({"kind": "stage_elsewhere", "run": rid, "home": r.get("home"), "stage": sid,
                                     "field": f"stage {sid} ({s.get('label')})", "shown": s.get("state"),
                                     "evidence_count": len(others),
                                     "evidence": sorted(others, key=lambda e: -(_t(e.get("t")) or 0))[:5]})
        if not d.get("fixed_points") and ev.get("fixed"):
            findings.append({"kind": "empty", "run": rid, "home": r.get("home"), "stage": "v4", "field": "fixed_points",
                             "shown": [], "evidence_count": len(ev["fixed"]), "evidence": proof("fixed")})
        tg = d.get("targets") or {}
        if not (tg.get("items") if isinstance(tg, dict) else tg) and ev.get("targets"):
            findings.append({"kind": "empty", "run": rid, "home": r.get("home"), "stage": None, "field": "targets",
                             "shown": tg, "evidence_count": len(ev["targets"]), "evidence": proof("targets")})
        # (4) a stage shown with nothing measured anywhere while kernel measurements or gated variants exist for it
        for s in d.get("stages") or []:
            sid, key = s.get("id"), s.get("key") if isinstance(s.get("key"), dict) else {}
            nothing = key.get("value") in (None, "") and not any(
                isinstance(f, dict) and f.get("value") not in (None, "") for f in s.get("findings") or [])
            kinds = [e for e in st.get(sid, []) if str(e.get("kind") or "").startswith(("kernel", "variant gate"))
                     and comparable(None, e, hw)[0]]
            if nothing and kinds:
                findings.append({"kind": "not_measured_but_exists", "run": rid, "home": r.get("home"), "stage": sid,
                                 "field": f"stage {sid}: nothing shown", "shown": key or None,
                                 "evidence_count": len(kinds), "evidence": kinds[:5]})
        # order: a stage done without the stage it builds on, for this model + hardware
        done = {s.get("id") for s in d.get("stages") or [] if s.get("state") in ("done", "running")}
        need = {"v1": ("v0", "latency"), "v2": ("v1", "profile"), "v3": ("v1", "profile")}
        for later, (earlier, q) in need.items():
            if later in done and not ev.get(q) and earlier not in done:
                findings.append({"kind": "order", "run": rid, "home": r.get("home"), "stage": later,
                                 "field": f"{later} without {earlier}",
                                 "shown": f"{later} done; no {earlier} record ({q}) for {hw}", "evidence": []})
    # the older run pages: every run the data service lists (/app/runs) and the launcher's (/v1/runs)
    details = {rid: (base, f"/app/runs/{rid}") for rid in runs}
    if launcher:
        for r in (get(launcher, "/v1/runs") or {}).get("runs") or []:
            if r.get("id") and r["id"] not in {x["id"] for x in flag}:
                details[r["id"]] = (launcher, f"/v1/runs/{r['id']}")
    for rid, (b, path) in sorted(details.items()):
        d = get(b, path)
        if not isinstance(d, dict) or d.get("_error") or not (d.get("pareto") or d.get("extras")):
            continue
        hwd = d.get("hardware") if isinstance(d.get("hardware"), dict) else {}
        hw = (d.get("model"), hwd.get("gpu"), hwd.get("count")) if d.get("model") else Index._hw_from_name(rid)
        read.setdefault(rid, {})["page"] = path
        findings += page_findings(rid, d, hw, idx.evidence.get(hw, {}) if hw else {})
    findings += routes(base, sorted(runs), get, status)
    uniq = {}
    for f in findings:
        f["id"] = hashlib.sha256(json.dumps([f["kind"], f["run"], f["stage"], f["field"]]).encode()).hexdigest()[:12]
        uniq.setdefault(f["id"], f)
    findings = list(uniq.values())
    counts = defaultdict(int)
    for f in findings:
        counts[f["kind"]] += 1
    return {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "base": base, "service": service(base) if get is _get else None,
            "homes": [str(h) for h in hs],
            "runs_read": len(runs), "records": {f"{k[0]} {k[1]}x{k[2]}": {q: len(v) for q, v in qs.items()}
                                                for k, qs in idx.evidence.items() if k and k[0]},
            "stage_records": {f"{k[0]} {k[1]}x{k[2]}": {s: len(v) for s, v in ss.items()}
                              for k, ss in idx.stage_records.items() if k and k[0]},
            "files_skipped": idx.files_skipped, "read": read, "counts": dict(counts), "findings": findings}


def summary(rep: dict, new: set[str] | None) -> str:
    lines = [f"# App completeness audit {rep['t']}", "",
             f"{rep['runs_read']} runs read from {rep['base']}"
             + (f" (pid {rep['service'].get('pid')}, started {rep['service'].get('started')}, {rep['service'].get('cwd')} at "
                f"{rep['service'].get('head')})" if (rep.get('service') or {}).get('pid') else "")
             + f"; records from {len(rep['homes'])} homes. "
             f"Findings: {sum(rep['counts'].values())} ({', '.join(f'{k} {v}' for k, v in sorted(rep['counts'].items())) or 'none'})"
             + (f"; new since the last audit: {len(new)}" if new is not None else "")
             + (f"; blocking gaps closed by the app: " + ", ".join(
                 f"{g['run']} {g['gap']} by {g['by']['run']} {g['by']['ref']}" if "run" in g else f"error {g.get('error')}"
                 for g in rep["gaps_closed"]) if rep.get("gaps_closed") else "") + ".", ""]
    by = defaultdict(list)
    for f in rep["findings"]:
        by[(f["kind"], f["stage"], f["field"])].append(f)
    for (kind, stage, field), fs in sorted(by.items(), key=lambda x: (x[0][0], str(x[0][1]), x[0][2])):
        ex = fs[0].get("evidence") or []
        own = sorted(f["run"] for f in fs if f.get("own_run"))
        lines.append(f"- {kind} | {stage} | {field}: {len(fs)} run(s) ({', '.join(sorted(f['run'] for f in fs))[:300]})"
                     + (f"; the run's OWN records hold it: {', '.join(own)}" if own else "")
                     + (f"; e.g. {ex[0].get('file')}" if ex else ""))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arc.audit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8450", help="the data service (lane U's app_api)")
    ap.add_argument("--launcher", default="http://127.0.0.1:8431",
                    help="the launcher (/v1/runs: its runs' older pages); empty: none")
    ap.add_argument("--out", default=str(MAIN / "logs" / "audit"))
    ap.add_argument("--strict", action="store_true", help="exit 1 when there is any finding")
    ap.add_argument("--close-gaps", action="store_true",
                    help="first close the blocking gaps whose record has appeared (arc/gaps.py close_all), as the app: "
                         "only the 30-min audit loop on main's code passes it; without it the audit writes to no run")
    ap.add_argument("--read-only", action="store_true",
                    help="write nothing to any run, even with --close-gaps (the default without --close-gaps; kept for "
                         "the merge train's suite tool, which passes it)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prev = out / "latest.json"
    before = None
    if prev.exists():
        try:
            before = {f["id"] for f in json.loads(prev.read_text())["findings"]}
        except (ValueError, KeyError):
            before = None
    closed = []
    try:  # blocking gaps whose record has appeared close themselves (arc/gaps.py): the app's act, before the audit reads;
        # only when asked (--close-gaps): an audit run by hand or by a test of a commit never writes to a real run
        if args.close_gaps and not args.read_only:
            from arc import gaps
            closed = gaps.close_all(homes())
    except Exception as e:  # noqa: BLE001 - said in the report, the audit goes on
        closed = [{"error": f"{type(e).__name__}: {e}"[:300]}]
    rep = audit(args.base, launcher=args.launcher or None)
    rep["gaps_closed"] = closed
    new = {f["id"] for f in rep["findings"]} - before if before is not None else None
    rep["new"] = sorted(new) if new is not None else None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps(rep, indent=1, default=str))
    md = summary(rep, new)
    (out / f"{stamp}.md").write_text(md)
    prev.write_text(json.dumps(rep, indent=1, default=str))
    print(md, end="")
    print(out / f"{stamp}.json")
    return 1 if args.strict and rep["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
