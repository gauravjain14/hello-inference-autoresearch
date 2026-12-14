"""The load generator (named loadgen, not harness, so it never shadows inference-observe's `harness` package
in the containers): the load harness, run identically against the reference engine and Resin (stdlib only; runs in the containers).

AgentX: the official harness (agentx-harness==1.0.14), InferenceX's replay flags (infx/bench/agentic/replay.py):
fast mode = AIPERF_EXPERIMENTAL_FAST (--warmup-requests-per-lane 1), durations under 900 s need --unsafe-override,
and --max-context-length = InferenceX's AIPERF_MAX_CONTEXT_LENGTH, which drops whole traces whose recorded peak
context exceeds the model's window (used when the model's context is below the corpus peaks).
fixed: aiperf synthetic ISL/OSL (with optional spreads), ignore_eos. mix: a distribution of ISL/OSL shapes.
trace: an uploaded mooncake-format trace. Each arrives at a concurrency, at a rate or (a trace) on its own timestamps:
spec.Workload.arrival, docs/workload_slo.md.

Reliability (run spec `reliability`, passed to the jobs as a dict; RELIABILITY holds the defaults): before each load
the server must answer its readiness URLs; during a load the engine process must stay alive and its health URL must
not fail every check for `unhealthy_after_s`; a load ends at its deadline. Each such end is a classified failure on
the load, never an exception, so the points already measured are kept. run_point re-runs a point on a restarted
server (Server) when the engine died or stopped answering, at most `server_restarts` times per job and only when the
time left fits a restart and the load. Every engine failure is listed in Server.failures: a restart saves the data,
the failure still counts against the engine (arc/orchestrator.py judge, the reliability line).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

AGENTX = "/opt/agentx/bin/agentx"
AIPERF = "/opt/agentx/bin/aiperf"
DATASET = "semianalysis_cc_traces_weka_062126"
DATASETS = ("semianalysisai/cc-traces-weka-062126",)
FULL_CONTEXT = 1_000_000  # models with at least this window replay every trace (InferenceX passes no cap)
ENGINE_FAILURES = ("engine_exited", "engine_unresponsive")  # the engine's own: a restart may save the data, not the verdict
RELIABILITY = {"server_restarts": 1, "health_every_s": 30, "health_timeout_s": 10, "unhealthy_after_s": 180,
               "ready_timeout_s": 300, "allowance_s": None, "load_ceiling_s": None, "stall_s": 1200}
# the harness's progress lines (warm-up and measured phases): requests returned so far
PROGRESS = re.compile(r"Phase (\w+) progress \| returned=(\d+)/(\d+)")
PROGRESS_EVERY_S = 30.0
RESERVE_S = 300  # a container's last seconds: stop the server, collect the files, return the result
POLL_S = 5.0
_DS_CHECK = ("import sys; from datasets import load_dataset; "
             "[print(n, len(load_dataset(n, split='train'))) for n in sys.argv[1:]]")


def datasets_ready(log=print) -> dict:
    """The AgentX corpus must load offline from the arc-hf-cache volume; warm it online once if it doesn't."""
    off = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    p = subprocess.run(["/opt/agentx/bin/python", "-c", _DS_CHECK, *DATASETS], env=off, capture_output=True,
                       text=True)
    if p.returncode == 0:
        return {"offline": True, "out": p.stdout.strip()}
    log(f"[harness] corpus not loadable offline, warming online: {p.stderr[-400:]}")
    on = {**os.environ, "HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}
    q = subprocess.run(["/opt/agentx/bin/python", "-c", _DS_CHECK, *DATASETS], env=on, capture_output=True, text=True)
    if q.returncode != 0:
        raise RuntimeError("AgentX corpus not loadable even online:\n" + q.stderr[-1500:])
    return {"offline": False, "warmed": True, "out": q.stdout.strip()}


def argv(*, url: str, model: str, tokenizer: str, conc: int, duration: int, mode: str, workload: dict,
         context: int | None, out_dir: str, metrics_url: str | None, trace_file: str | None) -> list[str]:
    kind = workload.get("kind", "agentx")
    if kind == "agentx":
        a = [AGENTX, "profile", "--url", url, "--model", model, "--tokenizer", tokenizer,
             "--concurrency", str(conc), "--benchmark-duration", str(duration), "--tokenizer-trust-remote-code"]
        if mode == "fast":
            a += ["--warmup-requests-per-lane", "1"]
        if context and context < FULL_CONTEXT:
            a += ["--max-context-length", str(context)]
        if metrics_url:
            a += ["--server-metrics", metrics_url]
        a += ["--output-artifact-dir", out_dir]
        if duration < 900:
            a.append("--unsafe-override")
        a += ["--public-dataset", DATASET]
        return a
    a = [AIPERF, "profile", "--url", url, "--model", model, "--tokenizer", tokenizer, "--tokenizer-trust-remote-code",
         "--endpoint-type", "chat", "--streaming", *_arrival(workload, conc, duration),
         "--output-artifact-dir", out_dir, "--extra-inputs", "ignore_eos:true"]
    if kind == "fixed":
        sd = {k: str(float(workload.get(k) or 0)) for k in ("isl_std", "osl_std")}
        a += ["--isl", str(workload["isl"]), "--synthetic-input-tokens-stddev", sd["isl_std"],
              "--osl", str(workload["osl"]), "--prompt-output-tokens-stddev", sd["osl_std"],
              "--warmup-request-count", str(conc)]
    elif kind == "mix":
        a += ["--sequence-distribution", ";".join(
            f"{b['isl']}|{float(b.get('isl_std') or 0)},{b['osl']}|{float(b.get('osl_std') or 0)}:{100 * b['share']}"
            for b in workload["lengths"]), "--warmup-request-count", str(conc)]
    elif kind == "trace":
        a += ["--custom-dataset-type", "mooncake_trace", "--input-file",
              sent_trace(trace_file or "/tmp/trace.jsonl", workload)]
    if metrics_url:
        a += ["--server-metrics", metrics_url]
    return a


def _replay():
    """infra/launcher/replay.py: a file beside this one in the containers, a package module here."""
    try:
        import replay
    except ImportError:
        from infra.launcher import replay
    return replay


SENT = ".sent.jsonl"


def sent_trace(trace_file: str, workload: dict) -> str:
    """The trace as aiperf must be given it, written beside it: every later turn of a conversation holds only its new
    part (replay.new_parts). Every load of a trace comes through here: the engine's, the reference's, the diagnostic
    pass's. A trace that is not there is left for aiperf to report."""
    f = Path(trace_file)
    if not f.exists():
        return trace_file
    rows, done = _replay().new_parts([json.loads(x) for x in f.read_text().splitlines() if x.strip()],
                                     workload.get("turns") or "auto")
    out = Path(str(f) + SENT)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(str(out) + ".info").write_text(json.dumps(done))
    return str(out)


def replayed(a: list[str]) -> dict | None:
    """After a load: every replayed prompt against the length its row says (replay.check). None: not a trace load.
    {"why": None} means they match; any other `why` says what was replayed instead, and the load measured nothing."""
    if "mooncake_trace" not in a or "--input-file" not in a:
        return None
    sent, art = Path(a[a.index("--input-file") + 1]), Path(a[a.index("--output-artifact-dir") + 1])
    if not str(sent).endswith(SENT) or not sent.exists():
        return {"why": f"the trace that was replayed ({sent.name}) is not one this harness prepared"}
    done = json.loads(Path(str(sent) + ".info").read_text())
    lines: list = []
    for f in sorted(art.rglob("profile_export.jsonl"))[:1]:
        for x in f.read_text().splitlines():
            try:
                lines.append(json.loads(x))
            except ValueError:
                lines.append(None)
    why, info = _replay().check(lines, [json.loads(x) for x in sent.read_text().splitlines() if x.strip()])
    return {**done, **info, "why": why}


def _arrival(workload: dict, conc: int, duration: int) -> list[str]:
    """How requests arrive (spec.Workload.arrival), each limit stated to aiperf. aiperf switches a trace whose first row
    has a timestamp to its own schedule unless told otherwise (aiperf/config/flags/_converter_profiling.py,
    _maybe_auto_promote_trace), so a trace at a concurrency or a rate says --no-fixed-schedule; and in a schedule
    replay --concurrency would hold arrivals back and --benchmark-duration would cut the trace, so those are passed
    only when the workload sets them (max_in_flight, duration_s)."""
    arrival, trace = workload.get("arrival") or "concurrency", workload.get("kind") == "trace"
    if arrival == "timestamps":
        a = ["--fixed-schedule", "--fixed-schedule-auto-offset"]
        if workload.get("max_in_flight"):
            a += ["--concurrency", str(workload["max_in_flight"])]
        if workload.get("duration_s"):
            a += ["--benchmark-duration", str(workload["duration_s"])]
        return a
    a = ["--no-fixed-schedule"] if trace else []
    if arrival == "rate":
        rate = dict(zip(workload["conc"], workload["rates"]))[conc]
        a += ["--request-rate", str(float(rate)), "--arrival-pattern", workload.get("pattern") or "poisson"]
        if workload.get("burstiness"):
            a += ["--arrival-smoothness", str(float(workload["burstiness"]))]
    return a + ["--concurrency", str(conc), "--benchmark-duration", str(duration)]


def windowed(workload: dict, seconds: int) -> dict:
    """The workload for a short load window (the diagnostic pass): a timestamp replay is cut at the window, since its
    command otherwise replays the whole trace; every other arrival already runs for the duration it is given."""
    return {**workload, "duration_s": seconds} if workload.get("arrival") == "timestamps" else workload


def schedule(workload: dict, trace_file: str | None) -> dict:
    """points.point()'s arrival-check arguments: the trace of a timestamp replay and the tolerance, else none."""
    if workload.get("arrival") != "timestamps" or not trace_file:
        return {}
    return {"schedule": Path(trace_file), "arrival_tol": float(workload.get("arrival_tolerance") or 0.01),
            "arrival_cut_s": workload.get("duration_s")}


def settings(given: dict | None) -> dict:
    """The run's reliability settings over the defaults (unknown keys are kept, None keeps a default)."""
    return {**RELIABILITY, **{k: v for k, v in (given or {}).items() if v is not None}}


def _failure(cls: str, t0: float, detail: str) -> dict:
    now = time.time()
    return {"class": cls, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "t": round(now, 1),
            "after_s": round(now - t0, 1), "detail": detail}


def healthy(url: str, timeout_s: float = 10.0) -> bool:
    """`url` answers 200 within the timeout."""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def ready(urls: list[str], alive=None, timeout_s: float = 300.0, every_s: float = 2.0) -> dict | None:
    """Readiness before a load: every URL answers 200. None when ready, else the classified failure."""
    t0 = time.time()
    while True:
        if alive is not None and not alive():
            return _failure("engine_exited", t0, "the engine process had exited before the load")
        if all(healthy(u) for u in urls):
            return None
        if time.time() - t0 >= timeout_s:
            return _failure("engine_unresponsive", t0, f"not ready: {', '.join(urls)} did not all answer 200 "
                                                       f"within {timeout_s:.0f} s")
        time.sleep(every_s)


def _end(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def returned(path: str, tail_bytes: int = 65536) -> tuple[str, int] | None:
    """The harness's latest progress, (phase, requests returned), from the end of its output; None before the first."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - tail_bytes))
            hits = PROGRESS.findall(fh.read().decode(errors="replace"))
    except OSError:
        return None
    return (hits[-1][0], int(hits[-1][1])) if hits else None


def progress_of(path: str, tail_bytes: int = 65536) -> dict | None:
    """The harness's latest progress line as {phase, returned, total}; None before the first."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - tail_bytes))
            hits = PROGRESS.findall(fh.read().decode(errors="replace"))
    except OSError:
        return None
    return {"phase": hits[-1][0], "returned": int(hits[-1][1]), "total": int(hits[-1][2])} if hits else None


def _live_load():
    """infra/launcher/live_load.py, as this module was imported: a package module here, a top-level one in a job's
    container (LIB on the path)."""
    if __package__:
        from infra.launcher import live_load
    else:
        import live_load
    return live_load


_MISSING_PKGS_RE = re.compile(
    r"requires the following packages that were not found in your environment:\s*([^\n.]+)"
)
_NO_MODULE_RE = re.compile(r"No module named ['\"]([A-Za-z0-9_.-]+)['\"]")


def _parse_missing_pkgs(err: str) -> list[str]:
    """Extract missing Python package names from transformers/ImportError diagnostics."""
    pkgs: list[str] = []
    for m in _MISSING_PKGS_RE.finditer(err):
        for tok in re.split(r"[,\s]+", m.group(1).strip()):
            tok = tok.strip("`'\".,;")
            if tok and re.match(r"^[A-Za-z0-9_.-]+$", tok) and tok not in pkgs:
                pkgs.append(tok)
    if not pkgs:
        for m in _NO_MODULE_RE.finditer(err):
            tok = m.group(1).split(".")[0]
            if tok and tok not in pkgs:
                pkgs.append(tok)
    return pkgs


def ensure_tokenizer_ready(tokenizer: str, log=print) -> dict[str, str]:
    """Ensure /opt/agentx can load a checkpoint's custom tokenizer (e.g. dynamic_module_utils deps like xgrammar).

    Returns extra env vars (if any) to pass to aiperf/agentx. Zero-op for standard tokenizers.
    """
    py = "/opt/agentx/bin/python"
    if not tokenizer or not os.path.exists(py) or not os.path.exists(tokenizer):
        return {}
    probe = [py, "-c",
             "import sys; from transformers import AutoTokenizer; "
             "AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)",
             tokenizer]
    off = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    r = subprocess.run(probe, env=off, capture_output=True, text=True)
    if r.returncode == 0:
        return {}
    pkgs = _parse_missing_pkgs((r.stderr or "") + "\n" + (r.stdout or ""))
    if pkgs:
        log(f"[harness] tokenizer {tokenizer} needs missing package(s) in /opt/agentx: {', '.join(pkgs)}")
        pip = "/opt/agentx/bin/pip"
        if os.path.exists(pip):
            inst = subprocess.run([pip, "install", "-q", *pkgs], capture_output=True, text=True)
        else:
            inst = subprocess.run(["uv", "pip", "install", "-q", "--python", py, *pkgs], capture_output=True, text=True)
        if inst.returncode == 0:
            r2 = subprocess.run(probe, env=off, capture_output=True, text=True)
            if r2.returncode == 0:
                log(f"[harness] installed {', '.join(pkgs)} into /opt/agentx; tokenizer verified")
                return {}
        else:
            log(f"[harness] pip install {' '.join(pkgs)} failed ({inst.returncode}): {(inst.stderr or '')[-300:]}")
    # Fallback: expose the container's own site-packages (which already serve the model) behind /opt/agentx
    import site
    host_sites = [p for p in (site.getsitepackages() if hasattr(site, "getsitepackages") else []) if os.path.isdir(p)]
    if host_sites:
        prev = os.environ.get("PYTHONPATH", "")
        extra_pp = os.pathsep.join([p for p in [prev, *host_sites] if p])
        r3 = subprocess.run(probe, env={**off, "PYTHONPATH": extra_pp}, capture_output=True, text=True)
        if r3.returncode == 0:
            log("[harness] tokenizer verified using container site-packages fallback")
            return {"PYTHONPATH": extra_pp}
    return {}


_AIPERF_INIT_RACE = "has no attribute '_conversation_cache'"
_AIPERF_WARMUP_ABORT = "Run aborted (warmup_failure)"


def _patch_aiperf_conversation_cache(log=print) -> None:
    """Fix agentx-harness 1.0.14 / aiperf Worker._conversation_cache startup AttributeError in /opt/agentx.

    Idempotent in-place patch inside the running container's /opt/agentx venv so every worker
    initializes `_conversation_cache = {}` before any request arrives (no image rebuild required).
    """
    root = Path("/opt/agentx/lib")
    if not root.is_dir():
        return
    try:
        for p in root.glob("python*/site-packages/aiperf/**/*.py"):
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "_conversation_cache" not in txt or "getattr(self, '_conversation_cache'" in txt:
                continue
            if "self._conversation_cache" in txt and "class " in txt and "def __init__(" in txt:
                if "self._conversation_cache:" not in txt and "self._conversation_cache =" not in txt:
                    continue
                # Guard any read of self._conversation_cache before on_start completes
                patched = txt.replace(
                    "self._conversation_cache.get(",
                    "getattr(self, '_conversation_cache', {}).get(",
                ).replace(
                    "in self._conversation_cache",
                    "in getattr(self, '_conversation_cache', {})",
                )
                if patched != txt:
                    p.write_text(patched, encoding="utf-8")
                    log(f"[harness] patched aiperf _conversation_cache startup guard in {p.name}")
    except Exception as e:  # noqa: BLE001
        log(f"[harness] aiperf startup guard skipped: {type(e).__name__}: {e}")


def _has_aiperf_init_race(stdout_path: str) -> bool:
    """Detect agentx-harness 1.0.14's 1ms startup race (Worker._conversation_cache not yet initialized)."""
    try:
        text = Path(stdout_path).read_text(errors="replace")
    except OSError:
        return False
    return _AIPERF_INIT_RACE in text and _AIPERF_WARMUP_ABORT in text


def run(a: list[str], out_dir: str, env_extra: dict | None = None, alive=None, log=print, *,
        health_url: str | None = None, deadline: float | None = None, rel: dict | None = None,
        hard_deadline: float | None = None) -> dict:
    """Run the harness. It is stopped, and the end classified in `failure`, when `alive()` turns False
    (engine_exited), when `health_url` failed every check for rel["unhealthy_after_s"] (engine_unresponsive), or at
    `deadline`, epoch seconds (load_overran). With a `hard_deadline` later than `deadline`, a load past its deadline
    runs on while the harness still returns requests (its progress lines), and stops on a stall (none returned for
    rel["stall_s"]) or at the hard deadline, saying which; `extended_s` is how long it ran past `deadline`. Returns rc,
    minutes, stdout, tail, failure (None when none), extended_s and `replay`: for a trace, how its replayed prompts
    compare with the recorded ones (None for other loads)."""
    rel = settings(rel)
    os.makedirs(out_dir, exist_ok=True)
    _patch_aiperf_conversation_cache(log=log)
    tok_env: dict[str, str] = {}
    if "--tokenizer" in a:
        idx = a.index("--tokenizer")
        if idx + 1 < len(a):
            tok_env = ensure_tokenizer_ready(a[idx + 1], log=log)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", **tok_env, **(env_extra or {})}
    max_attempts = 8
    stdout_path = f"{out_dir}/harness.stdout"
    stderr_path = f"{out_dir}/harness.stderr"
    artifacts_dir = f"{out_dir}/aiperf_artifacts"
    for attempt in range(1, max_attempts + 1):
        t0 = time.time()
        failure, next_check, bad_since = None, t0 + rel["health_every_s"], None
        seen, seen_at, noted, read_at = None, t0, 0.0, 0.0  # the harness's latest progress, and when it last moved
        race_hit = False
        with open(stdout_path, "w") as fo, open(stderr_path, "w") as fe:
            p = subprocess.Popen(a, stdout=fo, stderr=fe, env=env)
            while p.poll() is None:
                time.sleep(POLL_S)
                now = time.time()
                if alive is not None and not alive():
                    failure = _failure("engine_exited", t0, "the engine process exited during the load")
                elif health_url and now >= next_check:
                    next_check = now + rel["health_every_s"]
                    if healthy(health_url, rel["health_timeout_s"]):
                        bad_since = None
                    else:
                        bad_since = bad_since or now
                        if now - bad_since >= rel["unhealthy_after_s"]:
                            failure = _failure("engine_unresponsive", t0, f"{health_url} failed every check for "
                                                                          f"{now - bad_since:.0f} s")
                # Catch agentx-harness 1.0.14 startup race early so it neither fails c=16 nor hangs 80 min on teardown.
                if failure is None and now - t0 <= 120 and _has_aiperf_init_race(stdout_path):
                    race_hit = True
                    _end(p)
                    break
                if hard_deadline is not None and now - read_at >= PROGRESS_EVERY_S:  # followed from the start
                    read_at, got = now, returned(stdout_path)
                    if got != seen:
                        seen, seen_at = got, now
                if failure is None and deadline is not None and now >= deadline and p.poll() is None:
                    still = hard_deadline is not None and now < hard_deadline and now - seen_at < rel["stall_s"]
                    if still and now - noted >= 600:
                        noted = now
                        log(f"[harness] {now - deadline:.0f} s past the allowance; still returning requests ({seen}, the last "
                            f"{now - seen_at:.0f} s ago): running on, at most until {hard_deadline - t0:.0f} s")
                    if not still:
                        if hard_deadline is None:
                            why = f"the load was still running at its limit, {deadline - t0:.0f} s after it started"
                        elif now >= hard_deadline:
                            why = (f"the load was still running at its hard ceiling, {hard_deadline - t0:.0f} s after it "
                                   f"started ({now - deadline:.0f} s past its allowance; last progress {seen})")
                        else:
                            why = (f"no request returned for {now - seen_at:.0f} s past the allowance (a stall; last "
                                   f"progress {seen}), {now - t0:.0f} s after it started")
                        failure = _failure("load_overran", t0, why)
                if failure:
                    _end(p)
                    break
        out = Path(stdout_path).read_text(errors="replace")
        err = Path(stderr_path).read_text(errors="replace")
        if failure is None and (race_hit or (p.returncode != 0 and _AIPERF_INIT_RACE in out and _AIPERF_WARMUP_ABORT in out)):
            if attempt < max_attempts:
                delay = min(15, 3 + 2 * attempt)
                log(f"[harness] aiperf _conversation_cache startup race on attempt {attempt}/{max_attempts}; retrying in {delay} s")
                import shutil
                shutil.rmtree(artifacts_dir, ignore_errors=True)
                time.sleep(delay)
                continue
        log(f"[harness] rc={p.returncode} in {(time.time() - t0) / 60:.1f} min"
            + (f"; stopped: {failure['class']}: {failure['detail']}" if failure else ""))
        back = replayed(a) if p.returncode == 0 and failure is None else None  # a load that broke is already no measurement
        if back and back["why"]:
            log(f"[harness] {back['why']}")
        return {"rc": p.returncode, "minutes": round((time.time() - t0) / 60, 2), "stdout": out + "\n" + err,
                "tail": (out + err)[-3000:], "failure": failure, "replay": back,
                "extended_s": round(max(0.0, time.time() - deadline), 1) if deadline is not None and hard_deadline else 0.0}


class Server:
    """The engine the loads run against. `start(n)` starts it (n = restarts so far) and returns (process, seconds to
    ready); `stop(process)` stops it. Restarted at most rel["server_restarts"] times in a job."""

    def __init__(self, start, stop, health_url: str, ready_urls: list[str], rel: dict | None = None, log=print):
        self._start, self._stop, self.log = start, stop, log
        self.health_url, self.ready_urls, self.rel = health_url, ready_urls, settings(rel)
        self.proc, self.ready_s, self.restarts, self.failures = None, None, 0, []
        self.fresh_starts: list[dict] = []  # fresh(): one per standard-mode load, not crash restarts

    def start(self) -> float:
        self.proc, self.ready_s = self._start(self.restarts)
        return self.ready_s

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None:
            self._stop(self.proc)

    def fresh(self, label: str) -> float:
        """A fresh server for the next load, as InferenceX starts one per load (run.py:79-87): the same start as a
        restart, with `label` in place of the restart number, and not counted against the crash-restart limit."""
        self.stop()
        t = time.time()
        self.proc, self.ready_s = self._start(label)
        self.fresh_starts.append({"label": label, "ready_s": round(time.time() - t, 1)})
        self.log(f"[harness] fresh server for {label} in {time.time() - t:.0f} s")
        return self.ready_s

    def restart(self) -> float:
        self.stop()
        self.restarts += 1
        t = time.time()
        self.start()
        self.log(f"[harness] server restarted ({self.restarts} of {self.rel['server_restarts']}) in "
                 f"{time.time() - t:.0f} s")
        return self.ready_s


def each_load(server: Server, conc: list[int], fresh: bool, one) -> str | None:
    """one(c) for every load in order. With `fresh` (the fixed benchmark), each load first gets a server started for it
    (server.fresh), as InferenceX does; a start that fails ends the loads there. Returns why they ended early, or None."""
    for c in conc:
        if fresh:
            try:
                server.fresh(f"fresh-c{c}")
            except Exception as e:  # noqa: BLE001 - no load runs on a server that is not fresh
                return f"c{c}: the fresh server for this load did not start: {type(e).__name__}: {e}"[:600]
        one(c)
    return None


def _set_aside(d: str) -> str:
    """A failed attempt's folder keeps its files under a new name; nothing is removed. An engine that had already died
    when its load was about to start left no folder: an empty one is kept, so the attempt still shows."""
    os.makedirs(d, exist_ok=True)
    n = 1
    while os.path.exists(f"{d}.attempt-{n}"):
        n += 1
    os.rename(d, f"{d}.attempt-{n}")
    return f"{d}.attempt-{n}"


def run_point(server: Server, conc: int, d: str, argv, measure, *, duration_s: int, container_end: float,
              env_extra: dict | None = None, log=print, live: dict | None = None) -> dict:
    """One load at `conc` against `server`; argv(d) is the harness command, measure(d, r) the point. When the engine
    exited or stopped answering, the failure is recorded (server.failures: class, time, point) and the point re-runs
    once on a restarted server, if the restart limit allows and the time left fits the restart and the load. The
    point carries the harness command it ran (argv), its exit code and minutes. `live`: snapshots of the load while it
    runs (infra/launcher/live_load.Sampler's arguments: engine, metrics_url, publish, host_tier_dir, every_s), from the
    point's start (the readiness check, then the harness) to its end, in <d>/live/."""
    sampler = None
    if live:
        try:
            sampler = _live_load().Sampler(d, conc=conc, progress=lambda: progress_of(f"{d}/harness.stdout"), log=log,
                                           **live).start()
        except Exception as e:  # noqa: BLE001 - the load runs without its snapshots, and says so
            log(f"[live] no snapshots for this load: {type(e).__name__}: {e}"[:300])
    try:
        return _run_point(server, conc, d, argv, measure, duration_s=duration_s, container_end=container_end,
                          env_extra=env_extra, log=log)
    finally:
        if sampler is not None:
            sampler.stop()


def _run_point(server: Server, conc: int, d: str, argv, measure, *, duration_s: int, container_end: float,
               env_extra: dict | None, log) -> dict:
    rel, tried = server.rel, []
    allowance = float(rel["allowance_s"] or 0)
    while True:
        limit = hard = container_end - RESERVE_S
        if rel["allowance_s"] is not None:
            limit = min(limit, time.time() + duration_s + allowance + rel["ready_timeout_s"])
            if rel["load_ceiling_s"]:  # past the allowance it runs on while requests still return, up to the ceiling
                hard = min(hard, time.time() + duration_s + float(rel["load_ceiling_s"]) + rel["ready_timeout_s"])
        r = {"rc": None, "minutes": 0.0, "stdout": "", "tail": "", "failure": None}
        r["failure"] = ready(server.ready_urls, server.alive, rel["ready_timeout_s"])
        a = argv(d)
        if r["failure"] is None:
            r = run(a, d, env_extra, alive=server.alive, log=log, health_url=server.health_url, deadline=limit,
                    rel=rel, hard_deadline=hard if rel["load_ceiling_s"] and hard > limit else None)
        fail = r["failure"]
        if fail and fail["class"] in ENGINE_FAILURES:
            if part := getattr(server.proc, "ended", str)():  # an engine of several processes says which one ended
                fail["detail"] += f" ({part})"
            need = (server.ready_s or 0) + duration_s + allowance
            left = container_end - RESERVE_S - time.time()
            why = None
            if server.restarts >= rel["server_restarts"]:
                why = f"the restart limit ({rel['server_restarts']} per job) is reached"
            elif left < need:
                why = f"{left / 60:.0f} minutes left; a restart and the load need about {need / 60:.0f}"
            server.failures.append({**fail, "conc": conc, "restarted": why is None, "not_restarted_because": why})
            if why is None:
                tried.append({"dir": os.path.basename(_set_aside(d)), "failure": fail, "minutes": r["minutes"]})
                try:
                    server.restart()
                    continue
                except Exception as e:  # noqa: BLE001 - the point is reported as failed, with the reason
                    fail = _failure("restart_failed", time.time(), f"{type(e).__name__}: {e}"[:600])
                    server.failures.append({**fail, "conc": conc, "restarted": False})
                    r["failure"] = fail
        pt = measure(d, r)
        pt["argv"] = a[1:]
        pt["harness_rc"] = r["rc"]
        pt["harness_minutes"] = r["minutes"]
        if r.get("extended_s"):
            pt["extended_past_allowance_s"] = r["extended_s"]
        if r["rc"] != 0:
            pt["valid"] = False
            pt["harness_tail"] = r["tail"]
        if r.get("replay"):
            pt["replay"] = r["replay"]
            if r["replay"]["why"]:  # some other traffic was measured: these numbers are of nothing that was asked
                pt["valid"] = False
                pt["invalid_reason"] = r["replay"]["why"]
        if fail:
            pt["valid"] = False
            pt["failure"] = r["failure"]
            pt.setdefault("invalid_reason", f"{fail['class']}: {fail['detail']}")  # a verdict shows it
        if tried:
            pt["after_restart"] = True
            pt["failed_attempts"] = tried
        return pt


def collect(out_dir: str, max_bytes: int = 60_000_000) -> dict[str, bytes]:
    """The small artifacts to bring home (the per-record jsonl stays in the volume when it is large)."""
    files: dict[str, bytes] = {}
    for p in Path(out_dir).rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(out_dir))
        if "timeslices" in p.name:  # tens of MB, derivable from the per-record export
            continue
        if p.suffix in (".json", ".txt", ".csv", ".stdout", ".stderr", ".log", ".jsonl") and p.stat().st_size <= max_bytes:
            files[rel] = p.read_bytes()
    return files


def collect_point(base: str, conc: int, pt: dict) -> dict[str, bytes]:
    """A point's files under c<conc>/, and each failed attempt's under its own folder name."""
    files = {f"c{conc}/{rel}": b for rel, b in collect(f"{base}/c{conc}").items()}
    for at in pt.get("failed_attempts") or []:
        files.update({f"{at['dir']}/{rel}": b for rel, b in collect(f"{base}/{at['dir']}").items()})
    return files


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
