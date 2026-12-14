"""The fixed benchmark (docs/benchmark_fixed.md, docs/researcher_spec.md): one set of settings, read from the file, and a
lock that refuses any other.

The file is the authority. Its table gives the trace, the measured time and the loads; the harness's own rules
(agentx-harness 1.0.14, inferencex_agentx_mvp.py) and InferenceX's (infx/bench/agentic/run.py) give the rest, checked in
docs/benchmark_fixed_check.md. Nothing here takes a setting from a run: a run states what it wants to run, and the lock
compares it with the file before anything starts and again with the command the harness was started with.

  check_run(workload)   why this workload is not the fixed benchmark, [] when it is
  argv(...)             the one harness command for a load
  check_argv(argv)      why a command that was (or will be) run is not the fixed one, [] when it is
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "docs" / "benchmark_fixed.md"
DATASET = "semianalysis_cc_traces_weka_062126"
AGENTX = "/opt/agentx/bin/agentx"
# Flags the file forbids or that InferenceX does not pass for this benchmark. Any of them makes a command another benchmark.
FORBIDDEN = ("--unsafe-override", "--warmup-requests-per-lane", "--warmup-grace-period", "--failed-request-threshold",
             "--max-context-length", "--benchmark-grace-period", "--agentic-cache-warmup-duration",
             "--use-dynamo-conv-aware-routing", "--apply-chat-template", "--extra-inputs", "--random-seed",
             "--ignore-trace-delays", "--request-rate", "--num-dataset-entries", "--isl", "--osl")
MAX_FAILED = 0.10  # InferenceX infx/bench/agentic/run.py FAILED_REQUEST_THRESHOLD, and the harness's own default
# The goal's loads (the owner, 2026-12-04 09:3x: "no 32 or 64 users"): the launch rule's sweep, the sweep's default
# plan and the research view's goal. The benchmark file's own Loads row (InferenceX's ladder, up to 128) still bounds
# what a load may be; these are the ones the goal and the sweep use.
GOAL_LOADS = (1, 2, 4, 8, 16)
MIN_COVERAGE = 0.95  # harness, inferencex_agentx_mvp.py minimum_profile_metric_coverage_ratio


class FixedBenchmarkError(ValueError):
    """The requested run is not the fixed benchmark."""


def _rows(text: str) -> dict[str, str]:
    return {m.group(1).strip(): m.group(2).strip() for m in re.finditer(r"^\| ([^|]+) \| ([^|]+) \|", text, re.M)
            if m.group(1).strip() not in ("Setting", "---")}


def settings(text: str | None = None) -> dict:
    """The settings the file states, as numbers: {"trace", "seconds", "loads", "harness", "file_sha256"} (harness: the
    harness and its version, "agentx-harness 1.0.14"; None when the file does not name one)."""
    text = FILE.read_text() if text is None else text
    rows = _rows(text)
    try:
        trace = re.search(r"`([a-z0-9_]+)`", rows["Trace"]).group(1)
        seconds = int(re.search(r"([\d,]+) s per load", rows["Measured time"]).group(1).replace(",", ""))
        loads = [int(x) for x in re.search(r"([\d, ]+) users", rows["Loads"]).group(1).split(",")]
    except (KeyError, AttributeError, ValueError) as e:
        raise FixedBenchmarkError(f"{FILE.name} does not state the trace, measured time and loads: {e!r}") from e
    harness = re.search(r"(agentx-harness [\d.]+)", rows.get("Harness", ""))
    return {"trace": trace, "seconds": seconds, "loads": loads, "harness": harness.group(1) if harness else None,
            "file_sha256": hashlib.sha256(text.encode()).hexdigest()}


def check_run(workload: dict, text: str | None = None) -> list[str]:
    """Why this workload (arc.spec.Workload as a dict) is not the fixed benchmark; [] when it is."""
    s = settings(text)
    bad = []
    if workload.get("kind") != "agentx":
        bad.append(f"the workload is {workload.get('kind')!r}, not AgentX")
    if workload.get("mode") != "official":
        bad.append(f"mode {workload.get('mode')!r}: the fixed benchmark is the standard harness settings (official)")
    if workload.get("duration_s") is not None and int(workload["duration_s"]) != s["seconds"]:
        bad.append(f"measured time {workload['duration_s']} s: the file says {s['seconds']} s")
    conc = [int(c) for c in workload.get("conc") or []]
    extra = [c for c in conc if c not in s["loads"]]
    if extra or not conc:
        bad.append(f"loads {conc}: the file allows only {s['loads']}")
    if workload.get("arrival", "concurrency") != "concurrency":
        bad.append("arrival times are not a closed loop of users")
    for key in ("isl", "osl", "lengths", "rates", "trace_name", "trace_file", "max_in_flight"):
        if workload.get(key):
            bad.append(f"{key} is set, which changes the traffic")
    return bad


def argv(*, url: str, model: str, tokenizer: str, conc: int, out_dir: str, metrics_url: str | None,
         text: str | None = None) -> list[str]:
    """The harness command for one load, built only from the file. `metrics_url` is the server's /metrics (InferenceX
    passes it for vLLM), which only adds an export: the traffic is the same."""
    s = settings(text)
    if int(conc) not in s["loads"]:
        raise FixedBenchmarkError(f"{conc} users is not one of the file's loads {s['loads']}")
    if s["trace"] != DATASET:
        raise FixedBenchmarkError(f"the file's trace {s['trace']!r} is not one this code runs ({DATASET!r})")
    a = [AGENTX, "profile", "--url", url, "--model", model, "--tokenizer", tokenizer, "--concurrency", str(conc),
         "--benchmark-duration", str(s["seconds"]), "--tokenizer-trust-remote-code"]
    if metrics_url:
        a += ["--server-metrics", metrics_url]
    a += ["--output-artifact-dir", out_dir, "--public-dataset", s["trace"]]
    why = check_argv(a, text)
    if why:
        raise FixedBenchmarkError(f"the built command is not the fixed benchmark: {why}")
    return a


def _value(a: list[str], flag: str) -> str | None:
    return a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else None


ALLOWED = {"--url", "--model", "--tokenizer", "--concurrency", "--benchmark-duration", "--tokenizer-trust-remote-code",
           "--server-metrics", "--output-artifact-dir", "--public-dataset"}


def check_argv(a: list[str], text: str | None = None, max_context: int | None = None) -> list[str]:
    """Why this harness command is not the fixed benchmark; [] when it is. Every flag must be one the fixed benchmark
    uses: an unknown flag is refused, so a new one can't slip in unseen. Models whose context window is below the
    corpus peak (< 1M) pass InferenceX's --max-context-length <max_context> (loadgen.py)."""
    s = settings(text)
    cap_ctx = int(max_context) if max_context is not None and int(max_context) < 1_000_000 else None
    allowed = ALLOWED | ({"--max-context-length"} if cap_ctx is not None else set())
    forbidden = tuple(f for f in FORBIDDEN if f != "--max-context-length") if cap_ctx is not None else FORBIDDEN
    bad = []
    if len(a) < 2 or Path(a[0]).name != "agentx" or a[1] != "profile":
        bad.append(f"not an `agentx profile` command: {a[:2]}")
    for flag in (x for x in a if isinstance(x, str) and x.startswith("--")):
        name = flag.split("=", 1)[0]
        if name in forbidden:
            bad.append(f"{name} is not allowed")
        elif name not in allowed:
            bad.append(f"{name} is not part of the fixed benchmark")
        elif "=" in flag:
            bad.append(f"{flag}: give the value as its own word, so it can be checked")
    for flag in allowed - {"--server-metrics"}:
        n = a.count(flag)
        if n != 1 and flag != "--tokenizer-trust-remote-code":
            bad.append(f"{flag} appears {n} times")
    if cap_ctx is not None and _value(a, "--max-context-length") != str(cap_ctx):
        bad.append(f"max-context-length {_value(a, '--max-context-length')!r}: the run's window is {cap_ctx}")
    if _value(a, "--benchmark-duration") != str(s["seconds"]):
        bad.append(f"duration {_value(a, '--benchmark-duration')!r}: the file says {s['seconds']}")
    if _value(a, "--public-dataset") != s["trace"]:
        bad.append(f"trace {_value(a, '--public-dataset')!r}: the file says {s['trace']!r}")
    c = _value(a, "--concurrency")
    if not (c or "").isdigit() or int(c) not in s["loads"]:
        bad.append(f"{c!r} users: the file allows {s['loads']}")
    if "--tokenizer-trust-remote-code" not in a:
        bad.append("--tokenizer-trust-remote-code is missing (InferenceX passes it)")
    return bad


def require_run(workload: dict) -> dict:
    """The lock: the file's settings, or FixedBenchmarkError listing every difference."""
    why = check_run(workload)
    if why:
        raise FixedBenchmarkError("not the fixed benchmark (docs/benchmark_fixed.md): " + "; ".join(why))
    return settings()


def valid_by_harness(successes: float, errors: float, coverage: float | None, rc: int | None) -> tuple[bool, list[str]]:
    """The harness's own validity mark, as InferenceX applies it: exit code 0, at most 10% failed requests (inclusive) and
    the metric coverage the harness asks for. None of our own rules."""
    bad = []
    if rc != 0:
        bad.append(f"the harness exited with code {rc}")
    done = successes + errors
    if done <= 0:
        bad.append("no request completed")
    elif errors / done > MAX_FAILED:
        bad.append(f"{errors:g} of {done:g} requests failed, more than {MAX_FAILED:.0%}")
    if coverage is not None and coverage < MIN_COVERAGE:
        bad.append(f"metric coverage {coverage:.3f}, under {MIN_COVERAGE}")
    return not bad, bad


# ---- the runs: one job per load, so every load gets a fresh server (InferenceX infx/bench/agentic/run.py:79-87) -----
FIRST = (16, 1, 64)  # docs/benchmark_fixed.md: "Order of loads to run: 16, 1, 64, then the rest"
BENCHMARKS = ("fixed", "v0")  # the two named benchmarks; never shown as one
def per_model(model: str, text: str | None = None) -> dict:
    """The file's per-model row for a model (its name after the slash): {"draft_tokens", "forced_al"}. forced_al is the
    acceptance length speed runs force ("force 3.51 accepted tokens per step"), None for real acceptance or a model the
    table does not name. This row is the lock's input; the golden file and InferenceX lines it cites are its source."""
    text = FILE.read_text() if text is None else text
    name = model.split("/")[-1]
    for m in re.finditer(r"^\| ([^|]+) \| [^|]+ \| ([^|]+) \|", text, re.M):
        if m.group(1).strip() == name:
            k = re.search(r"(\d+) draft tokens", m.group(2))
            f = re.search(r"force ([\d.]+) accepted tokens per step", m.group(2))
            return {"draft_tokens": int(k.group(1)) if k else None, "forced_al": float(f.group(1)) if f else None}
    return {"draft_tokens": None, "forced_al": None}


def machine(model: str, text: str | None = None) -> dict:
    """The file's per-model machine and speculative decoding: {"gpus", "gpu", "spec_method", "draft_tokens"}, from its
    row ("4x H200", "DSpark, 5 draft tokens"); None each for a model the table does not name."""
    text = FILE.read_text() if text is None else text
    name = model.split("/")[-1]
    for m in re.finditer(r"^\| ([^|]+) \| ([^|]+) \| ([^|]+) \|", text, re.M):
        if m.group(1).strip() == name:
            hw = re.search(r"(\d+)x (\w+)", m.group(2))
            spec = re.match(r"\s*(\w+),", m.group(3))
            return {"gpus": int(hw.group(1)) if hw else None, "gpu": hw.group(2) if hw else None,
                    "spec_method": spec.group(1).lower() if spec else None, "draft_tokens": per_model(model, text)["draft_tokens"]}
    return {"gpus": None, "gpu": None, "spec_method": None, "draft_tokens": None}


# The reference's precision for a model with an InferenceX config: DeepSeek's vLLM arm on H200 is fp4
# (third_party/InferenceX/inferencex-e2e/configs/nvidia-master.yaml:5993). Inkling has no InferenceX config.
def _is_dsv41(model: str) -> bool:
    return model.strip().lower().startswith("deepseek-ai/deepseek-v4.1-flash")


REF_PRECISION = {
    "deepseek-ai/DeepSeek-V4.1-Flash": "fp4",
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": "fp4",
}

# Another harness version that replays, times and counts as the file's own one does: (other, the file's) -> evidence. A
# published row run with it is the same test. Each entry cites the diff that proves it.
HARNESS_SAME = {
    ("agentx-harness 1.0.13", "agentx-harness 1.0.14"):
        "docs/agentx_harness_1.0.13_vs_1.0.14.md: the PyPI wheels diffed (2026-12-04); every change is memory, CPU time or "
        "error logging, none to the requests sent, their timing or the metrics",
}


def published_differs(rec: dict, model: str, text: str | None = None) -> list[str]:
    """Why a published reference row (kind reference_published, InferenceX's own measurement) is not this benchmark's
    test, [] when it is. Its recorded config must be the fixed benchmark's: the reference image (by digest), the harness
    and its version, the trace, the GPU count and type, the precision, and speculative decoding (method and draft
    tokens). A field the row does not record is a difference: the row says what it ran or it is another test. A row
    that matches is the same test's reference, shown labelled published with its source; one that does not is compared
    on its own basis only (the lead, 2026-12-04, after the DS lane's check of InferenceX's vLLM TP4 rows)."""
    from arc.fixed_bench_run import REF_IMAGES  # the runner imports this module

    s, mc = settings(text), machine(model, text)
    want = {"image": REF_IMAGES.get(model), "harness": s["harness"], "trace": s["trace"], "gpus": mc["gpus"],
            "hardware": mc["gpu"], "precision": REF_PRECISION.get(model), "spec_method": mc["spec_method"],
            "draft_tokens": mc["draft_tokens"]}
    why = []
    for k, w in want.items():
        got = rec.get(k)
        if w is None:
            why.append(f"the fixed benchmark states no {k} for {model}")
        elif got in (None, ""):
            why.append(f"{k} not recorded")
        elif k == "harness" and (str(got), w) in HARNESS_SAME:
            continue
        elif (str(got).lower() if isinstance(w, str) else got) != (w.lower() if isinstance(w, str) else w):
            why.append(f"{k} {got!r}, the fixed benchmark's is {w!r}")
    return why


def forced_al(model: str, benchmark: str | None, text: str | None = None) -> float | None:
    """The acceptance length a load of this benchmark must force: the table's for the fixed benchmark (InferenceX forces
    the golden length on AgentX throughput runs, synthetic_acceptance.py:256-261, 322-323); None for v0 metrics, which
    turn speculative decoding off."""
    return per_model(model, text)["forced_al"] if (benchmark or "fixed") == "fixed" else None


def check_forced(model: str, benchmark: str | None, synthetic_al: float | None, text: str | None = None) -> list[str]:
    """Our engine's job: why the acceptance it asks to force is not the benchmark's; [] when it is."""
    want = forced_al(model, benchmark, text)
    got = None if synthetic_al is None else float(synthetic_al)
    if want == got:
        return []
    if want is None:
        return [f"forced acceptance {got}: this benchmark verifies drafts for real"]
    return [f"forced acceptance {got}: the file's {model.split('/')[-1]} row forces {want} accepted tokens per step"]


def check_serve_args(model: str, benchmark: str | None, args: list[str] | None, text: str | None = None) -> list[str]:
    """vLLM's job: why the speculative config it serves with does not force the benchmark's acceptance as InferenceX does
    (build_overrides: rejection_sample_method "synthetic" and synthetic_acceptance_length = the golden length, on a role
    whose adaptive verification is off, synthetic_acceptance.py:312-323); [] when it does."""
    import json
    args = [str(a) for a in args or []]
    spec = {}
    for i, a in enumerate(args):
        raw = args[i + 1] if a == "--speculative-config" and i + 1 < len(args) else (
            a.split("=", 1)[1] if a.startswith("--speculative-config=") else None)
        if raw is not None:
            try:
                spec = json.loads(raw)
            except ValueError:
                return [f"--speculative-config is not JSON: {raw[:120]}"]
    row = per_model(model, text)
    want = forced_al(model, benchmark, text)
    synthetic = spec.get("rejection_sample_method") == "synthetic" or "synthetic_acceptance_length" in spec
    if want is None:
        return ["the server forces acceptance: this benchmark verifies drafts for real"] if synthetic else []
    bad = []
    if spec.get("rejection_sample_method") != "synthetic" or spec.get("synthetic_acceptance_length") != want:
        bad.append(f"the server's acceptance is {spec.get('rejection_sample_method')!r} at "
                   f"{spec.get('synthetic_acceptance_length')}: the file forces {want} (rejection_sample_method synthetic)")
    if spec.get("enable_adaptive_verification") is True:
        bad.append("adaptive verification is on: InferenceX forces the golden length only with it off")
    if row["draft_tokens"] is not None and spec.get("num_speculative_tokens") != row["draft_tokens"]:
        bad.append(f"{spec.get('num_speculative_tokens')} draft tokens: the golden length is for {row['draft_tokens']}")
    return bad

# DeepSeek-V4.1-Flash on 4x H200, vLLM 0.33: the InferenceX recipe
# (benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/h200-fp4-mtp/agentic.yaml). The job adds --tensor-parallel-size
# and --max-model-len itself (infra/launcher/vllm_app.py _serve). Per load: max-num-seqs, max-cudagraph-capture-size
# (recipe lines 136-231); every load: max-num-batched-tokens 4096.
DSV41_ARGS = ["--language-model-only", "--tokenizer-mode", "deepseek_v41", "--tool-call-parser", "deepseek_v41",
              "--enable-auto-tool-choice", "--reasoning-parser", "deepseek_v41", "--engram-config", '{"cpu_offload":true}',
              "--safetensors-load-strategy", "prefetch", "--max-num-batched-tokens", "4096"]  # recipe lines 26-41, 142
DSV41_PER_LOAD = {1: (16, 64), 2: (16, 64), 4: (16, 64), 8: (16, 64), 16: (32, 128), 32: (64, 256), 64: (128, 512),
                  128: (256, 512)}  # users: (max-num-seqs, max-cudagraph-capture-size), recipe lines 136-231
DSV41_ENV = {"VLLM_USE_RUST_FRONTEND": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "7200"}  # recipe lines 42-43
DSPARK5 = {"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
           "rejection_sample_method": "block", "enable_adaptive_verification": False}  # recipe line 34


def oracle_server(model: str) -> dict:
    """The reference's serving arguments for the fidelity oracle and the accuracy pass (the run's reference phase): the
    model's own recipe without its drafter and without per-load limits; {} for a model vLLM serves with its defaults.
    DeepSeek-V4.1-Flash needs its tokenizer mode, the language-only model and the Engram tables in host memory (the
    InferenceX recipe, lines 26-43)."""
    if _is_dsv41(model):
        return {"serve_extra": list(DSV41_ARGS), "serve_env": dict(DSV41_ENV)}
    return {}


def resin_load(model: str, conc: int, seconds: int) -> dict:
    """Our engine's job for one load of the fixed benchmark (docs/benchmark_fixed.md): the golden acceptance length forced
    where the model has one, so no accuracy pass (forcing can't run with the gate's checks, infra/launcher/job.py), no
    profiler or tracer, one load (a fresh server). The orchestrator's gates never use this."""
    al = forced_al(model, "fixed")  # the file's per-model row (DeepSeek 3.51); None: real acceptance
    return {"conc": [int(conc)], "duration_s": int(seconds), "diagnostic": False, "skip_accuracy": True, "profile": False,
            "benchmark": "fixed", **({"synthetic_al": al} if al is not None else {})}


def order(loads: list[int]) -> list[int]:
    """16, 1, 64 first (those of them asked), then the rest in increasing order."""
    first = [c for c in FIRST if c in loads]
    return first + sorted(c for c in loads if c not in first)


# Flags that only add what the server reports, never how it serves (the owner, 2026-12-03: every term measured). Each is
# checked in the pinned images' own code (vllm_app.capture_support, 2026-12-03 19:25): --enable-prompt-tokens-details only
# fills usage.prompt_tokens_details.cached_tokens in responses (entrypoints/openai/*/serving.py; the engine counts cached
# tokens either way, v1/engine/output_processor.py; the Rust frontend vllm-rs parses the same flag). --otlp-traces-endpoint
# exports one span per finished request (queue, prefill, decode, TTFT, e2e) from the Python frontend's output processor,
# on a batch exporter thread; the Rust frontend has no such spans (vllm-rs carries none of their names), so it is passed
# only without it. Their effect on speed is measured (the capture A/B), not assumed.
OTLP_URL = "http://127.0.0.1:4318/v1/traces"  # the receiver in the job's container (infra/launcher/vllm_app.py)
# Off for scored loads until the capture's overhead is measured within noise (the lead, 2026-12-03 20:31; the A/B is
# infra/launcher/capture_ab.py); a commit then turns it on and records the measured overhead in every result.
CAPTURE_DEFAULT = False


def observe_args(env: dict) -> tuple[list[str], dict]:
    """The observation-only flags (and environment) for a reference server started with `env`."""
    args, extra = ["--enable-prompt-tokens-details"], {}
    if str(env.get("VLLM_USE_RUST_FRONTEND", "0")) != "1":
        args += ["--otlp-traces-endpoint", OTLP_URL]
        extra["OTEL_EXPORTER_OTLP_TRACES_PROTOCOL"] = "http/protobuf"
    return args, extra


def reference_server(model: str, conc: int, benchmark: str, bar_args: list[str] | None = None,
                     capture: bool | None = None) -> dict:
    """The reference's serve arguments and environment for one load of a named benchmark. The fixed benchmark is the
    model's InferenceX recipe where one exists (throughput at the golden acceptance length); v0 metrics turn speculative
    decoding off and keep prefix caching on, because without it the harness's warm-up can't finish (docs/benchmark_fixed.md,
    run inkling-2-mini-h200x1-1203-121212). Without a recipe, the run's resolved bar arguments are used as they are."""
    import json
    if benchmark not in BENCHMARKS:
        raise FixedBenchmarkError(f"benchmark {benchmark!r}: one of {BENCHMARKS}")
    if _is_dsv41(model):
        seqs, graph = DSV41_PER_LOAD[conc]
        args = [*DSV41_ARGS, "--max-num-seqs", str(seqs), "--max-cudagraph-capture-size", str(graph)]
        env = dict(DSV41_ENV)
        if benchmark == "fixed":
            al = forced_al(model, benchmark)
            if al is not None:
                spec = {**DSPARK5, "rejection_sample_method": "synthetic",
                        "synthetic_acceptance_length": al}
            else:
                spec = dict(DSPARK5)  # real DSpark draft verification on new checkpoints (e.g. 1214)
            args += ["--speculative-config", json.dumps(spec)]
        source = "InferenceX recipe dsv41flash/vllm/h200-fp4-mtp/agentic.yaml"
    else:
        args, env = list(bar_args or []), {}
        if benchmark == "v0":
            args = _drop(args, "--speculative-config")
        source = "the run's resolved bar arguments (no InferenceX recipe for this model)"
    prefix_cache = True  # vLLM's default; InferenceX's recipes leave it on; v0 keeps it on too (the warm-up needs it)
    speculative = "--speculative-config" in args
    observe, observe_env = observe_args(env) if (CAPTURE_DEFAULT if capture is None else capture) else ([], {})
    return {"serve_args": [*args, *observe], "serve_env": {**env, **observe_env}, "prefix_cache": prefix_cache,
            "source": source, "speculative": speculative, "observe_only": {"args": observe, "env": observe_env}}


def _drop(args: list[str], flag: str) -> list[str]:
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
            continue
        if x == flag:
            skip = True
            continue
        if not str(x).startswith(flag + "="):
            out.append(x)
    return out


def check_points(points: list[dict], max_context: int | None = None) -> list[str]:
    """After a run: every point's own recorded command (loadgen.run_point keeps argv without the program) must be the
    fixed one. Returns the reasons, one per bad point; [] when every point is fixed."""
    bad = []
    for p in points:
        a = p.get("argv")
        if not a:
            bad.append(f"c{p.get('conc')}: no recorded command")
            continue
        why = check_argv([AGENTX, *a], max_context=max_context)
        p["fixed_benchmark"] = not why
        if why:
            p["not_fixed_because"] = why
            bad.append(f"c{p.get('conc')}: " + "; ".join(why))
    return bad
