"""Modal app arc-profile-tools: which profilers the engine image has (CPU, no GPU), for the profile phase.

    python -m infra.launcher.profile_tools_app
"""
from __future__ import annotations

import json
import subprocess

import modal

from infra.launcher import resin_app as R

app = modal.App("arc-profile-tools")


@app.function(image=R.image, cpu=2, memory=4096, timeout=600)
def tools() -> dict:
    def sh(cmd):
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
        return (p.stdout + p.stderr).strip()[-1500:]
    return {"which": sh("which nsys ncu nvcc; ls /usr/local/cuda/bin | grep -iE 'nsys|ncu|nsight' || true"),
            "nsys": sh("nsys --version 2>&1 || true"), "ncu": sh("ncu --version 2>&1 || true"),
            "nsight_dirs": sh("ls -d /opt/nvidia/nsight* /usr/local/cuda*/nsight* 2>/dev/null || true"),
            "cuda": sh("nvcc --version 2>&1 | tail -2; ls -d /usr/local/cuda* 2>/dev/null"),
            "os": sh("cat /etc/os-release | head -3"), "apt_nsight": sh("apt-cache policy cuda-nsight-systems-12-8 nsight-systems 2>/dev/null | head -12 || true")}


BUSY = r"""
import time, hashlib
def host_work(n):
    h = b"x"
    for _ in range(n):
        h = hashlib.sha256(h).digest()
    return h
def outer():
    t = time.time()
    while time.time() - t < 3:
        host_work(2000)
outer()
"""


@app.function(image=R.image, cpu=2, memory=4096, timeout=900)
def nsys_cpu() -> dict:
    """Does nsys sample the host (CPU and Python stacks) in this container, and what tables does its SQLite export hold?
    A 3-second busy Python loop, no GPU."""
    import sqlite3

    def sh(cmd):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return p.returncode, (p.stdout + p.stderr)[-4000:]

    open("/tmp/busy.py", "w").write(BUSY)
    out_env = sh(["nsys", "status", "--environment"])
    out = {"help": sh(["bash", "-lc", "nsys profile --help | grep -iE -A2 'python-sampling|--sample|cpuctxsw|backtrace' | head -60"])[1]}
    out["profile"] = sh(["nsys", "profile", "--trace=osrt", "--sample=process-tree", "--cpuctxsw=process-tree",
                         "--python-sampling=true", "--python-sampling-frequency=1000", "--force-overwrite=true",
                         "--output", "/tmp/cpu_report", "python3", "/tmp/busy.py"])
    out["export"] = sh(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "--output", "/tmp/cpu_report.sqlite",
                        "/tmp/cpu_report.nsys-rep"])
    try:
        db = sqlite3.connect("/tmp/cpu_report.sqlite")
        tabs = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
        out["all_tables"] = tabs
        if "DIAGNOSTIC_EVENT" in tabs:
            out["diagnostics"] = [list(r) for r in db.execute(
                "select d.timestamp, s.value from DIAGNOSTIC_EVENT d left join StringIds s on s.id = d.text limit 40")]
        out["tables"] = {t: {"rows": db.execute(f"select count(*) from {t}").fetchone()[0],
                             "columns": [c[1] for c in db.execute(f"pragma table_info({t})")]}
                         for t in tabs if any(k in t.upper() for k in ("SAMPL", "CALLCHAIN", "COMPOSITE", "PYTHON", "SCHED", "THREAD", "STRING"))}
        for t in tabs:
            if any(k in t.upper() for k in ("CALLCHAIN", "PYTHON", "COMPOSITE")):
                out.setdefault("first_rows", {})[t] = [list(r) for r in db.execute(f"select * from {t} limit 5")]
    except Exception as e:  # noqa: BLE001
        out["sqlite_error"] = repr(e)
    out["environment"] = out_env
    out["perf_event_paranoid"] = sh(["bash", "-lc", "cat /proc/sys/kernel/perf_event_paranoid; uname -a"])
    return out


TRACE_SCHEMA = r"""
import json, sys
from datasets import load_dataset
d = load_dataset(sys.argv[1], split="train")
print("ROWS", len(d))
print("FEATURES", d.features)
def shape(v, depth=0):
    if isinstance(v, dict):
        return {k: shape(x, depth + 1) for k, x in list(v.items())[:12]}
    if isinstance(v, list):
        return [f"list[{len(v)}]", shape(v[0], depth + 1) if v and depth < 4 else None]
    if isinstance(v, str):
        return f"str[{len(v)}]"
    return type(v).__name__
print("ROW0", json.dumps(shape(d[0]))[:4000])
"""


@app.function(image=R.image, cpu=4, memory=16384, timeout=1200, volumes=R.VOLUMES, env=R.CONTAINER_ENV)
def trace_schema(name: str = "semianalysisai/cc-traces-weka-062126") -> str:
    """The fixed benchmark's trace, read offline from the HF cache volume with the AgentX venv: its columns and the
    shape of one row (lengths only; no text is printed)."""
    import os
    open("/tmp/schema.py", "w").write(TRACE_SCHEMA)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    p = subprocess.run(["/opt/agentx/bin/python", "/tmp/schema.py", name], capture_output=True, text=True, env=env, timeout=1100)
    return (p.stdout + p.stderr)[-8000:]


@app.function(image=R.image, cpu=2, memory=4096, timeout=600)
def harness_source(files: list[str]) -> dict:
    """Read named files of the harness's installed packages (aiperf), for building the same prompts."""
    sp = "/opt/agentx/lib/python3.12/site-packages/"
    return {f: open(sp + f).read() for f in files}


@app.function(image=R.image, cpu=2, memory=4096, timeout=600)
def harness_grep(pattern: str, sub: str = "aiperf") -> str:
    """grep -rn the harness's installed package for a pattern (file:line: text, first 80 hits)."""
    sp = "/opt/agentx/lib/python3.12/site-packages/"
    p = subprocess.run(["bash", "-lc", f"grep -rn --include=*.py -E {json.dumps(pattern)} {sp}{sub} | head -80"],
                       capture_output=True, text=True, timeout=500)
    return (p.stdout + p.stderr).replace(sp, "")


@app.function(image=R.image, cpu=2, memory=4096, timeout=600)
def harness_prompts() -> str:
    """Where the fixed benchmark's harness turns a trace's hash ids into prompt tokens (file names, signatures)."""
    cmd = r"""
SP=$(/opt/agentx/bin/python -c 'import site; print(site.getsitepackages()[0])')
echo SP=$SP; ls $SP | grep -iE 'agentx|aiperf|infx|harness' | head -20
grep -rln 'hash_ids' $SP/aiperf $SP/agentx* 2>/dev/null | head -20
echo ---; grep -rn 'def generate\|class PromptGenerator\|def _generate_cached_prompt\|def _build_token_sequence\|hash_id' $SP/aiperf/dataset/generator/prompt.py 2>/dev/null | head -30
echo ---; grep -rn 'seed\|corpus\|shakespeare' $SP/aiperf/dataset/generator/prompt.py 2>/dev/null | head -15
echo ---; grep -rn 'semianalysis_cc_traces\|cc-traces\|hash_id_scope\|block_size' $SP/agentx* 2>/dev/null | head -20
"""
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=500)
    return (p.stdout + p.stderr)[-9000:]


if __name__ == "__main__":
    import sys
    with modal.enable_output(), app.run():
        if sys.argv[1:2] == ["harness-grep"]:
            print(harness_grep.remote(sys.argv[2], *(sys.argv[3:4])))
        elif sys.argv[1:2] == ["harness-source"]:
            print(json.dumps(harness_source.remote(sys.argv[2:])))
        elif sys.argv[1:] == ["harness-prompts"]:
            print(harness_prompts.remote())
        elif sys.argv[1:] == ["trace-schema"]:
            print(trace_schema.remote())
        else:
            print(json.dumps(nsys_cpu.remote() if sys.argv[1:] == ["nsys-cpu"] else tools.remote(), indent=1, default=str))
