"""Which kernels of a decode chain can be PDL dependents (the lead, 2026-12-04): the griddepcontrol instructions in their
SASS, read with cuobjdump from the engine image's libraries and the engine's JIT kernel caches. No GPU.

    modal run infra/bench/pdl_sass.py --names KERNELS.json --out OUT.json

KERNELS.json: the chain's kernels as a profile recorded them ([{short, mangled, per_step, ms_per_step}], e.g. from
D-nsys-2's nsys export). What runs, in one CPU container:
  1. controls: a CUDA kernel compiled for sm_90a that calls cudaGridDependencySynchronize() and
     cudaTriggerProgrammaticLaunchCompletion() (griddepcontrol.wait / .launch_dependents), and the same kernel without
     them; the SASS opcodes only the first has are the ones matched below (none is assumed);
  2. the libraries at the served versions (the engine's own uv.lock: torch's libtorch_cuda for ATen, NCCL, cuBLASLt for
     nvjet), each kernel of the chain looked up by its mangled name;
  3. the JIT caches of the engine's kernel volume (Triton, Humming, DeepGEMM, TileLang, CuTe DSL): every cubin, by
     function name, which holds our own Triton kernels (lane M's call griddepcontrol.wait in source: the positive
     control of ours).
A dependent that never executes the wait may read before its predecessor's writes are visible, so a kernel whose SASS
has no wait cannot safely be the dependent of a programmatic edge; one that also has the trigger releases its own
dependents early.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/")  # in the container the module sits at /root
RESIN = ROOT / "engine" / "resin"
DEPS = "/opt/deps"
KERNEL_MOUNT = "/cache/resin-kernels"

image = (
    modal.Image.from_registry("nvidia/cuda:13.3.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install("uv==0.12.5")
    .add_local_file(RESIN / "pyproject.toml", f"{DEPS}/pyproject.toml", copy=True)
    .add_local_file(RESIN / "uv.lock", f"{DEPS}/uv.lock", copy=True)
    .add_local_file(RESIN / "models/cuda/pyproject.toml", f"{DEPS}/models/cuda/pyproject.toml", copy=True)
    .add_local_file(RESIN / "models/torch/pyproject.toml", f"{DEPS}/models/torch/pyproject.toml", copy=True)
    .run_commands(f"uv sync --project {DEPS} --frozen --no-install-workspace --no-default-groups --group deployment "
                  "--no-install-package flash-mla --no-install-package deep-select --no-install-package deep-gemm")  # their kernels: the JIT cache
    .run_commands(f"uv pip install --python {DEPS}/.venv/bin/python --no-deps humming-kernels==0.1.19")
)
app = modal.App("arc-pdl-sass")
kernels = modal.Volume.from_name("arc-launch-kernels", version=2)

CONTROL = r"""
#include <cuda_runtime.h>
#define BODY int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] * 2.0f;
extern "C" __global__ void pdl_off(const float* x, float* y, int n) { BODY }
extern "C" __global__ void pdl_wait(const float* x, float* y, int n) { cudaGridDependencySynchronize(); BODY }
extern "C" __global__ void pdl_trigger(const float* x, float* y, int n) { BODY cudaTriggerProgrammaticLaunchCompletion(); }
extern "C" __global__ void pdl_both(const float* x, float* y, int n) {
  cudaGridDependencySynchronize(); BODY cudaTriggerProgrammaticLaunchCompletion(); }
"""
FUNC = re.compile(r"^\s*Function : (\S+)")
ARCH = re.compile(r"^\s*(?:arch = |code for )(sm_\w+)")
HOPPER = ("sm_90", "sm_90a")  # only Hopper code counts (griddepcontrol is sm_90 and later; a fatbin also holds others)
OPCODE = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)(?:\.[A-Z0-9_.]+)?\b")


def sass_functions(text: str) -> dict[str, set[str]]:
    """{function: its SASS opcodes} from cuobjdump -sass output."""
    out: dict[str, set[str]] = {}
    cur, arch = None, "sm_90a"
    for ln in text.splitlines():
        a = ARCH.match(ln)
        if a:
            arch, cur = a.group(1), None
            continue
        m = FUNC.match(ln)
        if m:
            cur = m.group(1) if arch in HOPPER else None
            if cur:
                out.setdefault(cur, set())
            continue
        if cur:
            o = OPCODE.search(ln)
            if o:
                out[cur].add(o.group(1))
    return out


def sass_stream(argv: list[str]) -> dict[str, set[str]]:
    """sass_functions over a cuobjdump run read line by line (a library's whole SASS does not fit in memory)."""
    out: dict[str, set[str]] = {}
    cur, arch = None, None
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace") as p:
        for ln in p.stdout:
            a = ARCH.match(ln)
            if a:
                arch, cur = a.group(1), None
                continue
            m = FUNC.match(ln)
            if m:
                cur = m.group(1) if arch in HOPPER else None
                if cur:
                    out.setdefault(cur, set())
                continue
            if cur:
                o = OPCODE.search(ln)
                if o:
                    out[cur].add(o.group(1))
    return out


def hopper_functions(cuobjdump: str, lib: Path, scratch: Path, say=print) -> dict[str, set[str]]:
    """{function: SASS opcodes} of a library's Hopper cubins: extracted with cuobjdump -xelf (no disassembly), then
    disassembled one cubin per worker in parallel (a whole library through one cuobjdump -sass takes hours)."""
    import concurrent.futures as cf
    scratch.mkdir(parents=True, exist_ok=True)
    subprocess.run([cuobjdump, "-xelf", "all", str(lib)], cwd=scratch, capture_output=True)
    cubins = sorted(c for c in scratch.glob("*.cubin") if re.search(r"sm_90a?\b|sm_90a?\.", c.name))
    say("extracted", lib.name, len(list(scratch.glob("*.cubin"))), "cubins,", len(cubins), "for sm_90")
    out: dict[str, set[str]] = {}
    with cf.ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
        for i, fns in enumerate(ex.map(lambda c: sass_functions(_run([cuobjdump, "-sass", str(c)], timeout=1800)),
                                       cubins)):
            for fn, ops in fns.items():
                out.setdefault(fn, set()).update(ops)
            if (i + 1) % 100 == 0:
                say("disassembled", lib.name, i + 1, "of", len(cubins))
    return out


def demangle(fns: list[str]) -> dict[str, str]:
    """{mangled: demangled} through the toolkit's cu++filt (one call for the list)."""
    if not fns:
        return {}
    r = subprocess.run(["/usr/local/cuda/bin/cu++filt"], input="\n".join(fns), capture_output=True, text=True)
    lines = r.stdout.splitlines()
    return dict(zip(fns, lines)) if len(lines) == len(fns) else {}


def _run(argv: list[str], timeout: int = 1800) -> str:
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return r.stdout + ("\n" + r.stderr if r.returncode else "")


@app.function(image=image, cpu=32.0, memory=65536, timeout=7200, volumes={KERNEL_MOUNT: kernels})
def scan(names: list[dict], fast: bool = False, only: str = "") -> dict:
    import time
    t0 = time.time()
    say = lambda *a: print(f"[pdl_sass {time.time() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    cuobjdump = "/usr/local/cuda/bin/cuobjdump"
    out: dict = {"versions": {}, "controls": {}, "libraries": {}, "jit": {}, "kernels": []}
    out["versions"]["cuda_toolkit"] = _run(["/usr/local/cuda/bin/nvcc", "--version"]).strip().splitlines()[-1]
    py = f"{DEPS}/.venv/bin/python"
    out["versions"]["python_packages"] = _run([py, "-c", (
        "import importlib.metadata as m\n"
        "for p in ('torch','triton','nvidia-cublas','nvidia-nccl-cu13','humming-kernels','flashinfer-python'):\n"
        "    try: print(p, m.version(p))\n"
        "    except Exception as e: print(p, 'not installed')")]).strip().splitlines()
    # 1. controls
    work = Path("/tmp/pdl")
    work.mkdir(exist_ok=True)
    (work / "control.cu").write_text(CONTROL)
    out["controls"]["nvcc"] = _run(["/usr/local/cuda/bin/nvcc", "-arch=sm_90a", "-cubin", "-o", str(work / "control.cubin"),
                                    str(work / "control.cu")])[-400:]
    ctl = sass_functions(_run([cuobjdump, "-sass", str(work / "control.cubin")]))
    off = ctl.get("pdl_off", set())
    out["controls"]["opcodes"] = {k: sorted(v) for k, v in ctl.items()}
    flow = {"BSSY", "BSYNC", "BRA", "WARPSYNC", "EXIT", "BAR", "NOP"}  # control flow the call's branch adds, not PDL
    out["controls"]["wait_opcodes"] = sorted(ctl.get("pdl_wait", set()) - off - flow)
    out["controls"]["trigger_opcodes"] = sorted(ctl.get("pdl_trigger", set()) - off - flow)
    wait_ops = set(out["controls"]["wait_opcodes"])
    trig_ops = set(out["controls"]["trigger_opcodes"])

    def mark(ops: set[str]) -> dict:
        return {"wait": bool(ops & wait_ops), "trigger": bool(ops & trig_ops),
                "pdl_opcodes": sorted(ops & (wait_ops | trig_ops))}
    # 2. libraries
    site = Path(_run([py, "-c", "import torch, os; print(os.path.dirname(os.path.dirname(torch.__file__)))"]).strip())
    libs = {"aten": sorted(site.glob("torch/lib/libtorch_cuda*.so*")),
            "nccl": sorted(site.glob("nvidia/nccl/lib/libnccl.so*")) + sorted(site.glob("nvidia/*/lib/libnccl.so*")),
            "cublasLt": sorted(site.glob("nvidia/cublas/lib/libcublasLt.so*")) + sorted(site.glob("nvidia/*/lib/libcublasLt.so*"))}
    found: dict[str, dict] = {}
    want = {k["mangled"] for k in names} | {k["short"] for k in names}
    keep = re.compile(r"nvjet|xmma|ncclDevKernel|flash|humming|cutlass|splitKreduce|gemm", re.I)
    say("controls", out["controls"]["wait_opcodes"], out["controls"]["trigger_opcodes"])
    for lib, paths in libs.items():
        if only and lib not in only.split(","):
            continue
        paths = list(dict.fromkeys(paths))
        say("library", lib, [str(x) for x in paths])
        out["libraries"][lib] = {"files": [str(p) for p in paths]}
        census = {"functions": 0, "wait": 0, "trigger": 0}
        for p in paths:
            fns = hopper_functions(cuobjdump, p, work / lib, say)
            dem = demangle(list(fns))
            for fn, ops in fns.items():
                census["functions"] += 1
                mk = mark(ops)
                census["wait"] += mk["wait"]
                census["trigger"] += mk["trigger"]
                d = dem.get(fn, fn)
                if fn in want or keep.search(d) or any(d.startswith(w) for w in want if len(w) > 40):
                    found.setdefault(fn, {"lib": lib, "file": str(p), "demangled": d[:400], **mk})
        out["libraries"][lib]["census_sm90" if not fast else "chain_kernels_found"] = census
        say("library done", lib, census)
    # 3. JIT caches: every cubin in the kernel volume
    import concurrent.futures as cf
    cubins = sorted(Path(KERNEL_MOUNT).rglob("*.cubin"))
    jit_n = len(cubins)
    say("jit cubins", jit_n)
    with cf.ThreadPoolExecutor(max_workers=os.cpu_count() or 8) as ex:
        for p, fns in zip(cubins, ex.map(lambda c: sass_functions(_run([cuobjdump, "-sass", str(c)])), cubins)):
            dem = demangle(list(fns))
            for fn, ops in fns.items():
                found.setdefault(fn, {"lib": "jit:" + str(p.relative_to(KERNEL_MOUNT)).split("/")[1], "file": str(p),
                                      "demangled": dem.get(fn, fn)[:400], **mark(ops)})
    say("jit done")
    out["jit"] = {"cubins": jit_n}
    # the chain's kernels
    by_dem = {}
    for fn, v in found.items():
        by_dem.setdefault(v.get("demangled", fn), (fn, v))
    for k in names:
        hit = found.get(k["mangled"]) or found.get(k["short"]) or (by_dem.get(k["mangled"]) or (None, None))[1]
        if hit is None and len(k["mangled"]) > 40:  # a profile keeps a name's first characters only
            hit = next((v for d, (fn, v) in by_dem.items() if d.startswith(k["mangled"][:120])), None)
        out["kernels"].append({**{x: k[x] for x in ("short", "mangled", "per_step", "ms_per_step")},
                               **(hit or {"lib": "not found", "wait": None, "trigger": None})})
    out["functions"] = found  # every JIT kernel, and each library kernel of the families asked for or of the chain
    # lane M's own Triton kernels in the cache: the positive control of ours
    out["controls"]["ours"] = {fn: v for fn, v in found.items() if fn in ("_hc_transition_a_rows", "_hc_transition_b",
                                                                        "_swiglu", "_router_select", "_moe_prep")}
    return out


@app.local_entrypoint()
def main(names: str, out: str, fast: bool = False, only: str = ""):
    ks = json.loads(Path(names).read_text())
    res = scan.remote(ks, fast, only)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("versions", "controls")}, indent=1)[:4000])
    print(json.dumps({k: v.get("census_sm90") or v.get("chain_kernels_found") for k, v in res["libraries"].items()}))
