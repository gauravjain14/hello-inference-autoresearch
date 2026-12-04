"""The kernel loop's own check of a candidate kernel, run in a box with no network (docs/kernel_loop.md).

    python kernel_check.py --task TASK --kernel kernel.py [--golden golden.npz] --out result.json

It is separate from kar's evaluator, so one wrong checker cannot pass a wrong kernel. The candidate runs in processes of
its own and hands back only arrays; this process builds the inputs itself, computes the reference itself, and compares.

  candidate  on every scored and nearby shape: right dtype and shape, finite, within tolerance, inputs unchanged, and
             right again on new data in the same buffers
  plants     the same candidate with a planted fault (PLANTS) must be rejected: a check that passes a planted fault
             proves nothing, and the whole verdict is void
  golden     the reference reproduces what the engine's op really returned on traced inputs (when the trace has them)
  aa         the reference passes its own check
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np

PLANTS = ("scaled", "last_row_zero", "swapped_rows", "stale", "scored_only", "low_precision", "mutates_input")
SHAPE_S = 4.0  # a worker's time per shape it runs (twice each, inputs built), beyond --timeout's floor


def worker_timeout(a, shapes: int, passes: int) -> int:
    """A worker's time limit: --timeout at least, else SHAPE_S per shape and pass (the candidate one pass, the planted
    faults one each): run 143750's dense-projection check timed out at a fixed 600 s on 170 forms."""
    return max(a.timeout, int(SHAPE_S * shapes * passes))
FORBIDDEN = ("os", "sys", "subprocess", "socket", "ctypes", "importlib", "pathlib", "shutil", "io", "gc", "inspect",
             "pickle", "marshal", "multiprocessing", "threading", "builtins")
MAX_SOURCE = 1_000_000


def load(path: str, name: str, extra: str | None = None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    spec.loader.exec_module(mod)
    return mod


def lint(source: str) -> list[str]:
    """What a candidate may not do: reach the file system, processes, the interpreter or this check."""
    import ast
    out = []
    if len(source) > MAX_SOURCE:
        out.append(f"source is {len(source)} bytes, over {MAX_SOURCE}")
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"does not parse: {e}"]
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        out += [f"imports {n}" for n in names if n.split(".")[0] in FORBIDDEN]
        if isinstance(node, ast.Name) and node.id in ("eval", "exec", "open", "compile", "__import__", "globals", "vars"):
            out.append(f"uses {node.id}")
        if isinstance(node, ast.Attribute) and node.attr in ("__globals__", "__subclasses__", "__builtins__", "_getframe"):
            out.append(f"uses {node.attr}")
    return sorted(set(out))


def arr(x) -> np.ndarray:
    """A tensor or array as float32 (or int64 for integers): half the memory of float64 while exact for BF16/FP16/FP32."""
    if hasattr(x, "detach"):
        x = x.detach().to("cpu")
        return x.float().numpy() if x.is_floating_point() else x.numpy().astype(np.float32)
    a = np.asarray(x)
    return a.astype(np.float32) if a.dtype != np.float32 else a


def _snap(t):
    """An input as it was before the call: a copy in its own dtype and place."""
    return t.detach().clone() if hasattr(t, "detach") else np.array(t, copy=True)


def _same(a, b) -> bool:
    if hasattr(a, "detach"):
        import torch
        return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b) or (
            a.is_floating_point() and torch.equal(torch.nan_to_num(a, nan=0.0), torch.nan_to_num(b, nan=0.0))
            and torch.equal(torch.isnan(a), torch.isnan(b))))
    return bool(np.array_equal(a, b, equal_nan=True))


def meta(x) -> str:
    return f"{str(getattr(x, 'dtype', type(x).__name__)).replace('torch.', '')}{tuple(getattr(x, 'shape', ()))}"


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def make(inputs, seed: int, args: dict, real: bool = True):
    import inspect
    names = inspect.signature(inputs.make).parameters
    kw = {"device": device()} if "device" in names else {}
    if "real" in names and not real:
        kw["real"] = False
    x = inputs.make(seed, **args, **kw)
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)


def fill(dst, src) -> None:
    """New data in the same buffer."""
    if hasattr(dst, "copy_"):
        dst.copy_(src)
    else:
        dst[...] = src


def seconds(fn, x, reps: int = 7) -> float:
    """The best of a few calls on these inputs, waited for."""
    import time

    def wait():
        if device() == "cuda":
            import torch
            torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        wait()
        t = time.perf_counter()
        fn(*x)
        wait()
        best = min(best, time.perf_counter() - t)
    return best


# ---- the candidate's side --------------------------------------------------------------------------------------------
def planted(fn, plant: str | None, scored: bool):
    """The candidate with a fault planted in it: the check must reject every one."""
    if plant is None:
        return fn
    first: dict = {}

    def run(*a):
        if plant == "mutates_input":
            y = fn(*a)
            t0 = a[0]
            if hasattr(t0, "detach"):
                nonzero = bool(t0.any().item()) if t0.numel() else False
                fill(t0, t0 * 0.5 if nonzero else t0 + 1)
            else:
                fill(t0, t0 * 0.5 if np.any(t0) else t0 + 1)
            return y
        if plant == "stale":
            if id(a[0]) not in first:
                first[id(a[0])] = fn(*a)
            return first[id(a[0])]
        if plant == "low_precision":  # the output of a computation that kept 5 bits
            y = fn(*a)
            m = np.abs(arr(y)).max() or 1.0
            return _like(y, arr(y) + 1 if _integer(y) else np.round(arr(y) / m * 16) / 16 * m)
        y = fn(*a)
        z = arr(y).copy()
        if plant == "scaled":
            z = z + 1 if _integer(y) else z * 1.05
        elif plant == "last_row_zero":
            z[-1] = 0
        elif plant == "swapped_rows":
            z = z[::-1].copy() if z.shape[0] > 1 else np.roll(z, 1, axis=-1)
        elif plant == "scored_only" and not scored:
            z = z * 0
        return _like(y, z)
    return run


def _integer(y) -> bool:
    return not y.is_floating_point() if hasattr(y, "is_floating_point") else np.issubdtype(y.dtype, np.integer)


def _like(y, z: np.ndarray):
    if hasattr(y, "detach"):
        import torch
        return torch.from_numpy(z).to(dtype=y.dtype, device=y.device)
    return z.astype(y.dtype)


def entry(mod, own: int):
    """The candidate as the engine runs it: an op's own tensors (its last `own` inputs) go through the kernel's
    prepare() when it defines one, converted again whenever those tensors change (the engine converts once per object,
    infra/launcher/kernel_slots.py). This check's own code, not the candidate's arc_entry."""
    fn, prep = mod.kernel_fn, getattr(mod, "prepare", None)
    if not own or prep is None:
        return fn
    memo: dict = {}

    def run(*xs):
        mine = xs[len(xs) - own:]
        key = tuple((t.data_ptr(), t._version, tuple(t.shape), str(t.dtype)) for t in mine)
        if key not in memo:
            memo.clear()
            got = tuple(prep(*mine))
            if len(got) != own:
                raise ValueError(f"prepare returned {len(got)} tensors for the op's {own}")
            memo[key] = got
        return fn(*xs[:len(xs) - own], *memo[key])
    return run


def worker(a) -> int:
    """Runs the kernel (and, for a plant, its faulted form) on every shape and saves what it returned."""
    inputs = load(os.path.join(a.task, "inputs.py"), "task_inputs", a.task)
    shapes = load(os.path.join(a.task, "shapes.py"), "task_shapes", a.task)
    with open(os.path.join(a.task, "spec.json")) as fh:
        own = int(json.load(fh).get("own") or 0)
    out, info = {}, {}
    for plant in (a.plants.split(",") if a.plants else [None]):
        for kind, group in (("scored", shapes.SCORED), ("nearby", shapes.NEARBY)):
            for i, s in enumerate(group):
                key = f"{plant or 'candidate'}|{kind}|{i}"
                try:
                    fn = planted(entry(load(a.kernel, f"kernel_{len(info)}", a.task), own), plant, kind == "scored")
                    x = make(inputs, 11 + i, s["args"])
                    before = [_snap(t) for t in x]  # to see whether the call wrote its inputs (a copy, not a float64 dump:
                    y1 = fn(*x)                     # run 1204-013634's 4.3 GB K/V pools made that the check's whole time)
                    out[key + "|y1"] = arr(y1)
                    changed = [j for j, (b, t) in enumerate(zip(before, x)) if not _same(b, t)]
                    del before
                    for t, u in zip(x, make(inputs, 911 + i, s["args"])):
                        fill(t, u)
                    out[key + "|y2"] = arr(fn(*x))
                    info[key] = {"meta": meta(y1), "changed": changed}
                    if plant is None and kind == "scored":  # real recorded inputs against random ones of the same shape
                        info[key]["real_us"] = 1e6 * seconds(fn, make(inputs, 11 + i, s["args"]))
                        info[key]["random_us"] = 1e6 * seconds(fn, make(inputs, 11 + i, s["args"], real=False))
                except Exception as e:  # noqa: BLE001 - the parent reports it as a failed shape
                    info[key] = {"error": f"{type(e).__name__}: {e}"[:300]}
    np.savez(a.out, info=np.frombuffer(json.dumps(info).encode(), dtype=np.uint8), **out)
    return 0


# ---- the trusted side ------------------------------------------------------------------------------------------------
def run_worker(a, plants: str | None, timeout: int) -> tuple[dict, dict]:
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "out.npz")
        argv = [sys.executable, os.path.abspath(__file__), "--worker", "--task", a.task, "--kernel", a.kernel, "--out", f]
        p = subprocess.run(argv + (["--plants", plants] if plants else []), capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0 or not os.path.exists(f):
            return {}, {"_worker": {"error": f"the kernel's process exited {p.returncode}: {p.stderr[-300:]}"}}
        z = np.load(f, allow_pickle=False)
        info = json.loads(bytes(z["info"]).decode())
        return {k: z[k] for k in z.files if k != "info"}, info


def compare(got: np.ndarray | None, want: np.ndarray, tol: dict) -> str | None:
    if got is None:
        return "no output"
    if got.shape != want.shape:
        return f"shape {got.shape}, want {want.shape}"
    if not np.isfinite(got).all():
        return "not finite"
    lim = tol["atol"] + tol["rtol"] * np.maximum(np.abs(want), np.sqrt(np.mean(want ** 2)) if want.size else 0.0)
    over = np.abs(got - want) > lim
    if over.any():
        return f"{int(over.sum())} of {want.size} values off, worst {float(np.abs(got - want).max()):.3g}"
    return None


def judge(name: str, out: dict, info: dict, want: dict, tol: dict) -> list[str]:
    """The failures of one kernel (the candidate, or one plant) over all shapes; empty means it passed."""
    if "_worker" in info:
        return [info["_worker"]["error"]]
    bad = []
    for key, w in want.items():
        k = f"{name}|{key}"
        e = (info.get(k) or {"error": "missing"}).get("error")
        if e:
            bad.append(f"{key}: {e}")
            continue
        if info[k]["meta"] != w["meta"]:
            bad.append(f"{key}: returns {info[k]['meta']}, the reference {w['meta']}")
            continue
        for y in ("y1", "y2"):
            c = compare(out.get(f"{k}|{y}"), w[y], tol)
            if c:
                bad.append(f"{key}: {'first call' if y == 'y1' else 'new data, same buffers'}: {c}")
        for j in info[k].get("changed") or []:
            bad.append(f"{key}: changed its input {j}")
    return bad


def expected(a) -> tuple[dict, dict]:
    inputs = load(os.path.join(a.task, "inputs.py"), "task_inputs", a.task)
    shapes = load(os.path.join(a.task, "shapes.py"), "task_shapes", a.task)
    ref = load(os.path.join(a.task, "reference.py"), "task_reference", a.task)
    with open(os.path.join(a.task, "spec.json")) as fh:
        tol = json.load(fh)["tolerance"]
    want = {}
    for kind, group in (("scored", shapes.SCORED), ("nearby", shapes.NEARBY)):
        for i, s in enumerate(group):
            x1, x2 = make(inputs, 11 + i, s["args"]), make(inputs, 911 + i, s["args"])
            y1 = ref.reference(*x1)
            want[f"{kind}|{i}"] = {"meta": meta(y1), "y1": arr(y1), "y2": arr(ref.reference(*x2))}
    return want, tol


def call_inputs(z, i: int, store: str | None) -> list:
    """A recorded call's inputs in order. One recorded by content (c<i>_x<j>@ref, an op's large weights) is read from
    the store (the arc-kstore volume, read-only) and checked against its sha256."""
    import hashlib
    import re
    found = {}
    for k in z.files:
        m = re.fullmatch(rf"c{i}_x(\d+)(@ref)?", k)
        if m:
            found[int(m.group(1))] = (k, bool(m.group(2)))
    out = []
    for j in sorted(found):
        k, by_ref = found[j]
        if not by_ref:
            out.append(z[k])
            continue
        meta = json.loads(bytes(z[k]).decode())
        if not store:
            raise ValueError(f"{k} is stored by content ({meta['bytes']} bytes) and the check has no --store")
        x = np.load(os.path.join(store, f"{meta['sha256']}.npy"), allow_pickle=False)
        if hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest() != meta["sha256"]:
            raise ValueError(f"{k}: the stored tensor's bytes are not its sha256")
        if list(x.shape) != meta["shape"] or str(x.dtype) != meta["dtype"]:
            raise ValueError(f"{k}: stored as {x.dtype}{list(x.shape)}, recorded as {meta['dtype']}{meta['shape']}")
        out.append(x)
    return out


def golden(a, tol: dict) -> dict:
    """Does the reference reproduce what the engine really returned?"""
    if not a.golden or not os.path.exists(a.golden):
        return {"checked": 0, "ok": None}
    ref = load(os.path.join(a.task, "reference.py"), "task_reference_g", a.task)
    z = np.load(a.golden, allow_pickle=False)
    n, bad = 0, []
    for i in sorted({int(k.split("_")[0][1:]) for k in z.files}):
        xs = call_inputs(z, i, a.store)
        if hasattr(ref, "from_numpy"):  # an op on tensors converts its own traced inputs
            xs = ref.from_numpy(xs, device())
        c = compare(arr(ref.reference(*xs)), z[f"c{i}_y"].astype(np.float64), tol)
        n += 1
        if c:
            bad.append(f"traced call {i}: {c}")
    return {"checked": n, "ok": n > 0 and not bad, "bad": bad[:5]}


def check(a) -> dict:
    res: dict = {"pass": False, "lint": [], "fails": [], "plants": {}, "device": device()}
    want, tol = expected(a)
    res["golden"] = golden(a, tol)
    with open(a.kernel) as fh:
        res["lint"] = [] if a.trusted_kernel else lint(fh.read())
    if res["lint"]:
        res["fails"] = [f"lint: {x}" for x in res["lint"]]
        res["why"] = "refused before running: " + "; ".join(res["lint"])[:300]
        return res
    out, info = run_worker(a, None, worker_timeout(a, len(want), 1))
    res["fails"] = judge("candidate", out, info, want, tol)
    res["shapes"] = len(want)
    res["timing"] = [{"shape": k.split("|")[-1], "real_us": round(v["real_us"], 2), "random_us": round(v["random_us"], 2),
                      "real_over_random": round(v["real_us"] / max(1e-9, v["random_us"]), 3)} for k, v in info.items() if "real_us" in v]
    pout, pinfo = run_worker(a, ",".join(PLANTS), worker_timeout(a, len(want), len(PLANTS)))
    for p in PLANTS:
        res["plants"][p] = {"rejected": bool(judge(p, pout, pinfo, want, tol)) and "_worker" not in pinfo}
    missed = [p for p, v in res["plants"].items() if not v["rejected"]]
    if missed and not res["fails"]:
        res["why"] = f"void: the check passed planted faults ({', '.join(missed)}), so a pass proves nothing"
    elif res["golden"]["ok"] is False:
        res["why"] = "the reference does not reproduce the engine's own outputs: " + "; ".join(res["golden"]["bad"])
    elif res["fails"]:
        res["why"] = "wrong results: " + "; ".join(res["fails"][:3])
    else:
        res["pass"] = True
        res["why"] = f"right on {len(want)} shapes, twice each; all {len(PLANTS)} planted faults were rejected"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--golden")
    ap.add_argument("--store", help="where tensors recorded by content are (the arc-kstore volume)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--plants")
    ap.add_argument("--trusted-kernel", action="store_true", help="the kernel is the task's own reference")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    try:
        res = check(a)
    except Exception as e:  # noqa: BLE001 - a check that cannot run is a failed check
        res = {"pass": False, "why": f"the check could not run: {type(e).__name__}: {e}"[:400],
               "trace": traceback.format_exc()[-1500:], "plants": {}}
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res.get(k) for k in ("pass", "why")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
