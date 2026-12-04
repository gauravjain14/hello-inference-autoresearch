"""Kernel tasks the stack writes by itself (docs/kernel_loop.md): floors from a bound probe, and the kar task folder.

Nothing here runs author code or needs a GPU. Inputs are a profiled site (arc/kernel_loop.py `sites`), the GPU's
measured rates (a probe record: arc/kernel_probe.py on the GPU) and the current best kernel's source.

A site is one op the engine calls: {site, ref, family, phase, entry, regimes: {regime: {us, calls, shapes}}}. A shape
is one traced call form:

    {name, count, args: {...}, tensors: [{name, role, shape, dtype, touched, lo, hi, std}], bytes: {read, write}, flops: {pipe: n}}

`args` is what the generated inputs.py builds inputs from; when a trace gives only `tensors`, args is {"case": i}.
`bytes` and `flops` come from the tracer when it counted them (for example the experts a batch really touched); else
they are worked out from the tensors.

The floor of one call is what the hardware cannot beat:

    max(bytes to move / measured bandwidth, flops per pipe / measured peak of that pipe) + one launch

Bytes that fit in L2 count at the L2 rate, and writes that L2 absorbs do not count. A floor is `probed` only when every
rate in it was measured on the GPU; a spec-sheet floor may rank a gap but never closes one.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

DTYPE_BYTES = {"bf16": 2, "bfloat16": 2, "float16": 2, "fp16": 2, "float32": 4, "fp32": 4, "float64": 8, "fp8": 1,
               "float8_e4m3fn": 1, "float8_e5m2": 1, "float8_e8m0fnu": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4,
               "int64": 8, "bool": 1}
ATOL = {"bf16": (2e-3, 1.0 / 64), "bfloat16": (2e-3, 1.0 / 64), "float16": (1e-3, 1.0 / 256)}  # (atol, rtol) by output dtype
DEFAULT_TOL = (1e-5, 1e-4)
PROBE_KEYS = ("dram_gbs", "l2_gbs", "l2_bytes", "launch_us")
PIPE_KEYS = {"bf16": "bf16_tflops", "fp8": "fp8_tflops", "fp32": "fp32_tflops", "fp16": "bf16_tflops"}
KERNEL_FAMILIES = ("gemm", "moe", "attention", "sampling", "collective")  # worth a kernel of its own; the rest are fused
GENERATED = ("task.toml", "spec.json", "shapes.py", "opmodel.py", "inputs.py", "DESCRIPTION.md")  # never an author's


class TaskError(ValueError):
    pass


def slug(site: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", site.lower()).strip("-")[:48]


def sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


# ---- floors ----------------------------------------------------------------------------------------------------------
def shape_bytes(shape: dict) -> dict:
    """{read, write}: what a call must move, counted by the tracer or worked out from its tensors."""
    if shape.get("bytes"):
        return {"read": float(shape["bytes"].get("read") or 0), "write": float(shape["bytes"].get("write") or 0)}
    read = write = 0.0
    for t in shape.get("tensors") or []:
        n = DTYPE_BYTES.get(str(t.get("dtype")), 4) * math.prod(t["shape"]) * float(t.get("touched", 1.0))
        if t.get("role") == "out":
            write += n
        else:
            read += n
    return {"read": read, "write": write}


def call_floor(shape: dict, probe: dict) -> dict:
    """The floor of one call in us, what bounds it, and the numbers it came from."""
    b = shape_bytes(shape)
    l2 = float(probe.get("l2_bytes") or 0)
    in_l2 = min(b["read"], l2)
    mem = (b["read"] - in_l2) / (probe["dram_gbs"] * 1e3)  # GB/s x 1e3 = bytes per us
    mem += in_l2 / (max(probe.get("l2_gbs") or 0, probe["dram_gbs"]) * 1e3)
    mem += max(0.0, b["write"] - l2) / (probe["dram_gbs"] * 1e3)
    math_us = {}
    for pipe, n in (shape.get("flops") or {}).items():
        rate = probe.get(PIPE_KEYS.get(pipe, ""))
        if rate:
            math_us[pipe] = float(n) / (rate * 1e6)  # TFLOP/s x 1e6 = flop per us
    bound, t = max([("memory", mem)] + list(math_us.items()), key=lambda kv: kv[1])
    launch = float(probe.get("launch_us") or 0)
    return {"floor_us": t + launch, "bound": bound if t > launch else "launch", "mem_us": mem, "math_us": math_us,
            "launch_us": launch, "read": b["read"], "write": b["write"]}


def gemm_flops(shape: dict) -> dict:
    """{pipe: flops} of one call of a matrix multiply, from its traced tensors: the first input (M rows of K) and the
    output (the same M rows of N) give 2 x M x N x K, on the FP8 pipe when an input is FP8 (the weights), else BF16.
    {} when the tensors do not read as a multiply, so the floor stays the memory one."""
    ins = [t for t in shape.get("tensors") or [] if t.get("role") == "in" and t.get("shape")]
    out = next((t for t in shape.get("tensors") or [] if t.get("role") == "out" and t.get("shape")), None)
    if not ins or out is None or len(ins[0]["shape"]) < 2 or len(out["shape"]) < 2:
        return {}
    m = math.prod(ins[0]["shape"][:-1])
    if m != math.prod(out["shape"][:-1]):
        return {}
    fp8 = any("float8" in str(t.get("tensor_dtype") or t.get("dtype")) for t in ins)
    return {"fp8" if fp8 else "bf16": 2.0 * m * out["shape"][-1] * ins[0]["shape"][-1]}


OP_MODEL = 2  # 2: attention calls counted by FLOPs and the bytes they must move (attention_cost); 1: their tensors' bytes


def regime_context(name: str, reg: dict | None = None) -> dict | None:
    """What a regime asks of attention: {"kind": "decode", "context"} or {"kind": "prefill", "depth", "chunk"}. Exact
    from the profile's regime record when it carries them, else read from the regime's name as arc/kernel_loop.py and
    the worker write it ("decode b4 @98k", "prefill 8192 tok @327k": thousands rounded down, so a floor stays below)."""
    reg = reg or {}
    if reg.get("context_tokens") is not None or reg.get("depth") is not None:
        if reg.get("kind") == "prefill" or reg.get("depth") is not None:
            return {"kind": "prefill", "depth": int(reg.get("depth") or 0), "chunk": int(reg.get("tokens") or 0)}
        m = re.match(r"^decode b(\d+)", name)
        return {"kind": "decode", "context": int(reg["context_tokens"]), "batch": int(m.group(1)) if m else None}
    m = re.match(r"^decode b(\d+)(?: @(\d+)k)?$", name)
    if m:
        return {"kind": "decode", "context": int(m.group(2) or 4) * 1000, "batch": int(m.group(1))}
    m = re.match(r"^prefill (\d+) tok(?: @(\d+)k)?$", name)
    if m:
        return {"kind": "prefill", "depth": int(m.group(2) or 0) * 1000, "chunk": int(m.group(1))}
    return None


def attention_cost(shape: dict, ctx: dict | None) -> dict:
    """{flops, bytes} of one paged attention call, from its traced tensors and what its regime asks: the queries (the
    first 3-D input, tokens x heads x dim), the paged K and V caches (4-D inputs, pages x page size x KV heads x dim:
    the pool, of which a call reads only its sequences' keys) and the page table (2-D integer: sequences x pages, so a
    sequence reaches at most pages x page size keys: a local layer's window). Each query attends, on average, the
    context before it plus half the new tokens (causal), up to that reach. FLOPs: QK and PV, 4 x tokens x heads x dim x
    keys. Bytes, each once: the queries, the output, every other input but the pools (bias band, gates, tables), and
    K and V for the keys the call reaches. {} when the call does not read as one (the tensors' bytes stand)."""
    ts = [t for t in shape.get("tensors") or [] if t.get("shape")]
    ins = [t for t in ts if t.get("role") != "out"]
    out = next((t for t in ts if t.get("role") == "out"), None)
    q = next((t for t in ins if len(t["shape"]) == 3 and not _is_int(t)), None)
    pools = [t for t in ins if len(t["shape"]) == 4 and not _is_int(t)]
    table = next((t for t in ins if len(t["shape"]) == 2 and _is_int(t)), None)
    if ctx is None or q is None or out is None or len(pools) != 2 or table is None:
        return {}
    tokens, heads, dim = q["shape"]
    _, page, kv_heads, kv_dim = pools[0]["shape"]
    seqs, pages = table["shape"]
    if dim != kv_dim or not seqs or heads % max(kv_heads, 1):
        return {}
    per_seq = tokens / seqs
    if ctx.get("batch"):  # a decode graph runs padded to its captured batch: only the regime's sequences read keys
        seqs = min(seqs, int(ctx["batch"]))
        tokens = per_seq * seqs
    reach = pages * page
    before = ctx["context"] if ctx["kind"] == "decode" else ctx["depth"] + ctx["chunk"] / 2 - per_seq / 2
    keys = min(reach, max(0.0, before) + per_seq / 2)  # each query's keys, on average (causal)
    span = min(reach, max(0.0, before) + per_seq)  # the furthest key a sequence's queries reach in this call
    eb = lambda t: DTYPE_BYTES.get(str(t.get("dtype")), 4)  # noqa: E731
    kv = sum(seqs * span * kv_heads * kv_dim * eb(t) for t in pools)
    other = sum(eb(t) * math.prod(t["shape"]) for t in ins if t not in pools)
    pipe = "fp8" if "float8" in str(q.get("dtype")) or q.get("dtype") == "fp8" else "bf16"
    return {"flops": {pipe: 4.0 * tokens * heads * dim * keys},
            "bytes": {"read": other + kv, "write": eb(out) * math.prod(out["shape"])},
            "attention": {"keys": round(keys, 1), "span": round(span, 1), "reach": reach, "seqs": seqs}}


def attention_mean(case: dict) -> dict:
    """{flops, bytes} of a merged call form over the regimes it ran in, weighted as the form's time is: one form runs at
    every depth (the same shapes), and what it costs follows the depth."""
    regs = case.get("regimes") or {case.get("regime") or "": 1.0}
    got = [(w, attention_cost(case, regime_context(r))) for r, w in regs.items()]
    got = [(w, c) for w, c in got if c]
    tot = sum(w for w, _ in got)
    if not got or tot <= 0:
        return {}
    pipe = next(iter(got[0][1]["flops"]))
    return {"flops": {pipe: sum(w * c["flops"][pipe] for w, c in got) / tot},
            "bytes": {k: sum(w * c["bytes"][k] for w, c in got) / tot for k in ("read", "write")}}


def _is_int(t: dict) -> bool:
    return str(t.get("dtype")).startswith(("int", "uint", "bool"))


def site_floor(site: dict, probe: dict, regimes: dict | None = None) -> dict:
    """{regime: {floor_us per step, bound, calls}} for a site: each shape's call floor times its calls per step. A matrix
    multiply's shapes count their flops when the tracer did not (a prompt chunk's projections are bound by math); a
    paged attention call counts its FLOPs and the bytes it must move (attention_cost), not its pools' sizes.
    `regimes`: the profile's regime records (their context, when recorded)."""
    out = {}
    for reg, r in (site.get("regimes") or {}).items():
        shapes = r.get("shapes") or []
        if not shapes:
            continue
        total, bounds = 0.0, {}
        ctx = regime_context(reg, (regimes or {}).get(reg)) if site.get("family") == "attention" else None
        for s in shapes:
            if site.get("family") == "gemm" and not s.get("flops"):
                s = {**s, "flops": gemm_flops(s)}
            if site.get("family") == "attention" and not s.get("flops"):
                s = {**s, **attention_cost(s, ctx)}
            f = call_floor(s, probe)
            n = float(s.get("count") or 1)
            total += n * f["floor_us"]
            bounds[f["bound"]] = bounds.get(f["bound"], 0.0) + n * f["floor_us"]
        out[reg] = {"floor_us": total, "bound": max(bounds, key=bounds.get), "calls": r.get("calls")}
    return out


def probed(probe: dict) -> bool:
    return probe.get("source") == "measured" and all(probe.get(k) is not None for k in PROBE_KEYS)


def spec_sheet(gpu: dict) -> dict:
    """The GPU's published rates, for ranking before the probe has run. Never closes a gap."""
    return {"source": "spec sheet", "dram_gbs": gpu["hbm_tbs"] * 1e3, "l2_gbs": gpu["hbm_tbs"] * 1e3, "l2_bytes": 0,
            "launch_us": 0.0, "bf16_tflops": gpu["bf16_tflops"], "fp8_tflops": gpu["fp8_tflops"]}


# ---- the task folder -------------------------------------------------------------------------------------------------
TASK_FORMAT = 4  # how tasks are written and checked; a site that could not be tasked is tried again when this changes
# 3: a paged call's pools are compacted to the pages its table names (kernel_trace.compact_form)
# 4: the check sees written inputs from a copy, not float64 dumps (kernel_check; run 1204-013634's check timed out)
MAX_CASES = 24  # scored call forms per task, by weight: the check runs each twice, with 7 planted faults, in 600 s
CASE_COVER = 0.95  # ... at least this share of the weight, when MAX_CASES allows


def cases(site: dict) -> list[dict]:
    """The traced shapes of a site over its regimes, weighted by the seconds each costs, each with args that inputs.py
    can build from. One call form seen in several regimes is one case (its weights summed); only the heaviest are kept,
    up to MAX_CASES and at least CASE_COVER of the weight: run 143750's dense projections had 170 forms, and its
    reference check timed out at 600 s."""
    merged: dict[str, dict] = {}
    for reg, r in sorted((site.get("regimes") or {}).items()):
        shapes = r.get("shapes") or []
        tot = sum(float(s.get("count") or 1) for s in shapes) or 1.0
        for s in shapes:
            w = float(r.get("weight", 1.0)) * float(s.get("count") or 1) / tot
            key = json.dumps([[t.get("shape"), t.get("dtype")] for t in s.get("tensors") or []] or [s.get("args"), s.get("name")],
                             sort_keys=True)
            if key in merged:
                merged[key]["weight"] += w
                merged[key]["regimes"][reg] = merged[key]["regimes"].get(reg, 0.0) + w
            else:
                merged[key] = {**s, "regime": reg, "weight": w, "regimes": {reg: w}}
    out = sorted(merged.values(), key=lambda c: -c["weight"])
    total = sum(c["weight"] for c in out) or 1.0
    keep, acc = [], 0.0
    for c in out:
        if len(keep) >= MAX_CASES or (keep and acc >= CASE_COVER * total):
            break
        keep.append(c)
        acc += c["weight"]
    from infra.launcher.kernel_trace import compact_form  # a paged call's pools as its recording keeps them
    out = [{**c, "weight": round(c["weight"], 6), **({"tensors": compact_form(c["tensors"])} if c.get("tensors") else {})}
           for c in keep]
    if not out:
        raise TaskError(f"{site.get('site')}: no traced shapes, so no task can be written (the engine's trace is missing)")
    for i, c in enumerate(out):
        c["id"] = i
        c["args"] = dict(c.get("args") or {"case": i})
        c["name"] = re.sub(r"[^A-Za-z0-9_]+", "_", c.get("name") or f"{c['regime']}_{i}").strip("_")[:60]
    return out


def nearby(cs: list[dict]) -> list[dict]:
    """Shapes the kernel is not scored on but must get right: each dynamic size one up, and about half."""
    out, seen = [], {json.dumps(c["args"], sort_keys=True) for c in cs}
    varying = {k for c in cs for k, v in c["args"].items() if isinstance(v, int) and not isinstance(v, bool)
               and len({d["args"].get(k) for d in cs}) > 1}
    for c in cs:
        keys = sorted(varying) or sorted(k for k, v in c["args"].items() if isinstance(v, int))[:1]
        for k in keys:
            if k == "case" or not isinstance(c["args"].get(k), int):
                continue
            for v in (c["args"][k] + 1, max(1, c["args"][k] // 2 + 1)):
                a = {**c["args"], k: v}
                key = json.dumps(a, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    out.append({"name": f"near_{len(out)}_{k}{v}", "args": a})
    for c in cs:  # tensor-only traces: one more and half the rows of the first input
        if "case" in c["args"] and c.get("tensors"):
            rows = c["tensors"][0]["shape"][0] if c["tensors"][0].get("shape") else 1
            for v in {rows + 1, max(1, rows // 2 + 1)} - {rows}:
                out.append({"name": f"near_{len(out)}_rows{v}", "args": {**c["args"], "rows": v}})
    return out[:12]


RECORDED = "recorded.npz"  # the engine's own calls: inputs c<i>_x<j> and outputs c<i>_y

# How to look for a faster kernel: general methods, never a model's answer (arc/tests/test_kernel_method.py keeps it
# free of model-specific names and numbers). Every kernel task's DESCRIPTION.md carries it, and the kernels lane's brief.
METHOD = """How to look for the faster kernel (general methods; the examples are from other ops):
1. Roofline first. Divide each call's bytes and FLOPs (`opmodel.py`) by its measured time and compare with the GPU's
   peak (the rates above). A call at a small fraction of peak is a large target, not a kernel "at the limit". Example:
   a decode-size GEMM moving 9.2 MB in 69 us runs at 133 GB/s on a GPU with several TB/s.
2. Specialize regions. Where a mask, bias or scale is the identity over a large region of the iteration space (below a
   causal diagonal, outside a window, past the end of a correction band), loop over that region without it and apply
   it only where it changes values. Example: causal attention masks only the diagonal tiles; the tiles fully below the
   diagonal run unmasked.
3. Compose. Run the plain part of an op on the best vendor or library kernel in the image (FlashAttention, cuBLAS,
   CUTLASS, FlashInfer) and only the special part on a custom kernel, then merge exactly: partial attentions by their
   log-sum-exp, GEMM partial products as split-K sums. Example: attention over a shared prefix runs on the library
   kernel and the per-request suffix on another, merged by log-sum-exp (cascade attention).
4. Read what the reference engines run for the same op on the same GPU (file:line) before writing anything. Example: a
   sparse attention indexer's stand-in took 19,954 us per layer where a serving engine's kernel for the same op on the
   same GPU took 1,295 us.
5. Few rows want wide grids. At decode sizes (a handful of rows) a kernel is latency-bound: count its programs against
   the SMs, and split a grid of one program per row or per few routes over columns as well (each program then does the
   same arithmetic: the same bits). Fuse only steps with no grid-wide dependency between them: a fusion that leaves one
   program per output chunk to recompute a reduction every other chunk also needs serializes the work and loses.
   Example: a three-step low-rank mix (row norm, down projection, mix) fused into one program per column chunk gave the
   same bits and ran 6x slower than its three wide launches; an elementwise activation over 8 programs ran 9 us and
   over a program per column block 4.5 us."""
MAX_RECORDED = 16 << 20  # bytes of recordings a task carries

INPUTS = '''"""Generated by arc/kernel_tasks.py. A traced shape gets the engine's own recorded inputs when there are any (random data can
be far faster or slower than real data); other shapes, and shapes with no recording, get random data in the traced ranges."""
import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "spec.json")) as fh:
    CASES = json.load(fh)["cases"]
REAL = []
STORE = "/kstore"  # tensors recorded by content (an op's large weights), mounted read-only where a box asks for them
if os.path.exists(os.path.join(HERE, "recorded.npz")):
    import numpy as np
    z = np.load(os.path.join(HERE, "recorded.npz"), allow_pickle=False)

    def _x(k):
        if k in z.files:
            return z[k]
        meta = json.loads(bytes(z[k + "@ref"]).decode())
        f = os.path.join(STORE, meta["sha256"] + ".npy")
        return np.load(f, allow_pickle=False) if os.path.exists(f) else None
    for i in sorted({k.split("_")[0] for k in z.files}):
        n = sum(1 for k in z.files if k.startswith(f"{i}_x"))
        xs = [_x(f"{i}_x{j}") for j in range(n)]
        if all(x is not None for x in xs):  # without the store, this call's shapes get random data instead
            REAL.append(xs)
DT = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32,
      "fp32": torch.float32, "uint8": torch.uint8, "int8": torch.int8, "int32": torch.int32, "int64": torch.int64,
      "bool": torch.bool, "fp8": torch.uint8, "float8_e4m3fn": torch.float8_e4m3fn, "float8_e5m2": torch.float8_e5m2}


def as_dtype(x, dtype):
    """A recorded array as the op's tensor: FP8 is recorded as its raw bytes (uint8), BF16 as float32."""
    dt = DT[dtype]
    return x.view(dt) if str(dtype).startswith("float8") and x.dtype == torch.uint8 else x.to(dt)


def recorded(seed, ts, device):
    """A recorded call of exactly these shapes; another seed gives another call, or the same one with its rows moved on."""
    hits = [xs for xs in REAL if [list(x.shape) for x in xs] == [t["shape"] for t in ts]]
    if not hits:
        return None
    xs = [as_dtype(torch.from_numpy(x).to(device), t["dtype"]) for x, t in zip(hits[seed % len(hits)], ts)]
    if xs and xs[0].dim() > 1:
        xs[0] = torch.roll(xs[0], (seed // len(hits)) % xs[0].shape[0], 0)
    return tuple(xs)


def make(seed, case, rows=None, real=True, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    ts = [t for t in CASES[case]["tensors"] if t.get("role") != "out"]
    got = recorded(seed, ts, device) if real and rows is None else None
    if got is not None:
        return got
    old = ts[0]["shape"][0] if ts and ts[0]["shape"] else None
    out = []
    for t in ts:
        shape = [rows if rows is not None and i == 0 and d == old and t.get("role") == "in" else d
                 for i, d in enumerate(t["shape"])]
        dt = DT[t["dtype"]]
        if dt.is_floating_point:
            x = torch.randn(shape, generator=g, device=device) * float(t.get("std") or 1.0) + float(t.get("mean") or 0.0)
            out.append(x.to(dt))
        else:
            lo, hi = int(t.get("lo") or 0), int(t.get("hi") if t.get("hi") is not None else 255)
            out.append(torch.randint(lo, hi + 1, shape, generator=g, device=device).to(dt))
    return tuple(out)
'''


# An op that keeps tensors on its object (the site map's `self`: weights, scales) takes them as its last inputs. A kernel
# may keep them in a layout of its own: it defines prepare(*own) -> the same number of tensors, which the engine's binder
# runs once per object when it is built (infra/launcher/kernel_slots.py), and kernel_fn takes the prepared tensors. kar
# and the loop's own check call the task's entry, arc_entry: prepare's result is kept until those tensors change, so a
# benchmark times the kernel, not the conversion.
ENTRY = '''

# ---- the kernel loop's entry: kar and the loop call this; keep it as it is (arc/kernel_tasks.py ENTRY) ----
ARC_OWN = {own}  # the op's own tensors: its last ARC_OWN inputs, as the engine holds them
_arc_prepared = {{}}


def arc_entry(*xs):
    try:
        prep = prepare
    except NameError:
        prep = None
    if prep is None:
        return kernel_fn(*xs)
    own = xs[len(xs) - ARC_OWN:]
    key = tuple((t.data_ptr(), t._version, tuple(t.shape), str(t.dtype)) for t in own)
    if key not in _arc_prepared:
        _arc_prepared.clear()
        _arc_prepared[key] = tuple(prep(*own))
    return kernel_fn(*xs[:len(xs) - ARC_OWN], *_arc_prepared[key])
'''


def entry_footer(own: int) -> str:
    return ENTRY.format(own=int(own)) if own else ""


def toml(name: str, arch: str, tol: dict, precision: str, entry: str = "kernel_fn") -> str:
    q = json.dumps
    return (f"# Written by the kernel loop (arc/kernel_tasks.py). Do not edit: its hash is on record.\n"
            f"name = {q(name)}\narch = {q(arch)}\nentry = {q(entry)}\nreference = \"reference.py:reference\"\n"
            f"baseline = \"baseline.py\"\ninputs = \"inputs.py:make\"\nshapes = \"shapes.py:SCORED\"\n"
            f"nearby = \"shapes.py:NEARBY\"\n\n[tolerance]\natol = {tol['atol']}\nrtol = {tol['rtol']}\n"
            f"mean_err_ratio = 1.5\nmax_err_ratio = 4.0\n\n[rules]\nprecision = {q(precision)}\n\n"
            f"[bench]\nreps = 30\ncopies = 2\n\n[opmodel]\nbytes = \"opmodel.py:min_bytes\"\nflops = \"opmodel.py:flops\"\n")


def out_dtype(cs: list[dict]) -> str | None:
    for c in cs:
        for t in c.get("tensors") or []:
            if t.get("role") == "out":
                return str(t.get("dtype"))
    return None


def write(site: dict, *, task: str, attempt_no: int, base_commit: str, profile: str, probe: dict, baseline: str,
          base_kernel: str, reference: str, arch: str, measured: dict, findings: list[str] | None = None,
          engine_inputs: str | None = None, recorded: bytes | None = None, approach: str = "kernel",
          board: list[str] | None = None, known: list[str] | None = None) -> dict[str, str | bytes]:
    """The kar task folder {relative path: text} for a site. Everything that decides what is correct and how fast the
    hardware could be (shapes, inputs, tolerance, op model) is generated here from the trace and the probe; the
    reference is the engine's current op, as checked against its own recorded outputs; the baseline is the best kernel
    so far."""
    cs = cases(site)
    if site.get("family") == "attention":  # its op model: FLOPs and the bytes a call must move (attention_cost)
        cs = [{**c, **attention_mean(c)} if not c.get("flops") else c for c in cs]
    tol = dict(zip(("atol", "rtol"), ATOL.get(out_dtype(cs) or "", DEFAULT_TOL)))
    fl = site_floor(site, probe)
    models = {}
    for c in cs:
        models[json.dumps(c["args"], sort_keys=True)] = {"bytes": shape_bytes(c), "flops": c.get("flops") or {}}
    own = len(site.get("self") or [])
    forms = recorded_forms(recorded)
    real = [c for c in cs if forms and in_shapes(c) in forms]
    unrecorded = [c for c in cs if c not in real] if real else []
    if real:  # a kernel's speed counts only on the engine's own calls: shapes with no recording are checked, not scored
        cs = real
    spec = {"task": task, "site": site["site"], "ref": site.get("ref"), "family": site.get("family"), "own": own,
            "entry": site.get("entry") or "kernel_fn", "attempt_no": attempt_no, "base_commit": base_commit,
            "profile": profile, "probe": probe, "floor_us": {k: round(v["floor_us"], 4) for k, v in fl.items()},
            "measured_us": measured, "base_kernel": base_kernel, "tolerance": tol, "approach": approach,
            "recorded_sha256": sha(recorded) if recorded else None,
            "cases": [{k: c.get(k) for k in ("id", "name", "regime", "weight", "args", "tensors", "bytes", "flops",
                                             "count")} for c in cs],
            # the call forms the check runs (scored, and recorded-less ones under nearby): a new kernel serves exactly
            # these, the stock op every other form (kernel_slots.routed); task_format: how this task was written
            "checked_forms": sorted({form_key(c) for c in cs + unrecorded if c.get("tensors")}),
            "task_format": TASK_FORMAT}
    scored = [{"name": c["name"], "weight": max(1e-6, c["weight"]), "args": c["args"]} for c in cs]
    files = {
        "spec.json": json.dumps(spec, indent=1, sort_keys=True) + "\n",
        "shapes.py": "# Generated from the engine's trace.\nSCORED = " + repr(scored) + "\nNEARBY = " +
                     repr(nearby(cs) + [{"name": f"unrecorded_{c['name']}"[:60], "args": c["args"]} for c in unrecorded]) + "\n",
        "opmodel.py": ("# Generated: bytes and flops a call needs, per traced shape (0 for a shape that was not traced).\n"
                       "import json\nMODELS = " + repr(models) + "\n\n\ndef _m(a):\n"
                       "    return MODELS.get(json.dumps(a, sort_keys=True)) or {'bytes': {'read': 0, 'write': 0}, 'flops': {}}\n"
                       "\n\ndef min_bytes(**a):\n    return _m(a)['bytes']\n\n\ndef flops(**a):\n    return _m(a)['flops']\n"),
        "inputs.py": engine_inputs or INPUTS,
        "reference.py": reference,
        "baseline.py": baseline + (entry_footer(own) if "def arc_entry" not in baseline else ""),
        "task.toml": toml(task, arch, tol, "Accumulate in FP32 wherever the reference does. Do not lower any precision the "
                                           "reference keeps.", entry="arc_entry" if own else "kernel_fn"),
    }
    worst = max(fl.items(), key=lambda kv: kv[1]["floor_us"], default=(None, None))
    files["DESCRIPTION.md"] = (
        f"# {site['site']}: make the current best kernel faster\n\n"
        f"The stack wrote this task from a profile ({profile}) at engine commit {base_commit[:12]}. Nobody asked for it.\n\n"
        f"- What it must compute: `reference.py`, the engine's own op ({site.get('ref') or 'see the file'}).\n"
        f"- Start from: `baseline.py`, the best kernel so far ({base_kernel[:12]}). This is attempt {attempt_no + 1}.\n"
        + "".join(f"- {reg}: measured {measured.get(reg, 0):.2f} us per step, floor {v['floor_us']:.2f} us "
                  f"(bound by {v['bound']}; rates: {probe.get('source')})\n" for reg, v in sorted(fl.items()))
        + (f"- The largest floor is {worst[0]}.\n" if worst[0] else "")
        + "- Correct means: within the tolerance on the scored and the nearby shapes, on fresh data, with inputs unchanged.\n"
        + (f"- The scored shapes run on {'the engine' + chr(39) + 's own recorded inputs' if recorded else 'random inputs: nothing was recorded'}"
           + (f"; {len(unrecorded)} traced shapes with no recorded call are checked for correctness, not scored" if unrecorded else "")
           + ".\n")
        + (f"- The op keeps {own} tensors on its object (its last {own} inputs, as the engine holds them). A kernel may "
           "keep them in a layout of its own: define `prepare(*those tensors)` returning the same number of tensors, and "
           "make `kernel_fn` take the prepared ones. The engine converts once per object when it is built; `arc_entry` "
           "(the task's entry, keep it) does the same for kar and the check.\n" if own else "")
        + ("\nWhat earlier attempts on this op measured:\n" + "".join(f"- {f}\n" for f in findings) if findings else "")
        + ("\nThe board: what every task of this run measured, newest last (facts, not advice):\n" + "".join(f"- {b}\n" for b in board)
           if board else "")
        + "\n" + METHOD + "\n"
        + ("\nWhat the knowledge base records about this op (other runs' and lanes' measurements and rooflines, with "
           "their evidence):\n" + "".join(f"- {k}\n" for k in known) if known else ""))
    if recorded:
        files[RECORDED] = recorded
    return files


def traced_forms(site: dict) -> list[dict]:
    """Every traced call form of a site, over its regimes (not only the ones a task scores)."""
    return [x for r in (site.get("regimes") or {}).values() for x in r.get("shapes") or [] if x.get("tensors")]


def form_key(case: dict) -> str:
    """A traced call form as the binder sees a call (kernel_slots.routed): its inputs' shapes and dtypes, in order (the
    tracer's own key for the form)."""
    return json.dumps([[list(t["shape"]), t.get("dtype")] for t in case.get("tensors") or [] if t.get("role") != "out"])


def in_shapes(case: dict) -> list:
    """A traced call form's input shapes, in order."""
    return [list(t["shape"]) for t in case.get("tensors") or [] if t.get("role") != "out"]


def recorded_forms(recorded: bytes | None) -> list:
    """The input shapes of each recorded call (a tensor recorded by content counts by its recorded shape)."""
    if not recorded:
        return []
    import io

    import numpy as np
    z = np.load(io.BytesIO(recorded), allow_pickle=False)
    out = []
    for i in sorted({int(k.split("_")[0][1:]) for k in z.files}):
        found = {}
        for k in z.files:
            m = re.fullmatch(rf"c{i}_x(\d+)(@ref)?", k)
            if m:
                found[int(m.group(1))] = json.loads(bytes(z[k]).decode())["shape"] if m.group(2) else list(z[k].shape)
        out.append([found[j] for j in sorted(found)])
    return out


def fit(recorded: bytes | None) -> bytes | None:
    """A recording small enough to travel with the task (a larger one stays with the correctness check's own reference test)."""
    return recorded if recorded and len(recorded) <= MAX_RECORDED else None


def generated_sha(files: dict[str, str]) -> str:
    """The hash of the parts no author may change."""
    return sha(json.dumps({k: sha(files[k]) for k in GENERATED}, sort_keys=True))


def verify(files: dict[str, str], want: str) -> None:
    """The task's generated parts are the ones on record; raises TaskError naming what changed."""
    missing = [k for k in GENERATED if k not in files]
    if missing:
        raise TaskError(f"the task lacks {', '.join(missing)}")
    if generated_sha(files) != want:
        raise TaskError("the task's shapes, inputs, tolerance, floor or rules differ from the ones the stack wrote")
    rec = json.loads(files["spec.json"]).get("recorded_sha256")
    if (sha(files[RECORDED]) if RECORDED in files else None) != rec:
        raise TaskError("the task's recorded inputs are not the ones the stack recorded")
