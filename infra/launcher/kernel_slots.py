"""Engine side of the kernel loop: put the kernels of arc_kernels/ in place of the engine's own ops (docs/kernel_loop.md).

Each arc_kernels/<site>/slot.json names the op as "package.module:attr" (or "package.module:Class.attr"), the entry in
kernel.py and the kernel's sha256. bind() replaces that attribute; called() names the sites whose new kernel the engine
has really called since (graph capture calls it too). The engine job reports called() as `kernels_bound`, and the gate
refuses a measurement whose kernel is not in it: code that imported the old op by name (`from x import op`) would keep
it, and the old kernel would be measured as the new one. A kernel that cannot be bound at all raises.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path


LIVE = "/opt/arc"  # where the engine job mounts the source tree's live folders (infra/launcher/resin_app.py LIVE)
CALLS: dict[str, int] = {}  # site -> how often the engine has called its bound kernel
FALLBACKS: dict[str, int] = {}  # site -> calls of a form the kernel's check did not cover, served by the stock op


class NotBound(RuntimeError):
    pass


def counted(site: str, fn):
    CALLS[site] = 0

    @functools.wraps(fn)
    def run(*a, **kw):
        CALLS[site] += 1
        return fn(*a, **kw)
    return run


def form_of(a: tuple, kw: dict, own: tuple[str, ...]) -> str:
    """A call's form as the tracer keys it (kernel_trace.op_inputs: the call's tensors, then its object's own)."""
    import kernel_trace
    return json.dumps([[list(x.shape), kernel_trace._dtype(x)] for x in kernel_trace.op_inputs(a, kw, own)])


def routed(site: str, new, stock, forms: set[str], own: tuple[str, ...] = ()):
    """The new kernel for exactly the call forms its check covered (slot.json `forms`), the engine's own op for every
    other form: a kernel is never used on a shape nobody checked it on. Forms match exactly, so no unchecked size inside
    a range of checked ones reaches it either. Each fallback is counted (FALLBACKS), so a measurement shows it ran."""
    FALLBACKS[site] = 0

    @functools.wraps(stock)
    def run(*a, **kw):
        if form_of(a, kw, own) in forms:
            return new(*a, **kw)
        FALLBACKS[site] += 1
        return stock(*a, **kw)
    return run


def prepare_object(obj, own: tuple[str, ...], prep, site: str) -> None:
    """Convert an object's tensors into the kernel's layout, once: prep(*tensors) returns as many tensors, which replace
    the object's own (their old memory is released). Never inside a CUDA graph capture: the conversion would be captured
    and replayed every step."""
    import torch
    flag = f"_arc_prepared_{site}"
    if getattr(obj, flag, False):
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise NotBound(f"{site}: an object reached its first call inside a CUDA graph capture before its tensors were "
                       "converted; convert at construction (the binder wraps __init__)")
    got = tuple(prep(*[getattr(obj, n) for n in own]))
    if len(got) != len(own):
        raise NotBound(f"{site}: prepare returned {len(got)} tensors for the op's {len(own)}")
    for n, t in zip(own, got):
        setattr(obj, n, t)
    object.__setattr__(obj, flag, True)


def converting(cls: type, own: tuple[str, ...], prep, site: str) -> None:
    """The class converts each object's tensors as soon as it is built (before any graph capture)."""
    init = cls.__init__

    @functools.wraps(init)
    def built(obj, *a, **kw):
        init(obj, *a, **kw)
        if type(obj) is cls:  # a subclass converts at the end of its own __init__ chain, through its first call
            prepare_object(obj, own, prep, site)
    cls.__init__ = built


def method(fn, own: tuple[str, ...], prep=None, site: str = ""):
    """A kernel of tensors in place of a method: obj(x, ...) runs fn(x, ..., obj.<own[0]>, obj.<own[1]>, ...), the
    order the tracer recorded the op's inputs in (kernel_trace.op_inputs); arguments that are not tensors are dropped.
    With prepare, the object's tensors are the kernel's own layout (converted once, prepare_object)."""
    import torch

    @functools.wraps(fn)
    def run(obj, *a, **kw):
        if prep is not None:
            prepare_object(obj, own, prep, site)
        ts = [x for x in list(a) + list(kw.values()) if isinstance(x, torch.Tensor)]
        return fn(*ts, *[getattr(obj, n) for n in own])
    return run


def called() -> list[str]:
    return sorted(k for k, n in CALLS.items() if n)


def slots(src: str | Path) -> list[Path]:
    return sorted((Path(src) / "arc_kernels").glob("*/slot.json"))


def _owner(ref: str):
    mod, _, path = ref.partition(":")
    if not path:
        raise NotBound(f"{ref!r} is not package.module:attr")
    owner = importlib.import_module(mod)
    *outer, attr = path.split(".")
    for name in outer:
        owner = getattr(owner, name)
    if not hasattr(owner, attr):
        raise NotBound(f"{ref}: the engine has no such op")
    return owner, attr


def bind(src: str | Path) -> list[str]:
    """Bind every kernel of a source tree, before the engine is built; the sites (folder names) put in place."""
    out = []
    for slot in slots(src):
        s = json.loads(slot.read_text())
        kernel = slot.parent / "kernel.py"
        if hashlib.sha256(kernel.read_bytes()).hexdigest() != s["kernel_sha256"]:
            raise NotBound(f"{slot.parent.name}: kernel.py is not the one its slot names")
        spec = importlib.util.spec_from_file_location(f"arc_kernel_{slot.parent.name.replace('-', '_')}", kernel)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, s.get("entry") or "kernel_fn")
        owner, attr = _owner(s["ref"])
        static = isinstance(owner.__dict__.get(attr), staticmethod) if isinstance(owner, type) else False
        stock = owner.__dict__[attr].__func__ if static else getattr(owner, attr)
        if s.get("self"):  # a method that keeps its tensors on its object: the kernel takes them after the call's own
            prep = getattr(mod, "prepare", None)
            if prep is not None and isinstance(owner, type):  # the kernel's own layout: converted once per object, when built
                converting(owner, tuple(s["self"]), prep, slot.parent.name)
            fn = method(fn, tuple(s["self"]), prep, slot.parent.name)
        fn = counted(slot.parent.name, fn)
        if "forms" in s and not (s.get("self") and getattr(mod, "prepare", None) is not None):  # a converting kernel
            # serves every form (the loop wires it only when its check covered every traced form)
            fn = routed(slot.parent.name, fn, stock, set(s["forms"]), tuple(s.get("self") or ()))
        setattr(owner, attr, staticmethod(fn) if static else fn)
        out.append(slot.parent.name)
    return out


def hook(cfg: dict, result: dict, worker: dict, lead: bool = True) -> None:
    """The worker's one call, before the engine is built: bind the tree's kernels, and trace its ops while the worker
    measures. `worker` is the worker module's globals: its decode_regime and prefill_regime are wrapped, so the trace and
    the kernels that were really called end up in `result` next to the times. A failed trace costs the kernel loop its
    tasks, never the measurement. With several GPUs every rank binds the kernels (each runs its share of the step) and
    only the lead traces: it alone writes the result and the recorded calls (trace/golden_*.npz)."""
    src = cfg.get("kernels") or LIVE
    if not (Path(src) / "arc_kernels").is_dir():
        return
    print(f"[worker] kernels put in place: {bind(src)}", flush=True)
    import kernel_trace
    t = None
    if lead and cfg.get("profile", True) and not cfg.get("tap"):
        t = kernel_trace.open_trace(src, Path(cfg.get("fidelity_dir") or cfg["result"]).parent / "trace")
    if t is not None:
        t.install()  # before graph capture

        @contextlib.contextmanager
        def record(regime: str):
            """The recording pass: CUDA graphs off (the runner's own switches, read at every step) and the tracer keeping
            calls, so a recorded call's inputs are that op's real tensors at call time, never a captured graph's buffers
            read after its replay (run 1204-013634: another layer's page tables and lengths)."""
            runner = worker.get("RUNNER")
            saved = (getattr(runner, "cuda_graph_decode", None), getattr(runner, "cuda_graph_prefill", None))
            if runner is not None:
                runner.cuda_graph_decode, runner.cuda_graph_prefill = "disabled", "disabled"
            try:
                with t.recording(regime):
                    yield
            finally:
                if runner is not None:
                    runner.cuda_graph_decode, runner.cuda_graph_prefill = saved
        worker["RECORD"] = record
    step: dict = {"regimes": [], "prefill": {}}

    def note() -> None:
        result["kernels_bound"] = called()
        result["kernel_fallbacks"] = dict(FALLBACKS)  # calls of unchecked forms, served by the stock op
        if t is None:
            return
        try:
            t.snapshot()
            result["trace"] = t.result(step)
        except Exception as e:  # noqa: BLE001
            result["trace"] = {"sites": [], "error": f"{type(e).__name__}: {e}"[:400]}

    def measured(fn, regime, keep):
        @functools.wraps(fn)
        def run(engine, *a, **kw):
            if t is None:
                out = fn(engine, *a, **kw)
            else:
                with t.window(regime(a, kw), engine) as counted:  # the engine, or a wrapper counting its steps
                    out = fn(counted, *a, **kw)
            keep(out)
            note()
            return out
        return run
    worker["decode_regime"] = measured(  # named as the loop names it: users, and the context when the window names one
        worker["decode_regime"], lambda a, kw: kernel_trace.regime_name({"batch": a[2], "context_tokens": kw.get("context_tokens")}),
        step["regimes"].append)
    worker["prefill_regime"] = measured(worker["prefill_regime"], lambda a, kw: f"prefill {len(a[1])} tok", step["prefill"].update)
    if "prefill_at_depth" in worker:  # one prompt chunk read at depth (stage v2), its window named as its regime
        worker["prefill_at_depth"] = measured(
            worker["prefill_at_depth"], lambda a, kw: f"prefill {a[3]} tok" + (f" @{a[2] // 1000}k" if a[2] >= 1000 else ""),
            step.setdefault("prefills", []).append)
