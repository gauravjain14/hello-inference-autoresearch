"""Engine side of the kernel loop: which shapes the engine's ops are called with, and what each op costs
(docs/kernel_loop.md). Used by the engine worker when the source tree has a site map, arc_kernels/sites.json.

    t = open_trace(src, golden_dir)        # None without a site map
    t.install()                            # before graph capture
    with t.window("decode b1 @4k"): ...    # one per measured regime
    t.snapshot(); t.remove()
    trace = t.result(step)                 # {"sites": [...]}: what arc/kernel_loop.py build_profile reads

A site map entry is {site, ref "package.module:attr", family, phase, kernels: [regex of its GPU kernels' names], self?}.
`self` names the tensors a method reads from its object (["weight", "scale"] for a projection that keeps its weights):
they are recorded as the call's inputs after its own tensor arguments, in that order, and the binder hands them to the
new kernel the same way (kernel_slots.bind).

Code inside a captured CUDA graph runs in Python once, at capture; a replay makes no Python calls. So calls made during
a capture are kept per graph, and a window counts how often each graph is replayed. Values cannot be read while a graph
is being captured, so for such calls only shapes and types are kept, and a few tensors are held so that their real values
can be copied after a replay. Recorded calls with their real outputs (`golden`) are what a task's reference must reproduce.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import json
import re
from pathlib import Path

GOLDEN_CALLS = 3
GOLDEN_FORMS = 16  # beyond GOLDEN_CALLS, a call form (and regime) not recorded yet is still recorded, up to this many calls
GOLDEN_HELD_BYTES = 24 << 30  # at most this much recorded by content (compacted pools, large weights) held until saved
TRACE_FORMAT = 5  # 2: paged calls recorded compacted; 3: a paged recording whose table or used lengths are out of reach is
# dropped; 4: calls are recorded only in the recording pass (graphs off, real tensors at call time), never from captured
# graphs; 5: each site says what became of its recording-pass calls; a profile from an older tracer is measured again
GOLDEN_BYTES = 64 << 20  # a recorded call's own data (arguments, and its object's small tensors)
STORE_MIN = 8 << 20  # an object's tensor this large (an op's weights) is recorded once, by content: store/<sha256>.npy
STORE_BYTES = 16 << 30  # at most this much of one call's object tensors by content (a MoE layer's experts are ~2 GB)
# A call captured in a CUDA graph is held (its inputs and output stay allocated) until a measured window replays that
# graph; held tensors cannot be reused by the graph pool, so holding is bounded: one call per op and graph, at most
# CAPTURE_CALL_BYTES of a call's own data, CAPTURE_HELD_BYTES in all. DeepSeek-V4.1-Flash's kernel-test job ran rank 0
# (the tracing rank) out of memory in graph capture with 3 calls of up to 64 MB per op and graph (2026-12-03 21:41).
CAPTURE_CALLS = 1
CAPTURE_CALL_BYTES = 64 << 20  # a captured call's own data held for snapshot (a paged call's pools count compacted, by content)
CAPTURE_HELD_BYTES = 2 << 30


def regime_name(r: dict) -> str:
    """As arc/kernel_loop.py names a step regime."""
    b, ctx = int(r.get("batch") or 1), int(r.get("context_tokens") or 4096)
    return f"decode b{b}" + (f" @{ctx // 1000}k" if ctx >= 1000 else "")


def open_trace(src: str | Path, golden_dir: str | Path | None = None, graph_cls=None):
    f = Path(src) / "arc_kernels" / "sites.json"
    return Tracer(json.loads(f.read_text()), golden_dir, graph_cls) if f.is_file() else None


def _owner(ref: str):
    mod, _, path = ref.partition(":")
    owner = importlib.import_module(mod)
    *outer, attr = path.split(".")
    for name in outer:
        owner = getattr(owner, name)
    return owner, attr


def _is_tensor(x) -> bool:
    import torch
    return isinstance(x, torch.Tensor)


def _dtype(x) -> str:
    return str(x.dtype).replace("torch.", "").replace("bfloat16", "bf16")


SAMPLE = 1 << 20  # values described from at most this many elements: a whole expert table as float32 would need GBs


def head(x, n: int = SAMPLE):
    """About the first n elements of x (flattened), copying at most that many: reshape(-1) of a non-contiguous view
    copies all of it first (a paged KV pool's view: 50.2 GiB, out of memory in run 1204-013634's traced profile)."""
    t = x
    while t.numel() > n and t.dim() > 1:
        t = t[0] if t.shape[0] == 1 or t[0].numel() > n else t[: n // t[0].numel()]
    return (t[:n] if t.dim() == 1 else t).reshape(-1)[:n]


class StepCounted:
    """An engine whose step() is counted into a window, everything else passed through (for an engine whose own step
    attribute is read-only)."""

    def __init__(self, engine, w: dict, tracer=None):
        self._engine, self._w, self._tracer = engine, w, tracer

    def step(self, *a, **kw):
        self._w["steps"] += 0 if getattr(self._tracer, "_recording", False) else 1
        return self._engine.step(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._engine, name)


def describe(name: str, x, role: str, values: bool) -> dict:
    d = {"name": name, "role": role, "shape": list(x.shape), "dtype": _dtype(x)}
    v = head(x) if values and x.numel() else x
    if values and x.numel() and not x.is_floating_point() and _dtype(x) != "bool":
        d.update(lo=int(v.min()), hi=int(v.max()))
    elif values and x.numel() > 1 and x.is_floating_point():
        d.update(std=round(float(v.float().std()), 6), mean=round(float(v.float().mean()), 6))
    return d


def _nbytes(x) -> int:
    return x.numel() * x.element_size()


PAGE_CHUNK = 256  # pages copied at a time when a paged call is compacted (a few hundred MB of GPU memory at most)


def _int_dtype(d: str) -> bool:
    return str(d).startswith(("int", "uint", "bool"))


def paged_layout(shapes: list) -> tuple[int, list[int], int] | None:
    """(the page table's index, the pools' indices, the pages a compacted pool keeps) of a paged call's inputs, given as
    [(shape, dtype)]: one 2-D integer tensor (sequences x pages: the page table) and 4-D float tensors larger than the
    table can reach (the K/V pool: pages x page size x heads x dim). A call reads only the pages its table names, at most
    sequences x pages of them; None when the inputs do not read as such a call."""
    ints = [i for i, (sh, d) in enumerate(shapes) if len(sh) == 2 and _int_dtype(d)]
    if len(ints) != 1:
        return None
    n = int(shapes[ints[0]][0][0]) * int(shapes[ints[0]][0][1])
    pools = [i for i, (sh, d) in enumerate(shapes) if len(sh) == 4 and (not _int_dtype(d) or d == "uint8") and sh[0] > n]
    return (ints[0], pools, n) if pools and n > 0 else None


def compact_form(ts: list[dict]) -> list[dict]:
    """A call form's tensors as its compacted recording has them: each pool cut to the pages its table can name (sequences
    x pages), the table's values in that range. The task's inputs are built from these (a 205,600-page pool is 53.9 GB:
    run 1204-013634's reference check ran out of memory on an FP32 copy of it)."""
    ins = [t for t in ts if t.get("role") != "out"]
    lay = paged_layout([(t["shape"], t["dtype"]) for t in ins])
    if lay is None:
        return ts
    tab, pools, n = lay
    out = []
    for t in ts:
        t = dict(t)
        if t in [ins[i] for i in pools]:
            t.update(shape=[n, *t["shape"][1:]], compacted_from=t["shape"][0])
        elif t == ins[tab] and "lo" in t:
            t.update(lo=0, hi=n - 1)
        out.append(t)
    return out


def paged_valid(xs: list) -> bool:
    """A paged call's inputs read as a call the engine made: every table entry names a page of the pool (or is padding,
    negative), and each 1-D integer tensor of one entry per sequence (the used lengths) is within what the table can
    reach. A captured graph's buffers read after its replay can hold another layer's data or none: run 1204-013634
    recorded tables of zeros and used lengths of -1,117,798,578."""
    import torch
    lay = paged_layout([(list(x.shape), _dtype(x)) for x in xs])
    if lay is None:
        return True
    tab, pools, n = lay
    table, size = xs[tab], xs[pools[0]].shape[0]
    rows, width = table.shape
    reach = width * xs[pools[0]].shape[1]
    if bool((table >= size).any()):
        return False
    for i, x in enumerate(xs):
        if i != tab and x.dim() == 1 and _int_dtype(_dtype(x)) and x.shape[0] == rows:
            if bool((x < 0).any()) or bool((x > reach).any()):
                return False
    return bool((table >= 0).any()) if rows else False


def compact_inputs(xs: list) -> list:
    """A paged call's inputs as recorded: each pool reduced to the pages its table names (copied to the host a chunk at
    a time, never the whole pool on the GPU), padded with zero pages to sequences x pages, and the table remapped to
    them (an entry outside the pool, a padding entry, becomes page 0). Other inputs are returned as they are."""
    import torch
    lay = paged_layout([(list(x.shape), _dtype(x)) for x in xs])
    if lay is None:
        return list(xs)
    tab, pools, n = lay
    table, size = xs[tab], xs[pools[0]].shape[0]
    ids = torch.unique(table.reshape(-1))
    ids = ids[(ids >= 0) & (ids < size)]
    out = list(xs)
    inside = (table >= 0) & (table < size)
    out[tab] = torch.where(inside, torch.searchsorted(ids, table.contiguous()), torch.zeros_like(table)).to(table.dtype).cpu()
    for p in pools:
        pool = xs[p]
        c = torch.zeros((n, *pool.shape[1:]), dtype=pool.dtype)
        for i in range(0, len(ids), PAGE_CHUNK):
            part = ids[i:i + PAGE_CHUNK]
            c[i:i + len(part)] = pool.index_select(0, part.to(pool.device)).cpu()
        out[p] = c
    return out


def _copy(xs: list, n_own: int, skip: set | None = None) -> list:
    """A call's inputs as they are now: its arguments copied (the next call may overwrite them), its object's tensors
    (the op's state, such as its weights) by reference, and the `skip` ones (a paged call's pools, which compact_inputs
    copies page by page) by reference."""
    k = len(xs) - n_own
    return [x if i in (skip or ()) else x.detach().clone() for i, x in enumerate(xs[:k])] + list(xs[k:])


def _own_bytes(xs: list, n_own: int) -> int:
    """A held call's arguments as its recording copies them: a paged call's pools count compacted, and not at all when
    they go to the store by content."""
    lay = paged_layout([(list(x.shape), _dtype(x)) for x in xs])
    out = 0
    for i, x in enumerate(xs[:len(xs) - n_own]):
        n = lay[2] * _nbytes(x[0]) if lay and i in lay[1] else _nbytes(x)
        out += 0 if lay and i in lay[1] and n >= STORE_MIN else n
    return out


def _capturing() -> bool:
    import torch
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def stored(x):
    """A tensor as a recording keeps it: FP8 as its raw bytes (uint8, a quarter of a float32 copy: a projection's weights
    must fit a box's inputs), other floats as float32 (NumPy has no BF16), the rest as they are."""
    if "float8" in str(x.dtype):
        return x.contiguous().view(__import__("torch").uint8)
    return x.float() if x.is_floating_point() else x


def op_inputs(a: tuple, kw: dict, own: tuple[str, ...] = ()) -> list:
    """The tensors an op reads: its tensor arguments, then (a method's) the named tensors of its object, a[0]."""
    ins = [x for x in list(a[1:] if own else a) + list(kw.values()) if _is_tensor(x)]
    for name in own:
        x = getattr(a[0], name, None) if a else None
        if not _is_tensor(x):
            raise TypeError(f"the op's object has no tensor {name!r}")
        ins.append(x)
    return ins


class Tracer:
    def __init__(self, sites: list[dict], golden_dir: str | Path | None = None, graph_cls=None):
        self.sites, self.golden_dir = sites, Path(golden_dir) if golden_dir else None
        self.graph_cls = graph_cls
        self._undo: list = []
        self._graph: int | None = None  # the graph being captured
        self._window: dict | None = None
        self.windows: dict[str, dict] = {}
        self.captured: dict[int, dict] = {}  # graph -> site -> call form -> calls per replay
        self.forms: dict[str, dict[str, list]] = {s["site"]: {} for s in sites}  # site -> call form -> its tensors
        self.golden: dict[str, list] = {s["site"]: [] for s in sites}
        self._golden_keys: dict[str, set] = {s["site"]: set() for s in sites}
        self.content_bytes = 0  # recorded by content and held until saved
        self._recording = False  # inside recording(): calls are kept, steps and calls are not counted
        self.recording_notes: dict[str, dict] = {}  # per site, the recording pass's calls by what became of them
        self._last_regime: str | None = None  # the window snapshot() copies after
        self._stored: dict = {}  # (data_ptr, shape, dtype) -> its reference in the store
        self._held: list = []  # (site, graph, inputs, output) captured, not yet copied
        self.held_bytes = 0  # what the held calls keep allocated (their own data: arguments and outputs)
        self._replayed: set[int] = set()
        self._open: list[str] = []  # traced ops whose calls are running: what runs inside what
        self.inside: dict[str, set[str]] = {s["site"]: set() for s in sites}

    # ---- in and out of the engine ----------------------------------------------------------------------------------
    def install(self) -> None:
        for s in self.sites:
            owner, attr = _owner(s["ref"])
            raw = owner.__dict__.get(attr, getattr(owner, attr)) if isinstance(owner, type) else getattr(owner, attr)
            static = isinstance(raw, staticmethod)
            wrapped = self._wrap(s["site"], raw.__func__ if static else raw, tuple(s.get("self") or ()))
            self._set(owner, attr, raw, staticmethod(wrapped) if static else wrapped)
        cls = self.graph_cls
        if cls is None:
            import torch
            cls = torch.cuda.CUDAGraph if torch.cuda.is_available() else None
        if cls is not None:
            self._watch(cls)

    def _set(self, owner, attr, raw, new) -> None:
        self._undo.append((owner, attr, raw))
        setattr(owner, attr, new)

    def remove(self) -> None:
        for owner, attr, raw in reversed(self._undo):
            setattr(owner, attr, raw)
        self._undo = []

    def _watch(self, cls) -> None:
        begin, end, replay = cls.capture_begin, cls.capture_end, cls.replay

        def capture_begin(g, *a, **kw):
            self._graph = id(g)
            self.captured.setdefault(id(g), {})
            return begin(g, *a, **kw)

        def capture_end(g, *a, **kw):
            try:
                return end(g, *a, **kw)
            finally:
                self._graph = None

        def replayed(g, *a, **kw):
            self._replayed.add(id(g))
            if self._window is not None:
                self._window["replays"][id(g)] = self._window["replays"].get(id(g), 0) + 1
            return replay(g, *a, **kw)
        for name, fn, raw in (("capture_begin", capture_begin, begin), ("capture_end", capture_end, end), ("replay", replayed, replay)):
            self._set(cls, name, raw, fn)

    def _wrap(self, site: str, fn, own: tuple[str, ...] = ()):
        @functools.wraps(fn)
        def run(*a, **kw):
            ins = op_inputs(a, kw, own)
            cap = self._graph
            key = json.dumps([[list(x.shape), _dtype(x)] for x in ins])
            n_own = len(own)  # the object's tensors are its state, kept by reference; large ones go to the store
            lay = paged_layout([(list(x.shape), _dtype(x)) for x in ins])  # a paged call is recorded compacted
            size = [_nbytes(x) if lay is None or i not in lay[1] else lay[2] * _nbytes(x[0]) for i, x in enumerate(ins)]
            by_content = {i for i, n in enumerate(size) if n >= STORE_MIN and (i >= len(ins) - n_own or (lay and i in lay[1]))}
            big = sum(size[i] for i in by_content)
            small = self.golden_dir is not None and sum(size) - big < GOLDEN_BYTES and big < STORE_BYTES
            if cap is None:  # eager: recorded only in a recording pass (graphs off), as the op's inputs at call time
                keep = (self._recording and small and self._window is not None and self._wants(site, key)
                        and not _capturing() and self.content_bytes + big <= GOLDEN_HELD_BYTES)
            else:  # captured: never recorded (a graph's buffers read after its replay may hold another call's data)
                keep, own_bytes = False, 0
            if keep and cap is None and lay and not paged_valid(ins):
                keep = False  # not a call the engine made as it reads now (see paged_valid)
                self._note(site, "invalid paged inputs")
            elif self._recording and not keep:  # why a call of the recording pass was not kept, in the result
                self._note(site, "inside a graph capture" if cap is not None or _capturing() else
                           "over the size limits" if not small else "no window" if self._window is None else
                           "enough recorded" if not self._wants(site, key) else "recorded bytes cap")
            elif keep:
                self._note(site, "kept")
            saved = ins
            if keep and cap is None:  # before the call: it may write them
                try:
                    saved = compact_inputs(_copy(ins, n_own, skip=set(lay[1]))) if lay else _copy(ins, n_own)
                except Exception as e:  # noqa: BLE001 - a recording never stops the engine; the result says why
                    keep, saved = False, ins
                    self._note(site, f"copy failed: {type(e).__name__}: {e}"[:200])
            self.inside[site].update(x for x in self._open if x != site)
            self._open.append(site)
            try:
                y = fn(*a, **kw)
            finally:
                self._open.pop()
            if not _is_tensor(y):
                return y
            if key not in self.forms[site]:
                self.forms[site][key] = compact_form([describe(f"x{i}", x, "in", cap is None and not (lay and i in lay[1]))
                                                      for i, x in enumerate(ins)] + [describe("y", y, "out", False)])
            if cap is not None:
                c = self.captured[cap].setdefault(site, {})
                c[key] = c.get(key, 0) + 1
                total = own_bytes + _nbytes(y) if keep else 0
                if keep and total <= CAPTURE_CALL_BYTES and self.held_bytes + total <= CAPTURE_HELD_BYTES:
                    self._held.append((site, cap, saved, y, key, n_own))
                    self.held_bytes += total
            else:
                if self._window is not None and not self._recording:  # the recording pass is not a timed step
                    e = self._window["eager"].setdefault(site, {})
                    e[key] = e.get(key, 0) + 1
                if keep:
                    self.golden[site].append((saved, y.detach().clone(), n_own))
                    self._golden_keys[site].update({key, (key, self._window.get("regime"))})
                    self.content_bytes += big
            return y
        return run

    def _wants(self, site: str, key: str, regime: str | None = None) -> bool:
        """A recorded call is still wanted: up to GOLDEN_CALLS per op (snapshot takes call forms not recorded yet first),
        and beyond that a form not yet recorded in this regime, up to GOLDEN_FORMS (one form runs at every depth, and
        the deepest is the one that costs: run 1204-013634's attention at 327k)."""
        n = len(self.golden[site])
        regime = regime or (self._window or {}).get("regime")
        return n < GOLDEN_CALLS or ((key, regime) not in self._golden_keys[site] and n < GOLDEN_FORMS)

    # ---- windows ---------------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def window(self, regime: str, engine=None):
        """Count replays, eager calls and engine steps of one measured regime. Yields the engine the regime should drive:
        the engine itself with its step counted, or, when its step can't be replaced (a native engine's attribute is
        read-only: resin._resin.Engine), a wrapper that counts and passes everything else through (StepCounted)."""
        w = self._window = {"replays": {}, "eager": {}, "steps": 0, "regime": regime}
        step = getattr(engine, "step", None)
        use, patched = engine, False
        if step is not None:
            def counted(*a, **kw):
                w["steps"] += 0 if self._recording else 1
                return step(*a, **kw)
            try:
                engine.step = counted
                patched = True
            except (AttributeError, TypeError):  # run 1204-013634: every traced regime failed on this
                use = StepCounted(engine, w, self)
        try:
            yield use
        finally:
            if patched:
                engine.step = step
            self._window = None
            self.windows[regime] = w
            self._last_regime = regime

    def _note(self, site: str, why: str) -> None:
        n = self.recording_notes.setdefault(site, {})
        n[why] = n.get(why, 0) + 1

    @contextlib.contextmanager
    def recording(self, regime: str):
        """The recording pass of a measured window: the caller runs a few steps with CUDA graphs off; their calls are kept
        (up to GOLDEN_CALLS per op, then a form not yet recorded in this regime), and neither they nor their steps count
        in the window's numbers. Outside a window it opens one of its own for the regime, kept out of the windows."""
        own = self._window is None
        if own:
            self._window = {"replays": {}, "eager": {}, "steps": 0, "regime": regime}
        was, self._recording = self._recording, True
        try:
            yield
        finally:
            self._recording = was
            if own:
                self._window = None

    def snapshot(self) -> None:
        """After a window: copy what captured calls really read and returned in the last replay of their graph, for the
        graphs that window replayed (a graph captured for a batch the window never ran holds only its capture's data)."""
        regime = self._last_regime
        ran = set((self.windows.get(regime) or {}).get("replays") or {}) if regime else set(self._replayed)
        fresh = sorted(self._held, key=lambda h: (h[4], regime) in self._golden_keys[h[0]])  # forms not recorded yet first
        for site, g, xs, y, key, n_own in fresh:  # each stays held: a deeper regime replays the same graph with other data
            if g in ran and self._wants(site, key, regime):
                lay = paged_layout([(list(x.shape), _dtype(x)) for x in xs])
                big = sum(lay[2] * _nbytes(xs[i][0]) for i in lay[1]) if lay else 0
                if self.content_bytes + big > GOLDEN_HELD_BYTES or (lay and not paged_valid(xs)):
                    continue
                saved = compact_inputs(_copy(xs, n_own, skip=set(lay[1]))) if lay else _copy(xs, n_own)
                self.golden[site].append((saved, y.detach().clone(), n_own))
                self._golden_keys[site].update({key, (key, regime)})
                self.content_bytes += big
        self.held_bytes = sum(_own_bytes(xs, n_own) + _nbytes(y) for _, _, xs, y, _, n_own in self._held)

    # ---- the result --------------------------------------------------------------------------------------------------------
    def counts(self, site: str, w: dict) -> dict[str, float]:
        """Calls per step of each call form in a window: captured ones by their graphs' replays; with no replay, eager."""
        out: dict[str, float] = {}
        for g, n in w["replays"].items():
            for key, c in (self.captured.get(g) or {}).get(site, {}).items():
                out[key] = out.get(key, 0.0) + n * c
        if not out:
            out = {k: float(v) for k, v in (w["eager"].get(site) or {}).items()}
        return {k: v / max(1, w["steps"]) for k, v in out.items()}

    def result(self, step: dict) -> dict:
        tables = {regime_name(r): r.get("kernels") or [] for r in step.get("regimes") or []}
        pf = step.get("prefill") or {}
        tables[f"prefill {int(pf.get('tokens') or 0)} tok"] = pf.get("kernels") or []
        for p in step.get("prefills") or []:  # prompt chunks read at depth
            if p.get("name"):
                tables[p["name"]] = p.get("kernels") or []
        out = []
        for s in self.sites:
            regs = {}
            for regime, w in self.windows.items():
                mine = [s] + [x for x in self.sites if s["site"] in self.inside[x["site"]]]  # a region: its ops' kernels too
                rows = [k for k in tables.get(regime) or []
                        if any(re.search(p, k["name"]) for x in mine for p in x.get("kernels") or [])]
                us = sum(float(k.get("us_per_step") or 0) for k in rows)
                n = self.counts(s["site"], w)
                if us or n:
                    regs[regime] = {"us": us, "counted": sorted({k["name"] for k in rows}), "calls": sum(n.values()), "shapes": [
                        {"name": f"c{i}", "count": v, "tensors": self._ranged(s["site"], k)} for i, (k, v) in enumerate(n.items())]}
            rec = {**{k: s.get(k) for k in ("site", "ref", "family", "phase", "entry", "self")}, "regimes": regs,
                   "inside": sorted(self.inside[s["site"]]), "recording": self.recording_notes.get(s["site"], {})}
            g = self._save_golden(s["site"])
            out.append({**rec, "golden": g} if g else rec)
        return {"sites": out, "method": "wrapped op calls (graph captures by replay count); times from the profiler's kernels",
                "format": TRACE_FORMAT}

    def _store(self, x) -> dict:
        """A tensor saved once by content in golden_dir/store; its reference."""
        import hashlib

        import numpy as np
        k = (x.data_ptr(), tuple(x.shape), str(x.dtype))
        if k not in self._stored:
            a = stored(x).contiguous().cpu().numpy()
            sha = hashlib.sha256(memoryview(a).cast("B")).hexdigest()
            f = self.golden_dir / "store" / f"{sha}.npy"
            if not f.is_file():
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f.with_suffix(".part.npy"), a)
                f.with_suffix(".part.npy").rename(f)
            self._stored[k] = {"sha256": sha, "shape": list(a.shape), "dtype": str(a.dtype), "bytes": int(a.nbytes),
                               "tensor_dtype": _dtype(x)}
        return self._stored[k]

    def _ranged(self, site: str, key: str) -> list[dict]:
        """A call form's tensors; a captured one takes its value ranges from a recorded call of the same site."""
        ts = [dict(t) for t in self.forms[site][key]]
        if self.golden[site]:
            for t, x in zip(ts, self.golden[site][0][0]):
                if "lo" not in t and "std" not in t:
                    t.update({k: v for k, v in describe("", x, "", True).items() if k in ("lo", "hi", "std", "mean")})
        return ts

    def _save_golden(self, site: str) -> str | None:
        """Recorded calls as golden_<site>.npz: c<i>_x<j> (inputs), c<i>_y (output). An object's tensor of STORE_MIN or
        more is c<i>_x<j>@ref instead, {sha256, shape, dtype, bytes, tensor_dtype} as JSON bytes, its data saved once in
        store/<sha256>.npy (the engine job moves the store to the arc-kstore volume, which boxes mount read-only)."""
        if self.golden_dir is None or not self.golden[site]:
            return None
        import numpy as np
        d = {}
        for i, (xs, y, n_own) in enumerate(self.golden[site]):
            pools = {j for j, x in enumerate(xs) if x.dim() == 4 and x.is_floating_point() and _nbytes(x) >= STORE_MIN
                     and any(t.dim() == 2 and not t.is_floating_point() and t.shape[0] * t.shape[1] == x.shape[0] for t in xs)}
            for j, x in enumerate(xs):
                if (j >= len(xs) - n_own or j in pools) and _nbytes(x) >= STORE_MIN:  # a compacted pool by content too
                    d[f"c{i}_x{j}@ref"] = np.frombuffer(json.dumps(self._store(x)).encode(), dtype=np.uint8)
                else:
                    d[f"c{i}_x{j}"] = stored(x).cpu().numpy()
            d[f"c{i}_y"] = stored(y).cpu().numpy()
        self.golden_dir.mkdir(parents=True, exist_ok=True)
        f = self.golden_dir / f"golden_{re.sub(r'[^a-z0-9]+', '-', site.lower()).strip('-')}.npz"
        np.savez(f, **d)
        return f"trace/{f.name}"
