"""Every engine step of a served load, from the runner's own boundary, written to a file in the load's folder (the
owner, 2026-12-03: every term of the time accounting measured, none inferred). Runs in each rank's worker process;
nothing in the engine is edited.

It attaches as lane D's tap does (inference-observe io_taps/resin_tap.py, whose design this follows): the engine binds
the runner's `forward`, `enqueue` and `release` once, when it is built, so wrapping those bound methods on the runner
instance before that sees every BatchPlan. The hot path (the scheduler's thread) copies a few small arrays and two
CUDA events into a deque; a writer thread turns them into JSON lines every WRITE_S. Its own cost is measured on every
step and written with the file (hot_path_us), so the overhead is stated, never assumed.

steps-rank<r>.jsonl, one line per step:
  t_ns        wall clock at the step's start (the plan reached the runner)
  phase       PREFILL, DECODE or MIXED (the plan's own phase)
  rows        requests in the step; ids: their engine sequence ids (RESIN_REQUEST_LOG's request_id)
  qlen        tokens scheduled per row (prompt tokens read, or 1 + draft tokens to verify)
  ctx         context each row already holds in its cache (tokens), before the step
  out         tokens committed per row by the step (accepted ones, for a decode with drafts)
  host_ms     host time from the plan reaching the runner to its result (enqueue -> result with overlap)
  gpu_ms      GPU time between the step's two events (its kernels, on the runner's stream); gap_ms: GPU time since
              the previous step's end event (the GPU idle between steps, as the stream saw it)
  rel         sequences the engine released since the previous step (finished, cancelled or retracted)
steps-rank<r>.summary.json at the end: steps, dropped (a full deque drops, never blocks), hot_path_us mean/p99/max,
and its share of the steps' host time.

switch(on) turns recording on or off while the engine runs (the wrappers stay; off, they only call through): the
overhead A/B times the same step shapes with it off and on in one engine (resin_worker.overhead_ab).
"""
from __future__ import annotations

import collections
import json
import os
import sys
import threading
import time
from typing import Any

WRITE_S = 0.5
SUMMARY_S = 10.0
QUEUE = 50_000


def _diff(indptr: Any) -> list[int]:
    xs = indptr.tolist() if hasattr(indptr, "tolist") else list(indptr)
    return [b - a for a, b in zip(xs, xs[1:])]


def _phase(phase: Any) -> str:
    s = str(phase).upper()
    for name in ("MIXED", "PREFILL", "DECODE"):
        if name in s:
            return name
    return s


class _Completion:
    """An enqueued runner completion: the engine reads `feedback` and calls `result()`."""

    __slots__ = ("_inner", "_rec", "_done")

    def __init__(self, inner: Any, rec: dict | None):
        self._inner, self._rec, self._done = inner, rec, False

    @property
    def feedback(self) -> Any:
        return self._inner.feedback

    def result(self) -> Any:
        out = self._inner.result()
        if not self._done:
            self._done = True
            REC._finish(self._rec, out)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class StepRecorder:
    def __init__(self, path: str, rank: int):
        self.path, self.rank = path, rank
        self.q: collections.deque = collections.deque(maxlen=QUEUE)
        self.dropped = 0
        self.queued = self.written = 0  # records handed to the writer, and those it wrote (drained() waits on these)
        self.hot_ns: list[int] = []  # every step's own recording cost (two hot-path calls), for the summary
        self.host_ms_total = 0.0
        self.released: list[int] = []
        self.torch = None
        self.device = None
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.prev_end = None
        self.on = True  # switch(): off, every wrapper only calls through and nothing is recorded

    # ---- attach ---------------------------------------------------------------------------------------------------
    def attach(self, runner: Any) -> Any:
        try:  # the worker has torch loaded already; nothing here loads it (no GPU: host times only, gpu_ms absent)
            torch = sys.modules.get("torch")
            self.torch = torch if torch is not None and torch.cuda.is_available() else None
            self.device = torch.cuda.current_device() if self.torch is not None else None
        except Exception:  # noqa: BLE001
            self.torch = None
        fwd, enq, rel = runner.forward, getattr(runner, "enqueue", None), getattr(runner, "release", None)
        me = self

        def forward(plan, *a, **kw):
            if not me.on:
                return fwd(plan, *a, **kw)
            rec = me._begin(plan)
            out = fwd(plan, *a, **kw)
            me._finish(rec, out)
            return out
        runner.forward = forward
        if callable(enq):
            def enqueue(plan, *a, **kw):
                if not me.on:
                    return enq(plan, *a, **kw)
                rec = me._begin(plan)
                out = enq(plan, *a, **kw)
                if callable(getattr(out, "result", None)) and not hasattr(out, "token_indptr"):
                    return _Completion(out, rec)
                me._finish(rec, out)
                return out
            runner.enqueue = enqueue

        def release(ids, *a, **kw):
            if me.on:
                try:
                    me.released.extend(int(x) for x in ids)
                except Exception:  # noqa: BLE001
                    pass
            return rel(ids, *a, **kw) if callable(rel) else None
        runner.release = release
        self.thread = threading.Thread(target=self._writer, daemon=True)
        self.thread.start()
        return runner

    # ---- hot path (the scheduler's thread) --------------------------------------------------------------------------
    def _event(self):
        if self.torch is None:
            return None
        ev = self.torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _begin(self, plan: Any) -> dict | None:
        c0 = time.perf_counter_ns()
        try:
            rec = {"t_ns": time.time_ns(), "t0": time.perf_counter_ns(), "phase": _phase(plan.phase),
                   "ids": plan.sequence_ids.tolist(), "qlen": _diff(plan.token_indptr),
                   "ctx": plan.context_lengths.tolist(), "ev0": self._event()}
            if self.released:
                rec["rel"], self.released = self.released, []
        except Exception:  # noqa: BLE001 - a recorder never breaks a step
            rec = None
        if rec is not None:
            rec["hot"] = time.perf_counter_ns() - c0
        return rec

    def _finish(self, rec: dict | None, out: Any) -> None:
        if rec is None:
            return
        c0 = time.perf_counter_ns()
        try:
            rec["host_ms"] = (time.perf_counter_ns() - rec.pop("t0")) / 1e6
            rec["ev1"] = self._event()
            ti = getattr(out, "token_indptr", None)
            rec["out"] = _diff(ti) if ti is not None else None
            if len(self.q) == self.q.maxlen:
                self.dropped += 1
            rec["hot"] += time.perf_counter_ns() - c0
            self.q.append(rec)
            self.queued += 1
        except Exception:  # noqa: BLE001
            pass

    # ---- writer thread ----------------------------------------------------------------------------------------------
    def _line(self, rec: dict) -> str:
        ev0, ev1 = rec.pop("ev0", None), rec.pop("ev1", None)
        if ev0 is not None and ev1 is not None:
            ev1.synchronize()  # this thread waits for the step's end on the GPU; the engine does not
            rec["gpu_ms"] = round(ev0.elapsed_time(ev1), 4)
            if self.prev_end is not None:
                rec["gap_ms"] = round(self.prev_end.elapsed_time(ev0), 4)
            self.prev_end = ev1
        rec["rows"] = len(rec["ids"])
        rec["host_ms"] = round(rec["host_ms"], 4)
        hot = rec.pop("hot", 0)
        self.hot_ns.append(hot)
        self.host_ms_total += rec["host_ms"]
        return json.dumps(rec, separators=(",", ":"))

    def _drain(self, fh) -> None:
        while self.q:
            try:
                fh.write(self._line(self.q.popleft()) + "\n")
                self.written += 1
            except Exception:  # noqa: BLE001 - one record that fails is dropped and counted
                self.dropped += 1
        fh.flush()

    def _writer(self) -> None:
        if self.torch is not None:
            self.torch.cuda.set_device(self.device)  # the events' device, in this thread too
        last = time.time()
        with open(self.path, "a", buffering=1 << 20) as fh:
            while not self.stop.wait(WRITE_S):
                self._drain(fh)
                if time.time() - last >= SUMMARY_S:  # a worker that is killed still leaves its overhead
                    self.summary()
                    last = time.time()
            self._drain(fh)
        self.summary()

    def drained(self, timeout_s: float = 30.0) -> dict:
        """Wait until the writer has written (or dropped) every record handed to it; then the summary covers them all."""
        end = time.time() + timeout_s
        while self.written + self.dropped < self.queued and time.time() < end:
            time.sleep(0.01)
        return self.summary()

    def close(self) -> dict:
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=60)
        return self.summary()

    def summary(self) -> dict:
        hot = sorted(self.hot_ns)
        summary = {"rank": self.rank, "steps": len(hot), "dropped": self.dropped,
                   "hot_path_us": {"mean": round(sum(hot) / len(hot) / 1e3, 2) if hot else None,
                                   "p99": round(hot[int(0.99 * (len(hot) - 1))] / 1e3, 2) if hot else None,
                                   "max": round(hot[-1] / 1e3, 2) if hot else None},
                   "share_of_step_host_time": round(sum(hot) / 1e6 / self.host_ms_total, 5) if self.host_ms_total else None,
                   "gpu_events": self.torch is not None}
        try:
            with open(self.path.replace(".jsonl", ".summary.json"), "w") as fh:
                json.dump(summary, fh, indent=1)
        except OSError:
            pass
        return summary


REC: StepRecorder | None = None


def start(folder: str, rank: int, runner: Any) -> StepRecorder:
    """Attach the recorder to this rank's runner (before the engine is built), writing steps-rank<rank>.jsonl."""
    global REC
    os.makedirs(folder, exist_ok=True)
    REC = StepRecorder(os.path.join(folder, f"steps-rank{rank}.jsonl"), rank)
    REC.attach(runner)
    return REC


def switch(on: bool) -> None:
    """Recording on or off from now on (the recorder stays attached; off, its wrappers only call through)."""
    if REC is not None:
        REC.on = bool(on)
        REC.prev_end = None  # the GPU gap is measured between two recorded steps only


def capture_env(folder: str, rank: int = 0) -> dict:
    """The engine's own records, switched on through its environment before it starts (no engine code changes):
    RESIN_REQUEST_LOG (each request's admit, with its queue time and cached tokens, and its finish, with its TTFT) and
    RESIN_TELEMETRY_DIR with every step recorded (its step_ms, phase, prefill and decode tokens, waiting and running).
    One file and folder per rank."""
    os.makedirs(folder, exist_ok=True)
    return {"RESIN_REQUEST_LOG": os.path.join(folder, f"requests-rank{rank}.jsonl"),
            "RESIN_TELEMETRY_DIR": os.path.join(folder, f"telemetry-rank{rank}"),
            "RESIN_TELEMETRY_STEP_EVERY": "1", "RESIN_TELEMETRY_SLOW_STEP_MS": "0"}
