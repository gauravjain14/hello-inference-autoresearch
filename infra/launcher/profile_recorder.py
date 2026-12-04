"""Records every GPU of an engine at the same time, in windows the driver opens and closes (the profile phase,
docs/profile_phase.md). Runs inside the engine job's container, on every rank, model-agnostic.

Protocol, through files in one folder every rank can see (one machine):
  driver writes start_<k>; each rank starts its profiler and writes ready_<k>_<rank>;
  driver runs the window's steps, writes stop_<k>, and WAITS (no steps) until every rank wrote stopped_<k>_<rank>.
  Waiting matters: a rank that follows the driver is idle while the driver waits, so its recorder thread gets the
  processor and stops on time (2026-12-03: without the wait, follower windows ran 10x longer than the driver's).
  Each rank writes window k's recording (prof_<k>_rank<r>.json.gz: kernels in order, host calls, memory) and
  converted_<k>_<rank> as soon as the window stops, before stopped_<k>_<rank>: a later stall or a job timeout never
  loses an earlier window (2026-12-04, DeepSeek T-1A: every rank's recordings, kept for the end, were lost when a later
  window stalled and the job ran into its timeout). The driver's convert at the end only collects.
  Stalls: a rank that does not start a window within START_S, or stop it within STOP_S, is marked stalled: the window
  goes on (or ends) without it, its record says which ranks were missing with the last lines each wrote to its trail
  (crash_rank<r>.txt) and, for a rank stuck stopping, the Python stacks of all its threads (stall_<k>_rank<r>.txt,
  dumped by faulthandler's own thread after STALL_DUMP_S, which needs no GIL); later windows and convert do not wait for
  a stalled rank again.
  A sites window (the driver also wrote eager_<k> before start_<k>): each rank turns decode CUDA graphs off for the
  window (runner.cuda_graph_decode; every rank votes the same, so the step runs without graphs everywhere), records with
  Python stacks, and writes sites_<k>_rank<r>.json.gz (the function each kernel was launched from) instead of prof_.
  Host sampling (start(..., host_hz=N)): during every timed window a thread samples the main thread's Python stack N
  times a second, stamped with wall-clock ns like the kernels, and writes host_<k>_rank<r>.json.gz (what the host ran
  while the GPU waited; nsys can't sample the host under Modal's gVisor). Only Python frames: native time shows as the
  Python call that entered it; a thread holding the GIL in pure Python delays a sample by up to the switch interval.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
import traceback

# The host calls that put work on the GPU, kept with their correlation ids to split GPU idle at the call of whatever ends
# it. Copies count: on Inkling D4 (run inkling-2-mini-h200x1-1203-151156, job A, window 8) every large gap ended with a
# "Memcpy HtoD (Pinned -> Device)" (the next step's inputs), so 17.8 of 19.6 ms idle per step matched no launch call.
GPU_WORK_CALL = re.compile(r"Launch|Memcpy|Memset")
START_S = 120.0  # every rank's ready for a window (a rank stuck in its previous window never comes)
STOP_S = 300.0  # every rank's stopped, its recording written first
STALL_DUMP_S = 120.0  # a rank still stopping after this dumps its threads' stacks (stall_<k>_rank<r>.txt)
CONVERT_S = 120.0  # the end's collection: every window was written when it stopped
_STALLED: dict[str, dict[int, dict]] = {}  # folder -> rank -> where it stalled (driver side)
_TRAILS: dict[tuple[str, int], object] = {}


def _trail(folder: str, rank: int, stage: str) -> None:
    """One line on this rank's trail (crash_rank<r>.txt, the file the worker's _crash_log writes): the last line a
    stalled rank wrote says where it stopped."""
    try:
        fh = _TRAILS.get((folder, rank))
        if fh is None:
            fh = _TRAILS[(folder, rank)] = open(os.path.join(folder, f"crash_rank{rank}.txt"), "a", buffering=1)
        fh.write(f"{time.strftime('%H:%M:%S')} recorder: {stage}\n")
    except OSError:
        pass


def _last_lines(path: str, n: int = 3) -> list[str]:
    try:
        with open(path, errors="replace") as fh:
            return [ln.rstrip("\n") for ln in fh.readlines()[-n:]]
    except OSError:
        return []


def _memory() -> dict:
    import torch
    free, total = torch.cuda.mem_get_info()
    return {"free_gb": free / 1e9, "total_gb": total / 1e9, "allocated_gb": torch.cuda.memory_allocated() / 1e9,
            "reserved_gb": torch.cuda.memory_reserved() / 1e9}


def _apply_env(folder: str, k: int) -> dict | None:
    """A variant window (the driver wrote env_<k>.json): set those variables in this process for the window; returns
    the old values. Only switches the code reads at run time can change anything (a CUDA graph keeps its capture)."""
    path = f"{folder}/env_{k}.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        env = json.load(f)
    old = {key: os.environ.get(key) for key in env}
    os.environ.update({key: str(v) for key, v in env.items()})
    return old


def _restore_env(old: dict | None) -> None:
    for key, v in (old or {}).items():
        if v is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = v


def _correlation(e):
    try:
        c = e.correlation_id()
        return int(c) if c else None
    except Exception:  # noqa: BLE001 - an older profiler without it: idle is then not split
        return None


def _frame(filename: str, func: str) -> str:
    """'…/site-packages/resin/backend/cuda/runner.py', 'step' -> 'resin/backend/cuda/runner.py:step' (from the last
    engine package, else the last two path parts)."""
    parts = filename.replace("\\", "/").split("/")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "resin" or parts[i].startswith("resin_models_"):
            return "/".join(parts[i:]) + ":" + func
    return "/".join(parts[-2:]) + ":" + func


class _HostSampler:
    """Samples the main thread's Python stack `hz` times a second until stopped."""

    def __init__(self, hz: float):
        import sys

        self.hz, self.samples, self.stacks, self._index = hz, [], [], {}
        self._main = threading.main_thread().ident
        self._stop = threading.Event()
        self._sys = sys
        self._thread = threading.Thread(target=self._run, name="profile-host-sampler", daemon=True)
        self._thread.start()

    def _run(self):
        period = 1.0 / self.hz
        while not self._stop.is_set():
            t = time.time_ns()
            f = self._sys._current_frames().get(self._main)
            fr = []
            while f is not None and len(fr) < 32:
                fr.append(_frame(f.f_code.co_filename, f.f_code.co_name))
                f = f.f_back
            key = tuple(fr)
            si = self._index.get(key)
            if si is None:
                si = self._index[key] = len(self.stacks)
                self.stacks.append(list(key))
            self.samples.append([t, 0, si])
            time.sleep(period)

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(5)
        return {"hz": self.hz, "threads": ["MainThread"], "samples": self.samples, "stacks": self.stacks}


def start(folder: str, rank: int, tool: str | None = None, runner=None, host_hz: float = 0, profiler=None) -> None:
    """Start this rank's recorder thread (call from the main thread: the profiler's first use must be there).

    tool None: the torch profiler records each window here. tool "nsys" or "ncu": the process runs under that tool, which
    records only between cudaProfilerStart and cudaProfilerStop; a window here calls those two, and the tool writes its own
    report (the torch profiler stays off: two profilers can't share CUPTI). profiler(eager) -> an object with start()
    and stop(), for tests; default the torch profiler."""
    os.makedirs(folder, exist_ok=True)
    if tool:
        _start_cuda_api(folder, rank)
        return
    memory = _memory
    if profiler is None:
        import torch

        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts):
            pass

        def profiler(eager):
            return torch.profiler.profile(activities=acts, with_stack=eager)
    else:
        def memory():
            return {}

    def loop():
        import faulthandler

        k = 0
        while not os.path.exists(f"{folder}/convert"):
            if os.path.exists(f"{folder}/start_{k}"):
                mem0 = memory()
                env_old = _apply_env(folder, k)
                eager = os.path.exists(f"{folder}/eager_{k}")
                before = getattr(runner, "cuda_graph_decode", None)
                if eager and before is not None:
                    runner.cuda_graph_decode = "disabled"
                prof = profiler(eager)
                prof.start()
                host = _HostSampler(host_hz) if host_hz and not eager else None
                t0 = time.time()
                open(f"{folder}/ready_{k}_{rank}", "w").close()
                _trail(folder, rank, f"window {k} started")
                while not os.path.exists(f"{folder}/stop_{k}"):
                    time.sleep(0.002)
                _trail(folder, rank, f"window {k} stopping")
                # if stopping (the profiler's flush waits for this GPU) or writing hangs, faulthandler's own thread
                # writes every thread's stack here without needing the GIL; cancelled once the window is written
                dump = open(f"{folder}/stall_{k}_rank{rank}.txt", "w")
                faulthandler.dump_traceback_later(STALL_DUMP_S, repeat=False, file=dump, exit=False)
                try:
                    host_rec = host.stop() if host else None
                    prof.stop()
                    if eager and before is not None:
                        runner.cuda_graph_decode = before
                    _restore_env(env_old)
                    t1, mem1 = time.time(), memory()
                    if host_rec is not None:
                        with gzip.open(f"{folder}/host_{k}_rank{rank}.json.gz", "wt") as f:
                            json.dump(host_rec, f)
                    _write_window(folder, k, rank, prof, t0, t1, mem0, mem1, eager, before)
                    del prof  # written: its events are not kept for the end
                    open(f"{folder}/converted_{k}_{rank}", "w").close()
                finally:
                    faulthandler.cancel_dump_traceback_later()
                    dump.close()
                    if os.path.getsize(f"{folder}/stall_{k}_rank{rank}.txt") == 0:
                        os.remove(f"{folder}/stall_{k}_rank{rank}.txt")
                _trail(folder, rank, f"window {k} written")
                open(f"{folder}/stopped_{k}_{rank}", "w").close()
                k += 1
            time.sleep(0.01)

    threading.Thread(target=loop, name="profile-recorder", daemon=True).start()


def _write_window(folder: str, k: int, rank: int, prof, t0: float, t1: float, mem0: dict, mem1: dict, eager: bool,
                  before) -> None:
    """Window k's recording on this rank, written now: prof_<k>_rank<r>.json.gz (a sites window: sites_), or the error
    that stopped it in prof_<k>_rank<r>.error."""
    if eager:
        _write_sites(folder, k, rank, prof, before)
        return
    try:
        kernels, host, names, index, launches = [], {}, [], {}, []
        for e in prof.profiler.kineto_results.events():
            device, name = str(e.device_type()), e.name()
            corr = _correlation(e)
            if "CUDA" in device:
                if name not in index:
                    index[name] = len(names)
                    names.append(name)
                kernels.append([e.start_ns(), e.duration_ns(), index[name], int(e.device_resource_id()), corr])
            elif name.startswith("cu"):
                h = host.setdefault(name, [0, 0])
                h[0] += 1
                h[1] += e.duration_ns()
                if corr is not None and GPU_WORK_CALL.search(name):  # launches and copies, to split GPU idle
                    launches.append([e.start_ns(), corr])
        kernels.sort()
        with gzip.open(f"{folder}/prof_{k}_rank{rank}.json.gz", "wt") as f:
            json.dump({"rank": rank, "window": k, "started": t0, "stopped": t1, "names": names, "kernels": kernels,
                       "host_calls": host, "launches": launches, "memory": {"start": mem0, "end": mem1}}, f)
    except BaseException as error:  # noqa: BLE001 - written down, never hidden
        with open(f"{folder}/prof_{k}_rank{rank}.error", "w") as f:
            f.write(f"{type(error).__name__}: {error}\n" + traceback.format_exc())


def _write_sites(folder: str, k: int, rank: int, prof, graphs_before) -> None:
    """The sites window: the Chrome trace (in this container's /tmp, removed after) reduced to the function each
    kernel was launched from (profile_phase.sites_from_trace)."""
    tmp = f"/tmp/sites_trace_{k}_{rank}.json"
    try:
        import profile_phase as pp

        prof.export_chrome_trace(tmp)
        with open(tmp) as f:
            sites = pp.sites_from_trace(json.load(f))
        sites.update(rank=rank, window=k, graphs_switched_off=graphs_before is not None, graphs_before=graphs_before)
        with gzip.open(f"{folder}/sites_{k}_rank{rank}.json.gz", "wt") as f:
            json.dump(sites, f)
    except BaseException as error:  # noqa: BLE001 - written down, never hidden
        with open(f"{folder}/sites_{k}_rank{rank}.error", "w") as f:
            f.write(f"{type(error).__name__}: {error}\n" + traceback.format_exc())
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _start_cuda_api(folder: str, rank: int) -> None:
    import torch

    cudart = torch.cuda.cudart()

    def loop():
        k = 0
        while not os.path.exists(f"{folder}/convert"):
            if os.path.exists(f"{folder}/start_{k}"):
                torch.cuda.synchronize()
                cudart.cudaProfilerStart()
                open(f"{folder}/ready_{k}_{rank}", "w").close()
                while not os.path.exists(f"{folder}/stop_{k}"):
                    time.sleep(0.002)
                torch.cuda.synchronize()
                cudart.cudaProfilerStop()
                open(f"{folder}/stopped_{k}_{rank}", "w").close()
                open(f"{folder}/converted_{k}_{rank}", "w").close()  # the tool writes the report, not this thread
                k += 1
            time.sleep(0.01)

    threading.Thread(target=loop, name="profile-cuda-api", daemon=True).start()


def _wait(paths: list[str], seconds: float) -> bool:
    deadline = time.time() + seconds
    while not all(os.path.exists(p) for p in paths):
        if time.time() > deadline:
            return False
        time.sleep(0.002)
    return True


def _stall(folder: str, k: int, rank: int, phase: str) -> dict:
    """Where a rank stalled, from its own files: the last lines of its trail and, when it was stuck stopping, the stacks
    faulthandler dumped (the first 60 lines)."""
    out = {"window": k, "phase": phase, "last_lines": _last_lines(os.path.join(folder, f"crash_rank{rank}.txt"))}
    dump = os.path.join(folder, f"stall_{k}_rank{rank}.txt")
    if os.path.exists(dump):
        out["stacks"] = _last_lines(dump, 10**6)[:60]
    return out


def stalled(folder: str) -> dict[int, dict]:
    """The ranks this driver gave up on in `folder`, and where each stalled."""
    return dict(_STALLED.get(folder, {}))


def window(folder: str, k: int, world: int, run, meta: dict) -> dict:
    """Driver side: open window k on every rank, call run() (it takes the engine steps), close it. Returns meta plus the
    wall time of run(), whether every rank started and stopped, and (when some did not) which ranks stalled and where.
    A rank that misses START_S or STOP_S is stalled: the window goes on with the others (run() runs when any rank
    started: its steps may be what a stuck rank waits for), and later windows do not wait for it. meta["eager"]: a sites
    window."""
    gone = _STALLED.setdefault(folder, {})
    live = [r for r in range(world) if r not in gone]
    if meta.get("eager"):
        open(f"{folder}/eager_{k}", "w").close()
    if meta.get("env"):
        with open(f"{folder}/env_{k}.json", "w") as f:
            json.dump(meta["env"], f)
    open(f"{folder}/start_{k}", "w").close()
    _wait([f"{folder}/ready_{k}_{r}" for r in live], START_S)
    ready = [r for r in live if os.path.exists(f"{folder}/ready_{k}_{r}")]
    for r in set(live) - set(ready):
        gone[r] = _stall(folder, k, r, "start")
    started = len(ready) == world
    t0 = time.perf_counter()
    out = run() if ready else {}
    wall = time.perf_counter() - t0
    # written before the stop: under nsys the end of the capture ends the processes, and the step count must survive
    with open(f"{folder}/meta_{k}.json", "w") as f:
        json.dump({**meta, **(out or {}), "k": k, "wall_s": wall, "all_started": started, "all_stopped": None}, f)
    open(f"{folder}/stop_{k}", "w").close()
    _wait([f"{folder}/stopped_{k}_{r}" for r in ready], STOP_S)
    done = [r for r in ready if os.path.exists(f"{folder}/stopped_{k}_{r}")]
    for r in set(ready) - set(done):
        gone[r] = _stall(folder, k, r, "stop")
    rec = {**meta, **(out or {}), "k": k, "wall_s": wall, "all_started": started, "all_stopped": len(done) == world}
    missing = {r: gone[r] for r in range(world) if r not in done and r in gone}
    if missing:
        rec["stalled"] = {str(r): v for r, v in sorted(missing.items())}
    with open(f"{folder}/meta_{k}.json", "w") as f:
        json.dump(rec, f)
    return rec


def convert(folder: str, windows: int, world: int, seconds: float | None = None) -> list[str]:
    """Collect every rank's recordings (each rank wrote a window's when it stopped); the ones missing when the time is up.
    A stalled rank is not waited for: its windows after the stall are reported missing at once."""
    open(f"{folder}/convert", "w").close()
    gone = _STALLED.get(folder, {})
    want = [f"{folder}/converted_{k}_{r}" for k in range(windows) for r in range(world)]
    _wait([p for p in want if int(p.rsplit("_", 1)[1]) not in gone], CONVERT_S if seconds is None else seconds)
    return [p for p in want if not os.path.exists(p)]
