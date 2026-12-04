"""arc-spool: kar's GPU jobs as requests to the product's GPU-job spool (docs/gpu_jobs.md).

kar's driver and its agents run in the lane's sandbox, with no Modal credentials and no network. For each GPU job
this backend
  1. packs the job with kar's own remote.pack (the harness, the task folder, the files the job names, the
     supervisor's spec),
  2. stages the bundle and the job's command (job_entry.py) under spool/<agent>/inputs/<name>/,
  3. appends a job request (`inputs_from: "spool"`) to the agent's spool, holding one of `max_boxes` slots until
     the answer comes,
  4. checks the signed verdict and the returned job folder against it (verdict.py),
  5. unpacks the job folder (unpack.py: checked entries, no links followed, size caps) and returns remote.result:
     the same dict a local job gives.
kar's supervisor runs inside the job and enforces kar's per-phase and total limits, so a phase that hangs comes back
as kar's "timeout" with whatever the job wrote. The job's total limit is set `overhead_s` below the request's
max_seconds, so the supervisor stops the job before the orchestrator does. While a job runs, the orchestrator copies
kar's phase markers (the request's `progress`) to results/<agent>/<request>/live/progress.

Config (`--backend arc-spool:GPU[:MAX_BOXES]` plus `--backend-opt key=value`; install.py parses it):
    gpu         the run's GPU type; one GPU per job                                                     (required)
    max_boxes   requests in flight from this process at once                                            (default 1)
    run, agent, home
                the ARC run, the agent and the ARC home: $ARC_RUN, $ARC_AGENT and $ARC_HOME, which the sandbox
                sets; the options only in dev mode (mode.py)
    image       an image in the operator's catalog                                             (default "cuda-torch")
    profile_image
                the image for jobs kar runs under a profiler (nsys, ncu)                    (default "cuda-profile")
    cache       mount the agent's compiler-cache volume (Triton, CUDA, inductor caches)           (default off)
    python      the image's interpreter                                                            (default "python")
    verify_key  dev mode only: another path for the orchestrator's Ed25519 public key
                                                              (always <home>/runs/<run>/keys/job_verdict.pub otherwise)
    timeout_s   the operator's per-job limit: the ceiling of max_seconds                             (default 3600)
    overhead_s  a job's time besides kar's own limit: unpacking, profiler exports, packing            (default 300)
    max_usd     the per-job cost cap      (default: max_seconds + 150 s at the catalog price, arc.spec.GPUS)
    wait_s      how long a request may wait for its box to start before it is cancelled         (default 21600)
    poll_s      how often the ledger is read, in seconds                                             (default 2)
    env         the job's environment variables (checked like every request's env)

What comes back, in kar's terms:
    verdict ok, failed, timeout or cancelled, with the job folder   kar's own result from the folder; a timeout or a
                                                                    cancellation sets status "timeout" or "error" if
                                                                    the folder does not already say so
    the same without the job folder                                 "timeout" for a timeout, else "error"
    the request refused, or over_budget                             BackendError: the job never ran, and the same
                                                                    request would be refused again
    a verdict that fails a check, a spool that cannot be written,   "error"; the last two also cancel the request
    no start within wait_s (or no verdict after the box's
    lifetime), or cancel_all (the process stopping)
Every job folder gets spool.json, after the unpack: the request, its hashes, the verdict if it passed its checks, and
what the checks found.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path

from kar.backends import gate, remote

from arc.kar_spool import credentials, mode, spool, unpack, verdict

ENTRY, BUNDLE, OUT, INFO = "kar_job_entry.py", "bundle.tar.gz", "job.tar.gz", "info.json"
PROGRESS = "kar_job/job/progress"      # kar's phase markers, in the folder job_entry.py unpacks the bundle into
ENTRY_SOURCE = (Path(__file__).resolve().parent / "job_entry.py").read_bytes()
SUPERVISOR = Path(remote.HARNESS) / "kar" / "backends" / "supervise.py"
INFO_SECONDS = 120
VERDICT_GRACE_S = 60   # after the box's lifetime, time for the orchestrator to record the verdict (our margin)

_live: "weakref.WeakSet[SpoolBackend]" = weakref.WeakSet()


@atexit.register
def _cancel_at_exit() -> None:
    """`kar stop` ends the driver; the jobs it was waiting for are cancelled rather than left running."""
    for backend in list(_live):
        backend.cancel_all("the kar process exited")


@dataclass
class Outcome:
    """What one request came to. kind: "verdict" (signed and checked), "refused" (the spool refused the line), or
    "error" (no usable verdict; `problem` says why)."""
    name: str
    args: dict
    inputs_sha256: str
    kind: str = "error"
    request: str | None = None
    rec: dict | None = None
    problem: str | None = None
    results: Path | None = field(default=None, repr=False)

    def trace(self) -> dict:
        """For spool.json: what was sent and what came back, the verdict only if it passed its checks."""
        return {"request": self.request, "name": self.name, "args": self.args, "inputs_sha256": self.inputs_sha256,
                "request_sha256": spool.request_sha256(self.args), "answer": self.kind, "problem": self.problem,
                "verdict": self.rec if self.kind == "verdict" else None,
                "refusal": self.rec if self.kind == "refused" else None}


def _job_name(prefix: str, label: str) -> str:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in label)
    return f"{prefix}-{uuid.uuid4().hex[:8]}-{safe}"[:64]


class SpoolBackend:
    kind = "arc-spool"

    def __init__(self, cfg: dict):
        try:
            credentials.require_none()
        except credentials.CredentialsVisible as e:
            raise remote.BackendError(str(e)) from None
        self.cfg = {k: v for k, v in cfg.items() if k != "kind"}
        if not self.cfg.get("gpu"):
            raise remote.BackendError("arc-spool needs the run's GPU type: --backend arc-spool:GPU[:MAX_BOXES]")
        self.gpu = self.cfg["gpu"]
        dev = mode.dev()
        moved = [k for k in ("home", "run", "agent", "verify_key") if k in self.cfg]
        if moved and not dev:
            raise remote.BackendError(f"arc-spool: {', '.join(moved)} can be set only in dev mode ({mode.ENV}=1); "
                                      "in the sandbox they come from $ARC_HOME, $ARC_RUN and $ARC_AGENT")
        self.home = Path(self._setting("home", "ARC_HOME"))
        self.run_id = self._setting("run", "ARC_RUN")
        self.agent = self._setting("agent", "ARC_AGENT")
        self.slots = int(self.cfg.get("max_boxes", 1))
        self.image = self.cfg.get("image", "cuda-torch")
        self.profile_image = self.cfg.get("profile_image", "cuda-profile")
        self.cache = bool(self.cfg.get("cache", False))
        self.store = bool(self.cfg.get("store", False))  # the arc-kstore volume, read-only: the task's recorded weights
        self.python = self.cfg.get("python", "python")
        self.env = dict(self.cfg.get("env") or {})
        self.timeout_s = int(self.cfg.get("timeout_s", spool.MAX_SECONDS))
        self.overhead_s = int(self.cfg.get("overhead_s", 300))
        self.wait_s = float(self.cfg.get("wait_s", 6 * 3600))
        self.poll_s = float(self.cfg.get("poll_s", 2.0))
        if self.timeout_s - self.overhead_s < spool.MIN_SECONDS:
            raise remote.BackendError(f"arc-spool: timeout_s {self.timeout_s} leaves no time after overhead_s "
                                      f"{self.overhead_s}")
        self.spool = spool.Spool(self.home, self.run_id, self.agent)
        try:
            self.key = verdict.load_key(Path(self.cfg.get("verify_key") or self.spool.key), dev=dev)
        except verdict.VerdictError as e:
            raise remote.BackendError(f"arc-spool: {e}") from None
        self.name = "arc-spool-" + "".join(c if c.isalnum() or c in "-_." else "_"
                                           for c in f"{self.run_id}-{self.agent}-{self.gpu}")
        self._info = None
        self._info_lock = threading.Lock()
        self._lock = threading.Lock()          # guards the stop state and the two request sets below
        self._stop_why = None
        self._inflight: set[str] = set()
        self._cancelled: set[str] = set()
        self._stopped = threading.Event()
        _live.add(self)

    def _setting(self, key: str, env: str) -> str:
        value = self.cfg.get(key) or os.environ.get(env)
        if not value:
            raise remote.BackendError(f"arc-spool needs `{key}`: --backend-opt {key}=... or ${env}")
        return value

    def _max_usd(self, seconds: int) -> float:
        if "max_usd" in self.cfg:
            return float(self.cfg["max_usd"])
        from arc.spec import GPUS
        if self.gpu not in GPUS:
            raise remote.BackendError(f"arc-spool: no catalog price for GPU {self.gpu!r}; pass max_usd")
        # the box lives max_seconds + 150 s, and its lifetime is cut to what max_usd buys at the catalog price: in
        # cents, rounded up, so the cap never shortens the job
        box_s = seconds + spool.BOX_OVERHEAD_S
        return math.ceil(round(GPUS[self.gpu]["usd_per_h"] * box_s / 36, 6)) / 100

    # ---- one request ---------------------------------------------------------------------------------------------

    def _ask(self, name: str, files: dict[str, bytes], command: list[str], outputs: list[str], max_seconds: int,
             image: str | None = None, progress: str | None = None) -> Outcome:
        """Stage `files` as the job's inputs, send the request, wait for its answer and check it."""
        args = {"name": name, "image": image or self.image, "inputs_from": "spool", "inputs": [name], "workdir": name,
                "command": command, "outputs": outputs, "gpu": {"type": self.gpu, "count": 1},
                "max_seconds": max_seconds, "max_usd": self._max_usd(max_seconds), "env": self.env,
                "cache": self.cache, **({"store": True} if self.store else {})}
        if progress:
            args["progress"] = progress
        # the hash of the bytes as written here, not as read back: the orchestrator must have run exactly these
        out = Outcome(name=name, args=args,
                      inputs_sha256=spool.tree_sha256({f"{name}/{f}": spool.sha256(b) for f, b in files.items()}))
        try:
            (self.spool.inputs / name).mkdir(parents=True)
            for fname, data in files.items():
                (self.spool.inputs / name / fname).write_bytes(data)
        except OSError as e:
            out.problem = f"staging the job's inputs: {e}"
            return out
        try:
            spool.validate(out.args, self.spool.inputs)
        except spool.RequestError as e:
            raise remote.BackendError(f"arc-spool: {e}") from None
        with gate.any_slot(self.name, self.slots):
            with self._lock:
                if self._stopped.is_set():
                    out.problem = f"cancelled before it was sent: {self._stop_why}"
                    return out
                try:
                    out.request = self.spool.submit(out.args)
                except OSError as e:
                    out.problem = f"writing the spool request: {e}"
                    return out
                self._inflight.add(out.request)
            try:
                self._wait(out, max_seconds)
            finally:
                with self._lock:
                    self._inflight.discard(out.request)
        if out.kind == "verdict":
            out.results = self.spool.results(out.request)
            try:
                verdict.check(out.rec, self.key, request=out.request, agent=self.agent,
                              request_sha256=spool.request_sha256(out.args), inputs_sha256=out.inputs_sha256)
            except verdict.VerdictError as e:     # nothing from a verdict that fails its checks is kept
                out.kind, out.rec, out.problem = "error", None, f"verdict refused: {e}"
        return out

    def _wait(self, out: Outcome, max_seconds: int) -> None:
        """Poll the ledger for the answer. A request may wait `wait_s` for its box to start (job_started); a started
        box lives at most max_seconds + 150 s, and its verdict follows within VERDICT_GRACE_S. A job that yields to
        a higher-priority caller starts again, and its time counts from the new start."""
        start_by = time.time() + self.wait_s
        started, verdict_by = None, None
        running_s = max_seconds + spool.BOX_OVERHEAD_S + VERDICT_GRACE_S
        while True:
            try:
                answer = self.spool.answer(out.request)
            except OSError as e:
                answer, out.problem = None, f"reading the ledger: {e}"
            if answer and answer[0] != "started":
                out.kind, out.rec = answer
                out.problem = None
                return
            if answer and answer[1] != started:
                started, verdict_by = answer[1], time.time() + running_s
            if self._stopped.is_set():
                self._cancel(out.request)
                out.problem = f"cancelled: {self._stop_why}"
                return
            if time.time() > (verdict_by or start_by):
                self._cancel(out.request)
                out.problem = (f"{out.request} did not start within {self.wait_s:g} s" if started is None else
                               f"no verdict on {out.request} {running_s} s after it started") + "; cancelled it"
                return
            self._stopped.wait(self.poll_s)

    def _cancel(self, request: str) -> None:
        with self._lock:
            if request in self._cancelled:
                return
            self._cancelled.add(request)
        try:
            self.spool.cancel(request)
        except OSError:
            pass                               # the job then runs to its own limit; nothing else can stop it

    def cancel_all(self, why: str) -> None:
        """Stop: cancel every request in flight, and send no new ones."""
        with self._lock:
            self._stop_why = why
            self._stopped.set()
            inflight = list(self._inflight)
        for request in inflight:
            self._cancel(request)

    # ---- kar's backend calls -------------------------------------------------------------------------------------

    def run(self, job, job_dir, limits=None, total_s=3600, prefix_fn=None):
        os.makedirs(job_dir, exist_ok=True)
        max_seconds = min(self.timeout_s, int(total_s) + self.overhead_s)
        bundle, _ = remote.pack(job, prefix_fn=prefix_fn, limits=limits, total_s=max_seconds - self.overhead_s)
        # kar wraps a profiled job's worker in nsys or ncu (prefix_fn): those run where the profilers are installed
        out = self._ask(_job_name(f"kar-{job.get('mode', 'job')}", str(job.get("label") or "")),
                        {ENTRY: ENTRY_SOURCE, BUNDLE: bundle}, [self.python, ENTRY, "run", BUNDLE, OUT], [OUT],
                        max_seconds, image=self.profile_image if prefix_fn else self.image, progress=PROGRESS)
        try:
            res = self._result(out, job_dir)
        finally:                              # after the unpack, which needs the job folder empty
            fd = os.open(os.path.join(job_dir, "spool.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                         0o644)
            with os.fdopen(fd, "w") as f:
                json.dump(out.trace(), f, indent=1, default=str)
        checked = out.rec if out.kind == "verdict" else {}
        res["spool"] = {"request": out.request, "problem": out.problem,
                        **{k: checked.get(k) for k in ("status", "rc", "seconds", "usd", "simulated")}}
        return res

    def _result(self, out: Outcome, job_dir: str) -> dict:
        if out.kind == "refused":
            raise remote.BackendError(f"the orchestrator refused job {out.request}: {out.rec.get('why')}")
        if out.kind != "verdict":
            return remote.result(job_dir, transport_error=out.problem)
        rec, what = out.rec, f"job {out.request}"
        status = rec.get("status")
        if status == "over_budget":
            raise remote.BackendError(f"{what}: over_budget: {rec.get('reason')}")
        if status not in ("ok", "failed", "timeout", "cancelled"):
            return remote.result(job_dir, transport_error=f"{what}: unknown status {status!r}")
        try:
            folder = verdict.output(rec, out.results, OUT)
            if folder is not None:
                unpack.unpack(folder, job_dir)
        except verdict.VerdictError as e:
            return remote.result(job_dir, transport_error=f"{what}: {e}")
        except (unpack.UnpackError, OSError) as e:
            return remote.result(job_dir, transport_error=f"{what}: the returned job folder is refused: {e}")
        if status == "timeout":
            res = remote.result(job_dir)
            if res.get("status") != "timeout":
                why = "" if folder is not None else "; nothing came back"
                res = _restate(res, job_dir, "timeout", f"the orchestrator stopped {what} at its "
                                                        f"{out.args['max_seconds']} s limit{why}")
            return res
        if folder is None:
            return remote.result(job_dir, transport_error=f"{what} {status} (exit {rec.get('rc')}) without a job "
                                                          f"folder: {rec.get('reason') or 'no reason given'}")
        res = remote.result(job_dir)
        if status == "cancelled":
            res = _restate(res, job_dir, "error", f"backend: {what} was cancelled: {rec.get('reason')}")
        return res

    def info(self):
        """The GPU's name, arch and driver, from signed records only: the run's newest gpu_info record or job verdict
        that names a GPU of this run's type, else one small info job, checked like every job. The answer is kept in
        this object only: a file cache would be writable by the agents next to the driver, and a new driver process
        finds the info job's own signed verdict in the ledger."""
        with self._info_lock:
            if self._info is None:
                self._info = self._info_from_ledger() or self._info_from_job()
        return self._info

    def _this_gpu(self, name: str, arch: str) -> bool:
        """Whether a reported GPU is of this run's type: the catalog's compute capability, and the type's model
        (H200, A100, ...) in the reported name."""
        from arc.spec import GPUS
        want = GPUS.get(self.gpu)
        return (want is not None and arch == "sm_" + want["cc"].replace(".", "")
                and self.gpu.split("-")[0].upper() in str(name).upper().replace(" ", "-"))

    def _gpu_of(self, rec: dict) -> dict | None:
        """{name, arch, driver} of the first GPU a signed record names, if it is of this run's type."""
        gpus = rec.get("gpu")
        first = gpus[0] if isinstance(gpus, list) and gpus and isinstance(gpus[0], dict) else {}
        if not {"name", "driver", "cc"} <= set(first):
            return None
        found = {"name": first["name"], "arch": "sm_" + str(first["cc"]).replace(".", ""), "driver": first["driver"]}
        return found if self._this_gpu(found["name"], found["arch"]) else None

    def _info_from_ledger(self) -> dict | None:
        for rec in reversed(self.spool.records("jobs")):
            if rec.get("kind") in ("gpu_info", "job_verdict") and self._gpu_of(rec) and verdict.signed(rec, self.key):
                return self._gpu_of(rec)
        return None

    def _info_from_job(self) -> dict:
        out = self._ask(_job_name("kar-info", self.gpu), {ENTRY: ENTRY_SOURCE, "supervise.py": SUPERVISOR.read_bytes()},
                        [self.python, ENTRY, "info", INFO], [INFO], INFO_SECONDS)
        if out.kind == "refused":
            raise remote.BackendError(f"the orchestrator refused the GPU info job: {out.rec.get('why')}")
        if out.kind != "verdict" or out.rec.get("status") != "ok":
            raise remote.BackendError(f"the GPU info job {out.request} failed: "
                                      f"{out.problem or (out.rec or {}).get('reason') or out.rec}")
        try:
            data = verdict.output(out.rec, out.results, INFO)
        except verdict.VerdictError as e:
            raise remote.BackendError(f"the GPU info job {out.request}: {e}") from None
        found = json.loads(data or b"{}")
        if not {"name", "arch", "driver"} <= set(found):
            raise remote.BackendError(f"the GPU info job {out.request} found no GPU: {found}")
        if not self._this_gpu(found["name"], found["arch"]):
            raise remote.BackendError(f"the GPU info job {out.request} ran on {found['name']} ({found['arch']}), not "
                                      f"this run's {self.gpu}")
        return {k: found[k] for k in ("name", "arch", "driver")}

    def describe(self):
        return (f"arc-spool {self.gpu} through the orchestrator's GPU-job spool (run {self.run_id}, agent "
                f"{self.agent}, up to {self.slots} at once)")


def _restate(res: dict, job_dir: str, status: str, reason: str) -> dict:
    """`res` with another status and reason, and the log's tail kar shows for a failed job."""
    res = {**res, "status": status, "reason": reason}
    log = os.path.join(job_dir, "log.txt")
    if "log_tail" not in res and os.path.exists(log):
        with open(log, "rb") as f:
            res["log_tail"] = f.read()[-3000:].decode(errors="replace")
    return res
