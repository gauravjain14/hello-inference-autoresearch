"""A stand-in for the orchestrator's GPU-job runner, for the arc-spool tests. CPU only: no Modal, no GPU.

It reads the agents' spools under <home>/runs/<run>/spool/ and, for each job request,
  - refuses it on the record (spool_refused) when spool.validate does, or when the test says so,
  - copies the staged inputs to a scratch folder and hashes them (inputs_sha256),
  - runs the command in the workdir with an environment built from scratch: PATH with a fake `nvidia-smi` and the
    test's Python first, HOME=workdir, the request's env, and CUDA_VISIBLE_DEVICES="" so no real GPU is reachable,
  - stops it at its time limit or on a cancel line (SIGTERM, a grace period, then SIGKILL),
  - collects the outputs into runs/<run>/results/<agent>/<request>/outputs/ next to stdout.txt, stderr.txt and
    result.json,
  - appends a job_verdict, signed with an Ed25519 key, to ledger/jobs.jsonl (arc.ledger's format), after a signed
    gpu_info record for the run's first job.
kar's worker needs a CUDA GPU, so with `fake_gpu` the bundle's worker command is swapped for FAKE_WORKER, which runs
on the CPU: it checks the job's paths and the frozen evaluator hash with the bundle's own kar code, writes kar's phase
markers, and answers what kar's init and runs ask: smoke "ok", check and stress "accept" (a canary is rejected at
the stage kar expects of it), bench with every variant equally fast, calibrate with a fixed H200, and no profilers
("reject" for a candidate containing FAKE_REJECT, an exit without
a result for FAKE_CRASH, a link in its job folder for FAKE_LINK, a fork chain left behind for FAKE_FORKS; for
FAKE_HANG it writes worker.pid and then hang.out until it is killed). Everything else is the real code: the entry
script, the bundle, kar's supervisor and its limits, the packing and the unpacking.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from arc import ledger
from arc.kar_spool import spool, verdict

GPU = {"name": "NVIDIA H200", "driver": "580.95.05", "cc": "9.0", "memory": "143771 MiB"}
FAKE_NVIDIA_SMI = """import sys
VALUES = {"name": "NVIDIA H200", "compute_cap": "9.0", "driver_version": "580.95.05", "clocks.sm": "1980 MHz",
          "clocks.mem": "3201 MHz", "power.draw": "120.00 W", "temperature.gpu": "35", "utilization.gpu": "0 %",
          "clocks_throttle_reasons.active": "0x0000000000000000"}
query = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--query-gpu=")), None)
if query:
    print(", ".join(VALUES.get(f, "[N/A]") for f in query.split(",")))
"""

FAKE_WORKER = '''"""kar's worker on the CPU, for tests (the real one needs a CUDA GPU). The job file is its last
argument, so it also runs as a prefix (kar's prefix_fn) in front of the real worker's command, which it replaces."""
import json, os, sys, time
FAKE_DEVICE = {"name": "NVIDIA H200", "cc": "9.0", "sms": 132, "l2_bytes": 50 << 20, "mem_bytes": 141 << 30,
               "sm_clock_max_mhz": 1980.0, "mem_clock_mhz": 3201.0, "bus_bits": 6144, "nominal_dram_GBps": 4915.0}
FAKE_MEASURED = {"dram_GBps": 4200.0, "dram_read_GBps": 4200.0, "dram_copy_GBps": 4000.0, "l2_read_GBps": 9000.0,
                 "fp32_TFLOPs": 60.0, "tc_bf16_TFLOPs": 800.0, "tc_fp16_TFLOPs": 800.0, "tc_tf32_TFLOPs": 400.0,
                 "tc_fp8_TFLOPs": 1600.0, "graph_empty_us": 5.0, "eager_empty_us": 6.0, "l2_write_absorb_bytes": 0}
job_path = sys.argv[-1]
d = os.path.dirname(job_path)
root = os.path.dirname(d)
prog = open(os.path.join(d, "progress"), "a", buffering=1)
def phase(name):
    prog.write(f"{time.time():.3f}\\t{name}\\n")
phase("start")
job = json.load(open(job_path))
sys.path.insert(0, root)
from kar.evaluate.manifest import evaluator_sha
cand = open(job["path"]).read() if job.get("path") else ""
res = {"mode": job["mode"], "label": job.get("label")}
if job.get("evaluator_sha") and evaluator_sha() != job["evaluator_sha"]:
    res.update(status="evaluator_changed", reason="evaluator files changed since the run was frozen")
elif "FAKE_HANG" in cand:
    phase("shape slow")
    open(os.path.join(d, "worker.pid"), "w").write(str(os.getpid()))
    out = open(os.path.join(d, "hang.out"), "ab")
    t0 = time.time()
    while time.time() - t0 < 120:        # a hung kernel: it runs and writes until killed, whatever its parent does
        out.write(b"x" * 4096)           # (120 s bounds what a test that fails to stop it can leave behind)
        out.flush()
        time.sleep(0.05)
    sys.exit(1)
elif "FAKE_CRASH" in cand:
    sys.exit(3)
elif "FAKE_FORKS" in cand:               # leaves behind a chain that keeps forking a child and exiting
    t0 = time.time()
    if os.fork() == 0:
        hops = 0
        while time.time() - t0 < 60:     # (60 s bounds what a test that fails to stop it can leave behind)
            if os.fork():
                os._exit(0)
            hops += 1
            if hops % 200 == 1:          # it hops as fast as it can; a line now and then shows it ran
                with open(os.path.join(d, "forks.log"), "a") as f:
                    f.write(f"{os.getpid()}\\n")
        os._exit(0)
    res.update(status="accept")
elif "FAKE_LINK" in cand:                # candidate code planting a link in its own job folder
    os.symlink("/etc/passwd", os.path.join(d, "result_link.json"))
    res.update(status="accept")
else:
    assert os.path.isfile(os.path.join(job["task_root"], "task.toml")), job["task_root"]
    mode, label = job["mode"], job.get("label") or ""
    stage = None                         # a canary is rejected at the stage kar expects of it
    if label.startswith("canary:"):
        from kar.evaluate.canaries import GENERIC
        stage = GENERIC.get(label.split(":", 1)[1], "check")
    phase("shape t1_h4096")
    if mode == "smoke":
        res.update(status="reject", reason="canary: caught at smoke") if stage == "smoke" else res.update(status="ok")
    elif mode in ("check", "stress"):
        if stage == mode or "FAKE_REJECT" in cand:
            res.update(status="reject", reason="FAKE_REJECT: wrong output on t1_h4096")
        else:
            res.update(status="accept")
    elif mode == "bench":                # every variant equally fast: this GPU times nothing
        from kar.task import spec
        labels = [f"{v['label']}#{c}" for v in job["variants"] for c in range(v["copies"])]
        reps = int(job.get("reps") or 8)
        shapes = {s["name"]: {"weight": s["weight"], "instances": 1,
                              "times": {lb: [10.0 + 3.0 * i] * reps for lb in labels}}
                  for i, s in enumerate(spec.load(job["task_root"]).shape_list("scored"))}
        res.update(status="ok", bench={"empty_us": 5.0, "flush_bytes": 0, "reps": reps, "instances": 1,
                                       "shapes": shapes})
    elif mode == "calibrate":
        res.update(status="ok", hw={"device": FAKE_DEVICE, "measured": FAKE_MEASURED, "torch": "fake",
                                    "cuda": "fake"})
    elif mode in ("nsys", "ncu"):
        res.update(status="error", reason="the fake GPU runs no profilers")
    else:
        res.update(status="accept")
    res["seen"] = cand
with open(os.path.join(d, "result.json.tmp"), "w") as f:
    json.dump(res, f)
os.replace(os.path.join(d, "result.json.tmp"), os.path.join(d, "result.json"))
'''


LIMITS = {"start": 60, "import": 60, "smoke": 20, "shape": 60, "bench": 60, "default": 60}


def toy_job(tmp_path: Path, text: str = "kernel = 1\n", mode: str = "check") -> dict:
    """A kar job on a one-file task and a candidate holding `text`, frozen to this kar's evaluator."""
    from kar.evaluate.manifest import evaluator_sha
    task = tmp_path / "task"
    task.mkdir(exist_ok=True)
    (task / "task.toml").write_text("name = 'x'\n")
    cand = tmp_path / f"cand_{uuid.uuid4().hex[:6]}.py"
    cand.write_text(text)
    return {"mode": mode, "label": cand.name, "task_root": str(task), "path": str(cand), "seed": 1,
            "evaluator_sha": evaluator_sha()}


def cpu_worker(job_dir: str) -> list[str]:
    """A kar prefix_fn that runs FAKE_WORKER instead of kar's worker: for boxes without a GPU."""
    return ["python3", "-c", FAKE_WORKER]


def sandbox_argv(ro: list, rw: list, env: dict, extra: list = ()) -> list[str]:
    """bubblewrap laid out like a lane's sandbox: no network, an environment built from scratch, the system and this
    Python read-only, nothing of the user's home but the paths named."""
    toolchain = Path(sys.executable).resolve().parents[1]
    argv = ["bwrap", "--unshare-net", "--unshare-pid", "--die-with-parent", "--new-session", "--clearenv",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr"]
    for link in ("/bin", "/sbin", "/lib", "/lib32", "/lib64"):
        if os.path.islink(link):
            argv += ["--symlink", os.readlink(link), link]
        elif os.path.isdir(link):
            argv += ["--ro-bind", link, link]
    for p in ("/etc/ld.so.cache", "/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/etc/localtime", toolchain,
              *ro):
        if os.path.exists(p):
            argv += ["--ro-bind", str(p), str(p)]
    for p in rw:
        argv += ["--bind", str(p), str(p)]
    argv += list(extra)
    for k, v in {"PATH": f"/usr/bin:/bin:{toolchain}/bin", "LANG": "C.UTF-8", **env}.items():
        argv += ["--setenv", k, str(v)]
    return argv


def new_key(folder: Path) -> Ed25519PrivateKey:
    """A signing key, with its public half in `folder`/job_verdict.pub; the file and the folder are made read-only, as
    the sandbox mounts them."""
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    key = Ed25519PrivateKey.generate()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job_verdict.pub").write_text(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex())
    (folder / "job_verdict.pub").chmod(0o444)
    folder.chmod(0o555)
    return key


def sign(rec: dict, key: Ed25519PrivateKey) -> dict:
    return {**rec, "sig": key.sign(verdict.body(rec)).hex()}


class FakeOrchestrator:
    def __init__(self, home: Path, run: str, key: Ed25519PrivateKey, scratch: Path, *, fake_gpu: bool = True,
                 limit_s: float | None = None, grace_s: float = 5.0, collect_on_timeout: bool = True,
                 refuse=None, status=None, edit_verdict=None, hold: threading.Event | None = None):
        """limit_s caps every job's time limit (tests cannot wait the spool's 10 s minimum); refuse(args) -> a reason
        to refuse; status(args) -> a status to answer without running (e.g. "over_budget"); edit_verdict(rec) -> the
        record to sign instead; hold: jobs wait for it before they start."""
        self.home, self.run, self.key, self.scratch = Path(home), run, key, Path(scratch)
        self.fake_gpu, self.limit_s, self.grace_s = fake_gpu, limit_s, grace_s
        self.collect_on_timeout, self.refuse, self.status = collect_on_timeout, refuse, status
        self.edit_verdict, self.hold = edit_verdict, hold
        self.requests: list[dict] = []
        self.cancels: list[str] = []
        self.in_flight = self.peak = 0
        self._seen: dict[str, int] = {}
        self._gpu_info = False
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.bin = self.scratch / "bin"
        self.bin.mkdir(parents=True, exist_ok=True)
        for name in ("python", "python3"):
            (self.bin / name).write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
            (self.bin / name).chmod(0o755)
        (self.bin / "nvidia-smi").write_text(f"#!{sys.executable}\n{FAKE_NVIDIA_SMI}")
        (self.bin / "nvidia-smi").chmod(0o755)

    # ---- the loop --------------------------------------------------------------------------------------------------
    def __enter__(self):
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()
        self._threads.append(t)
        return self

    def __exit__(self, *exc):
        self._stop.set()
        for ev in self._cancel_events.values():
            ev.set()
        for t in list(self._threads):
            t.join(timeout=30)

    def _loop(self):
        root = self.home / "runs" / self.run / "spool"
        while not self._stop.is_set():
            for f in sorted(root.glob("*/requests.jsonl")) if root.is_dir() else []:
                agent = f.parent.name
                lines = [ln for ln in f.read_text().split("\n")[:-1] if ln.strip()]
                for seq in range(self._seen.get(agent, 0) + 1, len(lines) + 1):
                    self._seen[agent] = seq
                    self._ingest(agent, seq, json.loads(lines[seq - 1]))
            self._stop.wait(0.05)

    def _ingest(self, agent: str, seq: int, item: dict):
        if item.get("cmd") == "cancel":
            request = item["args"]["request"]
            with self._lock:
                self.cancels.append(request)
                ev = self._cancel_events.get(request)
            if ev:
                ev.set()
            return
        request = f"j-{agent}-{seq}"
        args = item["args"]
        self.requests.append({"request": request, "agent": agent, "args": args})
        try:
            spool.validate(args, self.home / "runs" / self.run / "spool" / agent / "inputs")
            why = self.refuse(args) if self.refuse else None
        except spool.RequestError as e:
            why = str(e)
        if why:
            ledger.append(self.run, "spool", {"kind": "spool_refused", "agent": agent, "seq": seq,
                                              "request": request, "why": why})
            return
        with self._lock:
            self._cancel_events[request] = threading.Event()
        t = threading.Thread(target=self._job, args=(agent, request, args), daemon=True)
        t.start()
        self._threads.append(t)

    # ---- one job ---------------------------------------------------------------------------------------------------
    def _job(self, agent: str, request: str, args: dict):
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            cancel = self._cancel_events[request]
        try:
            work = self.scratch / request
            inputs = self.home / "runs" / self.run / "spool" / agent / "inputs"
            for rel in args["inputs"]:             # the job's own copy, hashed as copied
                src = inputs / rel
                (shutil.copytree if src.is_dir() else shutil.copy2)(src, work / rel)
            inputs_sha256 = spool.tree_sha256_of(work, args["inputs"])
            if self.hold:
                while not self.hold.wait(0.05) and not cancel.is_set():
                    pass
            if cancel.is_set():
                outcome = ("cancelled", None, 0.0, None, "cancelled before it started")
            elif self.status and self.status(args):
                outcome = (self.status(args), None, 0.0, None, "answered by the test")
            else:
                ledger.append(self.run, "jobs", {"kind": "job_started", "request": request, "agent": agent})
                outcome = self._execute(work, args, cancel)
            self._verdict(agent, request, args, inputs_sha256, *outcome)
        finally:
            with self._lock:
                self.in_flight -= 1

    def _execute(self, work: Path, args: dict, cancel: threading.Event):
        """Run the command in the job's copy -> (status, rc, seconds, workdir to collect from or None, reason)."""
        cwd = work / args["workdir"]
        if self.fake_gpu and (cwd / "bundle.tar.gz").exists():
            _swap_worker(cwd / "bundle.tar.gz")
        env = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(cwd), "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "",
               **args.get("env", {})}
        limit = min(args["max_seconds"], self.limit_s or args["max_seconds"])
        t0 = time.time()
        status = None
        with open(work / "stdout.txt", "wb") as out, open(work / "stderr.txt", "wb") as err:
            p = subprocess.Popen(args["command"], cwd=cwd, env=env, stdout=out, stderr=err, start_new_session=True)
            while p.poll() is None:
                if cancel.is_set() or time.time() - t0 > limit:
                    status = "cancelled" if cancel.is_set() else "timeout"
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(self.grace_s)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()
                    break
                time.sleep(0.05)
        status = status or ("ok" if p.returncode == 0 else "failed")
        collect = status != "timeout" or self.collect_on_timeout
        return status, p.returncode, round(time.time() - t0, 2), cwd if collect else None, None

    def _verdict(self, agent, request, args, inputs_sha256, status, rc, seconds, workdir, reason):
        results = self.home / "runs" / self.run / "results" / agent / request
        (results / "outputs").mkdir(parents=True)
        manifest = []
        for path in _outputs(workdir, args["outputs"]) if workdir is not None else []:
            rel = path.relative_to(workdir).as_posix()
            data = path.read_bytes()
            (results / "outputs" / rel).parent.mkdir(parents=True, exist_ok=True)
            (results / "outputs" / rel).write_bytes(data)
            manifest.append({"path": rel, "bytes": len(data), "sha256": spool.sha256(data)})
        streams = {}
        for name in ("stdout", "stderr"):
            src = self.scratch / request / f"{name}.txt"
            data = src.read_bytes()[-65536:] if src.exists() else b""
            (results / f"{name}.txt").write_bytes(data)
            streams[f"{name}_sha256"] = spool.sha256(data)
        rec = {"kind": "job_verdict", "request": request, "agent": agent, "status": status, "rc": rc,
               "seconds": seconds, "usd": 0.0, "simulated": True, "reason": reason, "gpu": [GPU],
               "outputs": manifest, **streams,
               "app": f"arc-{self.run}-job", "request_sha256": spool.request_sha256(args),
               "inputs_sha256": inputs_sha256}
        if self.edit_verdict:
            rec = self.edit_verdict(rec)
        rec = sign(rec, self.key)
        (results / "result.json").write_text(json.dumps(rec))
        with self._lock:
            if not self._gpu_info:
                self._gpu_info = True
                ledger.append(self.run, "jobs", sign({"kind": "gpu_info", "gpu": [GPU]}, self.key))
        ledger.append(self.run, "jobs", rec)


def _outputs(workdir: Path, globs: list[str]) -> list[Path]:
    return sorted({p for g in globs for p in workdir.glob(g) if p.is_file()})


def _swap_worker(bundle: Path):
    """The fake GPU: the bundle's worker command becomes FAKE_WORKER (kar's real worker needs CUDA)."""
    with tarfile.open(bundle, mode="r:gz") as tf:
        members = [(m, tf.extractfile(m).read() if m.isfile() else None) for m in tf.getmembers()]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for m, data in members:
            if m.name == "spec.json":
                spec = json.loads(data)
                spec["cmd"] = ["python3", "@R@/fake_gpu/worker.py", "@R@/job/job.json"]
                data = json.dumps(spec).encode()
                m.size = len(data)
            tf.addfile(m, io.BytesIO(data) if data is not None else None)
        ti = tarfile.TarInfo("fake_gpu/worker.py")
        ti.size = len(FAKE_WORKER.encode())
        tf.addfile(ti, io.BytesIO(FAKE_WORKER.encode()))
    bundle.write_bytes(buf.getvalue())
