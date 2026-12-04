"""One lane GPU job (docs/gpu_jobs.md): the orchestrator's driver, run on the host with its credentials.

  /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_job --params <params.json> --out <result.json>
  /home/gaurav/anaconda3/bin/python -m infra.launcher.gpu_job --stop-orphans <rid>   (after an orchestrator restart)

The job's command is untrusted. It runs in a box with no network and no credentials:
  modal  a Modal Sandbox (block_network=True, no secrets, no Modal client inside), GPU and time limit as given
  local  a bubblewrap box (arc/sandbox.py) without a GPU: dry runs and tests
Before any input or command is in the box, the driver reads the GPUs (nvidia-smi, in its own exec) and keeps the
answer. A fixed wrapper (WRAPPER) then runs the command with a clean environment in its own process group, at the
time limit or on cancel sends SIGTERM and, after the grace period, SIGKILL, and exits with the command's status: the
driver takes that from the process itself (the sandbox API, or bwrap's exit), never from a file the job could
rewrite, and judges a timeout or a cancel by its own clock. A fixed collector (COLLECT) then tars the files matching
the output globs (regular files inside the workdir only). Tails and the archive are data the orchestrator checks.
Modal boxes carry tags (arc_run, arc_request, arc_attempt) so a restarted orchestrator can stop its orphans.

The orchestrator cancels by creating <job dir>/cancel. If this process's parent dies, it exits, which stops the
ephemeral Modal app and its sandbox. Progress goes to stdout.

params: {backend, app, image{base, python, apt, torch_index, pip}, gpu ("H200:1"), gpus, lifetime_s, command_s,
         grace_s, inputs_tar, workdir, command, env, outputs, progress, cache_volume, live_dir, job_dir,
         max_output_bytes, max_output_files, tags, attempt}
result: {rc, why, error, box_seconds, command_seconds, gpu, outputs_tar, stdout, stderr}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc.remote_end import record_of, recorded  # noqa: E402

RECORD: Path | None = None  # this job's own record of the Modal app it starts (arc/remote_end.py)
TAIL = 65536
LIVE_EVERY_S = 20
CACHE_ENV = {"TRITON_CACHE_DIR": "/cache/triton", "CUDA_CACHE_PATH": "/cache/cuda",
             "TORCHINDUCTOR_CACHE_DIR": "/cache/inductor"}

WRAPPER = r'''
import json, os, signal, subprocess, sys, time
a = json.loads(sys.argv[1])
box = a["box"]
out, err = open(box + "/stdout.txt", "wb"), open(box + "/stderr.txt", "wb")
t0 = time.time()
try:
    p = subprocess.Popen(a["argv"], cwd=a["cwd"], env=a["env"], stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                         start_new_session=True)
except OSError as e:
    sys.stderr.write("cannot start the command: " + str(e)[:300])
    sys.exit(127)
why, t_term = None, 0.0
while p.poll() is None:
    if why is None:
        cancel = os.path.exists(box + "/cancel")
        if cancel or time.time() - t0 > a["timeout"]:
            why, t_term = "stop", time.time()
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    elif time.time() - t_term > a["grace"]:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(0.25)
try:
    os.killpg(p.pid, signal.SIGKILL)  # what the command left running in its group
except ProcessLookupError:
    pass
rc = p.returncode
sys.exit(rc if rc >= 0 else 128 - rc)  # the command's status is this process's own: the driver reads it from the API
'''

COLLECT = r'''
import glob, io, json, os, stat, sys, tarfile
a = json.loads(sys.argv[1])
work = os.path.realpath(a["cwd"])
seen, total, notes = set(), 0, []
tar = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")
for pat in a["outputs"]:
    for rel in sorted(glob.glob(pat, root_dir=work, recursive=True)):
        full = os.path.join(work, rel)
        if rel in seen or not os.path.realpath(full).startswith(work + os.sep):
            continue
        try:
            fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                continue
            if len(seen) >= a["max_files"] or total + st.st_size > a["max_bytes"]:
                notes.append("output limit reached: the rest skipped")
                break
            ti = tar.gettarinfo(arcname=rel, fileobj=fh)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            tar.addfile(ti, fh)
            seen.add(rel)
            total += st.st_size
meta = json.dumps({"files": len(seen), "bytes": total, "notes": notes}).encode()
ti = tarfile.TarInfo("_arc_collect.json")
ti.size = len(meta)
tar.addfile(ti, io.BytesIO(meta))
tar.close()
'''


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _watch_parent() -> None:
    ppid = os.getppid()

    def loop():
        while True:
            time.sleep(5)
            if os.getppid() != ppid:
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def _put(path: Path, data: bytes) -> None:
    """Replace a live file in one step (the agent reads these while the job runs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _command_env(p: dict, home: str, path: str) -> dict:
    env = {"PATH": path, "HOME": home, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", **p.get("env", {})}
    if p.get("cache_volume"):
        env.update(CACHE_ENV)
    return env


def _wrapper_args(p: dict, box: str, work: str, path: str) -> dict:
    return {"argv": p["command"], "cwd": f"{work}/{p['workdir']}", "env": _command_env(p, work, path),
            "timeout": p["command_s"], "grace": p["grace_s"], "box": box}


def _collect_args(p: dict, work: str) -> dict:
    return {"cwd": f"{work}/{p['workdir']}", "outputs": p["outputs"], "max_bytes": p["max_output_bytes"],
            "max_files": p["max_output_files"]}


# ---- modal ------------------------------------------------------------------------------------------------------
def _image(spec: dict):
    import modal
    img = modal.Image.from_registry(spec["base"], add_python=spec.get("python"))
    if spec.get("apt"):
        img = img.apt_install(*spec["apt"])
    if spec.get("torch_index"):
        img = img.pip_install("torch", index_url=spec["torch_index"])
    if spec.get("pip"):
        img = img.pip_install(*spec["pip"])
    return img.entrypoint([])


def _text(sb, *cmd: str, limit: int = TAIL) -> str:
    p = sb.exec(*cmd)
    out = p.stdout.read()
    p.wait()
    return out[-limit:]


def _bytes(sb, *cmd: str, limit: int) -> bytes:
    p = sb.exec(*cmd, text=False)
    out = bytearray()
    for chunk in p.stdout:
        if len(out) < limit:
            out += chunk[: limit - len(out)]
    p.wait()
    return bytes(out)


def run_modal(p: dict, job_dir: Path, live: Path) -> dict:
    import modal
    res: dict = {"gpu": []}
    image = _image(p["image"])
    app = modal.App(p["app"])
    n = int(p["gpus"])
    with recorded(app, RECORD):
        vols = {"/cache": modal.Volume.from_name(p["cache_volume"], create_if_missing=True)} \
            if p.get("cache_volume") else {}
        if p.get("store_volume"):  # recorded op calls' large tensors by content (arc-kstore), read-only
            vols["/kstore"] = modal.Volume.from_name(p["store_volume"], version=2).read_only()
        t0 = time.time()
        log(f"creating the sandbox: {p['gpu']}, lifetime {p['lifetime_s']} s")
        sb = modal.Sandbox.create("sleep", "infinity", app=app, image=image, gpu=p["gpu"], timeout=int(p["lifetime_s"]),
                                  block_network=True, cpu=4.0 * n, memory=32768 * n, volumes=vols,
                                  tags=p.get("tags") or None)
        try:
            (job_dir / "started").write_text(str(time.time()))
            # before any input or command is in the box: the GPUs and the interpreter, read by the driver itself
            res["gpu"] = _gpus(_text(sb, "nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.total",
                                     "--format=csv,noheader"))
            py = _text(sb, "sh", "-c", "command -v python3 || command -v python").strip().splitlines()[-1]
            _text(sb, "mkdir", "-p", "/job/work")
            up = sb.exec("tar", "-x", "-f", "-", "-C", "/job/work", text=False)
            with open(p["inputs_tar"], "rb") as fh:
                while chunk := fh.read(1 << 20):
                    up.stdin.write(chunk)
                    up.stdin.drain()
            up.stdin.write_eof()
            up.stdin.drain()
            if up.wait() != 0:
                raise RuntimeError(f"unpacking the inputs failed: {up.stderr.read()[-300:]}")
            path = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            w = sb.exec(py, "-I", "-c", WRAPPER, json.dumps(_wrapper_args(p, "/job", "/job/work", path)))
            t_cmd, last, cancelled_at = time.time(), 0.0, None
            while w.poll() is None:
                if cancelled_at is None and (job_dir / "cancel").exists():
                    _text(sb, "touch", "/job/cancel")
                    cancelled_at = time.time()
                if cancelled_at and time.time() - cancelled_at > p["grace_s"] + 20:
                    log("the wrapper did not end after the cancel: collecting anyway")
                    break
                if time.time() - last > LIVE_EVERY_S:
                    _live_modal(sb, p, live)
                    last = time.time()
                time.sleep(2)
            res.update(_outcome(w.poll(), time.time() - t_cmd, p, cancelled_at is not None))
            (job_dir / "stdout.txt").write_bytes(_bytes(sb, "tail", "-c", str(TAIL), "/job/stdout.txt", limit=TAIL))
            (job_dir / "stderr.txt").write_bytes(_bytes(sb, "tail", "-c", str(TAIL), "/job/stderr.txt", limit=TAIL))
            _live_modal(sb, p, live)
            if p["outputs"]:
                data = _bytes(sb, py, "-I", "-c", COLLECT, json.dumps(_collect_args(p, "/job/work")),
                              limit=int(p["max_output_bytes"]) + (16 << 20))
                (job_dir / "outputs.tar").write_bytes(data)
        finally:
            sb.terminate()
            res["box_seconds"] = round(time.time() - t0, 3)
    return res


def _live_modal(sb, p: dict, live: Path) -> None:
    try:
        _put(live / "stdout.txt", _bytes(sb, "tail", "-c", str(TAIL), "/job/stdout.txt", limit=TAIL))
        _put(live / "stderr.txt", _bytes(sb, "tail", "-c", str(TAIL), "/job/stderr.txt", limit=TAIL))
        if p.get("progress"):
            _put(live / "progress", _bytes(sb, "tail", "-c", str(TAIL), f"/job/work/{p['workdir']}/{p['progress']}",
                                           limit=TAIL))
    except Exception as e:  # noqa: BLE001 - the live view is best effort
        log(f"live view: {type(e).__name__}: {e}"[:200])


# ---- local (bubblewrap, no GPU) ----------------------------------------------------------------------------------
def run_local(p: dict, job_dir: Path, live: Path) -> dict:
    from arc import gpu_jobs, sandbox
    res: dict = {"gpu": []}
    box = job_dir / "box"
    gpu_jobs.keep_aside(box)
    (box / "work").mkdir(parents=True)
    with tarfile.open(p["inputs_tar"]) as tar:  # our own archive of the snapshot
        tar.extractall(box / "work", filter="data")
    work = str(box / "work")
    path = f"/usr/bin:/bin:{sandbox.toolchains()[0]}/bin"
    t0 = time.time()
    argv = sandbox.argv([], [box], box, [sandbox.PY, "-I", "-c", WRAPPER,
                                         json.dumps(_wrapper_args(p, str(box), work, path))], {})
    (job_dir / "started").write_text(str(time.time()))
    w = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={"PATH": "/usr/bin:/bin"}, start_new_session=True)
    last, cancelled_at = 0.0, None
    while w.poll() is None:
        if time.time() - t0 > p["lifetime_s"]:
            log("the box outlived its lifetime: stopped")
            os.killpg(w.pid, 9)
            break
        if cancelled_at is None and (job_dir / "cancel").exists():
            gpu_jobs.touch_nofollow(box / "cancel")
            cancelled_at = time.time()
        if time.time() - last > min(LIVE_EVERY_S, 2):
            _live_local(box, p, live)
            last = time.time()
        time.sleep(0.2)
    rc = w.wait()  # bwrap's status is the wrapper's: the box's own files are never the source
    res.update(_outcome(rc, time.time() - t0, p, cancelled_at is not None))
    for name in ("stdout.txt", "stderr.txt"):  # data from the box: read without following links
        (job_dir / name).write_bytes(gpu_jobs.tail_bytes(box / name, TAIL))
    _live_local(box, p, live)
    if p["outputs"]:
        c = sandbox.argv([box], [], box, [sandbox.PY, "-I", "-c", COLLECT, json.dumps(_collect_args(p, work))], {})
        with open(job_dir / "outputs.tar", "wb") as fh:
            q = subprocess.Popen(c, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 env={"PATH": "/usr/bin:/bin"})
            limit, n = int(p["max_output_bytes"]) + (16 << 20), 0
            while chunk := q.stdout.read(1 << 20):
                if n < limit:
                    fh.write(chunk[: limit - n])
                n += len(chunk)
            q.wait()
    res["box_seconds"] = round(time.time() - t0, 3)
    return res


def _live_local(box: Path, p: dict, live: Path) -> None:
    from arc import gpu_jobs
    _put(live / "stdout.txt", gpu_jobs.tail_bytes(box / "stdout.txt", TAIL))
    _put(live / "stderr.txt", gpu_jobs.tail_bytes(box / "stderr.txt", TAIL))
    if p.get("progress"):  # read on the host: no component of the path may be a link the job made
        _put(live / "progress", gpu_jobs.tail_bytes(box / "work" / p["workdir"] / p["progress"], TAIL, base=box))


def _outcome(rc: int | None, seconds: float, p: dict, cancelled: bool) -> dict:
    """The command's outcome from what the driver saw itself: the wrapper process's exit status (from the sandbox
    API or bwrap), how long it ran, and whether the driver cancelled it. Nothing the job can write decides it."""
    out = {"rc": rc, "command_seconds": round(seconds, 3),
           "why": "cancelled" if cancelled else "timeout" if seconds >= p["command_s"] else None}
    if rc is None:
        out["error"] = "the wrapper did not end in time; the box was stopped"
    return out


def _gpus(text: str) -> list[dict]:
    """nvidia-smi's CSV (name, driver, compute capability, memory), read before the job ran."""
    out = []
    for ln in (text or "").strip().splitlines()[:16]:
        parts = [x.strip()[:80] for x in ln.split(",")]
        if len(parts) == 4:
            out.append(dict(zip(("name", "driver", "cc", "memory"), parts)))
    return out


def stop_orphans(run: str) -> int:
    """Terminate the run's lane-job sandboxes still running (tagged arc_run=<run>): after an orchestrator restart, an
    attempt's box may outlive the driver that started it. Prints and returns how many were stopped."""
    import modal
    n = 0
    for sb in modal.Sandbox.list(tags={"arc_run": run}):
        if sb.poll() is None:
            sb.terminate()
            n += 1
            log(f"stopped orphaned sandbox {sb.object_id} ({sb.get_tags()})")
    print(json.dumps({"stopped": n}))
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stop-orphans", metavar="RUN", help="terminate the run's tagged lane-job sandboxes and exit")
    a = ap.parse_args()
    if a.stop_orphans:
        stop_orphans(a.stop_orphans)
        return 0
    if not (a.params and a.out):
        ap.error("--params and --out are required")
    global RECORD
    RECORD = record_of(a.out)
    _watch_parent()
    p = json.loads(a.params.read_text())
    job_dir, live = Path(p["job_dir"]), Path(p["live_dir"])
    live.mkdir(parents=True, exist_ok=True)
    try:
        res = (run_modal if p["backend"] == "modal" else run_local)(p, job_dir, live)
    except BaseException as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}"[:2000], "traceback": traceback.format_exc()[-3000:]}
    a.out.write_text(json.dumps(res, indent=1, default=str))
    log(f"done: rc {res.get('rc')}, {res.get('why') or res.get('error') or 'ok'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
