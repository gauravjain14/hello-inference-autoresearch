"""The command of every arc-spool GPU job. It runs in the orchestrator's container, in the job's working directory:

    python kar_job_entry.py run BUNDLE OUT     unpack kar's job bundle, run kar's supervisor on it, and pack the job
                                               folder into OUT
    python kar_job_entry.py info OUT           the GPU's name, arch and driver as JSON (kar's supervise.info, from a
                                               supervise.py staged next to this file)

`run` does what kar's Modal function does (kar/backends/modal_backend.py, run_job), with kar's own code from the
bundle: the supervisor enforces kar's per-phase and total limits and writes supervisor.json, and
kar.backends.remote.pack_result packs the job folder.

Before packing, every process the job started is stopped; kar's supervisor starts the worker in a session of its
own, so a process group does not reach it. Where the system allows it, the supervisor runs as init of a new PID
namespace (`unshare`; as root a PID namespace alone, otherwise inside a user namespace): when that init dies, the
kernel kills every process in the namespace at once, including any that keeps forking. Where it does not, this says so
on stderr and falls back to the process tree: this process is a child subreaper (Linux), so what the job leaves behind
is reparented here; the tree is frozen with SIGSTOP until nothing in it runs, then killed. On SIGTERM (the
orchestrator's time limit or a cancel) the job is stopped and its folder still packed, so a stopped job returns what
it wrote. OUT appears only once it is complete. Standard library only: it runs under the image's Python.
"""
import ctypes
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time

PR_SET_CHILD_SUBREAPER = 36
STOPPED = []          # the signal that stopped the job, if one did


def descendants(pid):
    """{pid: state} of the live processes under `pid` (from /proc; zombies are not live)."""
    children = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()   # the command name before ")" may hold anything
        except (OSError, IndexError):
            continue
        if fields[0] != "Z":
            children.setdefault(int(fields[1]), []).append((int(name), fields[0]))
    out, todo = {}, [pid]
    while todo:
        for child, state in children.get(todo.pop(), []):
            out[child] = state
            todo.append(child)
    return out


def signal_all(pids, sig):
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def kill_descendants():
    """SIGKILL every live process under this one; one that is already gone is skipped. Killing the PID namespace's
    `unshare` kills its init, and with it the namespace."""
    signal_all(descendants(os.getpid()), signal.SIGKILL)


def stop_all():
    """Until nothing runs under this process: freeze what runs (SIGSTOP; a stopped process cannot fork), and once a
    pass finds everything stopped, kill it all and reap what was reparented here."""
    while True:
        procs = descendants(os.getpid())
        if not procs:
            return
        running = [pid for pid, state in procs.items() if state not in ("T", "t")]
        signal_all(running, signal.SIGSTOP)
        if not running:
            signal_all(procs, signal.SIGKILL)
            while True:
                try:
                    if os.waitpid(-1, os.WNOHANG)[0] == 0:
                        break
                except ChildProcessError:
                    break
        time.sleep(0.01)


def pid_namespace():
    """The prefix that runs a command as init of a new PID namespace (killed with its `unshare`), or [] when this
    system allows none."""
    tool = shutil.which("unshare")
    for extra in ([], ["--user", "--map-root-user"]) if tool else ():
        prefix = [tool, *extra, "--pid", "--fork", "--kill-child"]
        if subprocess.run(prefix + [sys.executable, "-c", ""], capture_output=True).returncode == 0:
            return prefix
    print("kar_job_entry: no PID namespace here (unshare missing or not permitted); the job's processes are stopped "
          "by freezing its process tree, which a process forking faster than a pass can outrun", file=sys.stderr)
    return []


def become_subreaper(libc=None):
    """Make this process a child subreaper (Linux): what the job leaves behind is reparented here, not to init. On
    failure it says so on stderr and goes on: the PID namespace still contains the job, but without one the fallback
    could miss a process whose parent exits."""
    libc = libc or ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0:
        return True
    print(f"kar_job_entry: prctl(PR_SET_CHILD_SUBREAPER) failed ({os.strerror(ctypes.get_errno())}); a process "
          "whose parent exits is reparented outside this process", file=sys.stderr)
    return False


def on_sigterm(signum, frame):
    STOPPED.append(signum)
    kill_descendants()


def run(bundle, out):
    signal.signal(signal.SIGTERM, on_sigterm)
    become_subreaper()
    root = os.path.abspath("kar_job")
    os.makedirs(root)
    with tarfile.open(bundle, mode="r:gz") as tf:
        tf.extractall(root, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    spec_path = os.path.join(root, "spec.json")
    with open(spec_path) as f:
        spec = json.load(f)
    spec["root"] = root
    # the job's interpreter is this one (as in kar's Modal function: the image's `python3` may be another)
    spec["cmd"] = [sys.executable if c == "python3" else c for c in spec["cmd"]]
    with open(spec_path, "w") as f:
        json.dump(spec, f)
    rc = None
    if not STOPPED:
        sup = subprocess.Popen([*pid_namespace(), sys.executable,
                                os.path.join(root, "kar", "backends", "supervise.py"), spec_path])
        if STOPPED:                       # stopped while the supervisor was starting
            kill_descendants()
        rc = sup.wait()
    stop_all()                            # nothing the job started may write while its folder is packed
    if not os.path.isdir(os.path.join(root, "job")):
        return 1
    sys.path.insert(0, root)
    from kar.backends import remote
    with open(out + ".part", "wb") as f:
        f.write(remote.pack_result(root))
    os.replace(out + ".part", out)
    return 128 + STOPPED[0] if STOPPED else rc


def info(out):
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("kar_supervise", os.path.join(here, "supervise.py"))
    supervise = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervise)
    with open(out, "w") as f:
        json.dump(supervise.info(), f)
    return 0


def main(argv):
    if argv[:1] == ["run"] and len(argv) == 3:
        return run(argv[1], argv[2])
    if argv[:1] == ["info"] and len(argv) == 2:
        return info(argv[1])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
