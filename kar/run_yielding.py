"""Drive one kar run on lane K's GPU, yielding it to lane A's gates (kar/gate_wait.py rule) and resuming after.

    python kar/run_yielding.py RUN_DIR LABEL -- CMD...     (CMD drives the run, e.g. kar/bin/karl run RUN --agent claude)

Loop: wait until starting would not keep a waiting gate from fitting; start CMD under the 1-GPU lease through
kar/bin/drive_once (one driver per run folder); while it runs, if a waiting gate would fit without our GPU, `kar stop`
the run (resumable), wait for the driver to exit, and go back to waiting. Ends when the driver exits on its own.
After the first start, CMD is replaced by `karl run RUN --agent claude` (the run folder exists by then).
"""
import importlib
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate_wait  # noqa: E402

PY = os.environ.get("ARC_PYTHON") or sys.executable
KARL = os.path.join(HERE, "bin", "karl")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def driving(run):
    return subprocess.run(["pgrep", "-f", f"kar run {run}( |$)"], capture_output=True).returncode == 0


def main():
    run, label = sys.argv[1], sys.argv[2]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    first = True
    while True:
        importlib.reload(gate_wait)                     # the yield rule can change while a run is in flight
        proc = None
        if driving(run):                                # adopt a driver that is already running (never start a second)
            log("adopting the running driver of", run)
        else:
            gate_wait.wait_to_start()
            if not first and os.path.exists(os.path.join(run, "run.json")):
                cmd = [KARL, "run", run, "--agent", "claude"]
            log("starting", " ".join(cmd))
            proc = subprocess.Popen([os.path.join(HERE, "bin", "drive_once"), run, PY, os.path.join(HERE, "lease.py"),
                                     label, "--", *cmd])
        first = False
        yielded = False
        while (proc.poll() is None) if proc is not None else driving(run):
            time.sleep(15)
            importlib.reload(gate_wait)
            if driving(run) and gate_wait.must_yield(1):
                log("a higher-priority want needs our GPU:", [w["label"] for w in gate_wait.must_yield(1)], "kar stop", run)
                subprocess.run([KARL, "stop", run])
                yielded = True
                if proc is not None:
                    proc.wait()
                while driving(run):
                    time.sleep(5)
                break
        if not yielded:
            rc = proc.returncode if proc is not None else 0
            if rc == 3:                                  # drive_once refused: another process holds this run's lock
                log("another process holds the driver lock of", run, "- waiting to adopt or start")
                time.sleep(30)
                continue
            log("driver exited on its own, rc", rc)
            return rc
        log("yielded; waiting until starting no longer blocks a higher-priority want")


if __name__ == "__main__":
    sys.exit(main())
