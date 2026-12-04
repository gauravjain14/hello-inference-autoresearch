"""A stand-in for arc/sandbox_nest.py, for trees that do not have it yet: the same command lines and the same mounts,
without the seccomp filter.

    python -I kar_spool_nest_fake.py --kar-agent RUN LANE --home HOME [--ro P]... -- CMD...
        the current root read-only; a fresh /dev, /proc and /tmp; RUN hidden; RUN/ws read-only; the lane folder, the
        lane's inbox and the HOME writable; HOME/.claude/settings.json read-only if present; the --ro paths read-only
    python -I kar_spool_nest_fake.py [--ro P]... [--hide P]... [--chdir D] -- CMD...
        the current root read-only; a fresh /dev, /proc and /tmp; the --ro paths read-only; the --hide paths hidden
"""
import os
import shutil
import sys


def _all(opts, flag):
    return [os.path.realpath(opts[i + 1]) for i, o in enumerate(opts) if o == flag]


def main(argv):
    cut = argv.index("--")
    opts, cmd = argv[:cut], argv[cut + 1:]
    hide, ro, rw, protect = _all(opts, "--hide"), _all(opts, "--ro"), [], []
    chdir = _all(opts, "--chdir")[0] if "--chdir" in opts else os.getcwd()
    if "--kar-agent" in opts:
        k = opts.index("--kar-agent")
        run, lane = os.path.realpath(opts[k + 1]), opts[k + 2]
        home = os.path.realpath(opts[opts.index("--home") + 1])
        ws = os.path.join(run, "ws")
        rw = [os.path.join(ws, "lanes", lane), os.path.join(ws, "queue", "in", lane), home]
        for p in rw:
            os.makedirs(p, exist_ok=True)
        hide.append(run)
        ro.append(ws)
        protect = [p for p in [os.path.join(home, ".claude", "settings.json")] if os.path.exists(p)]
        chdir = ws
    ops = [(len(p), 0, "hide", p) for p in hide] + [(len(p), 1, "ro", p) for p in ro]
    ops += [(len(p), 2, "rw", p) for p in rw] + [(len(p), 3, "ro", p) for p in protect]
    argv = [shutil.which("bwrap") or "/usr/bin/bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session"]
    for _, _, op, p in sorted(ops):
        argv += ["--tmpfs", p] if op == "hide" else ["--bind", p, p] if op == "rw" else ["--ro-bind", p, p]
    for p in hide:
        argv += ["--remount-ro", p]
    argv += ["--chdir", chdir, *cmd]
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main(sys.argv[1:])
