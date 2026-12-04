"""Puts the arc-spool backend into kar's backend factory, in this process only.

kar is another team's code and stays read-only (it is mounted read-only in the lane's sandbox), so the backend lives
here and is installed at runtime: install() wraps kar.backends.make and kar.backends.parse_spec. kar reaches both
through the module (`backends.make(...)`, `backends.parse_spec(...)`) in the runner, the run session, the CLI, the
config and the task validator, so after install() every one of them accepts

    --backend arc-spool:GPU[:MAX_BOXES] [--backend-opt key=value ...]    and run.json {"backend": {"kind": "arc-spool"}}

Every other backend spec and config goes to kar's own functions unchanged, unless install() is told to allow only
arc-spool (the launcher's product mode). install() first checks that kar's backend interface is the shape this plugin
wraps and calls, and refuses a kar where it is not. Options are listed in backend.py.
"""
from __future__ import annotations

import os
import sys

KIND = "arc-spool"
INT_OPTS = ("max_boxes", "timeout_s", "overhead_s")
FLOAT_OPTS = ("max_usd", "wait_s", "poll_s")
TEXT_OPTS = ("run", "agent", "home", "image", "profile_image", "python", "verify_key")
FLAG_OPTS = ("cache", "store")

_kar_make = None
_kar_parse_spec = None
_only = None          # the one backend kind make() allows, or None for all


def kar_repo() -> str:
    """kar's checkout: $KAR_REPO, else the one the lanes use (arc.agents.KAR_REPO)."""
    if os.environ.get("KAR_REPO"):
        return os.environ["KAR_REPO"]
    from arc.agents import KAR_REPO
    return str(KAR_REPO)


def require_read_only_kar() -> None:
    """kar's driver runs kar's own code, so in product mode its checkout must be on a read-only mount (as the driver's
    sandbox mounts it): then nothing in that sandbox can change the code that judges candidates."""
    repo = kar_repo()
    if not os.statvfs(repo).f_flag & os.ST_RDONLY:
        raise RuntimeError(f"kar's checkout {repo} is not on a read-only mount, so a process here could change kar")


def import_kar():
    """kar.backends, from kar's checkout. The checkout goes first on sys.path: this repository's own kar/ folder (task
    data, no __init__.py) would otherwise be imported as a namespace package named kar. kar's checkout is read-only
    to us, so this process stops writing bytecode caches (kar imports a task's modules from the task folder too)."""
    sys.dont_write_bytecode = True
    if "kar.backends" not in sys.modules:
        sys.path.insert(0, kar_repo())
    import kar.backends
    return kar.backends


def parse_spec(text, opts=()):
    """'arc-spool:H200' or 'arc-spool:H200:2' plus key=value options -> config; anything else is kar's."""
    parts = (text or "").split(":")
    if parts[0] != KIND:
        return _kar_parse_spec(text, opts)
    if len(parts) < 2 or not parts[1] or len(parts) > 3:
        raise ValueError("arc-spool backend: arc-spool:GPU[:MAX_BOXES]")
    cfg = {"kind": KIND, "gpu": parts[1]}
    if len(parts) == 3 and parts[2]:
        cfg["max_boxes"] = int(parts[2])
    for kv in opts:
        k, sep, v = kv.partition("=")
        if not sep:
            raise ValueError(f"--backend-opt {kv!r}: key=value")
        if k in INT_OPTS:
            cfg[k] = int(v)
        elif k in FLOAT_OPTS:
            cfg[k] = float(v)
        elif k in TEXT_OPTS:
            cfg[k] = v
        elif k in FLAG_OPTS:
            if v not in ("0", "1", "true", "false"):
                raise ValueError(f"--backend-opt {k}={v!r}: 1 or 0")
            cfg[k] = v in ("1", "true")
        elif k.startswith("env."):
            cfg.setdefault("env", {})[k[4:]] = v
        else:
            raise ValueError(f"--backend-opt {k!r}: arc-spool takes "
                             f"{', '.join(INT_OPTS + FLOAT_OPTS + TEXT_OPTS + FLAG_OPTS)} and env.NAME")
    return cfg


def make(cfg=None, gpu=0):
    kind = (cfg or {}).get("kind", "local")          # kar's own default when no backend is configured
    if kind == KIND:
        from arc.kar_spool.backend import SpoolBackend
        return SpoolBackend(cfg)
    if _only and kind != _only:
        raise ValueError(f"backend {kind!r} refused: this driver runs GPU jobs only through {_only} (the {kind} "
                         "backend would run them in this process's reach or need credentials)")
    return _kar_make(cfg, gpu)


def check_kar(backends, remote, gate) -> None:
    """Refuse a kar whose backend interface is not the shape this plugin wraps (make, parse_spec) and calls (the
    remote bundle functions, the slot gate)."""
    import inspect
    problems = []
    for fn, params in ((backends.make, ["cfg", "gpu"]), (backends.parse_spec, ["text", "opts"])):
        if list(inspect.signature(fn).parameters) != params:
            problems.append(f"{fn.__name__}({', '.join(params)})")
    problems += [f"remote.{n}" for n in ("pack", "pack_result", "result", "BackendError", "HARNESS")
                 if not hasattr(remote, n)]
    problems += ["gate.any_slot"] if not hasattr(gate, "any_slot") else []
    if problems:
        raise RuntimeError(f"kar's backend interface changed ({', '.join(problems)}): arc-spool needs a review for "
                           "this kar")


def install(only: str | None = None):
    """Wrap kar's factory (once per process). only: the one backend kind make() then allows."""
    global _kar_make, _kar_parse_spec, _only
    backends = import_kar()
    _only = only or _only
    if backends.make is make:
        return
    from kar.backends import gate, remote
    check_kar(backends, remote, gate)
    _kar_make, _kar_parse_spec = backends.make, backends.parse_spec
    backends.make, backends.parse_spec = make, parse_spec
