"""Keep author code out of kar's driver (docs/launcher.md, "Nested views").

kar's driver sandbox can write kar's scoring state and may create user namespaces, so no task or candidate code may
run in the driver process: a task's own Python, a candidate's module or its judge live only in the agents' and the
GPU jobs' sandboxes. This launcher runs a script (lane K's arc/kar_spool/launch.py) with two guards installed first:

    python -I arc/kar_guard.py --forbid DIR [--forbid DIR]... -- SCRIPT [ARGS...]

  imports   a module whose source resolves inside a forbidden folder raises ImportError
  compile   compiling source whose file name resolves inside one raises PermissionError (exec of a read file)

The forbidden folders are the kar run (task snapshot, candidates, lanes, ws) and any author checkout. The guards
stop the driver from running author code by accident or by design of a dependency; they are not a sandbox (the
driver's own code is trusted, the sandbox around it is the boundary).
"""
from __future__ import annotations

import importlib.abc
import os
import runpy
import sys


class AuthorCodeRefused(ImportError):
    pass


def _inside(path: str | None, roots: tuple[str, ...]) -> bool:
    """Whether a file name names a file inside a forbidden folder. Pseudo names (`<string>`, `<frozen ...>`) and a
    module spec's "built-in" or "frozen" origins name no file, so they are never inside; resolving them would read
    them against the working directory, which may be a forbidden folder (kar's driver starts in its run folder).
    Relative names do name files, so they resolve against the working directory."""
    if not path or path.startswith("<") or path in ("built-in", "frozen"):
        return False
    p = os.path.realpath(path)
    return any(p == r.rstrip(os.sep) or p.startswith(r) for r in roots)


class Guard(importlib.abc.MetaPathFinder):
    def __init__(self, roots: list[str]):
        self.roots = tuple(os.path.realpath(r).rstrip(os.sep) + os.sep for r in roots)

    def find_spec(self, name, path=None, target=None):
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is None:
                continue
            for loc in [spec.origin if spec.has_location else None, *(spec.submodule_search_locations or [])]:
                if _inside(loc, self.roots):
                    raise AuthorCodeRefused(f"kar_guard: {name} ({loc}) is author code; it runs only in an agent's or a "
                                            f"GPU job's sandbox, never in kar's driver")
            return spec
        return None


def install(roots: list[str]) -> Guard:
    g = Guard(roots)
    sys.meta_path.insert(0, g)
    rt = g.roots

    def hook(event: str, args: tuple) -> None:
        if event == "compile" and len(args) > 1 and isinstance(args[1], str) and _inside(args[1], rt):
            raise PermissionError(f"kar_guard: compiling {args[1]} (author code) in kar's driver is refused")
    sys.addaudithook(hook)
    return g


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: kar_guard.py --forbid DIR [--forbid DIR]... -- SCRIPT [ARGS...]")
    i = argv.index("--")
    opts, rest = argv[:i], argv[i + 1:]
    roots = [opts[j + 1] for j in range(0, len(opts) - 1) if opts[j] == "--forbid"]
    if not roots or not rest:
        raise SystemExit("kar_guard: at least one --forbid folder and a script are required")
    install(roots)
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")


if __name__ == "__main__":
    main()
