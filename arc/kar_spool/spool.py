"""The lane side of the GPU-job spool (docs/gpu_jobs.md): the request's rules, the request line, and the
orchestrator's answer.

Everything is a file under the ARC home:
    runs/<run>/spool/<agent>/requests.jsonl        requests, one JSON line each; a line's number is its seq
    runs/<run>/spool/<agent>/inputs/<name>/        a job's inputs (`inputs_from: "spool"`)
    runs/<run>/results/<agent>/<request>/          outputs/, stdout.txt, stderr.txt, live/, result.json
                                                   (written only by the orchestrator; read-only in the sandbox)
    runs/<run>/ledger/jobs.jsonl                   job_verdict and gpu_info records, signed
    runs/<run>/ledger/spool.jsonl                  spool_refused records
    runs/<run>/keys/job_verdict.pub                the orchestrator's Ed25519 public key (folder read-only)

The request id of line `seq` is `j-<agent>-<seq>`. The lines are the ones `lane_tools job` and `lane_tools cancel`
write. The orchestrator checks every request again; the checks here only make a bad request fail before it costs a
round trip.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import time
from pathlib import Path

from arc.ledger import _canon as canonical  # the ledger's canonical JSON: signatures and request hashes use it

# The request's rules, as docs/gpu_jobs.md states them.
NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
ENV_CREDENTIAL_WORDS = ("KEY", "TOKEN", "SECRET", "PASSW", "AUTH", "CRED", "COOKIE")
ENV_RUNTIME_PREFIXES = ("LD_", "PYTHON", "MODAL_", "NVIDIA_")
ENV_RUNTIME_NAMES = ("CUDA_VISIBLE_DEVICES", "PATH", "HOME", "TMPDIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
                     "TORCHINDUCTOR_CACHE_DIR")
MAX_INPUTS, MAX_INPUT_BYTES, MAX_INPUT_FILES = 32, 256 * 2**20, 5000
MAX_ARGV, MAX_ARG_CHARS = 64, 4096
MAX_OUTPUT_GLOBS = 32
MIN_SECONDS, MAX_SECONDS = 10, 3600
MAX_ENV, MAX_ENV_VALUE_BYTES = 20, 1024
BOX_OVERHEAD_S = 150   # the box lives max_seconds + 150 s (start-up, the SIGTERM grace, collection); max_usd covers it


class RequestError(ValueError):
    """The request breaks one of the spool's rules; nothing was sent."""


def _relative(path) -> bool:
    return (isinstance(path, str) and bool(path) and not os.path.isabs(path)
            and not {".", ".."} & set(path.split("/")))


def _input_files(root: Path, rel: str) -> list[Path]:
    """The regular files of input `rel`; RequestError on a link (anywhere on the way) or a special file."""
    p = root
    for part in rel.split("/"):
        p = p / part
        if p.is_symlink():
            raise RequestError(f"input {rel!r}: {p} is a link")
    if not p.exists():
        raise RequestError(f"input {rel!r} does not exist under {root}")
    found = [p] if not p.is_dir() else []
    for dp, dirs, files in os.walk(p):
        for name in dirs + files:
            if (Path(dp) / name).is_symlink():
                raise RequestError(f"input {rel!r}: {Path(dp) / name} is a link")
        found += [Path(dp) / f for f in files]
    for f in found:
        if not stat.S_ISREG(f.lstat().st_mode):
            raise RequestError(f"input {rel!r}: {f} is not a regular file")
    return found


def validate(args: dict, inputs_root: Path) -> None:
    """Raise RequestError naming the first rule `args` breaks. Inputs are read under `inputs_root`."""
    def need(ok: bool, why: str) -> None:
        if not ok:
            raise RequestError(why)

    need(isinstance(args.get("name"), str) and NAME.fullmatch(args["name"]) is not None,
         f"name {args.get('name')!r}: [A-Za-z0-9._-]{{1,64}}")
    need(isinstance(args.get("image"), str) and bool(args["image"]), "image: a name in the operator's image catalog")

    inputs = args.get("inputs")
    need(isinstance(inputs, list) and 1 <= len(inputs) <= MAX_INPUTS, f"inputs: 1 to {MAX_INPUTS} paths")
    files = []
    for rel in inputs:
        need(_relative(rel), f"input {rel!r}: a relative path without '.' or '..'")
        files += _input_files(inputs_root, rel)
    need(len(files) <= MAX_INPUT_FILES, f"inputs hold {len(files)} files; the limit is {MAX_INPUT_FILES}")
    total = sum(f.stat().st_size for f in files)
    need(total <= MAX_INPUT_BYTES, f"inputs hold {total} bytes; the limit is {MAX_INPUT_BYTES}")
    workdir = args.get("workdir")
    need(_relative(workdir) and any(Path(workdir) == Path(i) or Path(i) in Path(workdir).parents for i in inputs),
         f"workdir {workdir!r}: one of the inputs or a folder inside one")

    cmd = args.get("command")
    need(isinstance(cmd, list) and 1 <= len(cmd) <= MAX_ARGV, f"command: 1 to {MAX_ARGV} strings")
    need(all(isinstance(c, str) and len(c) <= MAX_ARG_CHARS for c in cmd),
         f"command: every argument a string of at most {MAX_ARG_CHARS} characters")
    need(bool(cmd[0]) and "=" not in cmd[0] and not cmd[0].startswith("-"),
         f"command[0] {cmd[0]!r}: a program, without '=' or a leading '-'")
    outputs = args.get("outputs")
    need(isinstance(outputs, list) and len(outputs) <= MAX_OUTPUT_GLOBS
         and all(isinstance(o, str) and o and not os.path.isabs(o) and ".." not in o.split("/") for o in outputs),
         f"outputs: at most {MAX_OUTPUT_GLOBS} relative globs without '..'")
    need(args.get("progress") is None or _relative(args["progress"]), "progress: a relative path")

    gpu = args.get("gpu")
    need(isinstance(gpu, dict) and isinstance(gpu.get("type"), str) and isinstance(gpu.get("count"), int)
         and gpu["count"] >= 1, "gpu: {type, count >= 1}")
    secs = args.get("max_seconds")
    need(isinstance(secs, int) and MIN_SECONDS <= secs <= MAX_SECONDS,
         f"max_seconds {secs!r}: between {MIN_SECONDS} and {MAX_SECONDS}")
    usd = args.get("max_usd")
    need(isinstance(usd, (int, float)) and usd > 0, f"max_usd {usd!r}: above 0")
    need(isinstance(args.get("cache", False), bool), "cache: true or false")
    need(isinstance(args.get("store", False), bool), "store: true or false")

    env = args.get("env", {})
    need(isinstance(env, dict) and len(env) <= MAX_ENV, f"env: at most {MAX_ENV} names")
    for k, v in env.items():
        need(isinstance(k, str) and ENV_NAME.fullmatch(k) is not None, f"env name {k!r}: [A-Z][A-Z0-9_]{{0,63}}")
        need(not any(w in k for w in ENV_CREDENTIAL_WORDS), f"env {k}: looks like a credential")
        need(not k.startswith(ENV_RUNTIME_PREFIXES) and k not in ENV_RUNTIME_NAMES, f"env {k}: steers the runtime")
        need(isinstance(v, str) and len(v.encode()) <= MAX_ENV_VALUE_BYTES,
             f"env {k}: a string of at most {MAX_ENV_VALUE_BYTES} bytes")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def request_sha256(args: dict) -> str:
    return sha256(canonical(args).encode())


def tree_sha256(files: dict[str, str]) -> str:
    """One hash for a set of files: sha256 over the lines `relpath NUL sha256(file) LF`, sorted by path. `files` maps
    each file's path (relative to the inputs root, with '/') to its sha256."""
    return sha256("".join(f"{p}\0{files[p]}\n" for p in sorted(files)).encode())


def tree_sha256_of(root: Path, inputs: list[str]) -> str:
    """tree_sha256 of every file under the listed inputs, read from disk (the orchestrator's side of the hash)."""
    return tree_sha256({f.relative_to(root).as_posix(): sha256(f.read_bytes())
                        for rel in inputs for f in _input_files(root, rel)})


class Spool:
    """One agent's spool in one run."""

    def __init__(self, home: Path, run: str, agent: str):
        self.home, self.run, self.agent = Path(home), run, agent
        self.dir = self.home / "runs" / run / "spool" / agent
        self.inputs = self.dir / "inputs"
        self.ledger = self.home / "runs" / run / "ledger"
        self.key = self.home / "runs" / run / "keys" / "job_verdict.pub"

    def _append(self, cmd: str, args: dict) -> int:
        """Append one request line; returns its seq (its line number, from 1), as lane_tools.spool does."""
        path = self.dir / "requests.jsonl"
        with open(path, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            fh.seek(0)
            seq = sum(1 for ln in fh.read().splitlines() if ln.strip()) + 1
            fh.write(json.dumps({"seq": seq, "cmd": cmd, "args": args, "t": time.time()}) + "\n")
        return seq

    def submit(self, args: dict) -> str:
        """Send a job request; returns its request id."""
        return f"j-{self.agent}-{self._append('job', args)}"

    def cancel(self, request: str) -> None:
        """Ask the orchestrator to stop a job: a queued one never runs, a running one gets SIGTERM."""
        self._append("cancel", {"request": request})

    def records(self, stream: str) -> list[dict]:
        path = self.ledger / f"{stream}.jsonl"
        try:
            text = path.read_text(errors="replace")
        except FileNotFoundError:
            return []
        out = []
        for ln in text.split("\n")[:-1]:      # the last part is "" or a line still being written
            try:
                out.append(json.loads(ln)["rec"])
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def answer(self, request: str) -> tuple[str, dict] | None:
        """("verdict", record) once the orchestrator judged the request, ("refused", record) if it refused to read
        it, ("started", the latest job_started record) while its box runs, or None while it waits to start."""
        started = None
        for r in reversed(self.records("jobs")):
            if r.get("request") != request:
                continue
            if r.get("kind") == "job_verdict":
                return "verdict", r
            if r.get("kind") == "job_started" and started is None:
                started = r
        for r in reversed(self.records("spool")):
            if r.get("kind") == "spool_refused" and r.get("request") == request:
                return "refused", r
        return ("started", started) if started else None

    def results(self, request: str) -> Path:
        return self.home / "runs" / self.run / "results" / self.agent / request
