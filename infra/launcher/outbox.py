"""Inside a job's container: what the job has so far, on the arc-results volume, so no process on the workstation is
needed for it to survive (infra/launcher/detached.py is the workstation's side).

On 2026-12-03 at 16:46 the workstation ran out of memory and every run driver was killed. The jobs were started with a
blocking call in an app that lives only as long as its driver, so every run in flight was lost with them. Jobs now run
in detached apps, and each writes to its own folder of the volume, calls/<function call id>/:

  started.json         at once: the function, the call, the time
  progress.json        every `every_s` seconds: the job's live result so far, without its files (watch())
  live.json            during a load, the latest snapshot of it (live()): the harness's progress and the engine's
                       counters (infra/launcher/live_load.py), committed as each is taken; live, not final
  files/<name>         the files the job has collected so far, each written once, then again at the end
  logs/<name>          the tail of each log the job named (mirror()), every `every_s` seconds
  result.summary.json  at the end, first: the result without its files (small: the points and the settings)
  result.json          then the files, then this: the result without its files, and `files_index`, their names
  error.json           when the function raised: the exception, after which it is raised as before
  work/<path>          every file of each folder the job named (mirror_dir()): the harness's whole output whatever its
                       size (aiperf's server_metrics_export.json is ~85 MB for an hour, over loadgen.collect's 60 MB:
                       on 2026-12-03 it was dropped and never came home), the engine's request and step records, logs
  work/manifest.json   at the end, before result.json: every work/ file's name, size and sha256, which the driver
                       checks after downloading (infra/launcher/detached.pull_work); a load is complete only when all match

Each step is committed, so a reader sees a whole step or none of it. The function still returns its result as before;
the volume is the copy that does not depend on anyone collecting the return value.

    @app.function(..., volumes={"/results": results})
    @outbox.durable(results, "/results")
    def agentx(...):
        meta = {...}
        outbox.watch(meta)            # what progress.json shows
        outbox.mirror(log_path)       # a log whose tail is kept
        outbox.mirror_dir(out_dir)    # a folder copied whole, with a manifest

Nothing here may cost the job its result: a write or commit that fails is printed and the job goes on.
"""
from __future__ import annotations

import functools
import json
import os
import threading
import time
import traceback
from pathlib import Path

EVERY_S = 180  # a few minutes: a commit is cheap next to an hour of load, and a lost driver loses at most this much view
LOG_TAIL = 2_000_000
CURRENT: "Outbox | None" = None  # the call this container is running (these functions take one input at a time)


def _say(msg: str) -> None:
    print(f"[outbox {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _plain(res) -> dict:
    """The result without its files, as JSON can hold it."""
    if not isinstance(res, dict):
        return {"value": res}
    return {k: v for k, v in res.items() if k != "files"}


def _bytes(b) -> bytes:
    return b if isinstance(b, (bytes, bytearray)) else str(b).encode()


class Outbox:
    def __init__(self, volume, mount: str, function: str, call_id: str | None, every_s: float = EVERY_S):
        self.volume, self.function, self.call_id, self.every_s = volume, function, call_id, every_s
        self.dir = Path(mount) / "calls" / (call_id or f"local-{os.getpid()}-{int(time.time())}")
        self.live: dict | None = None
        self.logs: list[str] = []
        self.dirs: list[tuple[str, tuple[str, ...]]] = []  # (folder, excluded top-level names)
        self.copied: dict[str, tuple[int, int]] = {}  # work/ path -> (size, mtime_ns) when last copied
        self.written: set[str] = set()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.t0 = time.time()

    # ---- writing ----------------------------------------------------------------------------------------------------
    def _json(self, name: str, obj) -> None:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_text(json.dumps(obj, indent=1, default=str))
        tmp.replace(p)

    def _files(self, files: dict, only_new: bool) -> None:
        for rel, b in list(files.items()):
            if only_new and rel in self.written:
                continue
            p = self.dir / "files" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_bytes(b))
            self.written.add(rel)

    def _walk(self):
        """(work/ relative path, source path) of every regular file in the mirrored folders."""
        for root, exclude in list(self.dirs):
            base = Path(root)
            if not base.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                rel_dir = Path(dirpath).relative_to(base)
                if rel_dir == Path("."):
                    dirnames[:] = [d for d in dirnames if d not in exclude]
                for name in filenames:
                    src = Path(dirpath) / name
                    if src.is_symlink() or not src.is_file() or (rel_dir == Path(".") and name in exclude):
                        continue
                    yield str(rel_dir / name), src

    def _sync(self) -> None:
        """Copy every mirrored file that is new or changed since its last copy (size or mtime), streaming."""
        import shutil
        for rel, src in self._walk():
            try:
                st = src.stat()
            except OSError:
                continue
            key = (st.st_size, st.st_mtime_ns)
            if self.copied.get(rel) == key:
                continue
            dst = self.dir / "work" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            self.copied[rel] = key

    def _manifest(self) -> dict:
        """Every work/ file as copied: name, size, sha256 (read back from the volume's copy, so it is what arrived)."""
        import hashlib
        entries = []
        work = self.dir / "work"
        for rel in sorted(self.copied):
            p = work / rel
            h, n = hashlib.sha256(), 0
            with open(p, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
                    n += len(chunk)
            entries.append({"name": rel, "size": n, "sha256": h.hexdigest()})
        doc = {"files": entries, "bytes": sum(e["size"] for e in entries), "t": time.time()}
        self._json("work/manifest.json", doc)
        return doc

    def _commit(self, what: str) -> None:
        try:
            self.volume.commit()
        except Exception as e:  # noqa: BLE001 - the next commit carries it
            _say(f"commit after {what} failed: {type(e).__name__}: {e}"[:400])

    def _step(self, what: str, do) -> None:
        with self.lock:
            try:
                do()
            except Exception as e:  # noqa: BLE001 - never the job's result
                _say(f"{what} not written: {type(e).__name__}: {e}"[:400])
            self._commit(what)

    # ---- the steps --------------------------------------------------------------------------------------------------
    def start(self) -> None:
        self._step("started.json", lambda: self._json("started.json", {
            "function": self.function, "call_id": self.call_id, "t": time.time(),
            "app": os.environ.get("MODAL_APP_ID"), "task": os.environ.get("MODAL_TASK_ID")}))
        _say(f"{self.function}: outputs in the volume at {self.dir} every {self.every_s:.0f} s")
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while not self.stop.wait(self.every_s):
            self.progress()

    def progress(self) -> None:
        def do():
            live = self.live
            if live is not None:
                snap = dict(live)  # the job adds to it meanwhile: a copy of the top level, then its parts
                self._json("progress.json", {**_plain(snap), "progress_t": time.time(),
                                             "elapsed_s": round(time.time() - self.t0)})
                self._files(dict(snap.get("files") or {}), only_new=True)
            self._sync()
            for path in list(self.logs):
                if os.path.exists(path):
                    with open(path, "rb") as fh:
                        fh.seek(max(0, os.path.getsize(path) - LOG_TAIL))
                        data = fh.read()
                    p = self.dir / "logs" / os.path.basename(path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
        self._step("progress", do)

    def finish(self, res) -> None:
        """result.summary.json first (a full disk or a lost container after it keeps the numbers), then the files, then
        result.json, which says the folder is whole."""
        self._halt()
        self.progress()  # the logs' last lines
        plain = _plain(res)
        self._step("result.summary.json", lambda: self._json("result.summary.json", plain))
        files = (res.get("files") or {}) if isinstance(res, dict) else {}
        self._step("files", lambda: self._files(files, only_new=False))
        work: dict = {}
        if self.dirs:
            def whole():
                self._sync()
                work.update(self._manifest())
            self._step("work", whole)
        self._step("result.json", lambda: self._json("result.json", {
            **plain, "files_index": sorted(files),
            **({"work_manifest": "work/manifest.json", "work_files": len(work.get("files") or []),
                "work_bytes": work.get("bytes")} if self.dirs else {})}))
        _say(f"{self.function}: result in the volume ({len(files)} files"
             + (f", {len(work.get('files') or [])} work files, {work.get('bytes') or 0:,} bytes)" if self.dirs else ")"))

    def failed(self, e: BaseException) -> None:
        self._halt()
        self.progress()
        self._step("error.json", lambda: self._json("error.json", {
            "error": f"{type(e).__name__}: {e}"[:4000], "traceback": traceback.format_exc()[-4000:]}))

    def _halt(self) -> None:
        self.stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=self.every_s + 60)


# ---- what a job's function calls ------------------------------------------------------------------------------------
def watch(live: dict) -> None:
    """The job's result as it grows (its points, its files): progress.json and files/ show it every few minutes."""
    if CURRENT is not None:
        CURRENT.live = live


def live(doc: dict) -> None:
    """A load's latest snapshot (infra/launcher/live_load.Sampler's publish): live.json, committed at once rather than
    with the next progress step, so the workstation sees it within minutes of its taking."""
    box = CURRENT
    if box is not None:
        box._step("live.json", lambda: box._json("live.json", doc))


def mirror(path: str) -> None:
    """A log whose last LOG_TAIL bytes are kept under logs/ every few minutes and at the end."""
    if CURRENT is not None and path not in CURRENT.logs:
        CURRENT.logs.append(str(path))


def mirror_dir(path: str, exclude: tuple[str, ...] = ()) -> None:
    """A folder copied whole to work/ (new and changed files every few minutes, all of it at the end, with a manifest).
    exclude: top-level names left out (the job's own inputs)."""
    if CURRENT is not None and all(str(path) != d for d, _ in CURRENT.dirs):
        CURRENT.dirs.append((str(path), tuple(exclude)))


def durable(volume, mount: str, every_s: float = EVERY_S):
    """A Modal function's body, with its outputs kept on `volume` (mounted at `mount`) as above. Apply it under
    @app.function, which then registers the wrapped body; the call's id names the folder."""
    def wrap(fn):
        @functools.wraps(fn)
        def run(*args, **kwargs):
            global CURRENT
            try:
                import modal
                call_id = modal.current_function_call_id()
            except Exception:  # noqa: BLE001 - outside a container (a local call, a test)
                call_id = None
            box = CURRENT = Outbox(volume, mount, fn.__name__, call_id, every_s)
            try:
                box.start()
                try:
                    res = fn(*args, **kwargs)
                except BaseException as e:
                    box.failed(e)
                    raise
                box.finish(res)
                return res
            finally:
                box._halt()
                CURRENT = None
        return run
    return wrap
