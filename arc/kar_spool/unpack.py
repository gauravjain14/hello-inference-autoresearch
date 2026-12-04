"""Unpacking a returned job folder into kar's job folder without trusting the archive or the folder.

The archive passed the verdict's checks, but its contents come from the job, and the job runs candidate code. kar's own
remote.unpack writes through links already in the job folder and has no size limit. Here every entry is checked
before anything is written:
  - regular files and folders only (no links, devices or FIFOs);
  - relative names without '..';
  - at most MAX_FILES entries and MAX_BYTES unpacked.
The job folder must be empty. Each file is then created new (O_EXCL), and every folder on its way is opened without
following links, so nothing is written outside the job folder or through a link planted in it.
"""
from __future__ import annotations

import io
import os
import tarfile

MAX_BYTES = 4 << 30      # unpacked; a job folder with profiler reports and exports is well under 1 GB
MAX_FILES = 20000
CHUNK = 1 << 20


class UnpackError(Exception):
    pass


def _name(raw: str) -> str | None:
    """The entry's path inside the job folder, or None for the folder itself."""
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if raw.startswith("/") or ".." in parts:
        raise UnpackError(f"{raw!r}: a name outside the job folder")
    return "/".join(parts) or None


def _open_dir(root_fd: int, parts: list[str]) -> int:
    """A descriptor of root/parts..., creating missing folders and never following a link."""
    fd = os.dup(root_fd)
    for part in parts:
        try:
            os.mkdir(part, 0o755, dir_fd=fd)
        except FileExistsError:
            pass
        try:
            nfd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except OSError as e:
            os.close(fd)
            raise UnpackError(f"{part}: not a folder of this job ({e.strerror})") from None
        os.close(fd)
        fd = nfd
    return fd


def unpack(blob: bytes, job_dir: str, max_bytes: int = MAX_BYTES, max_files: int = MAX_FILES) -> None:
    """Unpack the gzipped tar `blob` into the empty folder `job_dir`; UnpackError when anything fails a check."""
    os.makedirs(job_dir, exist_ok=True)
    root = os.open(job_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.listdir(root):
            raise UnpackError(f"{job_dir} is not empty: something else wrote to the job folder")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
            entries, total = [], 0
            for m in tf:
                name = _name(m.name)
                if name is None:
                    continue
                if not (m.isfile() or m.isdir()):
                    raise UnpackError(f"{m.name!r}: not a regular file or a folder")
                total += m.size if m.isfile() else 0
                entries.append((m, name))
                if len(entries) > max_files or total > max_bytes:
                    raise UnpackError(f"the job folder holds more than {max_files} entries or {max_bytes} bytes")
            for m, name in entries:
                parts = name.split("/")
                if m.isdir():
                    os.close(_open_dir(root, parts))
                    continue
                d = _open_dir(root, parts[:-1])
                try:
                    out = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=d)
                except OSError as e:
                    raise UnpackError(f"{name}: cannot be created new ({e.strerror})") from None
                finally:
                    os.close(d)
                with tf.extractfile(m) as src, os.fdopen(out, "wb") as dst:
                    while chunk := src.read(CHUNK):
                        dst.write(chunk)
    except (tarfile.TarError, EOFError) as e:
        raise UnpackError(f"the job folder does not unpack: {e}") from None
    finally:
        os.close(root)
