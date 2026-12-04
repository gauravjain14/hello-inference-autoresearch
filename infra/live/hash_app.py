"""The sha256 of recorded-traffic files, computed where they are: a small CPU function that reads the volume.

The pull (arc/live/pull.py) compares these with the bytes it received, so a damaged or cut-short download is never
taken for traffic. CPU only, read only.
"""
from __future__ import annotations

import modal

app = modal.App("arc-live-telemetry-hash")
volume = modal.Volume.from_name("arc-resin-telemetry", create_if_missing=True, version=2)


@app.function(image=modal.Image.debian_slim(python_version="3.11"), cpu=0.5, memory=512, timeout=600,
              volumes={"/telemetry": volume.read_only()})
def hashes(paths: list[str]) -> dict[str, str | None]:
    """path on the volume -> sha256, or None when the file is not there."""
    import hashlib
    out: dict[str, str | None] = {}
    for p in paths:
        try:
            h = hashlib.sha256()
            with open(f"/telemetry/{p.lstrip('/')}", "rb") as f:
                while chunk := f.read(1 << 20):
                    h.update(chunk)
            out[p] = h.hexdigest()
        except OSError:
            out[p] = None
    return out


def remote(paths: list[str]) -> dict[str, str | None]:
    with app.run():
        return hashes.remote(paths)
