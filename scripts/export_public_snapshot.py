#!/usr/bin/env python3
"""Export a read-only snapshot of the Arc console's data for the public website.

The public site (VITE_ARC_PUBLIC=1 build of app/) has no backend: it reads the JSON files
this script writes. Only GET endpoints are read, only the runs the console shows are
exported (dismissed and dry runs are skipped), local paths are scrubbed, and the export
aborts if anything that looks like a credential appears in the output.

Usage:
  python3 scripts/export_public_snapshot.py --out site/dist/data \
      [--app-api http://127.0.0.1:8461] [--launcher http://127.0.0.1:8465]

Stdlib only. Keep snapshot_path() identical to snapshotPath() in app/src/lib/public.ts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Ledger streams the console reads, with the limits it asks for (see app/src/lib/api.ts URLS
# and every useApi() call site). A URL the app asks for that is not exported shows as
# unavailable on the public site rather than breaking it.
STREAMS = [("points", 2000), ("gate", 2000), ("gate", 250), ("agents", 250),
           ("decisions", 60), ("accounting", 200), ("releases", 50)]

SECRET_PATTERNS = {
    "Anthropic key": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "OpenAI-style key": r"\bsk-[A-Za-z0-9]{32,}",
    "Google API key": r"AIza[0-9A-Za-z_-]{35}",
    "GitHub token": r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "Modal token": r"\b(?:ak|as)-[A-Za-z0-9]{20,}",
    "AWS key id": r"\bAKIA[0-9A-Z]{16}\b",
    "Private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Slack token": r"\bxox[baprs]-[A-Za-z0-9-]{10,}",
    "Bearer token": r"(?i)authorization['\"]?\s*[:=]\s*['\"]?bearer\s+[A-Za-z0-9._-]{20,}",
    "JWT": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
}


def snapshot_path(url: str) -> str:
    path, _, query = url.lstrip("/").partition("?")
    path = urllib.parse.unquote(path)
    if query:
        path += "__" + re.sub(r"[&=]", "_", urllib.parse.unquote(query))
    return path + ".json"


class Exporter:
    def __init__(self, app_api: str, launcher: str):
        self.app_api = app_api.rstrip("/")
        self.launcher = launcher.rstrip("/")
        self.data: dict[str, object] = {}
        self.missing: list[str] = []

    def backend(self, url: str) -> str:
        if url.startswith("/api/"):
            return self.app_api + url[len("/api"):]
        if url.startswith("/launcher/"):
            return self.launcher + url[len("/launcher"):]
        raise ValueError(url)

    def get(self, url: str, keep: bool = True):
        if url in self.data:
            return self.data[url]
        req = urllib.request.Request(self.backend(url), headers={"accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.load(r)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            self.missing.append(f"{url} ({getattr(e, 'code', '') or type(e).__name__})")
            return None
        if keep:
            self.data[url] = body
        return body


def enc(s: str) -> str:
    return urllib.parse.quote(s, safe="~-._")


def collect(ex: Exporter, include_dismissed: bool) -> None:
    targets = ex.get("/api/app/targets") or {}
    ex.get("/api/app/traffic-policy")
    models = ex.get("/api/app/models") or {}
    for m in models.get("models", []):
        if m.get("slug"):
            ex.get(f"/api/app/models/{m['slug']}/deployments")

    runs_doc = ex.get("/launcher/v1/runs", keep=False) or {"runs": []}
    shown = [r for r in runs_doc.get("runs", [])
             if include_dismissed or not (r.get("dismissed") or r.get("dry_run"))]
    ex.data["/launcher/v1/runs"] = {**runs_doc, "runs": shown}

    run_ids: list[str] = []
    for t in targets.get("targets", []):
        tid = enc(str(t["target_id"]).replace("/", "~"))
        ex.get(f"/api/app/targets/{tid}/forward-pass")
        ex.get(f"/api/app/targets/{tid}/evolution")
        if t.get("run_id"):
            run_ids.append(t["run_id"])
    run_ids += [r["id"] for r in shown]

    seen: set[str] = set()
    while run_ids:
        rid = run_ids.pop(0)
        if rid in seen:
            continue
        seen.add(rid)
        detail = ex.get(f"/launcher/v1/runs/{rid}")
        parent = ((detail or {}).get("spec") or {}).get("origin", {}) or {}
        if parent.get("parent"):
            run_ids.append(str(parent["parent"]))  # the model page stitches the parent run's climb
        for stream, limit in STREAMS:
            ex.get(f"/api/app/runs/{rid}/ledger?stream={stream}&limit={limit}")
        ex.get(f"/api/app/runs/{rid}/ledger?limit=1")
        ex.get(f"/api/app/runs/{rid}/kernel-profiles")


_PRIVATE_V4 = re.compile(r"^(?:127\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|0\.)")


def _public_ip(m: re.Match) -> str:
    ip = m.group(0)
    if _PRIVATE_V4.match(ip) or any(int(o) > 255 for o in ip.split(".")):
        return ip
    return "<ip>"


def scrub(text: str) -> str:
    home = os.path.expanduser("~")
    for path, label in ((str(ROOT), "<arc>"), (os.environ.get("ARC_HOME", ""), "<arc>"), (home, "~")):
        if path and len(path) > 1:
            text = text.replace(path, label)
    # Client addresses and private Modal endpoints/workspace links never go public.
    text = re.sub(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])", _public_ip, text)
    text = re.sub(r"https?://[A-Za-z0-9-]+--[A-Za-z0-9.-]+\.modal\.(?:direct|run)[^\s\"']*", "<modal-endpoint>", text)
    text = re.sub(r"modal\.com/apps/[A-Za-z0-9_-]+", "modal.com/apps/<workspace>", text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (replaced), e.g. site/dist/data")
    ap.add_argument("--app-api", default=f"http://127.0.0.1:{os.environ.get('ARC_APP_API_PORT', '8461')}")
    ap.add_argument("--launcher", default=f"http://127.0.0.1:{os.environ.get('ARC_LAUNCHER_PORT', '8465')}")
    ap.add_argument("--include-dismissed", action="store_true", help="also export dismissed and dry runs")
    args = ap.parse_args()

    ex = Exporter(args.app_api, args.launcher)
    collect(ex, args.include_dismissed)
    if "/api/app/targets" not in ex.data:
        print(f"[snapshot] the Arc API did not answer at {args.app_api}; is ./scripts/launch.sh running?", file=sys.stderr)
        return 2

    files: dict[str, str] = {}
    leaks: list[str] = []
    for url, body in ex.data.items():
        text = scrub(json.dumps(body, separators=(",", ":"), ensure_ascii=False))
        for kind, pat in SECRET_PATTERNS.items():
            if re.search(pat, text):
                leaks.append(f"{kind} in {url}")
        files[snapshot_path(url)] = text
    if leaks:
        print("[snapshot] refusing to publish: possible credentials found (values not shown):", file=sys.stderr)
        for l in leaks:
            print(f"  - {l}", file=sys.stderr)
        return 3

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=out.parent))
    total = 0
    for rel, text in files.items():
        p = tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        total += len(text.encode())
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "arc", "urls": sorted(ex.data)}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    # Also emit compact scrubbed live-tree JSONs as static fallback for every exported run
    arc_home = Path(os.environ.get("ARC_HOME") or str(ROOT))
    if not (arc_home / "runs").is_dir() and (ROOT.parent / "arc-neon" / "runs").is_dir():
        arc_home = ROOT.parent / "arc-neon"
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import export_live_tree
        live_dir = tmp / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        for url in ex.data:
            if url.startswith("/launcher/v1/runs/") and url.count("/") == 4:
                rid = url.rsplit("/", 1)[-1]
                rdir = arc_home / "runs" / rid
                if (rdir / "spec.json").is_file():
                    tree = export_live_tree.build_live_tree(rdir, max_rounds=6)
                    (live_dir / f"{rid}.json").write_text(json.dumps(tree, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[snapshot] warning: live-tree static fallback skipped: {e}", file=sys.stderr)
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)

    print(f"[snapshot] {len(files)} files, {total / 1e6:.1f} MB -> {out}")
    if ex.missing:
        print(f"[snapshot] {len(ex.missing)} endpoints unavailable (shown as missing on the site):")
        for m in ex.missing[:20]:
            print(f"  - {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
