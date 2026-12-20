#!/usr/bin/env bash
# Build the public, read-only website: the console UI with every launch/stop/steer control
# removed, a "Request a model" page, and a static snapshot of the run data.
#
# Usage:
#   ./scripts/build_public_site.sh [OUT_DIR]          # default: site/dist
#
# Needs the local Arc stack running (./scripts/launch.sh) so the snapshot can be read.
# Settings (environment or ~/.config/arc/public.env):
#   ARC_PUBLIC_REQUEST_API      URL of the request Worker, e.g. https://requests.example.dev
#   ARC_PUBLIC_TURNSTILE_SITEKEY Cloudflare Turnstile site key (public)
#   ARC_PUBLIC_REPO_URL          optional link to the code, shown on the request page
#
# Refresh the data without rebuilding the UI:
#   python3 scripts/export_public_snapshot.py --out site/dist/data
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/site/dist}" && cd "${1:-$ROOT/site/dist}" && pwd)"
CONF="${ARC_PUBLIC_CONFIG:-$HOME/.config/arc/public.env}"
# shellcheck disable=SC1090
[ -f "$CONF" ] && source "$CONF"

PY="${ARC_PYTHON:-$(command -v python3)}"
[ -d "$ROOT/app/node_modules" ] || npm --prefix "$ROOT/app" ci --no-audit --no-fund

echo "[public] building UI -> $OUT"
(
  cd "$ROOT/app"
  VITE_ARC_PUBLIC=1 \
  VITE_ARC_REQUEST_API="${ARC_PUBLIC_REQUEST_API:-}" \
  VITE_ARC_TURNSTILE_SITEKEY="${ARC_PUBLIC_TURNSTILE_SITEKEY:-}" \
  VITE_ARC_REPO_URL="${ARC_PUBLIC_REPO_URL:-}" \
  npx vite build --base ./ --outDir "$OUT" --emptyOutDir
)

echo "[public] exporting data snapshot"
"$PY" "$ROOT/scripts/export_public_snapshot.py" --out "$OUT/data"

# GitHub Pages: serve files as-is (no Jekyll), so paths with underscores work.
touch "$OUT/.nojekyll"

echo "[public] done: $OUT"
echo "[public] preview locally: python3 -m http.server 18480 --bind 127.0.0.1 --directory '$OUT'"
