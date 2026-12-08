#!/usr/bin/env bash
# One-command launcher for Arc · Neon (Launcher API + Live App API + Production Console UI).
# Usage:
#   ./scripts/launch.sh              # production build + serve on :8460 (APIs on :8461 & :8465)
#   ./scripts/launch.sh --dev        # Vite HMR dev server on :8460
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ARC_PYTHON:-$(command -v python3 || command -v python)}"
LAUNCHER_PORT="${ARC_LAUNCHER_PORT:-8465}"
APP_API_PORT="${ARC_APP_API_PORT:-8461}"
UI_PORT="${ARC_UI_PORT:-8460}"
MODE="${1:-prod}"

export ARC_HOME="$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ARC_LAUNCHER_PORT="$LAUNCHER_PORT"
export ARC_APP_API_PORT="$APP_API_PORT"
export ARC_LAUNCHER="http://127.0.0.1:${LAUNCHER_PORT}"
export ARC_APP_API="http://127.0.0.1:${APP_API_PORT}"
export ARC_UI_PORT="$UI_PORT"

if [ ! -d "$ROOT/app/node_modules" ]; then
  echo "[arc] Installing console UI dependencies..."
  npm --prefix "$ROOT/app" install
fi

PIDS=()
cleanup() {
  echo ""
  echo "[arc] Stopping Arc Neon services..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[arc] Starting Launcher API on http://127.0.0.1:${LAUNCHER_PORT} ..."
"$PY" -m arc.launcher &
PIDS+=($!)

echo "[arc] Starting Live App API on http://127.0.0.1:${APP_API_PORT} ..."
"$PY" -m arc.app_api &
PIDS+=($!)

if [ "$MODE" = "--dev" ]; then
  echo "[arc] Starting Arc Console (Vite dev) on http://127.0.0.1:${UI_PORT} ..."
  npm --prefix "$ROOT/app" run dev &
else
  echo "[arc] Building & starting Arc Console on http://127.0.0.1:${UI_PORT} ..."
  npm --prefix "$ROOT/app" run demo &
fi
PIDS+=($!)

echo "[arc] Ready → Open http://127.0.0.1:${UI_PORT}/#/"
wait
