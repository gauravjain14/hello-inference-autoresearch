#!/usr/bin/env bash
# One-command launcher for Arc (Launcher API + Live App API + Production Console UI).
# Usage:
#   ./scripts/launch.sh              # production build + serve on :8460 (APIs on :8461 & :8465)
#   ./scripts/launch.sh --dev        # Vite HMR dev server on :8460
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${ARC_CONFIG_FILE:-$HOME/.config/arc/env}"

# Load credentials & preferences written by ./scripts/setup.sh without clobbering explicit shell overrides
if [ -f "$CONFIG_FILE" ]; then
  _SAVED_PY="${ARC_PYTHON:-}"
  _SAVED_UI="${ARC_UI_PORT:-}"
  _SAVED_APP="${ARC_APP_API_PORT:-}"
  _SAVED_LAUNCH="${ARC_LAUNCHER_PORT:-}"
  # shellcheck disable=SC1090
  source "$CONFIG_FILE" || true
  [ -n "$_SAVED_PY" ] && export ARC_PYTHON="$_SAVED_PY"
  [ -n "$_SAVED_UI" ] && export ARC_UI_PORT="$_SAVED_UI"
  [ -n "$_SAVED_APP" ] && export ARC_APP_API_PORT="$_SAVED_APP"
  [ -n "$_SAVED_LAUNCH" ] && export ARC_LAUNCHER_PORT="$_SAVED_LAUNCH"
fi

# Resolve Python interpreter portably: $ARC_PYTHON -> .venv/bin/python -> python3 -> python
if [ -n "${ARC_PYTHON:-}" ] && [ -x "$ARC_PYTHON" ]; then
  PY="$ARC_PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python || true)"
fi

if [ -z "$PY" ]; then
  echo "[arc] Error: Python 3.11+ not found. Run ./scripts/setup.sh first." >&2
  exit 1
fi

if ! "$PY" -c 'import fastapi, uvicorn, pydantic, numpy, scipy, huggingface_hub, cryptography' 2>/dev/null; then
  echo "[arc] Missing Python packages from requirements.txt in $PY." >&2
  echo "[arc] Run ./scripts/setup.sh to install dependencies and configure credentials." >&2
  exit 1
fi

LAUNCHER_PORT="${ARC_LAUNCHER_PORT:-8465}"
APP_API_PORT="${ARC_APP_API_PORT:-8461}"
UI_PORT="${ARC_UI_PORT:-8460}"
MODE="${1:-prod}"

export ARC_HOME="$ROOT"
export ARC_PYTHON="$PY"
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
  echo "[arc] Stopping Arc services..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[arc] Python: $PY | Orchestrator: ${ARC_ORCHESTRATOR_BACKEND:-agy} | Agents: ${ARC_AGENT_BACKEND:-agy} | GPU: ${ARC_GPU_PROVIDER:-auto}"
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
