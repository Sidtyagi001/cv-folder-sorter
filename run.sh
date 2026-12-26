#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
  PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
  PY_CMD="python"
else
  echo "[ERROR] Python 3 was not found in PATH."
  echo "Install Python 3.10+ (for example via Homebrew: brew install python)."
  exit 1
fi

echo "Starting CV Folder Sorter..."
exec "$PY_CMD" server.py --open-browser "$@"
