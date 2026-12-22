#!/usr/bin/env bash
# Starts the whole tool with one command, on one address:
#
#     app/start.sh            then open http://localhost:8000
#
# It rebuilds the web pages when their source changed, then runs the backend, which
# serves both the API and the pages. Stop it with Ctrl+C. PORT=8080 app/start.sh picks
# another port. Settings (which model, which folders) default to the deployed
# `neurovision` model; the NVX_* variables in app/README.md still override them.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-8000}"
VENV=".venv-clinical"
FRONTEND="app/frontend"

if [ ! -x "$VENV/bin/uvicorn" ]; then
  echo "Missing $VENV. Build it first: docs/research_docs/reproducibility.md, section 5." >&2
  exit 1
fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use, so the tool may already be running: http://localhost:$PORT" >&2
  echo "To use another port: PORT=8080 app/start.sh" >&2
  exit 1
fi

# Rebuild only if a source file is newer than the last build.
if [ ! -f "$FRONTEND/dist/index.html" ] ||
  [ -n "$(find "$FRONTEND/src" "$FRONTEND/public" "$FRONTEND/index.html" "$FRONTEND/package.json" \
    -newer "$FRONTEND/dist/index.html" -print -quit 2>/dev/null)" ]; then
  [ -d "$FRONTEND/node_modules" ] || npm --prefix "$FRONTEND" ci
  npm --prefix "$FRONTEND" run build
fi

echo "NeuroVision-X: http://localhost:$PORT   (upload a scan: http://localhost:$PORT/clinical)"
# On PATH so the pipeline finds the tools installed next to Python (dcm2niix, hd-bet).
export PATH="$PWD/$VENV/bin:$PATH"
exec uvicorn app.backend.main:app --port "$PORT"
