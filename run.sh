#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec "$ROOT_DIR/backend/.venv/bin/uvicorn" app:app \
  --app-dir "$ROOT_DIR/backend" \
  --host 127.0.0.1 \
  --port 8001
