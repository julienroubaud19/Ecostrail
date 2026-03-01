#!/usr/bin/env bash
# ============================================================
# Launch the Ecostral FastAPI server
# ============================================================

set -e

VENV="/home/nvidia/.venv"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

cd "$PROJECT_DIR"

echo "Starting Ecostral FastAPI server..."
echo "  Project:  $PROJECT_DIR"
echo "  API docs: http://localhost:8000/docs"
echo ""

"$VENV/bin/uvicorn" ecostral.api.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --reload \
    --log-level info
