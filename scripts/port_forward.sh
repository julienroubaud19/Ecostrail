#!/usr/bin/env bash
# ============================================================
# Ecostral Port Forwarding Helper
# Run this on YOUR LOCAL machine to tunnel into the NVIDIA
# brev instance and access web UIs in your local browser.
# ============================================================

set -e

REMOTE="${1:-}"

if [[ -z "$REMOTE" ]]; then
    echo "Usage: $0 USER@<brev-instance-host>"
    echo ""
    echo "Example: $0 nvidia@ec2-1-2-3-4.compute-1.amazonaws.com"
    echo ""
    echo "After running, open:"
    echo "  JupyterLab  -> http://localhost:8888"
    echo "  FastAPI     -> http://localhost:8000/docs"
    exit 1
fi

echo "Setting up SSH tunnels to $REMOTE ..."
echo "Press Ctrl+C to stop all tunnels."
echo ""

# JupyterLab
ssh -N -L 8888:localhost:8888 "$REMOTE" &
PID_JUPYTER=$!
echo "[+] JupyterLab tunnel: http://localhost:8888  (PID $PID_JUPYTER)"

# FastAPI dashboard
ssh -N -L 8000:localhost:8000 "$REMOTE" &
PID_API=$!
echo "[+] FastAPI tunnel:    http://localhost:8000/docs  (PID $PID_API)"

echo ""
echo "All tunnels active. Waiting (Ctrl+C to exit)..."

cleanup() {
    echo ""
    echo "Stopping tunnels..."
    kill "$PID_JUPYTER" "$PID_API" 2>/dev/null || true
    echo "Done."
}
trap cleanup EXIT INT TERM

wait
