#!/usr/bin/env bash
# DZECK-1 — Jalankan API inference FastAPI di background (port 8000).
set -euo pipefail
cd /data/dzeck-1
mkdir -p logs
if pgrep -f "uvicorn api.main:app" > /dev/null; then
  echo "API sudah berjalan"
  exit 0
fi
nohup ./venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 \
  >> logs/api.log 2>&1 &
echo "API berjalan di 127.0.0.1:8000 pid=$!"
