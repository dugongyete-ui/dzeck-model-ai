#!/usr/bin/env bash
# DZECK-1 — Jalankan training di background (aman dari putus koneksi exec).
# Usage: scripts/train_bg.sh [base|smoke] [--resume] [--max-steps N]
set -euo pipefail
cd /data/dzeck-1
mkdir -p logs control
PRESET="${1:-base}"
shift || true
rm -f control/stop
# stdout python (print biasa & traceback) KE FILE TERPISAH — train_console.log
# hanya ditulis satu fd oleh train.py sendiri (anti baris saling menimpa).
nohup ./venv/bin/python -m src.train --preset "$PRESET" "$@" \
  >> logs/train_stdout.log 2>&1 &
echo "training dimulai: preset=$PRESET args=$* pid=$!"
