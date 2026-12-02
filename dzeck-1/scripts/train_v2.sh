#!/usr/bin/env bash
# DZECK-1 v2 — Continued pretraining di background (merge GPT-2 Indonesian).
# Usage: scripts/train_v2.sh [--resume] [--max-steps N]
set -euo pipefail
cd /data/dzeck-1
mkdir -p logs control checkpoints_v2
rm -f control/stop
# stdout python KE FILE TERPISAH — train_console.log hanya ditulis train_v2
# (satu fd, anti baris saling menimpa di disk FUSE).
nohup ./venv/bin/python -m src.train_v2 "$@" \
  >> logs/train_v2_stdout.log 2>&1 &
echo "training v2 dimulai: args=$* pid=$!"
