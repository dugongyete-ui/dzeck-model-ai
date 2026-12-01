#!/usr/bin/env bash
# DZECK-1 — Pipeline lengkap: dataset -> tokenizer -> training (idempoten).
# Dipakai tombol "Mulai" di Web UI: aman dijalankan berulang.
set -uo pipefail
cd /data/dzeck-1
mkdir -p logs control

log() { echo "[$(date -u +%H:%M:%S)] $*"; }

if [ ! -f data/processed/train.jsonl ]; then
  log "FASE 3: dataset belum ada — mengunduh & membersihkan korpus..."
  ./venv/bin/python -m src.prepare_data || { log "GAGAL: prepare_data"; exit 1; }
else
  log "FASE 3: dataset sudah ada (lewati)"
fi

if [ ! -f data/processed/dzeck_bpe.model ]; then
  log "FASE 4: melatih tokenizer BPE 8000..."
  ./venv/bin/python -m src.tokenizer 8000 || { log "GAGAL: tokenizer"; exit 1; }
else
  log "FASE 4: tokenizer sudah ada (lewati)"
fi

log "FASE 6: memulai training..."
rm -f control/stop
exec ./venv/bin/python -m src.train --preset base --resume
