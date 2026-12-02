#!/usr/bin/env bash
# DZECK-1 v2 — Pipeline lengkap dari server kosong:
#   pastikan bobot backbone GPT-2 Indonesian (MIT) terunduh ->
#   continued pretraining pada korpus sendiri (train_v2).
# Idempoten: aman dijalankan ulang kapan pun.
set -uo pipefail
cd /data/dzeck-1
mkdir -p logs

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> logs/pipeline_v2.log; }

# 1) bobot backbone (unduh bila belum ada; idempoten)
if [[ ! -f pretrained/gpt2-small-indonesian/pytorch_model.bin ]]; then
  log "bobot backbone belum ada -> jalankan pretrained_setup.sh"
  bash scripts/pretrained_setup.sh >> logs/pipeline_v2.log 2>&1 \
    || { log "ABORT: pretrained_setup gagal"; exit 1; }
fi
log "backbone siap"

# 2) pastikan korpus v1 sudah ada (dataset + split) — bila belum, siapkan
if [[ ! -f data/processed/train.jsonl ]]; then
  log "korpus belum ada -> prepare_data"
  ./venv/bin/python -m src.prepare_data >> logs/prepare.log 2>&1 \
    || { log "ABORT: prepare_data gagal"; exit 1; }
fi
log "korpus siap"

# 3) luncurkan continued pretraining v2
log "luncurkan train_v2 (fresh)"
bash scripts/train_v2.sh
log "training v2 diluncurkan"
