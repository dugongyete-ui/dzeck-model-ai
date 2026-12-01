#!/usr/bin/env bash
# DZECK-1 — Orkestrator otomatis (idempoten; dipanggil cron / dashboard / manual).
#
# Keadaan yang ditangani (berurutan):
#   1. Ada proses jalan (train/tokenizer/prepare_data/phase2_prep) -> skip.
#   2. Fase 2 sudah ditandai (logs/phase2.marker):
#      - data siap   -> resume / mulai training fase 2 (--max-steps 25000)
#      - data belum  -> jalankan phase2_prep.sh di background
#   3. Run 1 selesai (status.json state completed/stopped) -> mulai fase 2.
#   4. Selain itu -> resume run 1 (train_bg.sh base --resume).
set -uo pipefail
cd /data/dzeck-1
mkdir -p logs control

PY=./venv/bin/python

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> logs/auto.log; }

train_running() { pgrep -f "src.train" >/dev/null 2>&1; }
prep_running()  { pgrep -f "src.prepare_data" >/dev/null 2>&1; }
prep2_running() { pgrep -f "phase2_prep.sh" >/dev/null 2>&1; }
tok_running()   { pgrep -f "src.tokenizer" >/dev/null 2>&1; }

run_state() {
  "$PY" -c "import json;print(json.load(open('logs/status.json')).get('state','none'))" 2>/dev/null || echo none
}
run1_done() {
  local st
  st=$(run_state)
  [[ $st == completed || $st == stopped ]]
}

# --- 1) masih ada proses berjalan? tidak lakukan apa-apa ---
if train_running || tok_running || prep_running || prep2_running; then
  log "skip: proses masih berjalan (train=$(pgrep -fc 'src.train' 2>/dev/null || echo 0), prep2=$(pgrep -fc 'phase2_prep.sh' 2>/dev/null || echo 0))"
  exit 0
fi

# --- 2) fase 2 aktif? ---
if [[ -f logs/phase2.marker ]]; then
  if [[ -f logs/phase2_data_ready.marker ]]; then
    if [[ -f checkpoints/ckpt_latest.pt ]]; then
      log "fase 2: resume training (--max-steps 25000)"
      bash scripts/train_bg.sh base --resume --max-steps 25000
    else
      log "fase 2: mulai training baru (--max-steps 25000)"
      bash scripts/train_bg.sh base --max-steps 25000
    fi
  else
    log "fase 2: data belum siap -> jalankan phase2_prep.sh (background)"
    nohup bash scripts/phase2_prep.sh >> logs/phase2_prep.log 2>&1 &
  fi
  exit 0
fi

# --- 3) run 1 selesai? mulai fase 2 ---
if run1_done; then
  touch logs/phase2.marker
  log "run 1 selesai (state=$(run_state)) -> mulai fase 2 korpus 100jt token"
  nohup bash scripts/phase2_prep.sh >> logs/phase2_prep.log 2>&1 &
  exit 0
fi

# --- 4) run 1 belum selesai -> resume ---
log "run 1 belum selesai (state=$(run_state)) -> resume training"
bash scripts/train_bg.sh base --resume
