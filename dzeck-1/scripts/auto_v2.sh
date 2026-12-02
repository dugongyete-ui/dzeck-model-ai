#!/usr/bin/env bash
# DZECK-1 v2 — orkestrator keepalive DI SERVER (dipanggil keepalive lokal / cron).
# Aman & idempoten: menjaga training v2 + API :8000 tetap hidup.
set -uo pipefail
cd /data/dzeck-1
mkdir -p logs control

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> logs/auto_v2.log; }

st() {
  ./venv/bin/python -c "import json;print(json.load(open('logs/status.json')).get('$1','none'))" 2>/dev/null || echo none
}

# 1) training v2
if pgrep -f "src.train_v2" >/dev/null 2>&1; then
  echo "TRAINING: running"
else
  state="$(st state)"; step="$(st step)"; mx="$(st max_steps)"
  echo "TRAINING: dead (state=$state step=$step/$mx)"
  if [ "$state" != "completed" ]; then
    rm -f control/stop
    bash scripts/train_v2.sh --resume >/dev/null 2>&1
    sleep 3
    if pgrep -f "src.train_v2" >/dev/null 2>&1; then
      echo "TRAINING: resumed"
      log "resume training v2 (state=$state step=$step)"
    else
      echo "TRAINING: resume GAGAL (cek logs/train_v2_stdout.log)"
      log "resume GAGAL (state=$state step=$step)"
    fi
  else
    echo "TRAINING: completed — tidak perlu resume"
  fi
fi

# 2) API :8000
if pgrep -f "uvicorn api.main" >/dev/null 2>&1; then
  echo "API: running"
else
  bash scripts/start_api.sh >/dev/null 2>&1
  sleep 3
  if pgrep -f "uvicorn api.main" >/dev/null 2>&1; then
    echo "API: started"
  else
    echo "API: GAGAL start (cek logs/api.log)"
  fi
fi

# 3) ringkasan status untuk dashboard/cron
./venv/bin/python - <<'PYEOF' 2>/dev/null || true
import json
try:
    s = json.load(open("logs/status.json"))
    print(
        "STATUS: {} step {}/{} engine={} loss={} val_loss={} val_ppl={}".format(
            s.get("state"), s.get("step"), s.get("max_steps"),
            s.get("engine", "?"), s.get("loss"), s.get("val_loss"),
            s.get("val_ppl"),
        )
    )
except Exception as e:
    print("STATUS: error", e)
PYEOF
