#!/usr/bin/env bash
# DZECK-1 — Setup model open-source (.pt) INSTAN + serving FastAPI port 8001.
# Model (MIT): indobenchmark/indogpt + cahya/gpt2-small-indonesian-522M.
# Idempoten: aman dijalankan ulang; file yang sudah ada dilewati.
set -uo pipefail
cd /data/dzeck-1
mkdir -p models/opensource/indogpt models/opensource/gpt2-small-indonesian logs

PY=/data/dzeck-1/venv/bin/python
PIP=/data/dzeck-1/venv/bin/pip
BASE=https://huggingface.co

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> logs/opensource_setup.log; }

dl() { # dl <repo> <file> <outdir>
  local repo=$1 file=$2 out=$3
  if [[ -s $out/$file ]]; then log "skip $repo/$file (sudah ada)"; return 0; fi
  log "unduh $repo/$file ..."
  curl -sL --retry 3 --max-time 900 "$BASE/$repo/resolve/main/$file" -o "$out/$file" \
    || { log "GAGAL: $repo/$file"; return 1; }
  log "ok: $out/$file ($(du -h "$out/$file" | cut -f1))"
}

# --- 1. dependencies: transformers + fastapi/uvicorn ---
if ! "$PY" -c "import transformers" >/dev/null 2>&1; then
  log "install transformers + sentencepiece ..."
  "$PIP" install -q transformers sentencepiece >> logs/opensource_setup.log 2>&1 \
    || log "WARNING: gagal install transformers"
fi
"$PY" -c "import transformers; print('transformers', transformers.__version__)" >> logs/opensource_setup.log 2>&1 || true
if ! "$PY" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
  log "install fastapi + uvicorn ..."
  "$PIP" install -q fastapi "uvicorn[standard]" >> logs/opensource_setup.log 2>&1 \
    || log "WARNING: gagal install fastapi/uvicorn"
fi

# --- 2. unduh bobot (.pt / pytorch_model.bin) ---
dl indobenchmark/indogpt config.json models/opensource/indogpt
dl indobenchmark/indogpt pytorch_model.bin models/opensource/indogpt
dl indobenchmark/indogpt sentencepiece.bpe.model models/opensource/indogpt
dl indobenchmark/indogpt special_tokens_map.json models/opensource/indogpt
dl indobenchmark/indogpt tokenizer_config.json models/opensource/indogpt
dl cahya/gpt2-small-indonesian-522M config.json models/opensource/gpt2-small-indonesian
dl cahya/gpt2-small-indonesian-522M pytorch_model.bin models/opensource/gpt2-small-indonesian
dl cahya/gpt2-small-indonesian-522M vocab.json models/opensource/gpt2-small-indonesian
dl cahya/gpt2-small-indonesian-522M merges.txt models/opensource/gpt2-small-indonesian
dl cahya/gpt2-small-indonesian-522M special_tokens_map.json models/opensource/gpt2-small-indonesian
dl cahya/gpt2-small-indonesian-522M tokenizer_config.json models/opensource/gpt2-small-indonesian

# --- 3. jalankan serving FastAPI (port 8001) ---
if ! pgrep -f serve_opensource >/dev/null 2>&1; then
  log "start serve_opensource di port 8001 ..."
  (nohup "$PY" -m uvicorn src.serve_opensource:app --host 127.0.0.1 --port 8001 \
    >> logs/opensource_serve.log 2>&1 &)
  sleep 3
fi
curl -s -m 5 http://127.0.0.1:8001/health >> logs/opensource_setup.log 2>&1 || true

log "opensource setup selesai"
touch logs/opensource_ready.marker
