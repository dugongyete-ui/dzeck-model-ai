#!/usr/bin/env bash
# DZECK-1 — Setup model pretrained open-source (instan):
#   install transformers -> unduh bobot GPT-2 kecil Bahasa Indonesia (MIT) ->
#   salin bobot mentah sebagai .pt -> uji generate singkat.
# Idempoten: aman dijalankan ulang kapan pun.
set -uo pipefail
cd /data/dzeck-1
mkdir -p logs pretrained

PY=./venv/bin/python
PIP=./venv/bin/pip
MODEL_DIR=pretrained/gpt2-small-indonesian

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" >> logs/pretrained_setup.log; }

# 1) transformers (ringan; torch sudah ada dari training)
if ! "$PY" -c "import transformers" >/dev/null 2>&1; then
  log "install transformers..."
  "$PIP" install -q "transformers==4.46.3" >> logs/pretrained_setup.log 2>&1 \
    || { log "ABORT: gagal install transformers"; exit 1; }
fi
log "transformers siap: $("$PY" -c 'import transformers;print(transformers.__version__)')"

# 2) unduh bobot model (bila belum ada)
if [[ ! -f $MODEL_DIR/pytorch_model.bin ]]; then
  log "unduh cahya/gpt2-small-indonesian-522M (pytorch_model.bin ~487MB)..."
  "$PY" - <<'PYEOF' >> logs/pretrained_setup.log 2>&1 \
    || { log "ABORT: unduh model gagal"; exit 1; }
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="cahya/gpt2-small-indonesian-522M",
    local_dir="pretrained/gpt2-small-indonesian",
    allow_patterns=[
        "config.json",
        "pytorch_model.bin",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ],
    max_workers=4,
)
print("download selesai")
PYEOF
fi
log "bobot tersedia: $(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1)"

# 3) salin bobot mentah sebagai .pt (format torch.save murni)
cp -f "$MODEL_DIR/pytorch_model.bin" pretrained/dzeck-pretrained-gpt2-small-id.pt

# 4) uji generate cepat
log "uji generate..."
"$PY" -m src.generate_pretrained --prompt "Nama saya" --max-tokens 40 \
  >> logs/pretrained_setup.log 2>&1 && log "uji generate OK" \
  || log "WARNING: uji generate gagal (cek log)"

log "pretrained setup selesai"
touch logs/pretrained_ready.marker
