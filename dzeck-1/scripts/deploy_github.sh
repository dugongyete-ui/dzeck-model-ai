#!/usr/bin/env bash
# DZECK-1 — Tarik kode terbaru dari GitHub (dugongyete-ui/dzeck-model-ai)
# ke /data/dzeck-1. Data, venv, checkpoints, bobot, dan log TIDAK disentuh.
# Idempoten: aman dijalankan ulang kapan pun.
set -euo pipefail

REPO_URL="https://github.com/dugongyete-ui/dzeck-model-ai"
STAGE=/data/dzeck-repo

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*"; }

rm -rf "$STAGE"
mkdir -p "$STAGE"
if command -v git >/dev/null 2>&1; then
  git clone --depth 1 "$REPO_URL" "$STAGE" >/dev/null 2>&1
else
  curl -sL "$REPO_URL/archive/refs/heads/main.tar.gz" \
    | tar xz -C "$STAGE" --strip-components=1
fi
[[ -d "$STAGE/dzeck-1" ]] || { log "ABORT: repo tidak berisi dzeck-1"; exit 1; }

cd /data/dzeck-1
cp -a "$STAGE/dzeck-1/src/." src/
cp -a "$STAGE/dzeck-1/api/." api/
cp -a "$STAGE/dzeck-1/scripts/." scripts/
cp -f "$STAGE/dzeck-1/config.py" config.py
cp -f "$STAGE/dzeck-1/README.md" README.md
chmod +x scripts/*.sh
# bersihkan file yang sudah tidak dipakai (serving terpisah dihapus di v2)
rm -f src/serve_opensource.py src/tokenization_indonlg.py
find src api -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
rm -rf "$STAGE"
log "deploy selesai — kode dzeck-1 kini dari GitHub ($REPO_URL)"
