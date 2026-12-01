#!/usr/bin/env bash
# DZECK-1 — FASE 2: environment setup (venv + PyTorch CPU + dependencies)
set -euo pipefail
cd /data/dzeck-1

echo "=== [1/4] Buat virtual environment ==="
if [ ! -d venv ]; then
  python3 -m venv venv
fi

echo "=== [2/4] Upgrade pip ==="
./venv/bin/pip install --upgrade pip --quiet

echo "=== [3/4] Install PyTorch CPU ==="
if ! ./venv/bin/python -c "import torch" 2>/dev/null; then
  ./venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch --quiet
fi

echo "=== [4/4] Install dependencies lain ==="
./venv/bin/pip install -r requirements.txt --quiet

echo "=== VERIFIKASI ==="
./venv/bin/python - <<'EOF'
import torch, numpy, sentencepiece, fastapi, uvicorn
print("torch       :", torch.__version__, "| CUDA:", torch.cuda.is_available(), "(harus False, CPU-only)")
print("numpy       :", numpy.__version__)
print("sentencepiece:", sentencepiece.__version__)
print("fastapi     :", fastapi.__version__)
print("uvicorn     :", uvicorn.__version__)
print("threads torch:", torch.get_num_threads())
print("SEMUA LIBRARY OK")
EOF
echo "setup selesai."
