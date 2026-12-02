#!/usr/bin/env bash
# DZECK-1 — probe status untuk Web UI (output berseksi, diparse oleh Next.js API)
cd /data/dzeck-1 2>/dev/null || { echo "===NO_PROJECT==="; exit 0; }

echo "===STATUS==="
if [ -f logs/status.json ]; then cat logs/status.json; echo; else echo null; fi

echo "===PROC==="
if pgrep -f "src.train" > /dev/null 2>&1; then echo "training:yes"; else echo "training:no"; fi
if pgrep -f "uvicorn api.main" > /dev/null 2>&1; then echo "api:yes"; else echo "api:no"; fi
if pgrep -f "src.prepare_data" > /dev/null 2>&1; then echo "prepare:yes"; else echo "prepare:no"; fi

echo "===SYS==="
free -m | awk 'NR==2{printf "{\"mem_total_mb\":%s,\"mem_used_mb\":%s,\"mem_avail_mb\":%s}\n", $2,$3,$7}'
df -m /data | awk 'NR==2{printf "{\"disk_total_mb\":%s,\"disk_used_mb\":%s,\"disk_avail_mb\":%s}\n", $2,$3,$4}'
uptime | sed 's/.*load average: //' | tr -d ' '

echo "===TAIL==="
tail -n 4 logs/metrics.jsonl 2>/dev/null || true

echo "===CKPT==="
ls -la checkpoints/ 2>/dev/null | grep -E "ckpt_" | awk '{print "v1/"$9":"$5}' || true
ls -la checkpoints_v2/ 2>/dev/null | grep -E "ckpt_" | awk '{print "v2/"$9":"$5}' || true
ls -la models/dzeck1-v2/ 2>/dev/null | grep -E "pytorch_model|model.safetensors" | awk '{print "final/"$9":"$5}' || true

echo "===EVAL==="
if [ -f logs/eval_v2.json ]; then head -c 2000 logs/eval_v2.json; echo
elif [ -f logs/eval.json ]; then head -c 2000 logs/eval.json; echo
else echo null; fi

echo "===PIPE==="
[ -f data/processed/train.jsonl ] && echo "dataset:yes" || echo "dataset:no"
[ -f data/processed/dzeck_bpe.model ] && echo "tokenizer:yes" || echo "tokenizer:no"
[ -f data/processed/train.bin ] && echo "bins:yes" || echo "bins:no"
[ -f data/processed/train_gpt2.bin ] && echo "bins_v2:yes" || echo "bins_v2:no"
[ -f pretrained/gpt2-small-indonesian/pytorch_model.bin ] && echo "backbone:yes" || echo "backbone:no"
if [ -f data/processed/bin_gpt2_meta.json ]; then
  head -c 500 data/processed/bin_gpt2_meta.json | tr '\n' ' '; echo
fi
if [ -f data/processed/bin_meta.json ]; then
  head -c 500 data/processed/bin_meta.json | tr '\n' ' '; echo
fi
if [ -f data/processed/dataset_meta.json ]; then
  head -c 900 data/processed/dataset_meta.json | tr '\n' ' '; echo
fi

echo "===PHASES==="
[ -d venv ] && echo "env:yes" || echo "env:no"
[ -f logs/phases/model_tested ] && echo "tested:yes" || echo "tested:no"
[ -f logs/eval.json ] && echo "evaluated:yes" || echo "evaluated:no"
[ -f README.md ] && echo "docs:yes" || echo "docs:no"
[ -f logs/prepare.log ] && tail -c 200 logs/prepare.log | tr '\n' ' '; echo
echo "===END==="
