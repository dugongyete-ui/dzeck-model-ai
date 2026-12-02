# DZECK-1

Model bahasa **Bahasa Indonesia** — dibangun dalam dua fase yang menyatu
(satu model, bukan model terpisah):

1. **v1 — dari nol (selesai)**: decoder-only Transformer 3,36 jt parameter,
   tokenizer SentencePiece BPE dilatih sendiri, bobot dari inisialisasi acak.
   10.000 step, val perplexity 53,04.
2. **v2 — merge GPT-2 Indonesian (MIT), dilanjutkan (berjalan)**: backbone
   [cahya/gpt2-small-indonesian-522M](https://huggingface.co/cahya/gpt2-small-indonesian-522M)
   (GPT-2 124M, lisensi MIT) dimuat, lalu **DILANJUTKAN training-nya**
   (continued pretraining, LR kecil 5e-5) pada korpus Wikipedia Bahasa
   Indonesia milik sendiri — korpus dan pipeline yang sama dengan v1.

- **Arsitektur v2**: GPT-2 (12 layer, 12 head, 768 dim, byte-BPE 50257,
  context 1024) — 124.439.808 parameter FP32
- **Hardware**: CPU-only (4 vCPU, 8 GB RAM) — FP32, maksimal 3 thread training
- **Korpus**: Wikipedia Bahasa Indonesia (CC BY-SA 4.0), split per dokumen
- **Lisensi bobot backbone**: MIT · **Lisensi korpus**: CC BY-SA 4.0

## Spesifikasi model (preset base v1) — TERUKUR

| Item | Nilai |
|---|---|
| Layers | 4 |
| Attention heads | 4 |
| Embedding dim | 192 |
| Context length | 256 |
| Vocabulary | 8.000 (BPE, dilatih sendiri) |
| FFN hidden | 768 (4x) |
| **Parameter** | **3.364.992 (12,8 MB FP32)** — diukur, bukan asumsi |
| Optimizer | AdamW (wd 0.1, betas 0.9/0.95) |
| Scheduler | warmup 200 step + cosine decay 1e-3 → 1e-4 |
| Batch | 16 x 256 token (smoke test: 4) |
| Precision | FP32, CPU, 3 thread |
| Throughput nyata | ± 5.400 token/detik (0,75 s/step) |
| RAM training | ± 650-750 MB RSS |
| Korpus | 8.016 dokumen Wikipedia ID (CC BY-SA), 16,5 juta token train / 799 ribu val |

## Web UI (dashboard visual)

Dashboard Next.js (port 3000) memantau training ini secara live lewat API
instabox (exec): kurva loss train/val, perplexity, learning rate, throughput,
RAM, sampel otomatis per step, kontrol start/stop/resume, dan playground
generasi teks (temperature / top-k / top-p) yang memanggil API inference
FastAPI di mesin.

## Struktur proyek

```
dzeck-1/
├── config.py            # seluruh konfigurasi (model, training, data)
├── requirements.txt
├── data/
│   ├── raw/             # korpus mentah hasil unduhan
│   └── processed/       # jsonl bersih, tokenizer, bin token
├── src/
│   ├── model.py         # Transformer decoder-only (custom, random init) — v1
│   ├── tokenizer.py     # SentencePiece BPE (dilatih sendiri) — v1
│   ├── prepare_data.py  # pipeline dataset (fetch, clean, dedup, split)
│   ├── dataset.py       # tokenisasi ke bin + loader resumable (+ bins GPT-2)
│   ├── train.py         # training engine v1 (from scratch)
│   ├── train_v2.py      # continued pretraining v2 (merge GPT-2, MIT)
│   ├── generate.py      # generation v1 (temperature, top-k, top-p)
│   ├── generate_v2.py   # generation v2 (loader utama API)
│   ├── evaluate.py      # perplexity v1 + analisis overfitting
│   ├── evaluate_v2.py   # perplexity v2 (tokenizer GPT-2, before/after)
│   └── checkpoint.py    # checkpoint manager (save/load/rotate/resume)
├── api/main.py          # REST API FastAPI (/health, /generate) — v2 utama, fallback v1
├── checkpoints/         # v1: ckpt_latest.pt, ckpt_best.pt, ckpt_stepN.pt
├── checkpoints_v2/      # v2: ckpt_v2_latest.pt (optimizer), best, step
├── models/dzeck1-v2/    # model final v2 (save_pretrained, untuk serving)
├── pretrained/          # backbone GPT-2 Indonesian 124M (MIT, diunduh sekali)
├── logs/                # metrics.jsonl, samples.jsonl, status.json, eval_v2.json
├── tests/               # unit test arsitektur & pembelajaran
└── scripts/             # setup.sh, train_bg.sh, train_v2.sh, pipeline_v2.sh, deploy_github.sh
```

## Instalasi (FASE 2)

```bash
cd /data/dzeck-1
bash scripts/setup.sh
```

## Menjalankan seluruh pipeline

```bash
# FASE 3 — dataset (unduh + bersihkan + split per dokumen)
./venv/bin/python -m src.prepare_data

# FASE 4 — tokenizer (dilatih HANYA dari train split)
./venv/bin/python -m src.tokenizer 8000

# FASE 5 — unit test arsitektur & pembuktian bobot belajar
./venv/bin/python -m unittest discover tests -v

# FASE 6 — training
bash scripts/train_bg.sh base            # mulai baru
bash scripts/train_bg.sh base --resume   # lanjutkan dari checkpoint terakhir

# FASE 7 — evaluasi (perplexity + deteksi overfitting)
./venv/bin/python -m src.evaluate

# FASE 8 — generation CLI
./venv/bin/python -m src.generate --prompt "Indonesia adalah negara" --max-tokens 80

# FASE 9 — REST API
bash scripts/start_api.sh   # 127.0.0.1:8000
curl -s 127.0.0.1:8000/health
curl -s -X POST 127.0.0.1:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"Ibu kota Indonesia","max_tokens":60}'
```

## Menjalankan DZECK-1 v2 (merge GPT-2 Indonesian)

```bash
# 1) unduh backbone GPT-2 Indonesian 124M (MIT) — sekali saja, idempoten
bash scripts/pretrained_setup.sh

# 2) continued pretraining pada korpus sendiri
bash scripts/train_v2.sh             # mulai baru (fresh)
bash scripts/train_v2.sh --resume    # lanjutkan dari checkpoint v2 terakhir

# 3) evaluasi (perplexity val set, tokenizer GPT-2)
./venv/bin/python -m src.evaluate_v2           # model v2
./venv/bin/python -m src.evaluate_v2 --base    # backbone mentah (pembanding)

# 4) generation CLI + REST API (satu model DZECK-1)
./venv/bin/python -m src.generate_v2 --prompt "Indonesia adalah negara" --json
bash scripts/start_api.sh   # 127.0.0.1:8000 — v2 utama, fallback v1
```

## Melanjutkan training setelah server restart

Checkpoint menyimpan: bobot model, state optimizer, state scheduler, posisi data
(epoch + posisi permutasi), RNG state, dan statistik. Perintah resume:

```bash
bash scripts/train_bg.sh base --resume   # v1
bash scripts/train_v2.sh --resume        # v2 (merge GPT-2)
```

Training juga berhenti rapi (menyimpan checkpoint) jika file `control/stop`
dibuat atau proses menerima SIGTERM — dirancang untuk server dengan batas
waktu run (mis. 120 menit): cukup jalankan ulang perintah resume di atas.

## Log & monitoring

- `logs/metrics.jsonl` — satu JSON per event (`type: train|val`): step, loss,
  lr, token/detik, RAM; val: val_loss, val_ppl (perplexity)
- `logs/samples.jsonl` — contoh teks yang dihasilkan model setiap interval validasi
- `logs/status.json` — status sesaat (dipakai Web UI)
- `logs/train_console.log` — output konsol training

## Atribusi dataset

Korpus: Wikipedia Bahasa Indonesia, lisensi CC BY-SA 4.0.
Sumber: https://id.wikipedia.org — diambil via API resmi MediaWiki
(`prop=extracts`), hanya artikel non-redirect lolos filter kualitas.
Metadata lengkap: `data/processed/dataset_meta.json`.
