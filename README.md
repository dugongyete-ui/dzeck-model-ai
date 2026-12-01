# DZECK-1 — Model Bahasa Indonesia dari Nol

**DZECK-1** adalah model bahasa (language model) Bahasa Indonesia yang dibangun
**benar-benar dari nol** — pretraining dari inisialisasi acak. Tanpa bobot
pretrained pihak ketiga, tanpa model fondasi eksternal, tanpa API AI komersial.

> Arsitektur Transformer, tokenizer BPE, pipeline data, training engine,
> evaluasi, REST API, dan dashboard visual — semuanya dibuat sendiri.

---

## Spesifikasi model (preset `base`)

| Item | Nilai |
|---|---|
| Arsitektur | Decoder-only Transformer (implementasi sendiri, `src/model.py`) |
| Layers / Heads | 4 / 4 |
| Embedding dim | 192 (FFN 768 = 4x) |
| Context length | 256 token |
| Vocabulary | 8.000 — SentencePiece BPE dilatih dari korpus sendiri |
| **Parameter** | **3.364.992 (12,8 MB FP32)** — diukur, bukan asumsi |
| Optimizer | AdamW (wd 0.1, beta 0.9/0.95), grad clip 1.0 |
| Scheduler | warmup 200 step + cosine decay 1e-3 → 1e-4 |
| Precision | FP32, CPU-only, maksimal 3 thread |
| Throughput nyata | ± 5.400 token/detik (± 0,75 s/step) |
| RAM training | ± 650–750 MB RSS |
| Korpus | 8.016 dokumen Wikipedia Bahasa Indonesia — 16,5 jt token train / 799 rb val |

## Struktur repositori

```
dzeck-model-ai/
├── dzeck-1/                  # inti proyek (Python, PyTorch CPU)
│   ├── config.py             # seluruh konfigurasi (model, training, data)
│   ├── requirements.txt
│   ├── src/
│   │   ├── model.py          # Transformer decoder-only, random init
│   │   ├── tokenizer.py      # SentencePiece BPE (dilatih sendiri)
│   │   ├── prepare_data.py   # pipeline dataset (fetch, clean, dedup, split)
│   │   ├── dataset.py        # tokenisasi ke bin + loader resumable
│   │   ├── train.py          # training engine (AdamW, clip, scheduler, ckpt)
│   │   ├── generate.py       # generasi teks (temperature, top-k, top-p)
│   │   ├── evaluate.py       # perplexity + analisis overfitting
│   │   └── checkpoint.py     # checkpoint manager (save/load/rotate/resume)
│   ├── api/main.py           # REST API FastAPI (/health, /generate)
│   ├── tests/                # unit test arsitektur & pembuktian bobot belajar
│   ├── scripts/              # setup.sh, pipeline.sh, train_bg.sh, start_api.sh
│   ├── data/                 # korpus mentah & olahan (di-generate, tidak di-commit)
│   ├── checkpoints/          # bobot model (di-generate)
│   ├── logs/                 # metrics.jsonl, samples.jsonl, status.json
│   └── control/              # file kontrol (stop)
└── web-dashboard/            # dashboard visual Next.js 16
    ├── src/app/page.tsx      # halaman utama (charts, console, playground)
    ├── src/components/dzeck/ # komponen dashboard (9 komponen)
    ├── src/app/api/dzeck/    # API routes (status, metrics, samples, chat, ...)
    ├── src/lib/              # engine klien instabox + tipe + format
    └── mini-services/        # layanan WebSocket live log (socket.io)
```

## Menjalankan (server Linux CPU-only, mis. instabox.sh 4 vCPU / 8 GB)

### 1) Setup environment

```bash
cd dzeck-1
bash scripts/setup.sh        # venv + dependensi + torch CPU
```

### 2) Pipeline lengkap (FASE 3–9)

```bash
# dataset: unduh + bersihkan + split per dokumen (anti data-leakage)
./venv/bin/python -m src.prepare_data

# tokenizer: dilatih HANYA dari train split
./venv/bin/python -m src.tokenizer 8000

# unit test arsitektur & pembuktian bobot benar-benar belajar
./venv/bin/python -m unittest discover tests -v

# training (background, log ke logs/train_console.log)
bash scripts/train_bg.sh base            # mulai baru
bash scripts/train_bg.sh base --resume   # lanjut dari checkpoint terakhir

# evaluasi
./venv/bin/python -m src.evaluate

# generasi CLI
./venv/bin/python -m src.generate --prompt "Indonesia adalah negara" --max-tokens 80

# REST API
bash scripts/start_api.sh   # 127.0.0.1:8000
curl -s 127.0.0.1:8000/health
```

### 3) Web dashboard

Lihat `web-dashboard/README.md` — dashboard Next.js untuk memantau training
secara live: kurva loss train/val, perplexity, learning rate, throughput, RAM,
live console log (WebSocket), sampel otomatis, kontrol start/stop/resume,
dan playground generasi teks.

## Resume setelah server restart

Checkpoint menyimpan: bobot model, state optimizer, state scheduler, posisi
data (epoch + posisi permutasi), RNG state, dan statistik. Cukup jalankan:

```bash
bash scripts/train_bg.sh base --resume
```

Training berhenti rapi (menyimpan checkpoint) jika file `control/stop`
dibuat atau proses menerima SIGTERM — dirancang untuk server dengan batas
waktu run (mis. 120 menit): jalankan ulang perintah resume di atas.

## Log & monitoring

- `logs/metrics.jsonl` — satu JSON per event (`type: train|val`): step, loss,
  lr, token/detik, RAM; val: val_loss, val_ppl
- `logs/samples.jsonl` — contoh teks yang dihasilkan model tiap interval validasi
- `logs/status.json` — status sesaat (dipakai Web UI)
- `logs/train_console.log` — output konsol training penuh

## Prinsip proyek

1. **Dari nol** — semua bobot diinisialisasi acak (GPT-2 style init) dan
   dipelajari lewat pretraining sendiri.
2. **Anti data-leakage** — split train/val per dokumen, bukan per potongan.
3. **CPU-friendly** — FP32, 3 thread, RAM dijaga < 1 GB, inference dilock
   satu generasi pada satu waktu.
4. **Resumable** — checkpoint atomik + rotasi, resume deterministik (RNG).
5. **Terukur** — jumlah parameter, throughput, dan RAM dilaporkan dari
   pengukuran nyata, bukan perkiraan.

## Atribusi dataset

Korpus: **Wikipedia Bahasa Indonesia**, lisensi **CC BY-SA 4.0**.
Sumber: https://id.wikipedia.org — diambil via API resmi MediaWiki
(`prop=extracts`), hanya artikel non-redirect lolos filter kualitas.
