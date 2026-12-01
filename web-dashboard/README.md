# DZECK-1 Web Dashboard

Dashboard Next.js 16 untuk memantau dan mengontrol pretraining **DZECK-1** (model bahasa Indonesia dari nol) yang berjalan di mesin Linux instabox.sh.

![stack](https://img.shields.io/badge/Next.js_16-React_19-black) ![style](https://img.shields.io/badge/Tailwind_CSS_4-shadcn/ui-green)

## Fitur

- **Stat cards real-time**: progres training, train/val loss, perplexity, throughput, RAM
- **Kurva pembelajaran** (recharts): loss, perplexity, learning rate & token/detik
- **Kontrol mesin & training**: nyalakan/matikan mesin, mulai pipeline, resume training, stop training, jalankan evaluasi
- **Konsol log real-time** via socket.io (fallback otomatis ke polling HTTP bila websocket tidak tersedia)
- **Playground generasi teks**: temperature, top-k, top-p — menjalankan model di mesin via FastAPI atau CLI
- **Chat sidebar** dengan model hasil training (100% keluaran asli DZECK-1, tanpa AI pihak ketiga)
- **Timeline sampel** per step validasi — bukti kualitas teks meningkat
- **Monitor sistem** Linux (RAM, disk, load) + checklist 10 fase

## Arsitektur

```
Browser ──► Next.js API routes (/api/dzeck/*)
                │  (X-API-Key hanya di server)
                ▼
          instabox.sh API ──► mesin Linux (microVM Debian)
                                 └─ /data/dzeck-1 (training, FastAPI, logs)

dzeck-live (mini-service socket.io, port 3003)
   └─ polling status+log mesin ──push──► browser (real-time)
```

## Menjalankan

```bash
# 1. Install dependensi
bun install        # atau npm install

# 2. Salin env dan isi kredensial
cp .env.example .env.local
#   INSTABOX_API_KEY  : API key instabox.sh
#   INSTABOX_MACHINE_ID : ID mesin Linux

# 3. (Opsional, real-time) jalankan mini-service socket.io
cd mini-services/dzeck-live && bun install && bun run dev

# 4. Jalankan dashboard
bun run dev        # http://localhost:3000
```

> Dashboard tetap berfungsi tanpa mini-service (mode polling), namun log real-time (websocket) membutuhkan `dzeck-live` berjalan.

## Struktur

```
src/
├── app/
│   ├── page.tsx              # Dashboard utama (client component)
│   ├── layout.tsx            # Root layout + metadata
│   └── api/dzeck/            # 7 route: status, metrics, samples, logs,
│                             #         control, generate, chat
├── components/dzeck/         # 9 komponen UI khusus DZECK-1
├── components/ui/            # komponen shadcn/ui yang dipakai
├── hooks/use-toast.ts
└── lib/
    ├── instabox.ts           # klien API instabox.sh (server-only)
    ├── dzeck-engine.ts       # engine generation (FastAPI → CLI fallback)
    ├── dzeck-types.ts        # tipe bersama
    ├── dzeck-format.ts       # util format angka/waktu
    └── utils.ts              # cn()
mini-services/
└── dzeck-live/               # mini-service socket.io real-time
```

## Keamanan

- API key instabox **tidak pernah dikirim ke browser** — semua request ke instabox dilakukan dari API routes Next.js (server-side).
- Prompt dibatasi 512 karakter, maks 200 token generation, validasi input di semua route.
- Generation punya timeout (60–110 detik) dan fallback FastAPI → CLI.
