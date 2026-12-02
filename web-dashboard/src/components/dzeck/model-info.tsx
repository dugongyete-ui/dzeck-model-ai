"use client";

import { Brain, FileText, Layers, Scale } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import type { DzeckStatusResponse } from "@/lib/dzeck-types";
import { fmtBytes, fmtCompact } from "@/lib/dzeck-format";

interface Props {
  status: DzeckStatusResponse | null;
}

export function ModelInfo({ status }: Props) {
  const tr = status?.training;
  const params = tr?.params;
  const isV2 = (tr?.vocab_size ?? 50257) > 10000;
  const ckpts = status?.checkpoints ?? [];
  const evalData = status?.eval as
    | {
        val?: { perplexity?: number; loss?: number };
        kesimpulan?: string;
        engine?: string;
        perbandingan_v1?: { val_perplexity?: number } | null;
        kurva?: { catatan?: string; indikasi_overfitting?: boolean };
      }
    | null
    | undefined;

  const specs: { label: string; value: string }[] = isV2
    ? [
        { label: "Arsitektur", value: "GPT-2 decoder-only (merge)" },
        { label: "Layers", value: String(tr?.layers ?? 12) },
        { label: "Attention heads", value: String(tr?.heads ?? 12) },
        { label: "Embedding dim", value: String(tr?.embed_dim ?? 768) },
        { label: "Context length", value: `${tr?.context_len ?? 512} (max 1024)` },
        { label: "Vocabulary", value: `${fmtCompact(tr?.vocab_size ?? 50257)} (byte-BPE GPT-2)` },
        {
          label: "Parameter",
          value: params
            ? `${(params / 1e6).toFixed(1)} juta (FP32 ${((params * 4) / 1024 / 1024).toFixed(0)} MB)`
            : "124,4 juta",
        },
        { label: "Optimizer", value: "AdamW (lr 5e-5) + cosine + warmup" },
        { label: "Backbone", value: "GPT-2 Indonesian open-source (MIT)" },
      ]
    : [
        { label: "Arsitektur", value: "Decoder-only Transformer" },
        { label: "Layers", value: String(tr?.layers ?? 4) },
        { label: "Attention heads", value: String(tr?.heads ?? 4) },
        { label: "Embedding dim", value: String(tr?.embed_dim ?? 192) },
        { label: "Context length", value: String(tr?.context_len ?? 256) },
        { label: "Vocabulary (BPE)", value: fmtCompact(tr?.vocab_size ?? 8000) },
        {
          label: "Parameter",
          value: params
            ? `${(params / 1e6).toFixed(2)} juta (FP32 ${((params * 4) / 1024 / 1024).toFixed(1)} MB)`
            : "3,36 juta",
        },
        { label: "Optimizer", value: "AdamW + cosine + warmup" },
        { label: "Init", value: "Acak penuh (std 0.02) — tanpa pretrained" },
      ];

  return (
    <div className="grid gap-3 lg:grid-cols-2">
      <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <Brain className="size-4 text-emerald-400" />
            Model Card — DZECK-1 {isV2 ? "v2 (merge GPT-2)" : "v1 (dari nol)"}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-x-6 gap-y-1 sm:grid-cols-2">
            {specs.map((s) => (
              <div
                key={s.label}
                className="flex items-center justify-between gap-2 border-b border-zinc-800/60 py-1.5 text-xs"
              >
                <span className="text-zinc-500">{s.label}</span>
                <span className="text-right font-mono text-zinc-300">
                  {s.value}
                </span>
              </div>
            ))}
          </div>
          <div className="mt-3 rounded-md border border-emerald-900/50 bg-emerald-950/20 p-2.5 text-[11px] leading-relaxed text-emerald-300/80">
            {isV2 ? (
              <>
                <span className="font-semibold text-emerald-300">
                  Satu model, dua fase:
                </span>{" "}
                v1 dilatih 100% dari nol (selesai, 10.000 step, val ppl 53,0),
                lalu v2 menggabungkan backbone GPT-2 Indonesian 124M
                (open-source, MIT) dan{" "}
                <span className="font-semibold text-emerald-300">
                  melanjutkan training-nya
                </span>{" "}
                pada korpus Wikipedia Indonesia (CC BY-SA) yang sama — bukan
                model terpisah.
              </>
            ) : (
              <>
                DZECK-1 v1: tokenizer BPE dari korpus sendiri, bobot dari
                inisialisasi acak, pretraining next-token prediction murni di
                CPU. v2 (merge GPT-2 Indonesian, MIT) menunggu server.
              </>
            )}
          </div>
        </CardContent>
      </Card>

      <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <Layers className="size-4 text-amber-400" />
            Checkpoint & Hasil Evaluasi
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div>
            <div className="mb-1.5 flex items-center gap-1.5 text-[11px] uppercase tracking-wide text-zinc-500">
              <Scale className="size-3" /> Checkpoint tersimpan
            </div>
            {ckpts.length === 0 ? (
              <div className="text-xs text-zinc-600">
                Belum ada checkpoint — muncul otomatis saat training berjalan.
              </div>
            ) : (
              <ScrollArea className="max-h-28">
                <div className="space-y-1">
                  {ckpts.map((c) => (
                    <div
                      key={c.name}
                      className="flex items-center justify-between rounded border border-zinc-800 bg-zinc-950/60 px-2 py-1 font-mono text-[11px]"
                    >
                      <span className="text-zinc-300">{c.name}</span>
                      <span className="text-zinc-500">{fmtBytes(c.sizeBytes)}</span>
                    </div>
                  ))}
                </div>
              </ScrollArea>
            )}
          </div>
          <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-2.5 text-xs">
            <div className="mb-1 flex items-center gap-1.5 text-[11px] uppercase tracking-wide text-zinc-500">
              <FileText className="size-3" /> Evaluasi perplexity
            </div>
            {evalData?.val ? (
              <div className="space-y-1 text-zinc-400">
                <div>
                  {evalData.engine ? `${evalData.engine} · ` : ""}
                  Val perplexity:{" "}
                  <span className="font-mono text-teal-400">
                    {evalData.val.perplexity}
                  </span>{" "}
                  · val loss:{" "}
                  <span className="font-mono text-teal-400">
                    {evalData.val.loss}
                  </span>
                </div>
                {evalData.perbandingan_v1?.val_perplexity !== undefined &&
                  evalData.perbandingan_v1.val_perplexity !== null && (
                    <div className="text-zinc-500">
                      Pembanding v1 (dari nol, 3,36 jt param): val ppl{" "}
                      <span className="font-mono text-zinc-400">
                        {evalData.perbandingan_v1.val_perplexity}
                      </span>
                    </div>
                  )}
                {evalData.kesimpulan && (
                  <div className="text-zinc-500">{evalData.kesimpulan}</div>
                )}
              </div>
            ) : (
              <div className="text-zinc-600">
                Evaluasi v2 (val set, tokenizer GPT-2) dijalankan otomatis atau
                lewat tombol{" "}
                <code className="rounded bg-zinc-800 px-1 py-0.5 font-mono text-[11px] text-zinc-300">
                  python -m src.evaluate_v2
                </code>{" "}
                di mesin.
              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
