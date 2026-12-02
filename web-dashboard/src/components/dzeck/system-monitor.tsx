"use client";

import { CheckCircle2, Circle, Cpu, HardDrive, MemoryStick } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import type { DzeckStatusResponse } from "@/lib/dzeck-types";
import { fmtCompact } from "@/lib/dzeck-format";

interface Props {
  status: DzeckStatusResponse | null;
}

function PhaseRow({
  done,
  label,
  detail,
}: {
  done: boolean;
  label: string;
  detail?: string;
}) {
  return (
    <div className="flex items-start gap-2 text-xs">
      {done ? (
        <CheckCircle2 className="mt-0.5 size-3.5 shrink-0 text-emerald-400" />
      ) : (
        <Circle className="mt-0.5 size-3.5 shrink-0 text-zinc-600" />
      )}
      <div className="min-w-0">
        <div className={done ? "text-zinc-300" : "text-zinc-500"}>{label}</div>
        {detail && (
          <div className="truncate text-[11px] text-zinc-600">{detail}</div>
        )}
      </div>
    </div>
  );
}

export function SystemMonitor({ status }: Props) {
  const sys = status?.sys;
  const p = status?.pipeline;
  const machine = status?.machine;
  const memPct = sys ? sys.mem_used_mb / sys.mem_total_mb : 0;
  const diskPct = sys ? sys.disk_used_mb / sys.disk_total_mb : 0;

  return (
    <div className="grid gap-3 md:grid-cols-2">
      <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <Cpu className="size-4 text-rose-400" />
            Monitor Sistem Linux
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3 text-xs">
          <div>
            <div className="mb-1 flex justify-between text-zinc-400">
              <span className="flex items-center gap-1.5">
                <MemoryStick className="size-3" /> RAM
              </span>
              <span className="font-mono text-zinc-300">
                {sys
                  ? `${(sys.mem_used_mb / 1024).toFixed(1)} / ${(sys.mem_total_mb / 1024).toFixed(1)} GB`
                  : "—"}
              </span>
            </div>
            <Progress value={memPct * 100} className="h-1.5 bg-zinc-800 [&>div]:bg-rose-500" />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-zinc-400">
              <span className="flex items-center gap-1.5">
                <HardDrive className="size-3" /> Disk /data
              </span>
              <span className="font-mono text-zinc-300">
                {sys
                  ? `${(sys.disk_used_mb / 1024).toFixed(1)} / ${(sys.disk_total_mb / 1024).toFixed(1)} GB`
                  : "—"}
              </span>
            </div>
            <Progress value={diskPct * 100} className="h-1.5 bg-zinc-800 [&>div]:bg-amber-500" />
          </div>
          <div className="grid grid-cols-2 gap-2 pt-1">
            <div className="rounded border border-zinc-800 bg-zinc-950/60 p-2">
              <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                CPU
              </div>
              <div className="font-mono text-zinc-300">
                {machine?.vcpus ?? "—"} vCPU · load {status?.load ?? "—"}
              </div>
            </div>
            <div className="rounded border border-zinc-800 bg-zinc-950/60 p-2">
              <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                Korpus
              </div>
              <div className="font-mono text-zinc-300">
                {fmtCompact(p?.bin_meta?.train_tokens as number | undefined)}{" "}
                token train
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
            <CheckCircle2 className="size-4 text-emerald-400" />
            Checklist Fase DZECK-1
          </CardTitle>
        </CardHeader>
        <CardContent className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          <PhaseRow done label="F1 · Inspeksi sistem" detail="Debian 13 · 4 vCPU · 8 GB" />
          <PhaseRow
            done={p?.dataset ?? false}
            label="F3 · Dataset pipeline"
            detail={
              p?.dataset_meta?.n_docs_train
                ? `${fmtCompact(Number(p.dataset_meta.n_docs_train))} dok train · CC BY-SA`
                : "unduh + bersih + split"
            }
          />
          <PhaseRow
            done={p?.tokenizer ?? false}
            label="F4 · Tokenizer BPE"
            detail={
              p?.bin_meta?.vocab_size
                ? `vocab ${fmtCompact(Number(p.bin_meta.vocab_size))}`
                : "SentencePiece"
            }
          />
          <PhaseRow
            done={(status?.checkpoints?.length ?? 0) > 0}
            label="F5-6 · Model + training"
            detail="Transformer 4L/4H/192d dari nol"
          />
          <PhaseRow
            done={(status?.tail?.filter((e) => e.type === "val").length ?? 0) > 0}
            label="F7 · Evaluasi & validasi"
            detail="perplexity + deteksi overfit"
          />
          <PhaseRow
            done={(status?.checkpoints?.length ?? 0) > 0}
            label="F8 · Generation engine"
            detail="temperature / top-k / top-p"
          />
          <PhaseRow
            done={status?.proc.api ?? false}
            label="F9 · REST API FastAPI"
            detail="/health · /generate"
          />
          <PhaseRow done label="F10 · Dokumentasi" detail="README.md lengkap" />
          <PhaseRow done label="F2 · Environment" detail="PyTorch CPU + venv" />
          <PhaseRow
            done={(status?.checkpoints ?? []).some((c) => c.name.startsWith("v2/"))}
            label="F11 · v2 merge GPT-2 124M"
            detail="backbone MIT + continued pretraining"
          />
        </CardContent>
      </Card>
    </div>
  );
}
