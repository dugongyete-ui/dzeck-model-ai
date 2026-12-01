"use client";

import {
  Activity,
  Cpu,
  Database,
  Gauge,
  TrendingDown,
} from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import type { DzeckStatusResponse, TrainEvent } from "@/lib/dzeck-types";
import { fmtCompact, fmtDuration, fmtNum, fmtPct, fmtPpl } from "@/lib/dzeck-format";

interface Props {
  status: DzeckStatusResponse | null;
  latest: TrainEvent | null;
  lastVal: TrainEvent | null;
}

function StatCard({
  icon,
  label,
  value,
  sub,
  accent = "text-emerald-400",
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  sub: string;
  accent?: string;
}) {
  return (
    <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
      <CardContent className="p-4">
        <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-wider text-zinc-400">
          <span className={accent}>{icon}</span>
          {label}
        </div>
        <div className="mt-2 font-mono text-2xl font-bold tabular-nums text-zinc-50">
          {value}
        </div>
        <div className="mt-1 text-xs text-zinc-500">{sub}</div>
      </CardContent>
    </Card>
  );
}

export function StatCards({ status, latest, lastVal }: Props) {
  const tr = status?.training ?? null;
  const progress =
    tr?.max_steps && tr?.step ? Math.min(1, tr.step / tr.max_steps) : 0;

  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
      <Card className="col-span-2 border-zinc-800 bg-zinc-900/60 shadow-none md:col-span-3 xl:col-span-2">
        <CardContent className="p-4">
          <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wider text-zinc-400">
            <span className="flex items-center gap-2">
              <Activity className="size-3.5 text-emerald-400" />
              Progres Training
            </span>
            <span className="font-mono text-zinc-300">
              {tr?.step ?? 0} / {tr?.max_steps ?? "—"}
            </span>
          </div>
          <Progress
            value={progress * 100}
            className="mt-3 h-2 bg-zinc-800 [&>div]:bg-emerald-500"
          />
          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-zinc-500">
            <span>
              Epoch:{" "}
              <span className="font-mono text-zinc-300">{tr?.epoch ?? 0}</span>
            </span>
            <span>
              Token dilihat:{" "}
              <span className="font-mono text-zinc-300">
                {fmtCompact(tr?.tokens_seen)}
              </span>
            </span>
            <span>
              ETA:{" "}
              <span className="font-mono text-zinc-300">
                {fmtDuration(tr?.eta_seconds)}
              </span>
            </span>
          </div>
        </CardContent>
      </Card>

      <StatCard
        icon={<TrendingDown className="size-3.5" />}
        label="Train Loss"
        value={fmtNum(tr?.loss ?? latest?.loss)}
        sub={latest?.lr ? `lr ${latest.lr.toExponential(1)}` : "cross entropy"}
      />
      <StatCard
        icon={<Gauge className="size-3.5" />}
        label="Val Loss"
        value={fmtNum(tr?.val_loss ?? lastVal?.val_loss)}
        sub={
          tr?.best_val_loss !== undefined && tr?.best_val_loss !== null
            ? `terbaik ${fmtNum(tr?.best_val_loss)}`
            : lastVal
              ? `validasi step ${lastVal.step}`
              : "belum validasi"
        }
        accent="text-teal-400"
      />
      <StatCard
        icon={<Gauge className="size-3.5" />}
        label="Perplexity"
        value={fmtPpl(tr?.val_ppl ?? lastVal?.val_ppl)}
        sub="semakin kecil semakin baik"
        accent="text-teal-400"
      />
      <StatCard
        icon={<Cpu className="size-3.5" />}
        label="Throughput"
        value={latest?.tps ? fmtCompact(latest.tps) + "/s" : "—"}
        sub={
          latest?.sec_per_step
            ? `${latest.sec_per_step}s / step`
            : "token per detik"
        }
        accent="text-amber-400"
      />
      <StatCard
        icon={<Database className="size-3.5" />}
        label="RAM Proses"
        value={tr?.ram_mb ? tr.ram_mb + " MB" : "—"}
        sub={
          status?.sys
            ? `mesin ${fmtPct(status.sys.mem_used_mb / status.sys.mem_total_mb, 0)} terpakai`
            : "penggunaan memori"
        }
        accent="text-rose-400"
      />
    </div>
  );
}
