"use client";

import { useState } from "react";
import {
  Loader2,
  Play,
  Power,
  ServerCog,
  Square,
  Terminal,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import type { ControlResponse, DzeckStatusResponse } from "@/lib/dzeck-types";

interface Props {
  status: DzeckStatusResponse | null;
  onActionDone: () => void;
  toast: (msg: string, ok: boolean) => void;
}

export function Controls({ status, onActionDone, toast }: Props) {
  const [busy, setBusy] = useState<string | null>(null);
  const machineState = status?.machine?.state ?? "unknown";
  const machineRunning = machineState === "running";
  const trainingProc = status?.proc.training ?? false;
  const fetchRunning = status?.proc.prepare ?? false;
  const trState = status?.training?.state;
  const trainingDone = trState === "completed";
  const hasCkpt = (status?.checkpoints?.length ?? 0) > 0;
  const canResume =
    machineRunning && !trainingProc && !fetchRunning && hasCkpt && !trainingDone;
  const canStart =
    machineRunning && !trainingProc && !fetchRunning && !trainingDone;

  async function act(action: string) {
    setBusy(action);
    try {
      const res = await fetch("/api/dzeck/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      });
      const data = (await res.json()) as ControlResponse;
      toast(data.message, data.ok);
      onActionDone();
    } catch (e) {
      toast(e instanceof Error ? e.message : "Gagal terhubung", false);
    } finally {
      setBusy(null);
    }
  }

  const btn = "h-9 gap-1.5 text-xs font-medium";

  return (
    <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center justify-between text-sm font-semibold text-zinc-200">
          <span className="flex items-center gap-2">
            <ServerCog className="size-4 text-emerald-400" />
            Kontrol Mesin & Training
          </span>
          <Badge
            variant="outline"
            className={
              machineRunning
                ? "border-emerald-700 bg-emerald-950/50 text-emerald-400"
                : "border-amber-700 bg-amber-950/50 text-amber-400"
            }
          >
            {machineRunning
              ? "mesin aktif"
              : machineState === "paused"
                ? "mesin dijeda"
                : "mesin mati"}
          </Badge>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="grid grid-cols-2 gap-2">
          {canStart && (
            <Button
              onClick={() => act("start_pipeline")}
              disabled={busy !== null}
              className={`${btn} col-span-2 bg-emerald-600 text-white hover:bg-emerald-500`}
            >
              {busy === "start_pipeline" ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Play className="size-3.5" />
              )}
              Mulai Pipeline Lengkap
            </Button>
          )}
          {canResume && (
            <Button
              onClick={() => act("start_training")}
              disabled={busy !== null}
              className={`${btn} col-span-2 bg-teal-600 text-white hover:bg-teal-500`}
            >
              {busy === "start_training" ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Terminal className="size-3.5" />
              )}
              Lanjutkan Training (Resume)
            </Button>
          )}
          {trainingProc && (
            <Button
              onClick={() => act("stop_training")}
              disabled={busy !== null}
              className={`${btn} col-span-2 bg-rose-600 text-white hover:bg-rose-500`}
            >
              {busy === "stop_training" ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Square className="size-3.5" />
              )}
              Stop Training (simpan checkpoint)
            </Button>
          )}
          {!machineRunning && (
            <Button
              onClick={() => act("ensure_machine")}
              disabled={busy !== null}
              className={`${btn} col-span-2 bg-amber-600 text-white hover:bg-amber-500`}
            >
              {busy === "ensure_machine" ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Power className="size-3.5" />
              )}
              Nyalakan Mesin Linux
            </Button>
          )}
          <Button
            onClick={() => act("start_api")}
            disabled={busy !== null || !machineRunning}
            variant="outline"
            className={`${btn} border-zinc-700 bg-transparent text-zinc-300 hover:bg-zinc-800`}
          >
            {busy === "start_api" ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <ServerCog className="size-3.5" />
            )}
            Nyalakan API FastAPI
          </Button>
          <div className="flex items-center justify-center rounded-md border border-zinc-800 bg-zinc-950/60 px-2 text-[11px] text-zinc-500">
            {status?.proc.api ? (
              <span className="text-emerald-400">API inference: aktif</span>
            ) : (
              <span>API inference: mati</span>
            )}
          </div>
        </div>

        <div className="rounded-md border border-zinc-800 bg-zinc-950/60 p-2.5 text-[11px] leading-relaxed text-zinc-500">
          {fetchRunning && (
            <div className="mb-1 flex items-center gap-1.5 text-amber-400">
              <Loader2 className="size-3 animate-spin" />
              Pipeline dataset sedang berjalan...
            </div>
          )}
          {trainingDone && (
            <div className="mb-1 text-emerald-400">
              Training selesai. Model siap dipakai di playground di bawah.
            </div>
          )}
          <div>
            Run limit mesin:{" "}
            <span className="font-mono text-zinc-300">
              {status?.machine?.runMinutesLeft !== null &&
              status?.machine?.runMinutesLeft !== undefined
                ? `${status.machine.runMinutesLeft} menit tersisa`
                : machineRunning
                  ? "—"
                  : "tidak berlaku (mesin mati)"}
            </span>
            . Mesin mati otomatis setelah limit; klik &quot;Lanjutkan
            Training&quot; untuk resume dari checkpoint.
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
