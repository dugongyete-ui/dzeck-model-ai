import { NextRequest, NextResponse } from "next/server";
import { ibEnsureRunning, ibExec, ibMachine, ibStopMachine } from "@/lib/instabox";
import type { ControlResponse } from "@/lib/dzeck-types";

export const dynamic = "force-dynamic";
export const maxDuration = 120;

/** Kirim notifikasi ke mini-service dzeck-live (muncul di konsol real-time semua browser). */
function notifyLive(message: string) {
  void fetch(`${process.env.DZECK_LIVE_URL ?? "http://127.0.0.1:3031"}/notify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
    signal: AbortSignal.timeout(2500),
  }).catch(() => {
    /* service real-time tidak aktif — abaikan */
  });
}

interface ControlBody {
  action:
    | "ensure_machine"
    | "start_pipeline"
    | "start_training"
    | "stop_training"
    | "start_api"
    | "restart_training"
    | "stop_machine"
    | "run_eval";
}

export async function POST(req: NextRequest) {
  let body: ControlBody;
  try {
    body = (await req.json()) as ControlBody;
  } catch {
    return NextResponse.json(
      { ok: false, message: "Body JSON tidak valid" } satisfies ControlResponse,
      { status: 400 }
    );
  }

  try {
    // --- aksi yang tidak butuh mesin running ---
    if (body.action === "ensure_machine") {
      const m = await ibEnsureRunning();
      notifyLive(
        m?.state === "running"
          ? "Kontrol: nyalakan mesin — mesin Linux siap"
          : `Kontrol: nyalakan mesin — belum siap (state: ${m?.state ?? "?"})`
      );
      return NextResponse.json({
        ok: m?.state === "running",
        action: body.action,
        message:
          m?.state === "running"
            ? "Mesin Linux siap"
            : `Mesin belum siap (state: ${m?.state ?? "tidak diketahui"})`,
        machineState: m?.state,
      } satisfies ControlResponse);
    }

    if (body.action === "stop_training") {
      const m = await ibMachine();
      if (m?.state !== "running") {
        return NextResponse.json({
          ok: true,
          action: body.action,
          message: "Mesin tidak aktif — training pasti sudah berhenti",
        } satisfies ControlResponse);
      }
      await ibExec("mkdir -p /data/dzeck-1/control && touch /data/dzeck-1/control/stop", 15_000);
      notifyLive("Kontrol: stop training — sinyal stop terkirim, checkpoint akan tersimpan");
      return NextResponse.json({
        ok: true,
        action: body.action,
        message: "Sinyal stop terkirim — checkpoint akan tersimpan rapi",
      } satisfies ControlResponse);
    }

    // --- aksi yang butuh mesin running ---
    if (body.action === "stop_machine") {
      const m = await ibMachine();
      if (m?.state !== "running") {
        return NextResponse.json({
          ok: true,
          action: body.action,
          message: `Mesin sudah tidak running (state: ${m?.state ?? "?"})`,
        } satisfies ControlResponse);
      }
      const ok = await ibStopMachine();
      notifyLive(
        ok
          ? "Kontrol: matikan mesin — mesin dimatikan (data & checkpoint aman)"
          : "Kontrol: matikan mesin — gagal, coba lagi"
      );
      return NextResponse.json({
        ok,
        action: body.action,
        message: ok
          ? "Mesin dimatikan (data & checkpoint aman di /data)"
          : "Gagal mematikan mesin — coba lagi",
      } satisfies ControlResponse);
    }

    const m = await ibEnsureRunning();
    if (m?.state !== "running") {
      return NextResponse.json({
        ok: false,
        action: body.action,
        message: `Mesin belum bisa dinyalakan (state: ${m?.state ?? "?"}). Coba lagi sebentar.`,
        machineState: m?.state,
      } satisfies ControlResponse);
    }

    switch (body.action) {
      case "start_pipeline": {
        await ibExec(
          "cd /data/dzeck-1 && rm -f control/stop && (nohup bash scripts/pipeline_v2.sh > logs/pipeline.log 2>&1 &) && sleep 2 && pgrep -f 'pipeline_v2|src.train_v2|pretrained_setup' >/dev/null && echo PIPELINE_STARTED",
          20_000
        );
        notifyLive("Kontrol: mulai pipeline v2 (backbone GPT-2 → continued pretraining)");
        return NextResponse.json({
          ok: true,
          action: body.action,
          message: "Pipeline v2 dimulai: backbone GPT-2 → continued pretraining (cek status)",
        } satisfies ControlResponse);
      }
      case "start_training":
      case "restart_training": {
        const exec = await ibExec(
          "cd /data/dzeck-1 && bash scripts/train_v2.sh --resume && sleep 2 && pgrep -f src.train_v2 >/dev/null && echo TRAIN_STARTED",
          20_000
        );
        const started = (exec.stdout ?? "").includes("TRAIN_STARTED");
        notifyLive(
          started
            ? "Kontrol: lanjutkan training v2 — resume dari checkpoint terakhir"
            : "Kontrol: lanjutkan training v2 — gagal mulai, cek log di server"
        );
        return NextResponse.json({
          ok: started,
          action: body.action,
          message: started
            ? "Training v2 dilanjutkan dari checkpoint"
            : "Training v2 gagal mulai — cek log di server",
        } satisfies ControlResponse);
      }
      case "start_api": {
        await ibExec("cd /data/dzeck-1 && bash scripts/start_api.sh", 20_000);
        notifyLive("Kontrol: nyalakan API FastAPI (127.0.0.1:8000 di mesin)");
        return NextResponse.json({
          ok: true,
          action: body.action,
          message: "API inference FastAPI dijalankan di mesin (127.0.0.1:8000)",
        } satisfies ControlResponse);
      }
      case "run_eval": {
        // evaluasi v2 (perplexity val set, tokenizer GPT-2) di background
        // — hasil di logs/eval_v2.json
        await ibExec(
          "cd /data/dzeck-1 && (nohup ./venv/bin/python -m src.evaluate_v2 > logs/eval_v2_run.log 2>&1 &) && echo EVAL_STARTED",
          20_000
        );
        notifyLive("Kontrol: evaluasi perplexity v2 dijalankan (logs/eval_v2.json)");
        return NextResponse.json({
          ok: true,
          action: body.action,
          message: "Evaluasi perplexity v2 dijalankan (logs/eval_v2.json)",
        } satisfies ControlResponse);
      }
      default:
        return NextResponse.json(
          { ok: false, message: `Aksi tidak dikenal: ${body.action}` } satisfies ControlResponse,
          { status: 400 }
        );
    }
  } catch (e) {
    return NextResponse.json(
      {
        ok: false,
        message: e instanceof Error ? e.message : "Terjadi error",
      } satisfies ControlResponse,
      { status: 200 }
    );
  }
}
