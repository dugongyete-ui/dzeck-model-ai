import { NextResponse } from "next/server";
import { ibExec, ibMachine } from "@/lib/instabox";
import type {
  DzeckStatusResponse,
  TrainEvent,
  TrainingStatus,
} from "@/lib/dzeck-types";

export const dynamic = "force-dynamic";

function safeJson<T>(text: string | undefined, fallback: T): T {
  if (!text) return fallback;
  try {
    const v = JSON.parse(text);
    return (v ?? fallback) as T;
  } catch {
    return fallback;
  }
}

export async function GET() {
  try {
    const machine = await ibMachine();

    // Mesin tidak running: tidak bisa exec — kembalikan info mesin saja.
    if (!machine || machine.state !== "running") {
      const body: DzeckStatusResponse = {
        machine: machine
          ? {
              state: machine.state,
              name: machine.name,
              vcpus: machine.spec?.vcpus,
              memMiB: machine.spec?.memMiB,
              runStartedAt: machine.runStartedAt,
              maxRunMinutes: machine.maxRunMinutes,
              cooldownUntil: null,
            }
          : null,
        training: null,
        proc: { training: false, api: false, prepare: false },
        sys: null,
        load: null,
        tail: [],
        checkpoints: [],
        eval: null,
        pipeline: { dataset: false, tokenizer: false, bins: false },
        error: null,
      };
      return NextResponse.json(body);
    }

    // Sisa waktu run (paket free: max 120 menit per run)
    let runMinutesLeft: number | null = null;
    if (machine.runStartedAt && machine.maxRunMinutes) {
      const elapsed =
        (Date.now() - new Date(machine.runStartedAt).getTime()) / 60000;
      runMinutesLeft = Math.max(0, Math.round(machine.maxRunMinutes - elapsed));
    }

    const exec = await ibExec(
      "bash /data/dzeck-1/scripts/status_probe.sh",
      25_000
    );
    const out = exec.stdout ?? "";

    const section = (name: string): string => {
      const re = new RegExp(`===${name}===\\n([\\s\\S]*?)(?=\\n===|$)`);
      const m = out.match(re);
      return m ? m[1] : "";
    };

    const training: TrainingStatus | null = safeJson<TrainingStatus | null>(
      section("STATUS").trim() || undefined,
      null
    );

    const procLines = section("PROC").trim().split("\n");
    const proc = {
      training: procLines.some((l) => l.includes("training:yes")),
      api: procLines.some((l) => l.includes("api:yes")),
      prepare: procLines.some((l) => l.includes("prepare:yes")),
    };

    const sysLines = section("SYS").trim().split("\n").filter(Boolean);
    const sys = safeJson<DzeckStatusResponse["sys"]>(sysLines[0], null) ?? null;
    const disk = safeJson<DzeckStatusResponse["sys"]>(sysLines[1], null);
    if (sys && disk) Object.assign(sys, disk);
    const load = sysLines[2] ?? null;

    const tail: TrainEvent[] = section("TAIL")
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((l) => safeJson<TrainEvent>(l, { type: "train", step: 0 }))
      .filter((e) => e && e.step > 0)
      .slice(-4);

    const checkpoints = section("CKPT")
      .trim()
      .split("\n")
      .filter((l) => l.includes(":"))
      .map((l) => {
        const idx = l.lastIndexOf(":");
        return {
          name: l.slice(0, idx).trim(),
          sizeBytes: parseInt(l.slice(idx + 1), 10) || 0,
        };
      });

    const evalRaw = section("EVAL").trim();
    const evalData =
      evalRaw && evalRaw !== "null"
        ? safeJson<Record<string, unknown>>(evalRaw, {})
        : null;

    const pipeLines = section("PIPE").trim().split("\n").filter(Boolean);
    const pipeJsonLines = pipeLines.filter((l) => l.startsWith("{"));
    const binMeta = pipeJsonLines[0]
      ? safeJson<Record<string, number>>(pipeJsonLines[0], {})
      : {};
    const dsMeta = pipeJsonLines[1]
      ? safeJson<Record<string, string | number>>(pipeJsonLines[1], {})
      : {};

    const body: DzeckStatusResponse = {
      machine: {
        state: machine.state,
        name: machine.name,
        vcpus: machine.spec?.vcpus,
        memMiB: machine.spec?.memMiB,
        diskGiB: machine.spec?.persistentDiskGiB,
        runStartedAt: machine.runStartedAt,
        maxRunMinutes: machine.maxRunMinutes,
        runMinutesLeft,
        cooldownUntil: null,
      },
      training,
      proc,
      sys,
      load,
      tail,
      checkpoints,
      eval: evalData,
      pipeline: {
        dataset: pipeLines.includes("dataset:yes"),
        tokenizer: pipeLines.includes("tokenizer:yes"),
        bins: pipeLines.includes("bins:yes"),
        bin_meta: binMeta,
        dataset_meta: dsMeta as Record<string, string>,
        fetch_running: proc.prepare,
      },
      error: exec.exitCode !== 0 ? exec.stderr?.slice(0, 300) : null,
    };
    return NextResponse.json(body);
  } catch (e) {
    return NextResponse.json(
      {
        machine: null,
        training: null,
        proc: { training: false, api: false, prepare: false },
        sys: null,
        load: null,
        tail: [],
        checkpoints: [],
        eval: null,
        pipeline: { dataset: false, tokenizer: false, bins: false },
        error: e instanceof Error ? e.message : "unknown error",
      } satisfies DzeckStatusResponse,
      { status: 200 }
    );
  }
}
