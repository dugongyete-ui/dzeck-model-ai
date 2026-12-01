import { NextResponse } from "next/server";
import { ibExec, ibMachine } from "@/lib/instabox";
import type { LogLine } from "@/lib/dzeck-types";

export const dynamic = "force-dynamic";

/** File log di mesin yang dibaca (fallback bila websocket real-time tidak tersedia). */
const FILES: { key: string; file: string; source: string; lines: number }[] = [
  { key: "train_console", file: "logs/train_console.log", source: "train", lines: 150 },
  { key: "pipeline", file: "logs/pipeline.log", source: "pipeline", lines: 40 },
  { key: "eval_run", file: "logs/eval_run.log", source: "eval", lines: 40 },
  { key: "prepare", file: "logs/prepare.log", source: "data", lines: 30 },
];

/** Baris log terakhir dari mesin — dipakai dashboard saat mode polling. */
export async function GET() {
  try {
    const machine = await ibMachine();
    if (!machine || machine.state !== "running") {
      return NextResponse.json({
        logs: [],
        machineState: machine?.state ?? "unknown",
      });
    }
    const parts: string[] = ["cd /data/dzeck-1 2>/dev/null || exit 0"];
    for (const f of FILES) {
      parts.push(`echo "=F=${f.key}=1"; tail -n ${f.lines} ${f.file} 2>/dev/null`);
    }
    parts.push('echo "=ENDALL=1"');
    const exec = await ibExec(parts.join("\n"), 25_000);
    const out = exec.stdout ?? "";

    const logs: LogLine[] = [];
    const ts = new Date().toISOString();
    let source = "";
    for (const line of out.split("\n")) {
      const m = line.match(/^=F=(\w+)=1$/);
      if (m) {
        source = FILES.find((f) => f.key === m[1])?.source ?? "";
        continue;
      }
      if (line === "=ENDALL=1") break;
      if (!source || !line.trim()) continue;
      logs.push({ source, line: line.slice(0, 2000), ts });
    }
    return NextResponse.json({ logs, machineState: "running" });
  } catch (e) {
    return NextResponse.json({
      logs: [],
      machineState: "error",
      error: e instanceof Error ? e.message : "error",
    });
  }
}
