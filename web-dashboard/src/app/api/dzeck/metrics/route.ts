import { NextResponse } from "next/server";
import { ibExec, ibMachine } from "@/lib/instabox";
import type { TrainEvent } from "@/lib/dzeck-types";

export const dynamic = "force-dynamic";

/** Riwayat metrics lengkap (train + val) untuk grafik. */
export async function GET() {
  try {
    const machine = await ibMachine();
    if (!machine || machine.state !== "running") {
      return NextResponse.json({ events: [], machineState: machine?.state ?? "unknown" });
    }
    const exec = await ibExec(
      "tail -n 4000 /data/dzeck-1/logs/metrics.jsonl 2>/dev/null || true",
      25_000
    );
    const events: TrainEvent[] = (exec.stdout ?? "")
      .split("\n")
      .filter(Boolean)
      .map((l) => {
        try {
          return JSON.parse(l) as TrainEvent;
        } catch {
          return null;
        }
      })
      .filter((e): e is TrainEvent => !!e && typeof e.step === "number");
    return NextResponse.json({ events, machineState: "running" });
  } catch (e) {
    return NextResponse.json(
      { events: [], error: e instanceof Error ? e.message : "error" },
      { status: 200 }
    );
  }
}
