import { NextResponse } from "next/server";
import { ibExec, ibMachine } from "@/lib/instabox";
import type { SampleEvent } from "@/lib/dzeck-types";

export const dynamic = "force-dynamic";

/** Contoh teks yang dihasilkan model selama training (timeline kualitas). */
export async function GET() {
  try {
    const machine = await ibMachine();
    if (!machine || machine.state !== "running") {
      return NextResponse.json({ samples: [], machineState: machine?.state ?? "unknown" });
    }
    const exec = await ibExec(
      "tail -n 120 /data/dzeck-1/logs/samples.jsonl 2>/dev/null || true",
      25_000
    );
    const samples: SampleEvent[] = (exec.stdout ?? "")
      .split("\n")
      .filter(Boolean)
      .map((l) => {
        try {
          return JSON.parse(l) as SampleEvent;
        } catch {
          return null;
        }
      })
      .filter((s): s is SampleEvent => !!s && typeof s.step === "number");
    return NextResponse.json({ samples, machineState: "running" });
  } catch (e) {
    return NextResponse.json(
      { samples: [], error: e instanceof Error ? e.message : "error" },
      { status: 200 }
    );
  }
}
