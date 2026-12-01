import { NextRequest, NextResponse } from "next/server";
import { runDzeckGenerate } from "@/lib/dzeck-engine";
import type { GenerateResponse } from "@/lib/dzeck-types";

export const dynamic = "force-dynamic";
export const maxDuration = 120;

interface GenBody {
  prompt?: string;
  max_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  /** "dzeck" (default) | "pretrained" — bobot open-source GPT-2 Indonesia */
  engine?: string;
}

export async function POST(req: NextRequest) {
  let body: GenBody;
  try {
    body = (await req.json()) as GenBody;
  } catch {
    return NextResponse.json(
      { ok: false, error: "Body JSON tidak valid" } satisfies GenerateResponse,
      { status: 400 }
    );
  }

  const prompt = (body.prompt ?? "").trim().slice(0, 512);
  if (!prompt) {
    return NextResponse.json(
      { ok: false, error: "Prompt kosong" } satisfies GenerateResponse,
      { status: 400 }
    );
  }
  const maxTokens = Math.min(200, Math.max(5, Math.round(body.max_tokens ?? 80)));
  const temperature = Math.min(2, Math.max(0.1, body.temperature ?? 0.8));
  const topK = Math.min(200, Math.max(0, Math.round(body.top_k ?? 50)));
  const topP = Math.min(1, Math.max(0.1, body.top_p ?? 0.95));

  const engine = body.engine === "pretrained" ? "pretrained" : "dzeck";

  try {
    const r = await runDzeckGenerate({
      prompt,
      maxTokens,
      temperature,
      topK,
      topP,
      engine,
    });
    if (!r.ok) {
      return NextResponse.json({
        ok: false,
        error: r.error ?? "Generation gagal",
      } satisfies GenerateResponse);
    }
    return NextResponse.json({
      ok: true,
      output: r.output,
      prompt,
      gen_seconds: r.genSeconds,
      meta: { engine: r.engine },
    } satisfies GenerateResponse);
  } catch (e) {
    return NextResponse.json({
      ok: false,
      error: e instanceof Error ? e.message : "Terjadi error",
    } satisfies GenerateResponse);
  }
}
