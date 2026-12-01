import { NextRequest, NextResponse } from "next/server";
import { runDzeckGenerate } from "@/lib/dzeck-engine";

export const dynamic = "force-dynamic";
export const maxDuration = 120;

/**
 * Chat dengan model DZECK-1 hasil training.
 *
 * DZECK-1 adalah base language model (bukan model instruksi) — ia dilatih
 * murni dengan next-token prediction pada korpus Wikipedia Indonesia.
 * Route ini membangun prompt dari percakapan lalu memanggil engine generation
 * yang sama dengan Playground, sehingga jawaban yang muncul 100% keluaran
 * asli model (tidak ada AI pihak ketiga).
 */

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

interface ChatBody {
  messages?: ChatMessage[];
  mode?: "chat" | "raw";
  max_tokens?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
}

interface ChatResponse {
  ok: boolean;
  output?: string;
  prompt_built?: string;
  gen_seconds?: number;
  meta?: Record<string, unknown>;
  error?: string;
}

const MAX_MESSAGES = 12;
const MAX_PER_MSG = 512;
const MAX_PROMPT_CHARS = 700;

/**
 * Engine generation mengembalikan prompt + lanjutan. Buang echo prompt di
 * awal output (model menulis ulang promptnya secara verbatim / dengan
 * whitespace yang sedikit berbeda hasil decode SentencePiece).
 */
function stripPromptEcho(output: string, prompt: string): string {
  const np = prompt.replace(/\s+/g, " ").trim();
  if (!np) return output;
  let oi = 0; // indeks di output
  let pi = 0; // indeks di prompt ternormalisasi
  let lastWs = false;
  while (oi < output.length && pi < np.length) {
    const ch = output[oi];
    if (/\s/.test(ch)) {
      if (!lastWs && np[pi] === " ") pi++; // collapse whitespace jadi satu spasi
      lastWs = true;
      oi++;
      continue;
    }
    lastWs = false;
    if (ch === np[pi]) {
      oi++;
      pi++;
    } else {
      break; // echo tidak ditemukan — kembalikan output apa adanya
    }
  }
  if (pi >= np.length) return output.slice(oi).replace(/^\s+/, "");
  return output;
}

/** Bangun prompt teks dari riwayat percakapan. */
function buildChatPrompt(messages: ChatMessage[], mode: "chat" | "raw"): string {
  const lastUser = [...messages].reverse().find((m) => m.role === "user");
  if (mode === "raw" || !lastUser) {
    return lastUser?.content ?? "";
  }
  // Mode chat: template sederhana, beberapa turn terakhir sebagai konteks
  const turns = messages.slice(-5);
  let s = "";
  for (const m of turns) {
    const who = m.role === "user" ? "Pengguna" : "DZECK-1";
    s += `${who}: ${m.content.trim()}\n`;
  }
  s += "DZECK-1:";
  if (s.length > MAX_PROMPT_CHARS) s = s.slice(-MAX_PROMPT_CHARS);
  return s.trimEnd();
}

export async function POST(req: NextRequest) {
  let body: ChatBody;
  try {
    body = (await req.json()) as ChatBody;
  } catch {
    return NextResponse.json(
      { ok: false, error: "Body JSON tidak valid" } satisfies ChatResponse,
      { status: 400 }
    );
  }

  const messages = Array.isArray(body.messages) ? body.messages : [];
  if (messages.length === 0 || messages.length > MAX_MESSAGES) {
    return NextResponse.json(
      {
        ok: false,
        error: `Jumlah pesan tidak valid (1-${MAX_MESSAGES})`,
      } satisfies ChatResponse,
      { status: 400 }
    );
  }
  for (const m of messages) {
    if (
      (m.role !== "user" && m.role !== "assistant") ||
      typeof m.content !== "string" ||
      !m.content.trim()
    ) {
      return NextResponse.json(
        { ok: false, error: "Format pesan tidak valid" } satisfies ChatResponse,
        { status: 400 }
      );
    }
  }
  if (messages[messages.length - 1].role !== "user") {
    return NextResponse.json(
      { ok: false, error: "Pesan terakhir harus dari pengguna" } satisfies ChatResponse,
      { status: 400 }
    );
  }

  const mode = body.mode === "raw" ? "raw" : "chat";
  const prompt = buildChatPrompt(
    messages.map((m) => ({
      role: m.role,
      content: m.content.slice(0, MAX_PER_MSG),
    })),
    mode
  );
  if (!prompt.trim()) {
    return NextResponse.json(
      { ok: false, error: "Prompt kosong" } satisfies ChatResponse,
      { status: 400 }
    );
  }

  const maxTokens = Math.min(200, Math.max(10, Math.round(body.max_tokens ?? 80)));
  const temperature = Math.min(2, Math.max(0.1, body.temperature ?? 0.8));
  const topK = Math.min(200, Math.max(0, Math.round(body.top_k ?? 50)));
  const topP = Math.min(1, Math.max(0.1, body.top_p ?? 0.95));

  try {
    const r = await runDzeckGenerate({
      prompt,
      maxTokens,
      temperature,
      topK,
      topP,
    });
    if (!r.ok) {
      return NextResponse.json({
        ok: false,
        error: r.error ?? "Generation gagal",
      } satisfies ChatResponse);
    }
    const cleanOutput = stripPromptEcho(r.output ?? "", prompt);
    return NextResponse.json({
      ok: true,
      output: cleanOutput || r.output,
      prompt_built: prompt,
      gen_seconds: r.genSeconds,
      meta: { engine: r.engine, mode },
    } satisfies ChatResponse);
  } catch (e) {
    return NextResponse.json({
      ok: false,
      error: e instanceof Error ? e.message : "Terjadi error",
    } satisfies ChatResponse);
  }
}
