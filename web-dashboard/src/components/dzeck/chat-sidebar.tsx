"use client";

import { useEffect, useRef, useState } from "react";
import { BrainCircuit, Eraser, Loader2, Send, Settings2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import type { ChatApiResponse, ChatMessage } from "@/lib/dzeck-types";

const SARAN = [
  "hai anda siapa",
  "model apa kamu",
  "Indonesia adalah negara",
  "apa itu komputer",
];

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  hasModel: boolean;
  trainingStep?: number;
  toast: (msg: string, ok: boolean) => void;
}

/** Sidebar chat untuk menguji langsung model DZECK-1 hasil pretraining. */
export function ChatSidebar({
  open,
  onOpenChange,
  hasModel,
  trainingStep,
  toast,
}: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [mode, setMode] = useState<"chat" | "raw">("chat");
  const [temperature, setTemperature] = useState(0.8);
  const [maxTokens, setMaxTokens] = useState(80);
  const [showAdv, setShowAdv] = useState(false);
  const boxRef = useRef<HTMLDivElement>(null);

  // autoscroll ke bawah saat ada pesan baru
  useEffect(() => {
    const el = boxRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages, busy]);

  async function send(text?: string) {
    const content = (text ?? input).trim();
    if (!content || busy) return;
    if (!hasModel) {
      toast("Belum ada checkpoint — mulai training dulu", false);
      return;
    }
    const nextMessages: ChatMessage[] = [
      ...messages,
      { role: "user", content: content.slice(0, 512) },
    ];
    setMessages(nextMessages);
    setInput("");
    setBusy(true);
    try {
      const res = await fetch("/api/dzeck/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: nextMessages.map((m) => ({ role: m.role, content: m.content })),
          mode,
          max_tokens: maxTokens,
          temperature,
        }),
      });
      const data = (await res.json()) as ChatApiResponse;
      if (data.ok && data.output !== undefined) {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: data.output ?? "",
            meta: {
              gen_seconds: data.gen_seconds,
              engine: String((data.meta as Record<string, unknown>)?.engine ?? ""),
              mode: String((data.meta as Record<string, unknown>)?.mode ?? ""),
              step: trainingStep,
            },
          },
        ]);
      } else {
        toast(data.error ?? "Model gagal menjawab", false);
      }
    } catch (e) {
      toast(e instanceof Error ? e.message : "Gagal terhubung", false);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side="right"
        className="flex w-full flex-col gap-0 border-zinc-800 bg-zinc-950 p-0 sm:max-w-md"
      >
        <SheetHeader className="border-b border-zinc-800 bg-zinc-900/60 p-4 pb-3">
          <SheetTitle className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <BrainCircuit className="size-4 text-emerald-400" />
            Chat DZECK-1
            {trainingStep !== undefined && (
              <span
                className="rounded-full border border-zinc-700 bg-zinc-800/60 px-2 py-0.5 font-mono text-[10px] font-normal text-zinc-400"
                title="Step training saat ini — checkpoint yang dimuat API bisa sedikit di belakang ini"
              >
                training ~{trainingStep}
              </span>
            )}
          </SheetTitle>
          <SheetDescription className="text-[11px] leading-relaxed text-zinc-500">
            Uji langsung model hasil pretraining. Jawaban 100% keluaran asli
            DZECK-1 (3,4 juta parameter, dari nol) — bukan AI pihak ketiga.
          </SheetDescription>
          <div className="flex items-center gap-1.5 pt-1">
            <button
              onClick={() => setMode("chat")}
              aria-pressed={mode === "chat"}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] transition ${
                mode === "chat"
                  ? "border-emerald-700 bg-emerald-950/60 text-emerald-300"
                  : "border-zinc-700 bg-zinc-800/40 text-zinc-400 hover:text-zinc-200"
              }`}
              title="Template tanya-jawab sederhana"
            >
              Mode chat
            </button>
            <button
              onClick={() => setMode("raw")}
              aria-pressed={mode === "raw"}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] transition ${
                mode === "raw"
                  ? "border-emerald-700 bg-emerald-950/60 text-emerald-300"
                  : "border-zinc-700 bg-zinc-800/40 text-zinc-400 hover:text-zinc-200"
              }`}
              title="Pesan terakhir dikirim mentah — model melanjutkan teks"
            >
              Lanjutan teks (asli)
            </button>
            <button
              onClick={() => setShowAdv((v) => !v)}
              aria-pressed={showAdv}
              className="ml-auto flex items-center gap-1 rounded-full border border-zinc-700 bg-zinc-800/40 px-2.5 py-0.5 text-[11px] text-zinc-400 transition hover:text-zinc-200"
            >
              <Settings2 className="size-3" /> parameter
            </button>
          </div>
          {showAdv && (
            <div className="grid grid-cols-2 gap-3 pt-2">
              <div>
                <div className="mb-1 flex justify-between text-[10px] text-zinc-500">
                  <span>Temperature</span>
                  <span className="font-mono text-zinc-400">
                    {temperature.toFixed(2)}
                  </span>
                </div>
                <Slider
                  value={[temperature]}
                  min={0.1}
                  max={2}
                  step={0.05}
                  onValueChange={(v) => setTemperature(v[0])}
                />
              </div>
              <div>
                <div className="mb-1 flex justify-between text-[10px] text-zinc-500">
                  <span>Token maks</span>
                  <span className="font-mono text-zinc-400">{maxTokens}</span>
                </div>
                <Slider
                  value={[maxTokens]}
                  min={20}
                  max={200}
                  step={10}
                  onValueChange={(v) => setMaxTokens(v[0])}
                />
              </div>
            </div>
          )}
        </SheetHeader>

        {/* Daftar pesan */}
        <div
          ref={boxRef}
          className="flex-1 overflow-y-auto p-4 [&::-webkit-scrollbar]:w-1.5 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-zinc-800 [&::-webkit-scrollbar-track]:bg-transparent"
        >
          {messages.length === 0 && !busy && (
            <div className="mt-6 space-y-4">
              <div className="rounded-md border border-amber-800/60 bg-amber-950/20 p-3 text-[11px] leading-relaxed text-amber-200/80">
                Catatan jujur: DZECK-1 adalah model dasar yang dilatih dari nol
                hanya dengan next-token prediction (bukan model instruksi
                seperti ChatGPT). Ia akan <b>melanjutkan teks</b>, bukan
                menjawab pertanyaan — semakin lama training, kelanjutannya
                semakin menyerupai bahasa Indonesia wajar.
              </div>
              <div>
                <p className="mb-2 text-[11px] uppercase tracking-wide text-zinc-600">
                  Coba kirim
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {SARAN.map((s) => (
                    <button
                      key={s}
                      onClick={() => void send(s)}
                      disabled={!hasModel}
                      className="rounded-full border border-zinc-700 bg-zinc-800/50 px-3 py-1.5 text-xs text-zinc-300 transition hover:border-emerald-700 hover:text-emerald-400 disabled:opacity-50"
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          <div className="space-y-3">
            {messages.map((m, i) => (
              <div
                key={i}
                className={
                  m.role === "user"
                    ? "flex justify-end"
                    : "flex justify-start"
                }
              >
                <div
                  className={
                    m.role === "user"
                      ? "max-w-[85%] rounded-lg border border-emerald-800/60 bg-emerald-950/40 px-3 py-2 text-[13px] leading-relaxed text-emerald-50"
                      : "max-w-[90%] rounded-lg border border-zinc-800 bg-zinc-900/60 px-3 py-2 text-[13px] leading-relaxed text-zinc-200"
                  }
                >
                  {m.role === "assistant" && (
                    <div className="mb-1 flex items-center gap-1.5 text-[10px] text-zinc-500">
                      <BrainCircuit className="size-3 text-emerald-500" />
                      DZECK-1
                      {m.meta?.gen_seconds !== undefined && (
                        <span className="font-mono">
                          · {m.meta.gen_seconds}s
                        </span>
                      )}
                      {m.meta?.mode && (
                        <span className="font-mono">· {m.meta.mode}</span>
                      )}
                      {m.meta?.step !== undefined && (
                        <span className="font-mono">· step {m.meta.step}</span>
                      )}
                    </div>
                  )}
                  <p className="whitespace-pre-wrap break-words">{m.content}</p>
                </div>
              </div>
            ))}
            {busy && (
              <div className="flex justify-start">
                <div className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-900/60 px-3 py-2 text-[13px] text-zinc-400">
                  <Loader2 className="size-3.5 animate-spin text-emerald-400" />
                  DZECK-1 berpikir di CPU mesin instabox...
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Input */}
        <div className="border-t border-zinc-800 bg-zinc-900/60 p-3 pb-[calc(0.75rem+env(safe-area-inset-bottom))]">
          <div className="flex items-end gap-2">
            <Textarea
              value={input}
              onChange={(e) => setInput(e.target.value.slice(0, 512))}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void send();
                }
              }}
              placeholder={
                hasModel
                  ? "Tulis pesan untuk DZECK-1..."
                  : "Belum ada checkpoint — mulai training dulu"
              }
              disabled={!hasModel || busy}
              className="min-h-[44px] flex-1 resize-none border-zinc-700 bg-zinc-950/70 text-sm text-zinc-100 placeholder:text-zinc-600 focus-visible:ring-emerald-600"
              rows={1}
            />
            <Button
              onClick={() => void send()}
              disabled={busy || !hasModel || !input.trim()}
              className="size-[44px] shrink-0 bg-emerald-600 p-0 text-white hover:bg-emerald-500"
              aria-label="Kirim pesan"
            >
              {busy ? (
                <Loader2 className="size-4 animate-spin" />
              ) : (
                <Send className="size-4" />
              )}
            </Button>
          </div>
          <div className="mt-2 flex items-center justify-between text-[10px] text-zinc-600">
            <span>Enter kirim · Shift+Enter baris baru</span>
            {messages.length > 0 && (
              <button
                onClick={() => setMessages([])}
                className="flex items-center gap-1 transition hover:text-zinc-400"
              >
                <Eraser className="size-3" /> bersihkan
              </button>
            )}
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}
