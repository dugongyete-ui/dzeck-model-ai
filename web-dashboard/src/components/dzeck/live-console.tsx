"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDown, Eraser, TerminalSquare } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { LogLine } from "@/lib/dzeck-types";

const SOURCES = [
  { id: "semua", label: "Semua" },
  { id: "train", label: "Training" },
  { id: "pipeline", label: "Pipeline" },
  { id: "eval", label: "Evaluasi" },
  { id: "data", label: "Dataset" },
  { id: "kontrol", label: "Kontrol" },
  { id: "sistem", label: "Sistem" },
] as const;

const SOURCE_COLORS: Record<string, string> = {
  train: "text-emerald-400",
  pipeline: "text-teal-400",
  eval: "text-amber-400",
  data: "text-teal-400",
  kontrol: "text-amber-300",
  sistem: "text-rose-400",
};

function lineClass(line: string): string {
  if (/ERROR|GAGAL|Traceback|EARLY STOP/i.test(line)) return "text-rose-400";
  if (line.includes(">> VAL")) return "text-teal-300";
  if (line.includes(">> SAMPLE")) return "text-emerald-300";
  if (/RESUME|selesai|checkpoint|CKPT/i.test(line)) return "text-amber-200";
  return "text-zinc-300";
}

interface Props {
  logs: LogLine[];
  live: boolean;
  onClear: () => void;
}

/** Konsol log real-time — gaya terminal, autoscroll, filter sumber. */
export function LiveConsole({ logs, live, onClear }: Props) {
  const [filter, setFilter] = useState<string>("semua");
  const [atBottom, setAtBottom] = useState(true);
  const boxRef = useRef<HTMLDivElement>(null);
  const countRef = useRef(0);

  const filtered = useMemo(
    () => (filter === "semua" ? logs : logs.filter((l) => l.source === filter)),
    [logs, filter]
  );

  // autoscroll hanya bila pengguna sedang berada di dasar konsol
  useEffect(() => {
    const el = boxRef.current;
    if (!el) return;
    if (atBottom && filtered.length !== countRef.current) {
      el.scrollTop = el.scrollHeight;
    }
    countRef.current = filtered.length;
  }, [filtered, atBottom]);

  function handleScroll() {
    const el = boxRef.current;
    if (!el) return;
    setAtBottom(el.scrollHeight - el.scrollTop - el.clientHeight < 48);
  }

  function jumpBottom() {
    const el = boxRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
      setAtBottom(true);
    }
  }

  return (
    <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
      <CardHeader className="pb-2">
        <CardTitle className="flex flex-wrap items-center gap-2 text-sm font-semibold text-zinc-200">
          <TerminalSquare className="size-4 text-emerald-400" />
          Konsol Real-Time
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-semibold tracking-wide ${
              live
                ? "border-emerald-700 bg-emerald-950/60 text-emerald-400"
                : "border-amber-700 bg-amber-950/60 text-amber-400"
            }`}
          >
            <span
              className={`size-1.5 rounded-full ${live ? "animate-pulse bg-emerald-400" : "bg-amber-400"}`}
            />
            {live ? "LIVE · websocket" : "FALLBACK · polling"}
          </span>
          <span className="ml-auto text-[11px] font-normal text-zinc-500">
            {logs.length} baris · waktu UTC
          </span>
        </CardTitle>
        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          {SOURCES.map((s) => (
            <button
              key={s.id}
              onClick={() => setFilter(s.id)}
              aria-pressed={filter === s.id}
              className={`rounded-full border px-2.5 py-0.5 text-[11px] transition ${
                filter === s.id
                  ? "border-emerald-700 bg-emerald-950/60 text-emerald-300"
                  : "border-zinc-700 bg-zinc-800/40 text-zinc-400 hover:border-zinc-600 hover:text-zinc-200"
              }`}
            >
              {s.label}
            </button>
          ))}
          <div className="ml-auto flex gap-1.5">
            {!atBottom && (
              <Button
                size="sm"
                variant="outline"
                onClick={jumpBottom}
                className="h-7 gap-1 border-zinc-700 bg-transparent px-2 text-[11px] text-zinc-300 hover:bg-zinc-800"
              >
                <ArrowDown className="size-3" /> ke bawah
              </Button>
            )}
            <Button
              size="sm"
              variant="outline"
              onClick={onClear}
              className="h-7 gap-1 border-zinc-700 bg-transparent px-2 text-[11px] text-zinc-400 hover:bg-zinc-800"
            >
              <Eraser className="size-3" /> bersihkan
            </Button>
          </div>
        </div>
      </CardHeader>
      <CardContent>
        <div
          ref={boxRef}
          onScroll={handleScroll}
          className="max-h-[420px] overflow-y-auto rounded-md border border-zinc-800 bg-black/70 p-3 font-mono text-[11.5px] leading-relaxed [&::-webkit-scrollbar]:w-1.5 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-zinc-700 [&::-webkit-scrollbar-track]:bg-transparent"
        >
          {filtered.length === 0 ? (
            <div className="flex h-24 items-center justify-center gap-2 text-xs text-zinc-600">
              <span className="size-1.5 animate-pulse rounded-full bg-emerald-500" />
              Menunggu log real-time dari mesin instabox...
            </div>
          ) : (
            filtered.map((l, i) => (
              <div key={i} className="flex gap-2 break-words whitespace-pre-wrap">
                <span className="shrink-0 text-zinc-600">
                  {l.ts ? l.ts.slice(11, 19) : "--:--:--"}
                </span>
                <span
                  className={`shrink-0 font-semibold ${SOURCE_COLORS[l.source] ?? "text-zinc-500"}`}
                >
                  [{l.source}]
                </span>
                <span className={lineClass(l.line)}>{l.line}</span>
              </div>
            ))
          )}
        </div>
      </CardContent>
    </Card>
  );
}
