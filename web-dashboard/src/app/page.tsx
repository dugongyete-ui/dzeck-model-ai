"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { io } from "socket.io-client";
import { BrainCircuit, MessagesSquare, Radio, RefreshCw } from "lucide-react";
import { Toaster } from "@/components/ui/sonner";
import { toast as sonner } from "sonner";
import { StatCards } from "@/components/dzeck/stat-cards";
import { TrainingCharts } from "@/components/dzeck/training-charts";
import { Controls } from "@/components/dzeck/controls";
import { Playground } from "@/components/dzeck/playground";
import { SamplesTimeline } from "@/components/dzeck/samples-timeline";
import { SystemMonitor } from "@/components/dzeck/system-monitor";
import { ModelInfo } from "@/components/dzeck/model-info";
import { LiveConsole } from "@/components/dzeck/live-console";
import { ChatSidebar } from "@/components/dzeck/chat-sidebar";
import type {
  DzeckStatusResponse,
  LogLine,
  SampleEvent,
  TrainEvent,
} from "@/lib/dzeck-types";

// polling fallback (dipakai bila websocket real-time tidak tersedia)
const STATUS_POLL_MS = 6000;
// jaring pengaman pelan saat real-time aktif
const STATUS_POLL_LIVE_MS = 45000;
const METRICS_POLL_MS = 20000;
const LOGS_POLL_MS = 10000;

const MAX_METRICS = 4000;
const MAX_SAMPLES = 120;
const MAX_LOGS = 700;

/** Gabung array event tanpa duplikat (key unik per type+step). */
function mergeTrainEvents(prev: TrainEvent[], incoming: TrainEvent[]): TrainEvent[] {
  if (incoming.length === 0) return prev;
  const map = new Map(prev.map((e) => [`${e.type}:${e.step}`, e]));
  for (const e of incoming) map.set(`${e.type}:${e.step}`, e);
  return Array.from(map.values())
    .sort((a, b) => a.step - b.step)
    .slice(-MAX_METRICS);
}

function mergeSamples(prev: SampleEvent[], incoming: SampleEvent[]): SampleEvent[] {
  if (incoming.length === 0) return prev;
  const map = new Map(prev.map((s) => [String(s.step), s]));
  for (const s of incoming) map.set(String(s.step), s);
  return Array.from(map.values())
    .sort((a, b) => a.step - b.step)
    .slice(-MAX_SAMPLES);
}

export default function DzeckDashboard() {
  const [status, setStatus] = useState<DzeckStatusResponse | null>(null);
  const [events, setEvents] = useState<TrainEvent[]>([]);
  const [samples, setSamples] = useState<SampleEvent[]>([]);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [connected, setConnected] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<Date | null>(null);
  const [chatOpen, setChatOpen] = useState(false);
  const mounted = useRef(true);

  const notify = useCallback((msg: string, ok: boolean) => {
    if (ok) sonner.success(msg);
    else sonner.error(msg);
  }, []);

  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/dzeck/status", { cache: "no-store" });
      const data = (await res.json()) as DzeckStatusResponse;
      if (!mounted.current) return;
      setStatus(data);
      setConnected(!data.error);
      setLastUpdate(new Date());
    } catch {
      if (mounted.current) setConnected(false);
    }
  }, []);

  const fetchMetrics = useCallback(async () => {
    try {
      const res = await fetch("/api/dzeck/metrics", { cache: "no-store" });
      const data = (await res.json()) as { events: TrainEvent[] };
      if (mounted.current && Array.isArray(data.events)) setEvents(data.events);
    } catch {
      /* diamkan: grafik opsional */
    }
  }, []);

  const fetchSamples = useCallback(async () => {
    try {
      const res = await fetch("/api/dzeck/samples", { cache: "no-store" });
      const data = (await res.json()) as { samples: SampleEvent[] };
      if (mounted.current && Array.isArray(data.samples))
        setSamples(data.samples);
    } catch {
      /* diamkan */
    }
  }, []);

  const fetchLogs = useCallback(async () => {
    try {
      const res = await fetch("/api/dzeck/logs", { cache: "no-store" });
      const data = (await res.json()) as { logs?: LogLine[] };
      if (mounted.current && Array.isArray(data.logs))
        setLogs(data.logs.slice(-MAX_LOGS));
    } catch {
      /* diamkan */
    }
  }, []);

  // --- koneksi websocket real-time (mini-service dzeck-live, port 3003) ---
  useEffect(() => {
    // Jangan pernah tulis port di URL — gunakan XTransformPort (aturan gateway).
    // Polling dulu (paling ramah proxy), lalu auto-upgrade ke websocket.
    const socket = io("/?XTransformPort=3003", {
      transports: ["polling", "websocket"],
      forceNew: true,
      reconnection: true,
      reconnectionDelay: 1000,
      timeout: 10000,
    });

    socket.on("connect", () => {
      if (mounted.current) setWsConnected(true);
    });
    socket.on("disconnect", () => {
      if (mounted.current) setWsConnected(false);
    });

    socket.on("status", (data: DzeckStatusResponse) => {
      if (!mounted.current) return;
      setStatus(data);
      setConnected(!data.error);
      setLastUpdate(new Date());
    });

    socket.on("logs", (data: { init?: boolean; lines?: LogLine[] }) => {
      if (!mounted.current || !Array.isArray(data.lines)) return;
      const lines = data.lines;
      setLogs((prev) =>
        data.init
          ? lines.slice(-MAX_LOGS)
          : [...prev, ...lines].slice(-MAX_LOGS)
      );
    });

    socket.on("metrics", (data: { init?: boolean; events?: TrainEvent[] }) => {
      if (!mounted.current || !Array.isArray(data.events)) return;
      setEvents((prev) => mergeTrainEvents(prev, data.events as TrainEvent[]));
    });

    socket.on("samples", (data: { init?: boolean; samples?: SampleEvent[] }) => {
      if (!mounted.current || !Array.isArray(data.samples)) return;
      setSamples((prev) => mergeSamples(prev, data.samples as SampleEvent[]));
    });

    socket.on("notify", (data: { message?: string }) => {
      if (mounted.current && data.message) sonner(data.message);
    });

    return () => socket.disconnect();
  }, []);

  // --- fetch awal ---
  useEffect(() => {
    mounted.current = true;
    const first = setTimeout(() => {
      fetchStatus();
      fetchMetrics();
      fetchSamples();
      fetchLogs();
    }, 0);
    return () => {
      mounted.current = false;
      clearTimeout(first);
    };
  }, [fetchStatus, fetchMetrics, fetchSamples, fetchLogs]);

  // --- polling status: cepat saat WS mati, jaring pengaman saat WS hidup ---
  useEffect(() => {
    const s = setInterval(
      fetchStatus,
      wsConnected ? STATUS_POLL_LIVE_MS : STATUS_POLL_MS
    );
    return () => clearInterval(s);
  }, [wsConnected, fetchStatus]);

  // --- polling metrics/samples/log hanya saat WS mati ---
  useEffect(() => {
    if (wsConnected) return;
    const m = setInterval(fetchMetrics, METRICS_POLL_MS);
    const sa = setInterval(fetchSamples, METRICS_POLL_MS);
    const l = setInterval(fetchLogs, LOGS_POLL_MS);
    return () => {
      clearInterval(m);
      clearInterval(sa);
      clearInterval(l);
    };
  }, [wsConnected, fetchMetrics, fetchSamples, fetchLogs]);

  const refreshAll = useCallback(() => {
    fetchStatus();
    fetchMetrics();
    fetchSamples();
    fetchLogs();
  }, [fetchStatus, fetchMetrics, fetchSamples, fetchLogs]);

  const latest =
    events.length > 0 ? events[events.length - 1] : (status?.tail?.at(-1) ?? null);
  const lastVal =
    [...events, ...(status?.tail ?? [])]
      .filter((e) => e.type === "val" && e.val_loss !== undefined)
      .at(-1) ?? null;

  const machineState = status?.machine?.state ?? "unknown";
  const trainingActive = status?.proc.training ?? false;
  const hasModel = (status?.checkpoints?.length ?? 0) > 0;

  const stateBadge = (() => {
    if (machineState !== "running")
      return {
        text: machineState === "paused" ? "MESIN DIJEDA" : "MESIN MATI",
        cls: "border-amber-700 bg-amber-950/60 text-amber-400",
      };
    if (trainingActive)
      return {
        text: "TRAINING AKTIF",
        cls: "border-emerald-700 bg-emerald-950/60 text-emerald-400",
      };
    if (status?.training?.state === "completed")
      return {
        text: "TRAINING SELESAI",
        cls: "border-emerald-700 bg-emerald-950/60 text-emerald-400",
      };
    if (status?.proc.prepare)
      return {
        text: "SIAPKAN DATA",
        cls: "border-teal-700 bg-teal-950/60 text-teal-400",
      };
    return {
      text: "SIAP",
      cls: "border-zinc-700 bg-zinc-900 text-zinc-400",
    };
  })();

  return (
    <div className="flex min-h-screen flex-col bg-zinc-950 text-zinc-100">
      <Toaster theme="dark" position="top-center" richColors />

      {/* Sidebar chat dengan model hasil training */}
      <ChatSidebar
        open={chatOpen}
        onOpenChange={setChatOpen}
        hasModel={hasModel}
        trainingStep={status?.training?.step}
        toast={notify}
      />

      {/* Header */}
      <header className="sticky top-0 z-40 border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex size-9 items-center justify-center rounded-lg border border-emerald-800 bg-emerald-950/50">
              <BrainCircuit className="size-5 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight tracking-tight">
                DZECK-1 <span className="text-emerald-400">Console</span>
              </h1>
              <p className="text-[11px] text-zinc-500">
                Model bahasa Indonesia · v2: GPT-2 124M (MIT) digabung + continued
                pretraining · mesin Linux instabox
              </p>
            </div>
          </div>

          <div className="ml-auto flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold tracking-wide ${stateBadge.cls}`}
            >
              {trainingActive && (
                <Radio className="size-3 animate-pulse" />
              )}
              {stateBadge.text}
            </span>
            <span
              className="hidden items-center gap-1.5 rounded-full border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-400 sm:inline-flex"
              title={lastUpdate ? `Update terakhir ${lastUpdate.toLocaleTimeString("id-ID")}` : ""}
            >
              <span
                className={`size-1.5 rounded-full ${
                  wsConnected
                    ? "animate-pulse bg-emerald-500"
                    : connected
                      ? "bg-amber-500"
                      : "bg-rose-500"
                }`}
              />
              {wsConnected ? "real-time" : connected ? "polling" : "offline"}
            </span>
            <button
              onClick={() => setChatOpen(true)}
              className="inline-flex h-8 items-center gap-1.5 rounded-md border border-emerald-800 bg-emerald-950/50 px-2.5 text-[11px] font-semibold text-emerald-400 transition hover:bg-emerald-900/50"
            >
              <MessagesSquare className="size-3.5" />
              <span className="hidden sm:inline">Chat Model</span>
            </button>
            <button
              onClick={refreshAll}
              aria-label="Muat ulang data"
              className="flex size-8 items-center justify-center rounded-md border border-zinc-800 bg-zinc-900 text-zinc-400 transition hover:border-emerald-800 hover:text-emerald-400"
            >
              <RefreshCw className="size-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Konten */}
      <main className="mx-auto w-full max-w-7xl flex-1 space-y-4 px-4 py-5">
        <StatCards status={status} latest={latest} lastVal={lastVal} />

        <div className="grid gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <TrainingCharts events={events} />
          </div>
          <Controls status={status} onActionDone={refreshAll} toast={notify} />
        </div>

        <LiveConsole
          logs={logs}
          live={wsConnected}
          onClear={() => setLogs([])}
        />

        <div className="grid gap-4 lg:grid-cols-2">
          <Playground hasModel={hasModel} toast={notify} />
          <SamplesTimeline samples={samples} />
        </div>

        <SystemMonitor status={status} />
        <ModelInfo status={status} />

        <section className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-4">
          <h2 className="mb-2 text-sm font-semibold text-zinc-300">
            Cara Kerja Sistem Ini
          </h2>
          <div className="grid gap-3 text-xs leading-relaxed text-zinc-500 md:grid-cols-3">
            <p>
              <span className="font-semibold text-emerald-400">1. Mesin Linux.</span>{" "}
              Training berjalan di microVM Debian (4 vCPU, 8 GB RAM, CPU-only)
              di instabox.sh. Proyek lengkap ada di{" "}
              <code className="text-zinc-400">/data/dzeck-1</code> — PyTorch,
              SentencePiece, FastAPI, semua di dalam venv.
            </p>
            <p>
              <span className="font-semibold text-emerald-400">2. Dua fase, satu model.</span>{" "}
              v1 dilatih 100% dari nol (3,36 jt parameter, selesai di 10.000
              step, val ppl 53,0). v2 menggabungkan backbone GPT-2 Indonesian
              open-source (MIT, 124 jt parameter) lalu MELANJUTKAN training-nya
              (LR kecil 5e-5, cosine) pada korpus Wikipedia Indonesia (CC
              BY-SA) yang sama — dengan resume penuh (optimizer, scheduler,
              posisi data, RNG) lintas restart mesin.
            </p>
            <p>
              <span className="font-semibold text-emerald-400">3. Dashboard real-time.</span>{" "}
              Mini-service socket.io membaca status, metrics, dan konsol log di
              mesin setiap beberapa detik lalu langsung mendorongnya ke browser
              ini (tanpa refresh). Bila koneksi real-time terputus, dashboard
              otomatis beralih ke mode polling HTTP.
            </p>
          </div>
        </section>
      </main>

      {/* Footer sticky */}
      <footer className="mt-auto border-t border-zinc-800/80 bg-zinc-950">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-3 pb-[calc(0.75rem+env(safe-area-inset-bottom))] text-[11px] text-zinc-600">
          <span>
            DZECK-1 · v1 dari nol (3,36 jt param) → v2 merge GPT-2 Indonesian
            124M (MIT) + korpus Wikipedia ID (CC BY-SA)
          </span>
          <span className="font-mono">
            {status?.machine?.name
              ? `${status.machine.name} · ${machineState}`
              : "mesin: —"}
            {status?.machine?.runMinutesLeft !== null &&
            status?.machine?.runMinutesLeft !== undefined
              ? ` · run ${status.machine.runMinutesLeft}m tersisa`
              : ""}
          </span>
        </div>
      </footer>
    </div>
  );
}
