/**
 * DZECK-1 Live — mini-service real-time untuk Web UI.
 *
 * Port 3003 : socket.io (path "/") — diakses browser lewat gateway
 *             dengan query ?XTransformPort=3003 (aturan Caddy).
 * Port 3031 : HTTP internal (localhost saja) — /health dan /notify
 *             dipanggil oleh API routes Next.js.
 *
 * Cara kerja:
 * 1. Saat ada dashboard terhubung, service melakukan polling ke mesin
 *    Linux instabox.sh lewat API exec: status probe + tail log
 *    (train_console.log, pipeline.log, eval_run.log, prepare.log)
 *    + metrics.jsonl + samples.jsonl — semua dalam SATU exec per siklus.
 * 2. Setiap perubahan (baris log baru, metric baru, sampel baru, status)
 *    langsung di-push ke semua browser via socket.io (real-time).
 * 3. Bila tidak ada klien, polling berhenti otomatis (hemat kuota API).
 *
 * Protokol pembacaan file (anti-korupsi offset):
 * - Setiap seksi file diawali `=F=<key>=1`, ukuran file `=S=<bytes>`,
 *   isi chunk, lalu `=C=1` sebagai penanda akhir.
 * - Bila chunk tidak berakhir dengan newline (baris sedang ditulis /
 *   terpotong `head -c`), marker `=C=1` menempel di ujung baris parsial —
 *   terdeteksi dan baris parsial TIDAK dikonsumsi (offset menunggu baris
 *   lengkap). Offset dihitung per-baris-lengkap sehingga selalu presisi.
 * - Respons exec yang terpotong (marker =ENDALL=1 hilang) diabaikan penuh.
 */
import { createServer, type IncomingMessage, type ServerResponse } from "http";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Server } from "socket.io";

const SOCKET_PORT = 3003;
const INTERNAL_PORT = 3031;
const POLL_FAST_MS = 4000; // mesin running
const POLL_SLOW_MS = 15000; // mesin mati/paused (hanya info mesin)
const IDLE_GRACE_MS = 120_000; // tetap hangat setelah klien terakhir pergi

// ---------------------------------------------------------------------------
// env — dibaca dari root proyek Next.js
// ---------------------------------------------------------------------------
function loadEnvFile(path: string) {
  try {
    const text = readFileSync(path, "utf8");
    for (const line of text.split("\n")) {
      const m = line.match(
        /^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$/
      );
      if (m && !process.env[m[1]]) {
        process.env[m[1]] = m[2].replace(/^["']|["']$/g, "");
      }
    }
  } catch {
    /* file tidak ada — abaikan */
  }
}
loadEnvFile(join(import.meta.dir, "..", "..", ".env"));
loadEnvFile(join(import.meta.dir, "..", "..", ".env.local"));

const IB_BASE = "https://api.instabox.sh";
const IB_KEY = process.env.INSTABOX_API_KEY ?? "";
const IB_MACHINE = process.env.INSTABOX_MACHINE_ID ?? "";

// ---------------------------------------------------------------------------
// tipe data (sejajar dengan src/lib/dzeck-types.ts di webui)
// ---------------------------------------------------------------------------
interface LogLine {
  source: string;
  line: string;
  ts: string;
}
interface TrainEvent {
  type: string;
  step: number;
  [k: string]: unknown;
}
interface SampleEvent {
  step: number;
  [k: string]: unknown;
}
interface MachineInfo {
  state?: string;
  name?: string;
  runStartedAt?: string;
  maxRunMinutes?: number;
  spec?: { vcpus?: number; memMiB?: number; persistentDiskGiB?: number };
  runtime?: { ready?: boolean };
}

// ---------------------------------------------------------------------------
// klien instabox (versi ringkat dari src/lib/instabox.ts)
// ---------------------------------------------------------------------------
async function ibExec(cmd: string, timeoutMs = 30000): Promise<string> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}/exec`, {
      method: "POST",
      headers: { "X-API-Key": IB_KEY, "Content-Type": "application/json" },
      body: JSON.stringify({ cmd }),
      signal: ctrl.signal,
    });
    if (!res.ok) throw new Error(`instabox exec ${res.status}`);
    const data = (await res.json()) as { stdout?: string };
    return data.stdout ?? "";
  } finally {
    clearTimeout(timer);
  }
}

async function ibMachine(): Promise<MachineInfo | null> {
  try {
    const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}`, {
      headers: { "X-API-Key": IB_KEY },
    });
    if (!res.ok) return null;
    return (await res.json()) as MachineInfo;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// file yang dipantau di mesin (/data/dzeck-1)
// ---------------------------------------------------------------------------
const TAIL_FILES: { key: string; file: string; source: string }[] = [
  { key: "train_console", file: "logs/train_console.log", source: "train" },
  { key: "train_stdout", file: "logs/train_stdout.log", source: "train" },
  { key: "train_v2_stdout", file: "logs/train_v2_stdout.log", source: "train" },
  { key: "pipeline", file: "logs/pipeline.log", source: "pipeline" },
  { key: "eval_run", file: "logs/eval_run.log", source: "eval" },
  { key: "prepare", file: "logs/prepare.log", source: "data" },
  { key: "metrics", file: "logs/metrics.jsonl", source: "metrics" },
  { key: "samples", file: "logs/samples.jsonl", source: "samples" },
];

/** Seed = byte terakhir saat file pertama kali dilihat; cap = batas per siklus. */
const FILE_CFG: Record<string, { seed: number; cap: number }> = {
  train_console: { seed: 6000, cap: 16000 },
  train_stdout: { seed: 2500, cap: 8000 },
  train_v2_stdout: { seed: 2500, cap: 8000 },
  pipeline: { seed: 3000, cap: 8000 },
  eval_run: { seed: 3000, cap: 8000 },
  prepare: { seed: 2000, cap: 8000 },
  metrics: { seed: 5000, cap: 16000 },
  samples: { seed: 5000, cap: 16000 },
};

const offsets = new Map<string, number>(); // key -> byte offset (baris lengkap terakhir)

/** Dedup baris dobel dalam jendela terakhir (penulisan ganda di mesin / duplikat). */
const SEEN_WINDOW = 40;
const seenLines = new Map<string, { set: Set<string>; order: string[] }>();

function lineSeenOnce(key: string, line: string): boolean {
  let s = seenLines.get(key);
  if (!s) {
    s = { set: new Set(), order: [] };
    seenLines.set(key, s);
  }
  if (s.set.has(line)) return true;
  s.set.add(line);
  s.order.push(line);
  if (s.order.length > SEEN_WINDOW) {
    const old = s.order.shift();
    if (old !== undefined) s.set.delete(old);
  }
  return false;
}

function resetSeen(key: string) {
  seenLines.delete(key);
}

// ring buffer untuk klien yang baru terhubung
const ring = {
  logs: [] as LogLine[],
  metrics: [] as TrainEvent[],
  samples: [] as SampleEvent[],
  status: null as Record<string, unknown> | null,
};

function pushLog(source: string, line: string) {
  ring.logs.push({ source, line: line.slice(0, 2000), ts: new Date().toISOString() });
  if (ring.logs.length > 600) ring.logs.splice(0, ring.logs.length - 600);
}

// ---------------------------------------------------------------------------
// bangun perintah polling (satu exec untuk semua)
// ---------------------------------------------------------------------------
function buildPollCmd(): string {
  const parts: string[] = [
    'cd /data/dzeck-1 2>/dev/null || { echo "=NOPROJ=1"; exit 0; }',
    'echo "=PROBE=1"',
    "bash scripts/status_probe.sh 2>/dev/null",
  ];
  for (const f of TAIL_FILES) {
    const cfg = FILE_CFG[f.key];
    const off = offsets.get(f.key);
    // echo "" memastikan marker selalu mulai di baris baru
    parts.push('echo ""', `echo "=F=${f.key}=1"`);
    if (off === undefined) {
      parts.push(
        `W=${f.file}; if [ -f "$W" ]; then stat -c =S=%s "$W"; tail -c ${cfg.seed} "$W" 2>/dev/null; echo "=C=1"; fi`
      );
    } else {
      parts.push(
        `W=${f.file}; if [ -f "$W" ]; then stat -c =S=%s "$W"; tail -c +${off + 1} "$W" 2>/dev/null | head -c ${cfg.cap}; echo "=C=1"; fi`
      );
    }
  }
  parts.push('echo "=ENDALL=1"');
  return parts.join("\n");
}

interface FileSection {
  size: number;
  chunk: string;
  /** true bila =C=1 berdiri sendiri (chunk diakhiri newline). */
  cleanEnd: boolean;
  /** true bila marker akhir terlihat (seksi utuh). */
  endSeen: boolean;
}

interface ParsedPoll {
  probe: string | null;
  files: Map<string, FileSection>;
}

/** Parse stdout polling. Return null bila respons terpotong (=ENDALL hilang). */
function parsePollOutput(out: string): ParsedPoll | null {
  if (!out.includes("=ENDALL=1")) return null;

  const files = new Map<string, FileSection>();
  let probe: string | null = null;

  let target: "probe" | "file" | null = null;
  let curKey = "";
  let size = -1;
  let cleanEnd = false;
  let endSeen = false;
  let collecting = false;
  let chunk: string[] = [];

  const flush = () => {
    if (target === "probe") {
      probe = chunk.join("\n");
    } else if (target === "file" && curKey) {
      files.set(curKey, { size, chunk: chunk.join("\n"), cleanEnd, endSeen });
    }
    chunk = [];
  };

  for (const line of out.split("\n")) {
    if (line === "=PROBE=1") {
      flush();
      target = "probe";
      collecting = true;
      continue;
    }
    const fm = line.match(/^=F=(\w+)=1$/);
    if (fm) {
      flush();
      target = "file";
      curKey = fm[1];
      size = -1;
      cleanEnd = false;
      endSeen = false;
      collecting = true;
      continue;
    }
    if (line === "=ENDALL=1" || line === "=NOPROJ=1") {
      flush();
      target = null;
      collecting = false;
      continue;
    }
    if (target === null || !collecting) continue;

    if (target === "file") {
      if (size === -1) {
        const sm = line.match(/^=S=(\d+)$/);
        if (sm) {
          size = parseInt(sm[1], 10);
          continue;
        }
      }
      if (line === "=C=1") {
        cleanEnd = true;
        endSeen = true;
        collecting = false;
        continue;
      }
      // marker menempel di ujung baris parsial
      if (line.length > 5 && line.endsWith("=C=1")) {
        chunk.push(line.slice(0, -5));
        cleanEnd = false;
        endSeen = true;
        collecting = false;
        continue;
      }
    }
    chunk.push(line);
  }
  flush();
  return { probe, files };
}

/** Konsumsi chunk: hanya baris lengkap; kelola offset per file secara eksak. */
function consumeChunk(
  f: { key: string; file: string; source: string },
  sec: FileSection
): { logs: LogLine[]; metrics: TrainEvent[]; samples: SampleEvent[] } {
  const res = { logs: [] as LogLine[], metrics: [] as TrainEvent[], samples: [] as SampleEvent[] };
  const { size, chunk, cleanEnd, endSeen } = sec;
  if (size < 0) return res;
  if (!endSeen) return res; // seksi tidak utuh — skip defensif

  const cfg = FILE_CFG[f.key];
  const hadOffset = offsets.has(f.key);
  let startByte: number;
  if (hadOffset) {
    const off = offsets.get(f.key) as number;
    if (size + 4096 < off) {
      // benar-benar mengecil / dirotasi / training baru — reseed siklus depan
      offsets.set(f.key, Math.max(0, size - cfg.seed));
      resetSeen(f.key);
      return res;
    }
    if (size < off) return res; // fluktuasi ukuran di disk FUSE — tunggu siklus depan
    startByte = off;
  } else {
    startByte = Math.max(0, size - Buffer.byteLength(chunk, "utf8"));
    resetSeen(f.key); // seed baru — izinkan emit ulang isi jendela
  }

  let completePart: string; // bagian yang diakhiri newline per baris
  let partialTail = ""; // baris parsial di ujung chunk
  if (cleanEnd) {
    completePart = chunk;
  } else {
    const lastNl = chunk.lastIndexOf("\n");
    if (lastNl < 0) {
      // seluruh chunk masih satu baris parsial — tunggu siklus depan
      if (!hadOffset) offsets.set(f.key, startByte);
      return res;
    }
    completePart = chunk.slice(0, lastNl + 1);
    partialTail = chunk.slice(lastNl + 1);
  }

  // offset baru: posisi awal baris parsial (atau EOF bila bersih)
  if (!hadOffset) {
    offsets.set(f.key, size - Buffer.byteLength(partialTail, "utf8"));
  } else {
    offsets.set(f.key, startByte + Buffer.byteLength(completePart, "utf8"));
  }

  let lines: string[] = completePart === "" ? [] : completePart.split("\n");
  if (lines.length > 0 && lines[lines.length - 1] === "") lines.pop();
  // buang fragmen pertama hasil potongan seed (cut di tengah baris)
  if (!hadOffset && startByte > 0 && lines.length > 0) lines = lines.slice(1);

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line) continue;
    if (f.key === "metrics" || f.key === "samples") {
      try {
        const obj = JSON.parse(line) as { step?: unknown };
        if (typeof obj.step === "number") {
          if (f.key === "metrics") res.metrics.push(obj as TrainEvent);
          else res.samples.push(obj as SampleEvent);
        }
      } catch {
        /* baris JSON belum lengkap/rusak — abaikan */
      }
    } else {
      // dedup baris dobel (penulisan ganda di mesin) dalam jendela terakhir
      if (lineSeenOnce(f.key, line)) continue;
      res.logs.push({
        source: f.source,
        line: line.slice(0, 2000),
        ts: new Date().toISOString(),
      });
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// parse status probe (sejajar dengan /api/dzeck/status di webui)
// ---------------------------------------------------------------------------
function safeJson<T>(text: string | undefined, fallback: T): T {
  if (!text) return fallback;
  try {
    const v = JSON.parse(text);
    return (v ?? fallback) as T;
  } catch {
    return fallback;
  }
}

function buildStatusBody(
  machine: MachineInfo | null,
  probeOut: string | null
): Record<string, unknown> {
  if (!machine || machine.state !== "running" || probeOut === null) {
    return {
      machine: machine
        ? {
            state: machine.state,
            name: machine.name,
            vcpus: machine.spec?.vcpus,
            memMiB: machine.spec?.memMiB,
            runStartedAt: machine.runStartedAt,
            maxRunMinutes: machine.maxRunMinutes,
            runMinutesLeft: null,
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
  }

  const out = probeOut;
  const section = (name: string): string => {
    const m = out.match(new RegExp(`===${name}===\\n([\\s\\S]*?)(?=\\n===|$)`));
    return m ? m[1] : "";
  };

  const training = safeJson<Record<string, unknown> | null>(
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
  const sys = safeJson<Record<string, number> | null>(sysLines[0], null) ?? null;
  const disk = safeJson<Record<string, number> | null>(sysLines[1], null);
  if (sys && disk) Object.assign(sys, disk);
  const load = sysLines[2] ?? null;

  const tail = section("TAIL")
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((l) => safeJson<TrainEvent | null>(l, null))
    .filter((e): e is TrainEvent => !!e && typeof e.step === "number" && e.step > 0)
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
    evalRaw && evalRaw !== "null" ? safeJson<Record<string, unknown>>(evalRaw, {}) : null;

  const pipeLines = section("PIPE").trim().split("\n").filter(Boolean);
  const pipeJson = pipeLines.filter((l) => l.startsWith("{"));
  const binMeta = pipeJson[0] ? safeJson<Record<string, number>>(pipeJson[0], {}) : {};
  const dsMeta = pipeJson[1] ? safeJson<Record<string, string | number>>(pipeJson[1], {}) : {};

  let runMinutesLeft: number | null = null;
  if (machine.runStartedAt && machine.maxRunMinutes) {
    const elapsed = (Date.now() - new Date(machine.runStartedAt).getTime()) / 60000;
    runMinutesLeft = Math.max(0, Math.round(machine.maxRunMinutes - elapsed));
  }

  return {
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
      dataset_meta: dsMeta,
      fetch_running: proc.prepare,
    },
    error: null,
  };
}

// ---------------------------------------------------------------------------
// server socket.io (port 3003) + HTTP internal (port 3031)
// ---------------------------------------------------------------------------
const httpServer = createServer();
const io = new Server(httpServer, {
  // path WAJIB "/" agar diteruskan Caddy lewat ?XTransformPort=3003
  path: "/",
  cors: { origin: "*", methods: ["GET", "POST"] },
  pingTimeout: 60000,
  pingInterval: 25000,
});

let clients = 0;
let polling = false;
let pollTimer: ReturnType<typeof setTimeout> | null = null;
let idleTimer: ReturnType<typeof setTimeout> | null = null;
let lastMachineState: string | null = null;
let lastTrainState: string | null = null;
let lastErrorLogAt = 0;

function schedule(ms: number) {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = setTimeout(() => void tick(), ms);
}

async function tick(): Promise<void> {
  if (clients === 0) {
    polling = false;
    return;
  }
  try {
    const machine = await ibMachine();
    const state = machine?.state ?? "unknown";
    if (state !== lastMachineState) {
      pushLog(
        "sistem",
        lastMachineState === null
          ? `dzeck-live terhubung — mesin: ${state}`
          : `mesin berubah: ${lastMachineState} → ${state}`
      );
      if (lastMachineState !== null) {
        io.emit("logs", { lines: [ring.logs[ring.logs.length - 1]] });
      }
      lastMachineState = state;
    }

    if (machine && machine.state === "running") {
      const out = await ibExec(buildPollCmd(), 30000);
      const parsed = parsePollOutput(out);

      if (parsed) {
        const body = buildStatusBody(machine, parsed.probe);
        ring.status = body;
        io.emit("status", body);

        // transisi state training -> catat di konsol
        const tr = body.training as { state?: string; message?: string } | null;
        const trState = tr?.state ?? null;
        if (trState && trState !== lastTrainState) {
          if (lastTrainState !== null) {
            pushLog("sistem", `training: ${trState}${tr.message ? ` — ${tr.message}` : ""}`);
            io.emit("logs", { lines: [ring.logs[ring.logs.length - 1]] });
          }
          lastTrainState = trState;
        }

        const newLogs: LogLine[] = [];
        const newMetrics: TrainEvent[] = [];
        const newSamples: SampleEvent[] = [];
        for (const f of TAIL_FILES) {
          const sec = parsed.files.get(f.key);
          if (!sec) continue;
          const r = consumeChunk(f, sec);
          newLogs.push(...r.logs);
          newMetrics.push(...r.metrics);
          newSamples.push(...r.samples);
        }
        if (newLogs.length) {
          for (const l of newLogs) pushLog(l.source, l.line);
          io.emit("logs", { lines: newLogs });
        }
        if (newMetrics.length) {
          ring.metrics.push(...newMetrics);
          if (ring.metrics.length > 800) ring.metrics.splice(0, ring.metrics.length - 800);
          io.emit("metrics", { events: newMetrics });
        }
        if (newSamples.length) {
          ring.samples.push(...newSamples);
          if (ring.samples.length > 60) ring.samples.splice(0, ring.samples.length - 60);
          io.emit("samples", { samples: newSamples });
        }
      } else {
        // respons exec terpotong — abaikan siklus ini
        const now = Date.now();
        if (now - lastErrorLogAt > 60_000) {
          console.error("[dzeck-live] respons polling terpotong — dilewati");
          lastErrorLogAt = now;
        }
      }
      schedule(POLL_FAST_MS);
    } else {
      const body = buildStatusBody(machine, null);
      ring.status = body;
      io.emit("status", body);
      schedule(POLL_SLOW_MS);
    }
  } catch (e) {
    const now = Date.now();
    if (now - lastErrorLogAt > 60_000) {
      console.error("[dzeck-live] poll error:", e instanceof Error ? e.message : e);
      lastErrorLogAt = now;
    }
    schedule(POLL_SLOW_MS);
  }
}

function ensurePolling() {
  if (idleTimer) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
  if (!polling) {
    polling = true;
    void tick();
  }
}

io.on("connection", (socket) => {
  clients += 1;
  console.log(`[dzeck-live] klien terhubung (${clients} aktif)`);
  ensurePolling();
  // snapshot awal (init) — klien mengganti state lokalnya
  if (ring.status) socket.emit("status", ring.status);
  socket.emit("logs", { init: true, lines: ring.logs });
  socket.emit("metrics", { init: true, events: ring.metrics });
  socket.emit("samples", { init: true, samples: ring.samples });

  socket.on("disconnect", () => {
    clients = Math.max(0, clients - 1);
    console.log(`[dzeck-live] klien terputus (${clients} aktif)`);
    if (clients === 0) {
      idleTimer = setTimeout(() => {
        polling = false;
        if (pollTimer) {
          clearTimeout(pollTimer);
          pollTimer = null;
        }
      }, IDLE_GRACE_MS);
    }
  });
});

// --- HTTP internal (localhost:3031) ---
function jsonRes(res: ServerResponse, code: number, data: unknown) {
  res.writeHead(code, { "Content-Type": "application/json" });
  res.end(JSON.stringify(data));
}

const internal = createServer((req: IncomingMessage, res: ServerResponse) => {
  const url = req.url ?? "";
  if (req.method === "GET" && url.startsWith("/health")) {
    jsonRes(res, 200, {
      ok: true,
      clients,
      polling,
      machineState: lastMachineState,
      logsBuffered: ring.logs.length,
      envLoaded: Boolean(IB_KEY && IB_MACHINE),
    });
    return;
  }
  if (req.method === "POST" && url.startsWith("/notify")) {
    let body = "";
    req.on("data", (c: Buffer) => (body += c.toString("utf8")));
    req.on("end", () => {
      let message = "";
      try {
        message = String((JSON.parse(body) as { message?: string }).message ?? "");
      } catch {
        /* body invalid */
      }
      if (message) {
        pushLog("kontrol", message);
        io.emit("logs", { lines: [ring.logs[ring.logs.length - 1]] });
        io.emit("notify", { message });
      }
      jsonRes(res, 200, { ok: true });
    });
    return;
  }
  jsonRes(res, 404, { ok: false });
});

httpServer.listen(SOCKET_PORT, () => {
  console.log(`[dzeck-live] socket.io berjalan di port ${SOCKET_PORT} (path "/")`);
});
internal.listen(INTERNAL_PORT, "127.0.0.1", () => {
  console.log(`[dzeck-live] HTTP internal di 127.0.0.1:${INTERNAL_PORT}`);
  if (!IB_KEY || !IB_MACHINE) {
    console.error("[dzeck-live] PERINGATAN: INSTABOX_API_KEY / INSTABOX_MACHINE_ID belum termuat");
  }
});

process.on("SIGTERM", () => {
  httpServer.close();
  internal.close();
  process.exit(0);
});
process.on("SIGINT", () => {
  httpServer.close();
  internal.close();
  process.exit(0);
});
