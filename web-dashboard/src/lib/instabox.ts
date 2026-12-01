/**
 * DZECK-1 — Library server-side untuk berkomunikasi dengan mesin Linux
 * di instabox.sh (API resmi). API key TIDAK pernah dikirim ke browser.
 */

const IB_BASE = "https://api.instabox.sh";
const IB_KEY = process.env.INSTABOX_API_KEY ?? "";
export const IB_MACHINE = process.env.INSTABOX_MACHINE_ID ?? "";

export interface ExecResult {
  stdout: string;
  stderr: string;
  exitCode: number;
  oomKilled?: boolean;
}

export interface MachineInfo {
  id: string;
  name: string;
  state: string;
  desiredState: string;
  ready?: boolean;
  runStartedAt?: string;
  maxRunMinutes?: number;
  autoSuspendAfterSeconds?: number;
  oomKills?: number;
  spec?: { vcpus: number; memMiB: number; persistentDiskGiB?: number };
  runtime?: { ready?: boolean };
}

function authHeaders(extra: Record<string, string> = {}): HeadersInit {
  return { "X-API-Key": IB_KEY, ...extra };
}

/** Jalankan perintah shell di mesin remote (bash -lc). */
export async function ibExec(
  cmd: string,
  timeoutMs = 30_000
): Promise<ExecResult> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}/exec`, {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ cmd }),
      signal: ctrl.signal,
      cache: "no-store",
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`instabox exec ${res.status}: ${text.slice(0, 300)}`);
    }
    return (await res.json()) as ExecResult;
  } finally {
    clearTimeout(timer);
  }
}

/** Info mesin (state, spec, run limit). */
export async function ibMachine(): Promise<MachineInfo | null> {
  const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}`, {
    headers: authHeaders(),
    cache: "no-store",
  });
  if (!res.ok) return null;
  return (await res.json()) as MachineInfo;
}

/** Tunggu hingga mesin running (setelah start/resume). */
export async function ibWaitRunning(
  maxWaitMs = 90_000
): Promise<MachineInfo | null> {
  const deadline = Date.now() + maxWaitMs;
  while (Date.now() < deadline) {
    const m = await ibMachine();
    if (m && m.state === "running" && m.runtime?.ready) return m;
    await new Promise((r) => setTimeout(r, 4000));
  }
  return ibMachine();
}

function idemKey(): string {
  return `dz-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

/** Start mesin yang stopped (butuh Idempotency-Key). */
export async function ibStartMachine(): Promise<boolean> {
  const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}/start`, {
    method: "POST",
    headers: authHeaders({
      "Content-Type": "application/json",
      "Idempotency-Key": idemKey(),
    }),
    body: "{}",
  });
  return res.ok || res.status === 202;
}

/** Resume mesin yang paused. */
export async function ibResumeMachine(): Promise<boolean> {
  const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}/resume`, {
    method: "POST",
    headers: authHeaders({
      "Content-Type": "application/json",
      "Idempotency-Key": idemKey(),
    }),
    body: "{}",
  });
  return res.ok || res.status === 202;
}

/** Stop mesin yang running (hemat kuota). */
export async function ibStopMachine(): Promise<boolean> {
  const res = await fetch(`${IB_BASE}/v1/machines/${IB_MACHINE}/stop`, {
    method: "POST",
    headers: authHeaders({
      "Content-Type": "application/json",
      "Idempotency-Key": idemKey(),
    }),
    body: "{}",
  });
  return res.ok || res.status === 202;
}

/** Pastikan mesin siap dipakai; return state akhir. */
export async function ibEnsureRunning(): Promise<MachineInfo | null> {
  const m = await ibMachine();
  if (!m) return null;
  if (m.state === "running") return m;
  if (m.state === "paused") {
    await ibResumeMachine();
    return ibWaitRunning();
  }
  await ibStartMachine();
  return ibWaitRunning();
}

/** Baca file dari mesin remote (raw bytes). */
export async function ibReadFile(path: string): Promise<string | null> {
  const res = await fetch(
    `${IB_BASE}/v1/machines/${IB_MACHINE}/files/content?path=${encodeURIComponent(path)}`,
    { headers: authHeaders(), cache: "no-store" }
  );
  if (!res.ok) return null;
  return await res.text();
}
