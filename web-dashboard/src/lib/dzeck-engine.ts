/**
 * DZECK-1 — Engine generation bersama (dipakai /api/dzeck/generate dan /api/dzeck/chat).
 *
 * SATU model DZECK-1 (v2 = merge GPT-2 Indonesian 124M MIT + continued
 * pretraining pada korpus sendiri; fallback v1 model dari-nol).
 *
 * Alur: pastikan mesin instabox hidup → coba FastAPI di mesin (model sudah
 * termuat di RAM, cepat; server memilih v2 dulu lalu v1) → fallback CLI v2
 * → fallback CLI v1. API key tidak pernah keluar dari server.
 */
import { ibEnsureRunning, ibExec } from "@/lib/instabox";

export type DzeckEngine = "dzeck";

export interface DzeckGenParams {
  prompt: string;
  maxTokens: number;
  temperature: number;
  topK: number;
  topP: number;
  /** Deprecated: diterima demi kompatibilitas lama, diabaikan (model tunggal). */
  engine?: string;
}

export interface DzeckGenResult {
  ok: boolean;
  output?: string;
  /** "fastapi" | "cli-v2" | "cli-v1" */
  engine?: string;
  genSeconds?: number;
  error?: string;
  machineState?: string;
}

function b64(text: string): string {
  return Buffer.from(text, "utf8").toString("base64");
}

const NUM = (v: number) => String(v);

export async function runDzeckGenerate(
  params: DzeckGenParams
): Promise<DzeckGenResult> {
  const { prompt, maxTokens, temperature, topK, topP } = params;

  // Pastikan mesin hidup (start/resume otomatis bila perlu)
  const m = await ibEnsureRunning();
  if (m?.state !== "running") {
    return {
      ok: false,
      error: `Mesin Linux belum siap (state: ${m?.state ?? "?"}) — coba lagi sebentar`,
      machineState: m?.state,
    };
  }

  // 1) Coba lewat FastAPI (model termuat di RAM -> cepat; v2 utama, v1 fallback)
  try {
    const healthExec = await ibExec(
      "curl -s -m 6 http://127.0.0.1:8000/health 2>/dev/null || echo NOAPI",
      12_000
    );
    const healthRaw = healthExec.stdout?.trim() ?? "NOAPI";
    if (healthRaw !== "NOAPI") {
      const health = JSON.parse(healthRaw) as { model_loaded?: boolean };
      if (health.model_loaded) {
        const genCmd =
          `P=$(echo ${b64(prompt)} | base64 -d); ` +
          `curl -s -m 60 -X POST http://127.0.0.1:8000/generate ` +
          `-H 'Content-Type: application/json' ` +
          `-d "$(python3 -c "import json,sys;print(json.dumps({'prompt':sys.argv[1],'max_tokens':int(sys.argv[2]),'temperature':float(sys.argv[3]),'top_k':int(sys.argv[4]),'top_p':float(sys.argv[5])}))" "$P" ${NUM(maxTokens)} ${NUM(temperature)} ${NUM(topK)} ${NUM(topP)})"`;
        const genExec = await ibExec(genCmd, 75_000);
        const out = genExec.stdout?.trim() ?? "";
        if (out.startsWith("{")) {
          const parsed = JSON.parse(out) as {
            output?: string;
            engine?: string;
            gen_seconds?: number;
            detail?: string;
          };
          if (parsed.output !== undefined) {
            return {
              ok: true,
              output: parsed.output,
              engine: parsed.engine ?? "fastapi",
              genSeconds: parsed.gen_seconds,
            };
          }
        }
      }
    } else {
      // API belum jalan: nyalakan sekali (untuk request berikutnya lebih cepat)
      await ibExec(
        "cd /data/dzeck-1 && bash scripts/start_api.sh 2>/dev/null || true",
        15_000
      );
    }
  } catch {
    // jatuh ke fallback CLI di bawah
  }

  // 2) Fallback: proses background via CLI v2 + polling (muat model 124M
  //    di CPU bisa >60 dtk, melebihi batas satu exec — jalankan nohup lalu poll)
  const v2Launch =
    `cd /data/dzeck-1 && P=$(echo ${b64(prompt)} | base64 -d) && ` +
    `rm -f logs/gen_v2_run.json logs/gen_v2_run.err && ` +
    `nohup ./venv/bin/python -m src.generate_v2 --prompt "$P" ` +
    `--max-tokens ${NUM(maxTokens)} --temperature ${NUM(temperature)} ` +
    `--top-k ${NUM(topK)} --top-p ${NUM(topP)} ` +
    `--json > logs/gen_v2_run.json 2> logs/gen_v2_run.err & echo PID:$!`;
  const launch = await ibExec(v2Launch, 15_000);
  if (launch.stdout?.includes("PID:")) {
    const deadline = Date.now() + 90_000;
    while (Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 5000));
      const poll = await ibExec(
        "cd /data/dzeck-1 && if [ -s logs/gen_v2_run.json ]; then cat logs/gen_v2_run.json; " +
          "elif pgrep -f src.generate_v2 >/dev/null; then echo PENDING; " +
          "else echo FAILED; tail -c 300 logs/gen_v2_run.err 2>/dev/null; fi",
        10_000
      );
      const out = poll.stdout?.trim() ?? "";
      if (out === "PENDING") continue;
      const jsonMatch = out.match(/\{[\s\S]*\}/);
      if (jsonMatch && !out.startsWith("FAILED")) {
        try {
          const parsed = JSON.parse(jsonMatch[0]) as {
            output?: string;
            error?: string;
            gen_seconds?: number;
            engine?: string;
          };
          if (parsed.output !== undefined) {
            return {
              ok: true,
              output: parsed.output,
              engine: parsed.engine ?? "cli-v2",
              genSeconds: parsed.gen_seconds,
            };
          }
          if (parsed.error) break; // v2 gagal -> coba v1 di bawah
        } catch {
          /* coba polling berikutnya */
        }
      }
      if (out.startsWith("FAILED")) break;
    }
  }

  // 3) Fallback terakhir: CLI v1 (model 3,36 jt dari nol — pasti cepat)
  const v1Cmd =
    `cd /data/dzeck-1 && P=$(echo ${b64(prompt)} | base64 -d) && ` +
    `./venv/bin/python -m src.generate --prompt "$P" ` +
    `--max-tokens ${NUM(maxTokens)} --temperature ${NUM(temperature)} ` +
    `--top-k ${NUM(topK)} --top-p ${NUM(topP)} --json`;
  const v1Exec = await ibExec(v1Cmd, 110_000);
  const out1 = v1Exec.stdout?.trim() ?? "";
  if (out1.startsWith("{")) {
    const parsed = JSON.parse(out1) as {
      output?: string;
      error?: string;
      gen_seconds?: number;
    };
    if (parsed.output !== undefined) {
      return {
        ok: true,
        output: parsed.output,
        engine: "cli-v1",
        genSeconds: parsed.gen_seconds,
      };
    }
    return { ok: false, error: parsed.error ?? "Generation gagal" };
  }
  return {
    ok: false,
    error: "Generation gagal — mesin siap tapi model tidak bisa dimuat",
  };
}
