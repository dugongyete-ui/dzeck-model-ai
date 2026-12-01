/**
 * DZECK-1 — Engine generation bersama (dipakai /api/dzeck/generate dan /api/dzeck/chat).
 *
 * Alur: pastikan mesin instabox hidup → coba FastAPI di mesin (model sudah
 * termuat di RAM, cepat) → fallback CLI (muat checkpoint best).
 * API key tidak pernah keluar dari server.
 */
import { ibEnsureRunning, ibExec } from "@/lib/instabox";

export interface DzeckGenParams {
  prompt: string;
  maxTokens: number;
  temperature: number;
  topK: number;
  topP: number;
}

export interface DzeckGenResult {
  ok: boolean;
  output?: string;
  engine?: "fastapi" | "cli";
  genSeconds?: number;
  error?: string;
  machineState?: string;
}

function b64(text: string): string {
  return Buffer.from(text, "utf-8").toString("base64");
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

  // 1) Coba lewat FastAPI (model termuat di RAM -> cepat)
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
            gen_seconds?: number;
            detail?: string;
          };
          if (parsed.output !== undefined) {
            return {
              ok: true,
              output: parsed.output,
              engine: "fastapi",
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

  // 2) Fallback: generation langsung via CLI (muat checkpoint best)
  const cliCmd =
    `cd /data/dzeck-1 && P=$(echo ${b64(prompt)} | base64 -d) && ` +
    `./venv/bin/python -m src.generate --prompt "$P" ` +
    `--max-tokens ${NUM(maxTokens)} --temperature ${NUM(temperature)} ` +
    `--top-k ${NUM(topK)} --top-p ${NUM(topP)} --json`;
  const cliExec = await ibExec(cliCmd, 110_000);
  const out = cliExec.stdout?.trim() ?? "";
  if (out.startsWith("{")) {
    const parsed = JSON.parse(out) as {
      output?: string;
      error?: string;
      gen_seconds?: number;
    };
    if (parsed.output !== undefined) {
      return {
        ok: true,
        output: parsed.output,
        engine: "cli",
        genSeconds: parsed.gen_seconds,
      };
    }
    return { ok: false, error: parsed.error ?? "Generation gagal" };
  }
  return {
    ok: false,
    error: "Generation gagal — model mungkin belum punya checkpoint",
  };
}
