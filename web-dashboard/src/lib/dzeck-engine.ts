/**
 * DZECK-1 — Engine generation bersama (dipakai /api/dzeck/generate dan /api/dzeck/chat).
 *
 * Alur: pastikan mesin instabox hidup → coba FastAPI di mesin (model sudah
 * termuat di RAM, cepat) → fallback CLI (muat checkpoint best).
 * API key tidak pernah keluar dari server.
 */
import { ibEnsureRunning, ibExec } from "@/lib/instabox";

export type DzeckEngine = "dzeck" | "pretrained";

export interface DzeckGenParams {
  prompt: string;
  maxTokens: number;
  temperature: number;
  topK: number;
  topP: number;
  /** "dzeck" = model hasil training dari nol; "pretrained" = bobot open-source GPT-2 Indonesia (MIT) */
  engine?: DzeckEngine;
}

export interface DzeckGenResult {
  ok: boolean;
  output?: string;
  engine?: "fastapi" | "cli" | "pretrained";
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
  const engine: DzeckEngine = params.engine ?? "dzeck";

  // Pastikan mesin hidup (start/resume otomatis bila perlu)
  const m = await ibEnsureRunning();
  if (m?.state !== "running") {
    return {
      ok: false,
      error: `Mesin Linux belum siap (state: ${m?.state ?? "?"}) — coba lagi sebentar`,
      machineState: m?.state,
    };
  }

  // Jalur khusus model pretrained open-source (GPT-2 Indonesia, MIT)
  if (engine === "pretrained") {
    return runPretrainedGenerate({
      prompt,
      maxTokens,
      temperature,
      topK,
      topP,
    });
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

/**
 * Generation memakai bobot pretrained open-source
 * (cahya/gpt2-small-indonesian-522M, MIT, 124 jt parameter).
 * Bobot diunduh sekali ke /data/dzeck-1/pretrained (persisten).
 */
async function runPretrainedGenerate(params: {
  prompt: string;
  maxTokens: number;
  temperature: number;
  topK: number;
  topP: number;
}): Promise<DzeckGenResult> {
  const { prompt, maxTokens, temperature, topK, topP } = params;

  // Pastikan bobot sudah terunduh; bila belum, luncurkan setup di background
  const probe = await ibExec(
    "cd /data/dzeck-1 && if [ -f pretrained/gpt2-small-indonesian/pytorch_model.bin ]; then echo READY; elif pgrep -f pretrained_setup >/dev/null 2>&1; then echo DOWNLOADING; else (nohup bash scripts/pretrained_setup.sh >/dev/null 2>&1 &); echo STARTING; fi",
    15_000
  );
  const probeState = probe.stdout?.trim().split("\n").pop() ?? "UNKNOWN";
  if (probeState !== "READY") {
    return {
      ok: false,
      engine: "pretrained",
      error:
        probeState === "DOWNLOADING"
          ? "Model pretrained sedang diunduh (487 MB) — coba lagi dalam 2-5 menit"
          : "Bobot model belum ada — pengunduhan baru dimulai, coba lagi dalam 3-6 menit",
    };
  }

  // 1) Coba FastAPI serve_opensource (model warm di RAM — paling cepat)
  try {
    const health = await ibExec(
      "curl -s -m 6 http://127.0.0.1:8001/health 2>/dev/null || echo NOAPI",
      12_000
    );
    if (health.stdout?.trim().startsWith("{")) {
      const genCmd =
        `P=$(echo ${b64(prompt)} | base64 -d); ` +
        `curl -s -m 55 -X POST http://127.0.0.1:8001/generate ` +
        `-H 'Content-Type: application/json' ` +
        `-d "$(python3 -c "import json,sys;print(json.dumps({'prompt':sys.argv[1],'model':'gpt2-id','max_tokens':int(sys.argv[2]),'temperature':float(sys.argv[3]),'top_k':int(sys.argv[4]),'top_p':float(sys.argv[5])}))" "$P" ${NUM(maxTokens)} ${NUM(temperature)} ${NUM(topK)} ${NUM(topP)})"`;
      const gen = await ibExec(genCmd, 60_000);
      const genOut = gen.stdout?.trim() ?? "";
      if (genOut.startsWith("{")) {
        const parsed = JSON.parse(genOut) as {
          ok?: boolean;
          output?: string;
          gen_seconds?: number;
        };
        if (parsed.output !== undefined) {
          return {
            ok: true,
            output: parsed.output,
            engine: "pretrained",
            genSeconds: parsed.gen_seconds,
          };
        }
      }
    } else {
      // Server belum jalan: nyalakan sekali (idempoten), request ini jatuh ke fallback
      await ibExec(
        "cd /data/dzeck-1 && (nohup ./venv/bin/python -m uvicorn src.serve_opensource:app --host 127.0.0.1 --port 8001 >> logs/opensource_serve.log 2>&1 &) && echo SERVER_STARTED",
        15_000
      );
    }
  } catch {
    // jatuh ke jalur background di bawah
  }

  // 2) Fallback: proses background + polling (tahan CPU sibuk / request lama)
  // di mesin (nohup) lalu hasilnya dipolling — karena exec API instabox
  // memotong perintah lama (~60 dtk), sementara muat+generate bisa lebih.
  const launchCmd =
    `cd /data/dzeck-1 && P=$(echo ${b64(prompt)} | base64 -d) && ` +
    `rm -f logs/pretrained_run.json logs/pretrained_run.err && ` +
    `nohup ./venv/bin/python -m src.generate_pretrained --prompt "$P" ` +
    `--max-tokens ${NUM(maxTokens)} --temperature ${NUM(temperature)} ` +
    `--top-k ${NUM(topK)} --top-p ${NUM(topP)} ` +
    `> logs/pretrained_run.json 2> logs/pretrained_run.err & echo PID:$!`;

  const launch = await ibExec(launchCmd, 15_000);
  if (!launch.stdout?.includes("PID:")) {
    return {
      ok: false,
      engine: "pretrained",
      error: "Gagal meluncurkan proses generation di mesin",
    };
  }

  // Polling hasil (maks ~92 dtk total; masing-masing exec pendek)
  const deadline = Date.now() + 92_000;
  while (Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5000));
    const poll = await ibExec(
      "cd /data/dzeck-1 && if [ -s logs/pretrained_run.json ]; then cat logs/pretrained_run.json; elif pgrep -f src.generate_pretrained >/dev/null; then echo PENDING; else echo FAILED; tail -c 300 logs/pretrained_run.err 2>/dev/null; fi",
      10_000
    );
    const out = poll.stdout?.trim() ?? "";
    if (out === "PENDING") continue;
    if (out.startsWith("FAILED")) {
      return {
        ok: false,
        engine: "pretrained",
        error: `Generation pretrained gagal: ${
          out.replace("FAILED", "").trim() || "lihat log mesin"
        }`,
      };
    }
    const jsonMatch = out.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      try {
        const parsed = JSON.parse(jsonMatch[0]) as {
          ok?: boolean;
          output?: string;
          gen_seconds?: number;
        };
        if (parsed.output !== undefined) {
          return {
            ok: true,
            output: parsed.output,
            engine: "pretrained",
            genSeconds: parsed.gen_seconds,
          };
        }
      } catch {
        /* coba polling berikutnya */
      }
    }
  }

  // Timeout: proses mungkin masih berjalan (CPU dibagi dengan training)
  const still = await ibExec(
    "pgrep -f src.generate_pretrained >/dev/null && echo BUSY || echo DONE",
    8_000
  );
  return {
    ok: false,
    engine: "pretrained",
    error:
      still.stdout?.trim() === "BUSY"
        ? "Masih diproses di mesin (CPU dibagi dengan training) — hasilnya siap dalam ~1 menit, coba generate lagi"
        : "Generation pretrained melebihi batas waktu — coba lagi",
  };
}
