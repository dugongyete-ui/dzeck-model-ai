"use client";

import { useState } from "react";
import { Loader2, Send, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import type { GenerateResponse } from "@/lib/dzeck-types";

const PRESETS = [
  "Indonesia adalah negara",
  "Ibu kota provinsi Jawa Barat adalah",
  "Pada zaman dahulu, ada seorang raja yang",
  "Ilmu pengetahuan dan teknologi berkembang",
];

type Engine = "dzeck" | "pretrained";

const ENGINE_INFO: Record<
  Engine,
  { label: string; hint: string; badge: string }
> = {
  dzeck: {
    label: "DZECK-1 (dari nol)",
    hint: "3,4 jt parameter — dilatih murni dari inisialisasi acak di mesin ini",
    badge: "proyek latihan",
  },
  pretrained: {
    label: "GPT-2 Indo (instan)",
    hint: "124 jt parameter — bobot open-source cahya/gpt2-small-indonesian (MIT), siap pakai",
    badge: "open-source",
  },
};

interface Props {
  hasModel: boolean;
  toast: (msg: string, ok: boolean) => void;
}

export function Playground({ hasModel, toast }: Props) {
  const [engine, setEngine] = useState<Engine>("dzeck");
  const [prompt, setPrompt] = useState("Indonesia adalah negara");
  const [maxTokens, setMaxTokens] = useState(80);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(50);
  const [topP, setTopP] = useState(0.95);
  const [busy, setBusy] = useState(false);
  const [output, setOutput] = useState<string | null>(null);
  const [meta, setMeta] = useState<string | null>(null);

  async function generate() {
    if (!prompt.trim()) {
      toast("Prompt tidak boleh kosong", false);
      return;
    }
    setBusy(true);
    setOutput(null);
    try {
      const res = await fetch("/api/dzeck/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          max_tokens: maxTokens,
          temperature,
          top_k: topK,
          top_p: topP,
          engine,
        }),
      });
      const data = (await res.json()) as GenerateResponse;
      if (data.ok && data.output) {
        setOutput(data.output);
        setMeta(
          `${data.gen_seconds ?? "—"}s via ${String((data.meta as Record<string, unknown>)?.engine ?? "engine")}`
        );
      } else {
        toast(data.error ?? "Generation gagal", false);
      }
    } catch (e) {
      toast(e instanceof Error ? e.message : "Gagal terhubung", false);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm font-semibold text-zinc-200">
          <Sparkles className="size-4 text-amber-400" />
          Playground Generasi Teks
          {!hasModel && engine === "dzeck" && (
            <span className="ml-auto text-[11px] font-normal text-zinc-500">
              butuh checkpoint — mulai training dulu
            </span>
          )}
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Pemilih engine */}
        <div className="space-y-1.5">
          <div className="grid grid-cols-2 gap-2">
            {(Object.keys(ENGINE_INFO) as Engine[]).map((key) => {
              const active = engine === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setEngine(key)}
                  aria-pressed={active}
                  className={`rounded-md border px-3 py-2 text-left transition ${
                    active
                      ? "border-emerald-700 bg-emerald-950/50"
                      : "border-zinc-800 bg-zinc-950/40 hover:border-zinc-700"
                  }`}
                >
                  <span
                    className={`block text-xs font-semibold ${
                      active ? "text-emerald-400" : "text-zinc-400"
                    }`}
                  >
                    {ENGINE_INFO[key].label}
                  </span>
                  <span
                    className={`mt-0.5 block text-[10px] ${
                      active ? "text-emerald-600" : "text-zinc-600"
                    }`}
                  >
                    {ENGINE_INFO[key].badge}
                  </span>
                </button>
              );
            })}
          </div>
          <p className="text-[11px] leading-snug text-zinc-500">
            {ENGINE_INFO[engine].hint}
          </p>
        </div>

        <div className="space-y-1.5">
          <Label htmlFor="dz-prompt" className="text-xs text-zinc-400">
            Prompt (Bahasa Indonesia)
          </Label>
          <Textarea
            id="dz-prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value.slice(0, 512))}
            placeholder="Tulis awal kalimat..."
            className="min-h-[70px] border-zinc-700 bg-zinc-950/60 text-sm text-zinc-100 placeholder:text-zinc-600 focus-visible:ring-emerald-600"
          />
          <div className="flex flex-wrap gap-1.5 pt-1">
            {PRESETS.map((p) => (
              <button
                key={p}
                onClick={() => setPrompt(p)}
                className="rounded-full border border-zinc-700 bg-zinc-800/50 px-2.5 py-1 text-[11px] text-zinc-400 transition hover:border-emerald-700 hover:text-emerald-400"
              >
                {p.length > 28 ? p.slice(0, 28) + "..." : p}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-x-6 gap-y-3 md:grid-cols-4">
          <div className="space-y-1.5">
            <Label className="flex justify-between text-xs text-zinc-400">
              Token maks <span className="font-mono text-zinc-300">{maxTokens}</span>
            </Label>
            <Slider
              value={[maxTokens]}
              min={10}
              max={200}
              step={10}
              onValueChange={(v) => setMaxTokens(v[0])}
            />
          </div>
          <div className="space-y-1.5">
            <Label className="flex justify-between text-xs text-zinc-400">
              Temperature <span className="font-mono text-zinc-300">{temperature.toFixed(2)}</span>
            </Label>
            <Slider
              value={[temperature]}
              min={0.1}
              max={2}
              step={0.05}
              onValueChange={(v) => setTemperature(v[0])}
            />
          </div>
          <div className="space-y-1.5">
            <Label className="flex justify-between text-xs text-zinc-400">
              Top-K <span className="font-mono text-zinc-300">{topK}</span>
            </Label>
            <Slider
              value={[topK]}
              min={0}
              max={100}
              step={5}
              onValueChange={(v) => setTopK(v[0])}
            />
          </div>
          <div className="space-y-1.5">
            <Label className="flex justify-between text-xs text-zinc-400">
              Top-P{" "}
              <span className="font-mono text-zinc-300">{topP.toFixed(2)}</span>
            </Label>
            <Slider
              value={[topP]}
              min={0.1}
              max={1}
              step={0.05}
              onValueChange={(v) => setTopP(v[0])}
            />
          </div>
        </div>

        <Button
          onClick={generate}
          disabled={busy || (engine === "dzeck" && !hasModel)}
          className="h-9 w-full gap-1.5 bg-emerald-600 text-xs font-medium text-white hover:bg-emerald-500"
        >
          {busy ? (
            <Loader2 className="size-3.5 animate-spin" />
          ) : (
            <Send className="size-3.5" />
          )}
          {busy
            ? engine === "pretrained"
              ? "Memproses di mesin — 30-120 dtk saat training aktif..."
              : "Menghasilkan teks (model berjalan di CPU)..."
            : "Generate"}
        </Button>

        {output !== null && (
          <div className="rounded-md border border-zinc-800 bg-zinc-950/70 p-3">
            <div className="mb-1.5 flex items-center justify-between text-[11px] text-zinc-500">
              <span className="flex items-center gap-1">
                <Sparkles className="size-3 text-emerald-400" />
                {engine === "pretrained" ? "Output GPT-2 Indo (pretrained)" : "Output DZECK-1"}
              </span>
              {meta && <span className="font-mono">{meta}</span>}
            </div>
            <p className="whitespace-pre-wrap font-mono text-[13px] leading-relaxed text-zinc-200">
              {output}
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
