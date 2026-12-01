"use client";

import { History } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Badge } from "@/components/ui/badge";
import type { SampleEvent } from "@/lib/dzeck-types";
import { fmtNum, fmtPpl } from "@/lib/dzeck-format";

interface Props {
  samples: SampleEvent[];
}

export function SamplesTimeline({ samples }: Props) {
  const ordered = [...samples].sort((a, b) => b.step - a.step);

  return (
    <Card className="flex h-full flex-col border-zinc-800 bg-zinc-900/60 shadow-none">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center justify-between text-sm font-semibold text-zinc-200">
          <span className="flex items-center gap-2">
            <History className="size-4 text-teal-400" />
            Bukti Belajar: Sampel per Step
          </span>
          <span className="text-xs font-normal text-zinc-500">
            {samples.length} sampel
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="flex-1">
        {ordered.length === 0 ? (
          <div className="flex h-40 items-center justify-center text-center text-sm text-zinc-600">
            Sampel otomatis muncul setiap interval validasi — terlihat bagaimana
            kualitas teks meningkat seiring training.
          </div>
        ) : (
          <ScrollArea className="h-[420px] pr-3">
            <div className="space-y-3">
              {ordered.map((s, i) => (
                <div
                  key={`${s.step}-${i}`}
                  className="rounded-md border border-zinc-800 bg-zinc-950/60 p-3"
                >
                  <div className="mb-1.5 flex flex-wrap items-center gap-2">
                    <Badge
                      variant="outline"
                      className="border-zinc-700 bg-zinc-800/60 font-mono text-[10px] text-zinc-300"
                    >
                      step {s.step}
                    </Badge>
                    {s.val_loss !== undefined && (
                      <span className="text-[11px] text-zinc-500">
                        val loss{" "}
                        <span className="font-mono text-teal-400">
                          {fmtNum(s.val_loss)}
                        </span>
                        {s.val_ppl !== undefined && (
                          <>
                            {" "}
                            · ppl{" "}
                            <span className="font-mono text-teal-400">
                              {fmtPpl(s.val_ppl)}
                            </span>
                          </>
                        )}
                      </span>
                    )}
                  </div>
                  <p className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-zinc-300">
                    {s.output}
                  </p>
                </div>
              ))}
            </div>
          </ScrollArea>
        )}
      </CardContent>
    </Card>
  );
}
