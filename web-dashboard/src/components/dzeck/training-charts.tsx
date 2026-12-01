"use client";

import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { TrainEvent } from "@/lib/dzeck-types";

interface Props {
  events: TrainEvent[];
}

interface ChartPoint {
  step: number;
  loss?: number;
  val_loss?: number;
  val_ppl?: number;
  lr?: number;
  tps?: number;
}

function mergeEvents(events: TrainEvent[]): ChartPoint[] {
  const map = new Map<number, ChartPoint>();
  for (const e of events) {
    const cur = map.get(e.step) ?? { step: e.step };
    if (e.type === "train") {
      cur.loss = e.loss;
      cur.lr = e.lr;
      cur.tps = e.tps;
    } else {
      cur.val_loss = e.val_loss;
      cur.val_ppl = e.val_ppl;
    }
    map.set(e.step, cur);
  }
  return Array.from(map.values()).sort((a, b) => a.step - b.step);
}

const tooltipStyle = {
  backgroundColor: "#18181b",
  border: "1px solid #3f3f46",
  borderRadius: "8px",
  fontSize: "12px",
  color: "#e4e4e7",
};

function ChartFrame({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="h-[300px] w-full">
      <div className="mb-2 text-xs text-zinc-500">{title}</div>
      {children}
    </div>
  );
}

export function TrainingCharts({ events }: Props) {
  const data = mergeEvents(events);
  const valPoints = data.filter((d) => d.val_loss !== undefined);

  return (
    <Card className="border-zinc-800 bg-zinc-900/60 shadow-none">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center justify-between text-sm font-semibold text-zinc-200">
          <span>Kurva Pembelajaran</span>
          <span className="text-xs font-normal text-zinc-500">
            {data.length} titik data · {valPoints.length} validasi
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent>
        {data.length === 0 ? (
          <div className="flex h-[300px] items-center justify-center text-sm text-zinc-600">
            Belum ada data training — mulai pipeline untuk melihat kurva loss
            turun secara langsung.
          </div>
        ) : (
          <Tabs defaultValue="loss">
            <TabsList className="bg-zinc-800/60">
              <TabsTrigger value="loss" className="text-xs data-[state=active]:bg-zinc-700">
                Loss
              </TabsTrigger>
              <TabsTrigger value="ppl" className="text-xs data-[state=active]:bg-zinc-700">
                Perplexity
              </TabsTrigger>
              <TabsTrigger value="speed" className="text-xs data-[state=active]:bg-zinc-700">
                LR & Kecepatan
              </TabsTrigger>
            </TabsList>
            <TabsContent value="loss" className="mt-3">
              <ChartFrame title="Cross-entropy loss — train (hijau) vs validasi (teal)">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data} margin={{ top: 5, right: 10, bottom: 0, left: -18 }}>
                    <CartesianGrid stroke="#27272a" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="step"
                      stroke="#71717a"
                      fontSize={11}
                      tickLine={false}
                    />
                    <YAxis stroke="#71717a" fontSize={11} tickLine={false} domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      labelFormatter={(l) => `step ${l}`}
                    />
                    <Line
                      type="monotone"
                      dataKey="loss"
                      name="train loss"
                      stroke="#10b981"
                      strokeWidth={1.6}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="val_loss"
                      name="val loss"
                      stroke="#14b8a6"
                      strokeWidth={2}
                      dot={{ r: 2.5, fill: "#14b8a6" }}
                      connectNulls
                    />
                  </LineChart>
                </ResponsiveContainer>
              </ChartFrame>
            </TabsContent>
            <TabsContent value="ppl" className="mt-3">
              <ChartFrame title="Perplexity validasi (e^val_loss) — makin rendah makin baik">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data} margin={{ top: 5, right: 10, bottom: 0, left: -8 }}>
                    <CartesianGrid stroke="#27272a" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="step"
                      stroke="#71717a"
                      fontSize={11}
                      tickLine={false}
                    />
                    <YAxis stroke="#71717a" fontSize={11} tickLine={false} domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={tooltipStyle}
                      labelFormatter={(l) => `step ${l}`}
                    />
                    <Line
                      type="monotone"
                      dataKey="val_ppl"
                      name="val ppl"
                      stroke="#f59e0b"
                      strokeWidth={2}
                      dot={{ r: 2.5, fill: "#f59e0b" }}
                      connectNulls
                    />
                  </LineChart>
                </ResponsiveContainer>
              </ChartFrame>
            </TabsContent>
            <TabsContent value="speed" className="mt-3">
              <ChartFrame title="Learning rate (amber) & throughput token/detik (hijau)">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data} margin={{ top: 5, right: 10, bottom: 0, left: -8 }}>
                    <CartesianGrid stroke="#27272a" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="step"
                      stroke="#71717a"
                      fontSize={11}
                      tickLine={false}
                    />
                    <YAxis yAxisId="lr" stroke="#71717a" fontSize={11} tickLine={false} />
                    <YAxis yAxisId="tps" orientation="right" stroke="#71717a" fontSize={11} tickLine={false} />
                    <Tooltip contentStyle={tooltipStyle} labelFormatter={(l) => `step ${l}`} />
                    <Line
                      yAxisId="lr"
                      type="monotone"
                      dataKey="lr"
                      name="learning rate"
                      stroke="#f59e0b"
                      strokeWidth={1.6}
                      dot={false}
                    />
                    <Line
                      yAxisId="tps"
                      type="monotone"
                      dataKey="tps"
                      name="token/detik"
                      stroke="#10b981"
                      strokeWidth={1.4}
                      dot={false}
                      connectNulls
                    />
                  </LineChart>
                </ResponsiveContainer>
              </ChartFrame>
            </TabsContent>
          </Tabs>
        )}
      </CardContent>
    </Card>
  );
}
