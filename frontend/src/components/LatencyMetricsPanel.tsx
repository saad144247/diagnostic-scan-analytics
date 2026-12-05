"use client";

import React from "react";
import type { DiagnosticPredictionResponse } from "@/types/diagnostic";

interface LatencyMetricsPanelProps {
  result: DiagnosticPredictionResponse | null;
}

export function LatencyMetricsPanel({ result }: LatencyMetricsPanelProps) {
  if (!result) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-5">
        <h2 className="text-base font-semibold text-slate-100">3. Inference Latency Telemetry</h2>
        <p className="mt-2 text-xs text-slate-400">
          Metrics populate after each asynchronous `/api/v1/predict` execution. Target ONNX
          forward-pass latency is &lt;100 ms.
        </p>
      </div>
    );
  }

  const { latency } = result;
  const stages = [
    { name: "Async Preprocessing", ms: latency.preprocessing_ms },
    { name: "ONNX Runtime Inference", ms: latency.inference_ms },
    { name: "Grad-CAM Overlay Synthesis", ms: latency.gradcam_ms },
    { name: "Async HTTP Roundtrip", ms: latency.network_roundtrip_ms },
  ];

  return (
    <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/90 p-5">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-base font-semibold text-slate-100">3. Inference Latency Telemetry</h2>
        <span
          className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${
            latency.sub_100ms_inference
              ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/40"
              : "bg-amber-500/15 text-amber-300 border border-amber-500/40"
          }`}
        >
          {latency.sub_100ms_inference ? "Sub-100ms ONNX Pass" : ">=100ms ONNX Pass"}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">ONNX Inference</div>
          <div className="mt-1 font-mono text-xl font-bold text-cyan-300">
            {latency.inference_ms.toFixed(2)} ms
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">Total Pipeline</div>
          <div className="mt-1 font-mono text-xl font-bold text-slate-100">
            {latency.total_pipeline_ms.toFixed(2)} ms
          </div>
        </div>
      </div>

      <div className="space-y-2.5">
        {stages.map((stage) => {
          const sharePct =
            latency.total_pipeline_ms > 0
              ? Math.min(100, (stage.ms / latency.total_pipeline_ms) * 100)
              : 0;
          return (
            <div key={stage.name} className="space-y-1 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-300">{stage.name}</span>
                <span className="font-mono text-slate-200">{stage.ms.toFixed(2)} ms</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-sky-400"
                  style={{ width: `${sharePct}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="border-t border-slate-800 pt-3 text-[11px] text-slate-400">
        <div>Request ID: <span className="font-mono text-slate-300">{result.request_id}</span></div>
        <div className="mt-0.5">Runtime: {result.model_runtime}</div>
      </div>
    </div>
  );
}