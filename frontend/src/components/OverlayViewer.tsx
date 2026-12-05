"use client";

import React, { useState } from "react";
import type { DiagnosticPredictionResponse } from "@/types/diagnostic";

interface OverlayViewerProps {
  result: DiagnosticPredictionResponse | null;
}

type ViewMode = "overlay" | "heatmap" | "original";

export function OverlayViewer({ result }: OverlayViewerProps) {
  const [viewMode, setViewMode] = useState<ViewMode>("overlay");

  if (!result) {
    return (
      <div className="flex h-full min-h-[380px] flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-900/70 p-6 text-center">
        <p className="text-sm font-medium text-slate-300">No diagnostic scan analyzed yet</p>
        <p className="mt-1 max-w-md text-xs text-slate-500">
          Upload a chest X-ray or brain MRI image to inspect class probability distributions,
          Grad-CAM saliency highlights, and stage-by-stage execution latency.
        </p>
      </div>
    );
  }

  const activeBase64 =
    viewMode === "overlay"
      ? result.overlay_image_base64
      : viewMode === "heatmap"
        ? result.heatmap_only_base64
        : result.original_resized_base64;

  const imageSrc = `data:image/png;base64,${activeBase64}`;

  return (
    <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/90 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-100">2. Grad-CAM Visual Overlay</h2>
          <p className="text-xs text-slate-400">{result.top_focus_region}</p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-1 text-xs">
          <button
            type="button"
            onClick={() => setViewMode("overlay")}
            className={`rounded-md px-2.5 py-1 font-medium transition ${
              viewMode === "overlay"
                ? "bg-cyan-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Grad-CAM Overlay
          </button>
          <button
            type="button"
            onClick={() => setViewMode("heatmap")}
            className={`rounded-md px-2.5 py-1 font-medium transition ${
              viewMode === "heatmap"
                ? "bg-cyan-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Heatmap Only
          </button>
          <button
            type="button"
            onClick={() => setViewMode("original")}
            className={`rounded-md px-2.5 py-1 font-medium transition ${
              viewMode === "original"
                ? "bg-cyan-500 text-slate-950"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Normalized Scan
          </button>
        </div>
      </div>

      <div className="flex items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-black p-3">
        <img
          src={imageSrc}
          alt={`Diagnostic scan ${viewMode} view`}
          className="max-h-[360px] w-auto rounded-lg object-contain"
        />
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3.5">
          <div className="text-xs uppercase tracking-wider text-slate-400">Primary Finding</div>
          <div className="mt-1 text-base font-semibold text-cyan-300">{result.predicted_label}</div>
          <div className="mt-0.5 text-xs text-slate-300">
            Confidence: <span className="font-mono font-semibold">{result.confidence_pct.toFixed(2)}%</span>
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-slate-950/80 p-3.5">
          <div className="mb-2 text-xs uppercase tracking-wider text-slate-400">
            Class Probability Distribution
          </div>
          <div className="space-y-2">
            {result.probabilities.map((item) => (
              <div key={item.label} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-200">{item.label}</span>
                  <span className="font-mono text-slate-300">{item.confidence_pct.toFixed(2)}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-cyan-400"
                    style={{ width: `${Math.min(100, Math.max(0, item.confidence_pct))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}