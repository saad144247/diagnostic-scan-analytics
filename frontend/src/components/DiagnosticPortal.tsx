"use client";

import React, { useEffect, useState } from "react";
import { DropzoneUploader } from "@/components/DropzoneUploader";
import { LatencyMetricsPanel } from "@/components/LatencyMetricsPanel";
import { OverlayViewer } from "@/components/OverlayViewer";
import { fetchBackendHealth, predictDiagnosticScan } from "@/lib/api";
import type {
  DiagnosticPredictionResponse,
  HealthStatusResponse,
  ScanModality,
} from "@/types/diagnostic";

export function DiagnosticPortal() {
  const [modality, setModality] = useState<ScanModality>("chest_xray");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<DiagnosticPredictionResponse | null>(null);
  const [health, setHealth] = useState<HealthStatusResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetchBackendHealth()
      .then((data) => {
        if (active) setHealth(data);
      })
      .catch(() => {
        if (active) {
          setHealth({
            status: "degraded",
            service: "diagnostic-scan-backend",
            inference_reachable: false,
            inference_status: null,
          });
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsSubmitting(true);
    setErrorMessage(null);

    try {
      const prediction = await predictDiagnosticScan(selectedFile, modality);
      setResult(prediction);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unexpected prediction error.";
      setErrorMessage(message);
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <main className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <header className="mb-8 flex flex-col justify-between gap-4 border-b border-slate-800 pb-6 md:flex-row md:items-center">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Diagnostic Scan Analytics System
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Asynchronous FastAPI + ONNX Runtime computer vision pipeline with Grad-CAM visual
            overlays for Chest X-Ray and Brain MRI scans.
          </p>
        </div>

        <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900 px-3.5 py-1.5 text-xs">
          <span
            className={`h-2 w-2 rounded-full ${
              health?.status === "ok" ? "bg-emerald-400" : "bg-amber-400"
            }`}
          />
          <span className="text-slate-300">
            Pipeline: {health?.status === "ok" ? "Healthy (ONNX Ready)" : "Checking / Degraded"}
          </span>
        </div>
      </header>

      {errorMessage && (
        <div className="mb-6 rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {errorMessage}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-6 lg:col-span-4">
          <DropzoneUploader
            selectedFile={selectedFile}
            modality={modality}
            isSubmitting={isSubmitting}
            onFileSelect={(file) => {
              setSelectedFile(file);
              setErrorMessage(null);
            }}
            onModalityChange={setModality}
            onSubmit={handleAnalyze}
          />
          <LatencyMetricsPanel result={result} />
        </div>

        <div className="lg:col-span-8">
          <OverlayViewer result={result} />
        </div>
      </div>

      <footer className="mt-10 border-t border-slate-800/80 pt-4 text-xs text-slate-500">
        {result?.disclaimer ??
          "Research & analytics prototype only. Not intended for clinical diagnosis or medical decision-making."}
      </footer>
    </main>
  );
}