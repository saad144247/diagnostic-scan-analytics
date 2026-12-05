"use client";

import React, { useRef, useState } from "react";
import type { ScanModality } from "@/types/diagnostic";

interface DropzoneUploaderProps {
  selectedFile: File | null;
  modality: ScanModality;
  isSubmitting: boolean;
  onFileSelect: (file: File) => void;
  onModalityChange: (modality: ScanModality) => void;
  onSubmit: () => void;
}

export function DropzoneUploader({
  selectedFile,
  modality,
  isSubmitting,
  onFileSelect,
  onModalityChange,
  onSubmit,
}: DropzoneUploaderProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const droppedFile = event.dataTransfer.files?.[0];
    if (droppedFile) {
      onFileSelect(droppedFile);
    }
  };

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const picked = event.target.files?.[0];
    if (picked) {
      onFileSelect(picked);
    }
  };

  return (
    <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/90 p-5">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold text-slate-100">1. Scan Input &amp; Modality</h2>
        <span className="text-xs text-slate-400">PNG / JPEG / BMP</span>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={() => onModalityChange("chest_xray")}
          className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
            modality === "chest_xray"
              ? "border-cyan-400 bg-cyan-500/15 text-cyan-300"
              : "border-slate-700 bg-slate-800/70 text-slate-300 hover:border-slate-600"
          }`}
        >
          Chest X-Ray
        </button>
        <button
          type="button"
          onClick={() => onModalityChange("brain_mri")}
          className={`rounded-lg border px-3 py-2 text-xs font-medium transition ${
            modality === "brain_mri"
              ? "border-cyan-400 bg-cyan-500/15 text-cyan-300"
              : "border-slate-700 bg-slate-800/70 text-slate-300 hover:border-slate-600"
          }`}
        >
          Brain MRI
        </button>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-8 text-center transition ${
          isDragging
            ? "border-cyan-400 bg-cyan-950/30"
            : "border-slate-700 bg-slate-950/60 hover:border-slate-500"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/jpg,image/webp,image/bmp"
          onChange={handleFileChange}
          className="hidden"
        />
        <p className="text-sm font-medium text-slate-200">
          Drag and drop a diagnostic scan here, or click to browse
        </p>
        <p className="mt-1 text-xs text-slate-400">
          Preprocessed asynchronously at 224x224 with CLAHE contrast normalization
        </p>
      </div>

      {selectedFile && (
        <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950 px-3 py-2 text-xs">
          <span className="truncate font-medium text-slate-200">{selectedFile.name}</span>
          <span className="ml-2 shrink-0 text-slate-400">
            {(selectedFile.size / 1024).toFixed(1)} KB
          </span>
        </div>
      )}

      <button
        type="button"
        disabled={!selectedFile || isSubmitting}
        onClick={onSubmit}
        className="w-full rounded-lg bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
      >
        {isSubmitting ? "Running Async Inference & Grad-CAM..." : "Run Diagnostic Inference"}
      </button>
    </div>
  );
}