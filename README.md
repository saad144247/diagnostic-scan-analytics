# Diagnostic Scan Analytics System

An asynchronous computer vision and medical scan analytics platform designed for low-latency analysis of **Chest X-Ray** and **Brain MRI** images. The system combines an async FastAPI gateway, OpenCV image preprocessing, a lightweight depthwise-separable vision classifier with PyTorch autograd Grad-CAM explainability, and a Next.js diagnostic dashboard inside a containerized multi-service architecture.

## Key Highlights

- **Asynchronous End-to-End Pipeline:** Non-blocking FastAPI (`uvloop`) endpoints with executor-offloaded OpenCV preprocessing and persistent `httpx.AsyncClient` calls to the inference microservice.
- **Explainable AI (Grad-CAM Overlays):** Computes spatial activation gradients over the final convolutional block (`target_stage`) and renders blended `COLORMAP_JET` overlays, standalone heatmaps, and peak-saliency contour highlights.
- **Latency Telemetry & Sub-100ms Inference Target:** Tracks stage-by-stage execution time (`preprocessing_ms`, `inference_ms`, `gradcam_ms`, `network_roundtrip_ms`, `total_pipeline_ms`) and reports whether model inference executed under `100 ms`.
- **Multi-Service Containerization:** Ready to run via Docker Compose (`frontend`, `backend`, `inference`) with health checks and shared volume persistence, or locally via Python and Node.js.

## System Architecture

- **Frontend Diagnostic Portal (`frontend` — Next.js 15, React 19, TypeScript, Tailwind CSS):** Drag-and-drop image uploader, modality selector (`chest_xray` / `brain_mri`), interactive view switcher (Grad-CAM Overlay, Heatmap Only, Normalized Scan), class probability bars, and latency metrics panel.
- **Asynchronous API Gateway & Preprocessor (`backend` — Python 3.13, FastAPI, OpenCV, HTTPX):** Validates uploads, applies CLAHE contrast enhancement + resizing (`224x224`) + ImageNet normalization asynchronously, dispatches NCHW tensors to `/infer`, and composites Grad-CAM PNG overlays.
- **Inference & Grad-CAM Service (`inference` — Python 3.13, PyTorch, ONNX Runtime, FastAPI):** Runs `DiagnosticScanNet` (`target_stage` depthwise-separable CNN), warms up the runtime session on startup, and returns class probabilities alongside normalized spatial Grad-CAM maps.

## Repository Structure

```text
diagnostic-scan-analytics/
├── .env.example
├── .gitignore
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── app/
│       ├── main.py
│       ├── core/config.py
│       ├── models/schemas.py
│       ├── services/
│       │   ├── preprocessing.py
│       │   ├── inference.py
│       │   └── gradcam.py
│       └── api/
│           ├── dependencies.py
│           └── routes/
│               ├── health.py
│               └── predict.py
├── inference/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── artifacts/
│   └── src/
│       ├── model_def.py
│       ├── export_onnx.py
│       └── gradcam_engine.py
└── frontend/
    ├── Dockerfile
    ├── package.json
    ├── next.config.ts
    ├── tsconfig.json
    └── src/
        ├── app/
        │   ├── globals.css
        │   ├── layout.tsx
        │   └── page.tsx
        ├── components/
        │   ├── DiagnosticPortal.tsx
        │   ├── DropzoneUploader.tsx
        │   ├── OverlayViewer.tsx
        │   └── LatencyMetricsPanel.tsx
        ├── lib/api.ts
        └── types/diagnostic.ts