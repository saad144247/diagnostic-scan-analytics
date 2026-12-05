# Diagnostic Scan Analytics System

An asynchronous computer vision and medical scan analytics platform designed for low-latency analysis of **Chest X-Ray** and **Brain MRI** images. The system combines an async FastAPI gateway, OpenCV image preprocessing, a lightweight depthwise-separable vision classifier with PyTorch autograd Grad-CAM explainability, and a Next.js diagnostic dashboard inside a containerized multi-service architecture.

## Live Preview & Deployment Note

- **Frontend UI Preview:** `[https://diagnostic-scan-analytics.vercel.app](https://diagnostic-scan-analytics.vercel.app)` hosts the Next.js diagnostic dashboard interface for viewing the layout, controls, and interactive views.
- **Full Inference Pipeline Note:** Because the Python `backend` (`port 8000`) and `inference` (`port 8001` — PyTorch + ONNX Runtime + OpenCV) services are not hosted on the free frontend deployment, uploading a scan directly on the static Vercel preview will not run live model inference. To test end-to-end prediction, Grad-CAM overlays, and latency telemetry, run the services locally or via Docker Compose using the instructions below.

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
```


API Endpoints
GET /api/v1/health — Checks backend health and verifies connectivity/status of the inference service.

POST /api/v1/predict — Accepts multipart/form-data (file and modality: chest_xray | brain_mri), runs preprocessing, inference, and Grad-CAM overlay generation, and returns probabilities, base64 PNG images, focus region summary, and latency telemetry.

GET /docs — Interactive Swagger / OpenAPI specification served by FastAPI.

How It Works
Upload & Validation: The user picks Chest X-Ray or Brain MRI and uploads an image (PNG, JPEG, BMP, WebP) in the Next.js portal.

Async Preprocessing: POST /api/v1/predict checks file size and type, then runs preprocess_scan_async in an executor thread to decode the image, apply CLAHE contrast normalization, resize to 224x224, and normalize into an (1, 3, 224, 224) float32 NCHW tensor.

Model & Grad-CAM Execution: The backend sends the base64-encoded tensor over async HTTP to /infer, where the model computes class probabilities and spatial Grad-CAM weights on the final feature stage.

Overlay & Telemetry Response: The backend blends the heatmap over the resized scan with high-activation contours, records per-stage latency in milliseconds, and returns JSON to the UI.

Running with Docker Compose
Create your environment file:

Bash
cp .env.example .env
Build and start all services:

Bash
docker compose up --build -d
Access the UI at http://localhost:3000 and API docs at http://localhost:8000/docs.

Running Locally Without Docker
Inference Service (port 8001):

Bash
cd inference
pip install -r requirements.txt
PYTHONPATH=..:. uvicorn inference.src.gradcam_engine:app --host 0.0.0.0 --port 8001
Backend API (port 8000):

Bash
cd backend
pip install -r requirements.txt
PYTHONPATH=..:. INFERENCE_SERVICE_URL=http://localhost:8001 uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
Frontend UI (port 3000):

Bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev
Disclaimer
This project is a computer vision and software engineering demonstration built for research and portfolio showcase purposes. It is not a certified medical device and should not be used for clinical diagnosis or patient care decisions.
