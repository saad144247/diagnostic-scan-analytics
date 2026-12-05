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


## API Endpoints

- `GET /api/v1/health` — Checks backend health and verifies connectivity/status of the inference service.
- `POST /api/v1/predict` — Accepts `multipart/form-data` (`file` and `modality`: `chest_xray` | `brain_mri`), runs preprocessing, inference, and Grad-CAM overlay generation, and returns probabilities, base64 PNG images, focus region summary, and latency telemetry.
- `GET /docs` — Interactive Swagger / OpenAPI specification served by FastAPI.

## How It Works

1. **Upload & Validation:** The user picks `Chest X-Ray` or `Brain MRI` and uploads an image (`PNG`, `JPEG`, `BMP`, `WebP`) in the Next.js portal.
2. **Async Preprocessing:** `POST /api/v1/predict` checks file size and type, then runs `preprocess_scan_async` in an executor thread to decode the image, apply CLAHE contrast normalization, resize to `224x224`, and normalize into an `(1, 3, 224, 224)` `float32` NCHW tensor.
3. **Model & Grad-CAM Execution:** The backend sends the base64-encoded tensor over async HTTP to `/infer`, where the model computes class probabilities and spatial Grad-CAM weights on the final feature stage.
4. **Overlay & Telemetry Response:** The backend blends the heatmap over the resized scan with high-activation contours, records per-stage latency in milliseconds, and returns JSON to the UI.

## Running with Docker Compose

```bash
   cp .env.example .env

Build and start all services:

docker compose up --build -d

Access the UI at http://localhost:3000 and API docs at http://localhost:8000/docs.

Running Locally Without Docker
Inference Service (port 8001):

cd inference
pip install -r requirements.txt
PYTHONPATH=..:. uvicorn inference.src.gradcam_engine:app --host 0.0.0.0 --port 8001

Backend API (port 8000):

cd backend
pip install -r requirements.txt
PYTHONPATH=..:. INFERENCE_SERVICE_URL=http://localhost:8001 uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload


Frontend UI (port 3000):

cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev

Disclaimer
This project is a computer vision and software engineering demonstration built for research and portfolio showcase purposes. It is not a certified medical device and should not be used for clinical diagnosis or patient care decisions.



## How It Works

1. **Upload & Validation:** The user picks `Chest X-Ray` or `Brain MRI` and uploads an image (`PNG`, `JPEG`, `BMP`, `WebP`) in the Next.js portal.
2. **Async Preprocessing:** `POST /api/v1/predict` checks file size and type, then runs `preprocess_scan_async` in an executor thread to decode the image, apply CLAHE contrast normalization, resize to `224x224`, and normalize into an `(1, 3, 224, 224)` `float32` NCHW tensor.
3. **Model & Grad-CAM Execution:** The backend sends the base64-encoded tensor over async HTTP to `/infer`, where the model computes class probabilities and spatial Grad-CAM weights on the final feature stage.
4. **Overlay & Telemetry Response:** The backend blends the heatmap over the resized scan with high-activation contours, records per-stage latency in milliseconds, and returns JSON to the UI.
