import base64
import time
import uuid
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
import httpx
from backend.app.api.dependencies import get_app_settings, get_http_client
from backend.app.core.config import Settings
from backend.app.models.schemas import (
    ClassProbability,
    DiagnosticPredictionResponse,
    LatencyBreakdown,
    ScanModality,
)
from backend.app.services.gradcam import generate_gradcam_overlays_async
from backend.app.services.inference import InferenceServiceError, run_remote_inference_async
from backend.app.services.preprocessing import preprocess_scan_async

router = APIRouter(tags=["Diagnostic Prediction"])

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}


@router.post("/predict", response_model=DiagnosticPredictionResponse)
async def predict_scan(
    file: UploadFile = File(..., description="Brain MRI or Chest X-Ray image file"),
    modality: ScanModality = Form(default="chest_xray", description="Scan modality: chest_xray or brain_mri"),
    settings: Settings = Depends(get_app_settings),
    client: httpx.AsyncClient = Depends(get_http_client),
) -> DiagnosticPredictionResponse:
    request_start = time.perf_counter()
    request_id = str(uuid.uuid4())

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{file.content_type}'. Upload a PNG, JPEG, or BMP image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(raw_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    try:
        tensor_nchw, rgb_resized, original_b64, prep_ms = await preprocess_scan_async(
            raw_bytes, target_size=settings.model_input_size
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image preprocessing failed: {exc}") from exc

    tensor_b64 = base64.b64encode(tensor_nchw.tobytes())

    try:
        infer_payload, net_ms = await run_remote_inference_async(
            client=client,
            inference_url=settings.inference_service_url,
            request_id=request_id,
            modality=modality,
            tensor_nchw_bytes=tensor_b64,
            tensor_shape=list(tensor_nchw.shape),
            timeout_seconds=settings.inference_timeout_seconds,
        )
    except InferenceServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    cam_grid = infer_payload.get("gradcam_map")
    if not cam_grid:
        raise HTTPException(status_code=502, detail="Inference response missing Grad-CAM activation map.")

    try:
        overlay_b64, heatmap_b64, region_summary, gradcam_ms = await generate_gradcam_overlays_async(
            rgb_resized=rgb_resized,
            cam_list=cam_grid,
            alpha=settings.gradcam_alpha,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Grad-CAM rendering failed: {exc}") from exc

    total_ms = round((time.perf_counter() - request_start) * 1000.0, 2)
    inference_ms = float(infer_payload.get("inference_ms", 0.0))

    probabilities = [
        ClassProbability(
            label=item["label"],
            probability=round(float(item["probability"]), 4),
            confidence_pct=round(float(item["probability"]) * 100.0, 2),
        )
        for item in infer_payload.get("probabilities", [])
    ]

    predicted_label = str(infer_payload.get("predicted_label", "Uncertain"))
    confidence = float(infer_payload.get("confidence", 0.0))

    return DiagnosticPredictionResponse(
        request_id=request_id,
        modality=modality,
        predicted_label=predicted_label,
        confidence=round(confidence, 4),
        confidence_pct=round(confidence * 100.0, 2),
        probabilities=probabilities,
        overlay_image_base64=overlay_b64,
        heatmap_only_base64=heatmap_b64,
        original_resized_base64=original_b64,
        top_focus_region=region_summary,
        model_runtime=str(infer_payload.get("runtime", "ONNX Runtime (CPU)")),
        latency=LatencyBreakdown(
            preprocessing_ms=prep_ms,
            inference_ms=round(inference_ms, 2),
            gradcam_ms=gradcam_ms,
            network_roundtrip_ms=net_ms,
            total_pipeline_ms=total_ms,
            sub_100ms_inference=inference_ms < 100.0,
        ),
    )