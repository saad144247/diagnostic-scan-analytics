from typing import Literal
from pydantic import BaseModel, Field


ScanModality = Literal["chest_xray", "brain_mri"]


class ClassProbability(BaseModel):
    label: str = Field(..., description="Diagnostic class label")
    probability: float = Field(..., ge=0.0, le=1.0, description="Normalized probability score")
    confidence_pct: float = Field(..., ge=0.0, le=100.0, description="Percentage confidence")


class LatencyBreakdown(BaseModel):
    preprocessing_ms: float = Field(..., ge=0.0, description="Async image decoding, resize, and normalization latency in ms")
    inference_ms: float = Field(..., ge=0.0, description="ONNX Runtime forward pass duration in ms")
    gradcam_ms: float = Field(..., ge=0.0, description="Grad-CAM heatmap computation and overlay synthesis duration in ms")
    network_roundtrip_ms: float = Field(..., ge=0.0, description="Backend-to-inference async HTTP roundtrip duration in ms")
    total_pipeline_ms: float = Field(..., ge=0.0, description="End-to-end request latency in ms")
    sub_100ms_inference: bool = Field(..., description="True when ONNX inference completes under 100ms")


class DiagnosticPredictionResponse(BaseModel):
    request_id: str
    modality: ScanModality
    predicted_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_pct: float = Field(..., ge=0.0, le=100.0)
    probabilities: list[ClassProbability]
    overlay_image_base64: str = Field(..., description="Base64-encoded PNG Grad-CAM heatmap overlay")
    heatmap_only_base64: str = Field(..., description="Base64-encoded PNG colorized Grad-CAM heatmap")
    original_resized_base64: str = Field(..., description="Base64-encoded PNG resized scan image")
    top_focus_region: str = Field(..., description="Spatial summary of peak activation region")
    model_runtime: str = Field(default="ONNX Runtime (CPU)")
    latency: LatencyBreakdown
    disclaimer: str = Field(
        default="Research & analytics prototype only. Not intended for clinical diagnosis or medical decision-making."
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    inference_reachable: bool
    inference_status: dict | None = None