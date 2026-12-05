export type ScanModality = "chest_xray" | "brain_mri";

export interface ClassProbability {
  label: string;
  probability: number;
  confidence_pct: number;
}

export interface LatencyBreakdown {
  preprocessing_ms: number;
  inference_ms: number;
  gradcam_ms: number;
  network_roundtrip_ms: number;
  total_pipeline_ms: number;
  sub_100ms_inference: boolean;
}

export interface DiagnosticPredictionResponse {
  request_id: string;
  modality: ScanModality;
  predicted_label: string;
  confidence: number;
  confidence_pct: number;
  probabilities: ClassProbability[];
  overlay_image_base64: string;
  heatmap_only_base64: string;
  original_resized_base64: string;
  top_focus_region: string;
  model_runtime: string;
  latency: LatencyBreakdown;
  disclaimer: string;
}

export interface HealthStatusResponse {
  status: "ok" | "degraded";
  service: string;
  inference_reachable: boolean;
  inference_status: Record<string, unknown> | null;
}