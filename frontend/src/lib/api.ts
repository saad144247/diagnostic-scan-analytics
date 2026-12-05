import type {
  DiagnosticPredictionResponse,
  HealthStatusResponse,
  ScanModality,
} from "@/types/diagnostic";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") || "http://localhost:8000";

export async function fetchBackendHealth(): Promise<HealthStatusResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/health`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }
  return response.json();
}

export async function predictDiagnosticScan(
  file: File,
  modality: ScanModality
): Promise<DiagnosticPredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("modality", modality);

  const response = await fetch(`${API_BASE_URL}/api/v1/predict`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let errorMessage = `Prediction request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (typeof errBody?.detail === "string") {
        errorMessage = errBody.detail;
      }
    } catch {
      // Keep default error message if JSON parse fails
    }
    throw new Error(errorMessage);
  }

  return response.json();
}