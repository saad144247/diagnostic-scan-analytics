import time
import httpx
from backend.app.models.schemas import ScanModality


class InferenceServiceError(Exception):
    """Raised when the inference microservice fails or times out."""


async def run_remote_inference_async(
    client: httpx.AsyncClient,
    inference_url: str,
    request_id: str,
    modality: ScanModality,
    tensor_nchw_bytes: bytes,
    tensor_shape: list[int],
    timeout_seconds: float,
) -> tuple[dict, float]:
    """
    Sends preprocessed NCHW float32 tensor payload over async HTTP to the inference service
    and returns (response_json, network_roundtrip_ms).
    """
    endpoint = f"{inference_url.rstrip('/')}/infer"
    payload = {
        "request_id": request_id,
        "modality": modality,
        "tensor_shape": tensor_shape,
        "tensor_b64": tensor_nchw_bytes.decode("ascii") if isinstance(tensor_nchw_bytes, bytes) else tensor_nchw_bytes,
    }

    t0 = time.perf_counter()
    try:
        response = await client.post(endpoint, json=payload, timeout=timeout_seconds)
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise InferenceServiceError(f"Inference service timed out after {timeout_seconds}s") from exc
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        raise InferenceServiceError(f"Inference service returned HTTP {exc.response.status_code}: {detail}") from exc
    except httpx.RequestError as exc:
        raise InferenceServiceError(f"Failed to reach inference service at {endpoint}: {exc}") from exc

    roundtrip_ms = (time.perf_counter() - t0) * 1000.0
    return response.json(), round(roundtrip_ms, 2)