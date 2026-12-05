from fastapi import APIRouter, Depends
import httpx
from backend.app.api.dependencies import get_app_settings, get_http_client
from backend.app.core.config import Settings
from backend.app.models.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    settings: Settings = Depends(get_app_settings),
    client: httpx.AsyncClient = Depends(get_http_client),
) -> HealthResponse:
    inference_reachable = False
    inference_status: dict | None = None

    try:
        resp = await client.get(f"{settings.inference_service_url.rstrip('/')}/health", timeout=2.5)
        if resp.status_code == 200:
            inference_reachable = True
            inference_status = resp.json()
    except httpx.RequestError:
        inference_reachable = False

    return HealthResponse(
        status="ok" if inference_reachable else "degraded",
        service="diagnostic-scan-backend",
        inference_reachable=inference_reachable,
        inference_status=inference_status,
    )