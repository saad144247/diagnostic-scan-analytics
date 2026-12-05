from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import httpx
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.predict import router as predict_router
from backend.app.core.config import get_settings

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("diagnostic-backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=50, keepalive_expiry=30.0)
    app.state.http_client = httpx.AsyncClient(limits=limits)
    logger.info("Backend initialized. Inference target: %s", settings.inference_service_url)
    try:
        yield
    finally:
        await app.state.http_client.aclose()
        logger.info("Backend HTTP client closed cleanly.")


app = FastAPI(
    title="Diagnostic Scan Analytics API",
    version="0.1.0",
    description="Asynchronous diagnostic scan preprocessing, ONNX inference orchestration, and Grad-CAM overlay API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api/v1")
app.include_router(predict_router, prefix="/api/v1")