
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.admin import router as admin_router
from app.api.copilot import router as copilot_router
from app.api.prediction import router as prediction_router
from app.core.config import get_settings
from app.db.session import init_db
from app.monitoring.logging import configure_logging
from app.monitoring.metrics import instrument
from app.monitoring.tracing import setup_tracing
from app.security.rate_limit import limiter
from app.services.intent_service import ModelNotAvailableError
from app.services.prediction_service import get_prediction_service


settings = get_settings()
configure_logging(settings.log_level, settings.log_json)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tables are created for local SQLite; production applies Alembic migrations before start-up.
    if settings.database_url.startswith("sqlite"):
        init_db()
    # Warm the model once at startup instead of at import time.
    # A missing model degrades /health and /predict (503) rather than crashing the process.
    if settings.preload_model:
        try:
            get_prediction_service()
        except ModelNotAvailableError as error:
            logger.warning("Starting without a model: %s", error)
    if not settings.api_key_list:
        logger.warning("RESOLVEAI_API_KEYS is empty: API authentication is DISABLED (development only)")
    yield


app = FastAPI(
    title="ResolveAI",
    description="AI-powered Customer Support Intelligence Platform",
    version="2.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)
instrument(app)
setup_tracing(app, settings.otel_endpoint)


@app.get("/")
def root():
    return {
        "message": "Welcome to ResolveAI",
        "status": "running"
    }


@app.get("/health")
def health_check():
    model_loaded = get_prediction_service.cache_info().currsize > 0
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
    }


app.include_router(prediction_router)
app.include_router(copilot_router)
app.include_router(admin_router)
