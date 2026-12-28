"""Read-only model registry endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.prediction import prediction_service_dependency
from app.db.models import ModelVersion
from app.db.session import get_db
from app.schemas.prediction import ModelRegistryResponse, ModelVersionSummary
from app.security.auth import require_api_key
from app.services.prediction_service import PredictionService


router = APIRouter(
    prefix="/api/v1/admin",
    tags=["Admin"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/models", response_model=ModelRegistryResponse)
def list_models(
    db: Session = Depends(get_db),
    service: PredictionService = Depends(prediction_service_dependency),
) -> ModelRegistryResponse:
    """List registered versions and identify the model currently loaded by the API."""
    rows = db.query(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc()).all()
    production = next((row for row in rows if row.stage == "production"), None)
    model_info = service.model_info()
    active_version = production.version if production else (
        model_info.get("trained_at") or model_info.get("model_name", "unknown")
    )

    versions = [
        ModelVersionSummary(
            version=row.version,
            stage=row.stage,
            metrics=row.metrics or {},
            created_at=row.created_at,
            active=row is production,
        )
        for row in rows
    ]
    return ModelRegistryResponse(
        active_version=active_version,
        active_stage="production" if production else "loaded",
        model_name=model_info.get("model_name", "unknown"),
        versions=versions,
    )
