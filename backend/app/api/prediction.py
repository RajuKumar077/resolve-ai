
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.prediction import ModelInfoResponse, PredictionRequest, PredictionResponse
from app.security.auth import require_api_key
from app.services.intent_service import ModelNotAvailableError
from app.services.prediction_service import PredictionService, get_prediction_service


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["Prediction"],
    dependencies=[Depends(require_api_key)],
)


def prediction_service_dependency() -> PredictionService:
    try:
        return get_prediction_service()
    except ModelNotAvailableError as error:
        logger.error("Prediction model unavailable: %s", error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The prediction model is not available. Train or restore the model artifacts."
        ) from None


@router.get("/model", response_model=ModelInfoResponse)
def model_info(service: PredictionService = Depends(prediction_service_dependency)):
    return ModelInfoResponse(**service.model_info())


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK
)
def predict_intent(
    request: PredictionRequest,
    service: PredictionService = Depends(prediction_service_dependency),
):
    try:
        return PredictionResponse(**service.predict(request.message))

    except ValueError as error:
        logger.warning("Invalid prediction request: %s", error)

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error)
        ) from error

    except Exception:
        logger.exception("Unexpected error during intent prediction")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the prediction."
        ) from None
