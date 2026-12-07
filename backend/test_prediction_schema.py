
from app.schemas.prediction import PredictionResponse


sample_response = {
    "message": "I want to cancel my purchase",
    "predicted_intent": "cancel_order",
    "probability": 0.905,
    "decision": "accepted",
    "requires_review": False,
    "threshold": 0.70,
    "top_predictions": [
        {
            "intent": "cancel_order",
            "probability": 0.905
        },
        {
            "intent": "delete_account",
            "probability": 0.0416
        },
        {
            "intent": "check_cancellation_fee",
            "probability": 0.009
        }
    ]
}

result = PredictionResponse(**sample_response)

print("SCHEMA VALIDATION SUCCESSFUL")
print(result.model_dump_json(indent=4))
