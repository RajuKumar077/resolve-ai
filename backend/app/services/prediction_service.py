
from app.services.intent_service import intent_service
from app.services.decision_engine import decision_engine


class PredictionService:
    def predict(self, message: str):
        # Step 1: Get intent predictions
        intent_result = intent_service.predict(message)

        # Step 2: Evaluate the top prediction
        decision_result = decision_engine.evaluate(intent_result)

        # Step 3: Combine both results
        return {
            "message": intent_result["message"],
            "predicted_intent": decision_result["predicted_intent"],
            "probability": decision_result["probability"],
            "decision": decision_result["decision"],
            "requires_review": decision_result["requires_review"],
            "threshold": decision_result["threshold"],
            "top_predictions": intent_result["predictions"]
        }


prediction_service = PredictionService()
