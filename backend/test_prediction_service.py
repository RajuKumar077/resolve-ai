
from app.services.prediction_service import prediction_service

messages = [
    "I want to cancel my purchase",
    "Where is my order?",
    "Please send me my invoice",
    "How can I track my refund?",
    "I want to change my delivery address"
]

for message in messages:
    result = prediction_service.predict(message)

    print("\n" + "=" * 60)
    print("MESSAGE:", result["message"])
    print("INTENT:", result["predicted_intent"])
    print("PROBABILITY:", result["probability"])
    print("DECISION:", result["decision"])
    print("REQUIRES REVIEW:", result["requires_review"])
    print("TOP PREDICTIONS:", result["top_predictions"])
