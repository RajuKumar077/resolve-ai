
from app.services.decision_engine import decision_engine

test_predictions = [
    {
        "predictions": [
            {"intent": "cancel_order", "probability": 0.905}
        ]
    },
    {
        "predictions": [
            {"intent": "track_order", "probability": 0.65}
        ]
    },
    {
        "predictions": [
            {"intent": "get_refund", "probability": 0.42}
        ]
    }
]

for prediction in test_predictions:
    result = decision_engine.evaluate(prediction)
    print(result)
