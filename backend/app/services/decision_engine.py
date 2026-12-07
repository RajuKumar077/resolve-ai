
class DecisionEngine:
    def __init__(self, threshold: float = 0.70):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.threshold = threshold

    def evaluate(self, prediction: dict):
        top_prediction = prediction["predictions"][0]

        probability = top_prediction["probability"]
        predicted_intent = top_prediction["intent"]

        if probability >= self.threshold:
            decision = "accepted"
            requires_review = False
        else:
            decision = "needs_review"
            requires_review = True

        return {
            "predicted_intent": predicted_intent,
            "probability": probability,
            "decision": decision,
            "requires_review": requires_review,
            "threshold": self.threshold
        }


decision_engine = DecisionEngine()
