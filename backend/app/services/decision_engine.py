
class DecisionEngine:
    """Routes a prediction to accepted, needs_review or out_of_scope.

    Order: out-of-scope check first (the message does not resemble any known intent),
    then the acceptance threshold on calibrated confidence.
    """

    def __init__(self, threshold: float = 0.70, ood_threshold: float | None = None):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        if ood_threshold is not None and not -1 <= ood_threshold <= 1:
            raise ValueError("Out-of-scope threshold must be between -1 and 1.")

        self.threshold = threshold
        self.ood_threshold = ood_threshold

    def evaluate(self, prediction: dict):
        top_prediction = prediction["predictions"][0]
        probability = top_prediction["probability"]
        similarity = prediction.get("similarity")
        ood_score = prediction.get("ood_score", similarity)

        if self.ood_threshold is not None and ood_score is not None and ood_score < self.ood_threshold:
            decision = "out_of_scope"
        elif probability >= self.threshold:
            decision = "accepted"
        else:
            decision = "needs_review"

        return {
            "predicted_intent": top_prediction["intent"],
            "probability": probability,
            "decision": decision,
            "requires_review": decision != "accepted",
            "threshold": self.threshold,
            "similarity": similarity,
            "ood_score": ood_score,
            "ood_threshold": self.ood_threshold,
        }
