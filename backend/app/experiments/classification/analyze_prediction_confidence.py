
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[4]

TRAIN_PATH = ROOT / "data" / "processed" / "bitext_train.csv"
VAL_PATH = ROOT / "data" / "processed" / "bitext_validation.csv"

MODEL_DIR = ROOT / "backend" / "app" / "models" / "saved"

VECTORIZER_PATH = MODEL_DIR / "hybrid_tfidf.joblib"
CLASSIFIER_PATH = MODEL_DIR / "hybrid_classifier.joblib"
METADATA_PATH = MODEL_DIR / "hybrid_metadata.json"

OUTPUT_DIR = ROOT / "data" / "processed"


# --------------------------------------------------
# 2. Load saved model and validation data
# --------------------------------------------------

print("=" * 75)
print("PREDICTION CONFIDENCE ANALYSIS")
print("=" * 75)

vectorizer = joblib.load(VECTORIZER_PATH)
classifier = joblib.load(CLASSIFIER_PATH)

metadata = pd.read_json(METADATA_PATH, typ="series")

validation = pd.read_csv(VAL_PATH)

X_val = validation["instruction"].astype(str).tolist()
y_true = validation["intent"].astype(str).to_numpy()

print(f"\nValidation samples: {len(X_val)}")
print(f"Number of classes: {len(classifier.classes_)}")
print(f"Model: {metadata.get('model_name', 'Hybrid classifier')}")


# --------------------------------------------------
# 3. Load embedding model
# --------------------------------------------------

print("\nLoading sentence transformer...")

# Use the same embedding model the classifier was trained with.
embedding_model = SentenceTransformer(metadata["embedding_model"])


# --------------------------------------------------
# 4. Generate validation features
# --------------------------------------------------

print("\nGenerating character TF-IDF features...")

X_char = vectorizer.transform(X_val)

print("Generating semantic embeddings...")

X_semantic = embedding_model.encode(
    X_val,
    normalize_embeddings=True,
    show_progress_bar=True
)

X_semantic = csr_matrix(X_semantic)

X_combined = hstack([
    X_char,
    X_semantic
]).tocsr()


# --------------------------------------------------
# 5. Generate predictions and probabilities
# --------------------------------------------------

print("\nGenerating predictions...")

probabilities = classifier.predict_proba(X_combined)

predicted_indices = np.argmax(probabilities, axis=1)

y_pred = classifier.classes_[predicted_indices]

top_probabilities = probabilities[
    np.arange(len(y_true)),
    predicted_indices
]

correct = (y_true == y_pred)


# --------------------------------------------------
# 6. Overall performance
# --------------------------------------------------

accuracy = np.mean(correct)

print("\n" + "=" * 75)
print("OVERALL RESULTS")
print("=" * 75)

print(f"Accuracy: {accuracy:.4%}")
print(f"Correct predictions: {correct.sum()}")
print(f"Incorrect predictions: {(~correct).sum()}")
print(f"Average top probability: {top_probabilities.mean():.4%}")


# --------------------------------------------------
# 7. Confidence bucket analysis
# --------------------------------------------------

print("\n" + "=" * 75)
print("CONFIDENCE BUCKET ANALYSIS")
print("=" * 75)

results = pd.DataFrame({
    "message": X_val,
    "actual_intent": y_true,
    "predicted_intent": y_pred,
    "top_probability": top_probabilities,
    "correct": correct
})

bins = np.arange(0.0, 1.1, 0.1)

results["confidence_bucket"] = pd.cut(
    results["top_probability"],
    bins=bins,
    right=False,
    include_lowest=True
)

bucket_report = (
    results.groupby("confidence_bucket", observed=False)
    .agg(
        samples=("correct", "size"),
        accuracy=("correct", "mean"),
        average_probability=("top_probability", "mean")
    )
    .reset_index()
)

print(
    bucket_report.to_string(
        index=False,
        formatters={
            "accuracy": lambda x: f"{x:.2%}",
            "average_probability": lambda x: f"{x:.2%}"
        }
    )
)


# --------------------------------------------------
# 8. Expected Calibration Error (ECE)
# --------------------------------------------------

ece = 0.0
total_samples = len(results)

for _, row in bucket_report.iterrows():

    if row["samples"] == 0:
        continue

    difference = abs(
        row["accuracy"] - row["average_probability"]
    )

    ece += (
        row["samples"] / total_samples
    ) * difference

print(f"\nExpected Calibration Error (ECE): {ece:.4f}")


# --------------------------------------------------
# 9. High-probability incorrect predictions
# --------------------------------------------------

high_confidence_errors = results[
    (~results["correct"]) &
    (results["top_probability"] >= 0.80)
].sort_values(
    "top_probability",
    ascending=False
)

print("\n" + "=" * 75)
print("HIGH-PROBABILITY INCORRECT PREDICTIONS")
print("=" * 75)

print(f"Count: {len(high_confidence_errors)}")

if len(high_confidence_errors) > 0:

    print(
        high_confidence_errors[
            [
                "message",
                "actual_intent",
                "predicted_intent",
                "top_probability"
            ]
        ].head(20).to_string(
            index=False,
            formatters={
                "top_probability": lambda x: f"{x:.2%}"
            }
        )
    )
else:
    print("No incorrect predictions above 80%.")


# --------------------------------------------------
# 10. Save analysis reports
# --------------------------------------------------

all_results_path = OUTPUT_DIR / "confidence_analysis_results.csv"

bucket_path = OUTPUT_DIR / "confidence_bucket_report.csv"

errors_path = OUTPUT_DIR / "high_confidence_errors.csv"

results.to_csv(all_results_path, index=False)
bucket_report.to_csv(bucket_path, index=False)
high_confidence_errors.to_csv(errors_path, index=False)

print("\n" + "=" * 75)
print("SAVED REPORTS")
print("=" * 75)

print(all_results_path)
print(bucket_path)
print(errors_path)

print("\nCONFIDENCE ANALYSIS COMPLETED")
