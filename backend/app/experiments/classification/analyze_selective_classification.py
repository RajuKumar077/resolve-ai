
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[4]

INPUT_PATH = (
    ROOT / "data" / "processed" /
    "confidence_analysis_results.csv"
)

OUTPUT_PATH = (
    ROOT / "data" / "processed" /
    "selective_classification_report.csv"
)


# --------------------------------------------------
# 2. Load confidence analysis results
# --------------------------------------------------

print("=" * 75)
print("SELECTIVE CLASSIFICATION ANALYSIS")
print("=" * 75)

df = pd.read_csv(INPUT_PATH)

print(f"\nTotal validation samples: {len(df)}")


# --------------------------------------------------
# 3. Define probability thresholds
# --------------------------------------------------

thresholds = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95
]


# --------------------------------------------------
# 4. Calculate coverage and selective accuracy
# --------------------------------------------------

reports = []

for threshold in thresholds:

    accepted = df[
        df["top_probability"] >= threshold
    ]

    rejected = df[
        df["top_probability"] < threshold
    ]

    accepted_count = len(accepted)
    rejected_count = len(rejected)

    if accepted_count > 0:

        correct_count = int(accepted["correct"].sum())

        incorrect_count = accepted_count - correct_count

        selective_accuracy = (
            correct_count / accepted_count
        )

    else:

        correct_count = 0
        incorrect_count = 0
        selective_accuracy = float("nan")

    coverage = accepted_count / len(df)

    report = {
        "threshold": threshold,
        "accepted": accepted_count,
        "rejected": rejected_count,
        "correct_accepted": correct_count,
        "incorrect_accepted": incorrect_count,
        "coverage": coverage,
        "selective_accuracy": selective_accuracy
    }

    reports.append(report)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

report_df = pd.DataFrame(reports)

print("\n" + "=" * 100)
print("ACCURACY-COVERAGE TRADE-OFF")
print("=" * 100)

display_df = report_df.copy()

display_df["coverage"] = (
    display_df["coverage"] * 100
)

display_df["selective_accuracy"] = (
    display_df["selective_accuracy"] * 100
)

print(
    display_df.to_string(
        index=False,
        formatters={
            "coverage": lambda x: f"{x:.2f}%",
            "selective_accuracy": lambda x: (
                "N/A" if pd.isna(x) else f"{x:.2f}%"
            ),
            "threshold": lambda x: f"{x:.0%}"
        }
    )
)


# --------------------------------------------------
# 6. Identify rejected errors
# --------------------------------------------------

print("\n" + "=" * 75)
print("REJECTED INCORRECT PREDICTIONS")
print("=" * 75)

for threshold in thresholds:

    rejected_errors = df[
        (df["top_probability"] < threshold) &
        (~df["correct"])
    ]

    print(
        f"Threshold {threshold:.0%}: "
        f"{len(rejected_errors)} incorrect predictions rejected"
    )


# --------------------------------------------------
# 7. Save report
# --------------------------------------------------

report_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 75)
print("REPORT SAVED")
print("=" * 75)

print(OUTPUT_PATH)

print("\nSELECTIVE CLASSIFICATION ANALYSIS COMPLETED")
