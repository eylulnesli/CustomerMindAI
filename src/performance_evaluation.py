import json
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"
EVALUATION_DIR = BASE_DIR / "evaluation"

GROUND_TRUTH_PATH = EVALUATION_DIR / "ground_truth_our.csv"

ground_truth = pd.read_csv(
    GROUND_TRUTH_PATH,
    keep_default_na=False
)

SENTIMENT_LABELS = [
    "Positive",
    "Negative",
    "Mixed",
    "Neutral"
]

# Use classes represented in the reference dataset
ACTIVE_LABELS = [
    label for label in SENTIMENT_LABELS
    if label in ground_truth["true_sentiment"].values
]

metrics = []
all_predictions = []


def load_predictions(prompt_type):

    if prompt_type == "zero_shot":

        df = pd.read_csv(
            OUTPUTS_DIR / "zero_shot_parsed.csv"
        )

        return df[[
            "review_id",
            "predicted_sentiment"
        ]]

    path = OUTPUTS_DIR / f"{prompt_type}_results.json"

    results = json.loads(
        path.read_text(encoding="utf-8")
    )

    predictions = []

    for item in results:

        analysis = item.get("analysis") or {}

        predictions.append({
            "review_id": item["review_id"],
            "predicted_sentiment": (
                analysis.get("overall_sentiment", "Invalid")
            )
        })

    return pd.DataFrame(predictions)


for prompt_type in [
    "zero_shot",
    "structured",
    "few_shot"
]:

    predictions = load_predictions(prompt_type)

    merged = ground_truth.merge(
        predictions,
        on="review_id",
        how="left",
        validate="one_to_one"
    )

    merged["predicted_sentiment"] = (
        merged["predicted_sentiment"]
        .fillna("Missing")
    )

    y_true = merged["true_sentiment"]
    y_pred = merged["predicted_sentiment"]

    valid_predictions = y_pred.isin(
        SENTIMENT_LABELS
    ).sum()

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        labels=ACTIVE_LABELS,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=ACTIVE_LABELS,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=ACTIVE_LABELS,
        average="macro",
        zero_division=0
    )

    metrics.append({
        "prompt_type": prompt_type,
        "total_reviews": len(merged),
        "valid_predictions": valid_predictions,
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    merged["prompt_type"] = prompt_type

    merged["correct_prediction"] = (
        y_true == y_pred
    )

    all_predictions.append(merged)

    matrix_labels = SENTIMENT_LABELS + [
        label for label in ["Invalid", "Unparsed", "Missing"]
        if label in y_pred.values
    ]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=matrix_labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=matrix_labels,
        columns=matrix_labels
    )

    matrix_df.to_csv(
        EVALUATION_DIR /
        f"{prompt_type}_confusion_matrix.csv"
    )

    print("\n" + "=" * 50)
    print(prompt_type.upper())
    print("=" * 50)

    print("Valid predictions:", valid_predictions)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nCLASSIFICATION REPORT:")

    print(classification_report(
        y_true,
        y_pred,
        labels=ACTIVE_LABELS,
        zero_division=0
    ))


metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    EVALUATION_DIR / "sentiment_metrics.csv",
    index=False
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    EVALUATION_DIR / "sentiment_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 50)
print("PROMPT PERFORMANCE COMPARISON")
print("=" * 50)

print(metrics_df.to_string(index=False))

print("\nAll evaluation files saved successfully!")