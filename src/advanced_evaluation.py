import json
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"
EVALUATION_DIR = BASE_DIR / "evaluation"

ground_truth = pd.read_csv(
    EVALUATION_DIR / "ground_truth_our.csv",
    keep_default_na=False
)

TOPIC_LABELS = [
    "Size & Fit",
    "Fabric & Material",
    "Product Quality",
    "Design & Style",
    "Comfort",
    "Price & Value",
    "Color & Appearance",
    "Return & Refund",
    "Other"
]

ground_truth["topic_list"] = ground_truth[
    "true_topics"
].apply(
    lambda x: [
        topic.strip()
        for topic in x.split("|")
        if topic.strip()
    ]
)

# Check reference topic labels
unknown_topics = {
    topic
    for topics in ground_truth["topic_list"]
    for topic in topics
    if topic not in TOPIC_LABELS
}

if unknown_topics:
    raise ValueError(
        f"Unknown reference topics: {unknown_topics}"
    )

mlb = MultiLabelBinarizer(classes=TOPIC_LABELS)

mlb.fit([TOPIC_LABELS])

metrics = []
details = []

for prompt_type in ["structured", "few_shot"]:

    path = OUTPUTS_DIR / f"{prompt_type}_results.json"

    results = json.loads(
        path.read_text(encoding="utf-8")
    )

    results_by_id = {
        item["review_id"]: item
        for item in results
    }

    if len(results_by_id) != len(results):
        raise ValueError(
            f"Duplicate IDs in {prompt_type}"
        )

    true_topics = []
    predicted_topics = []

    true_severity = []
    predicted_severity = []

    json_valid_count = 0
    schema_valid_count = 0
    evidence_valid_count = 0

    total_evidence = 0
    verified_evidence = 0

    missing_count = 0

    for _, row in ground_truth.iterrows():

        review_id = int(row["review_id"])

        item = results_by_id.get(review_id, {})

        if not item:
            missing_count += 1

        schema_valid = bool(
            item.get("schema_valid")
        )

        analysis = (
            item.get("analysis") or {}
            if schema_valid else {}
        )

        json_valid_count += int(
            bool(item.get("json_valid"))
        )

        schema_valid_count += int(schema_valid)

        evidence_valid_count += int(
            schema_valid
            and bool(item.get("evidence_valid"))
            and bool(analysis.get("aspects"))
        )

        aspects = analysis.get("aspects", [])

        topics = sorted({
            aspect["topic"]
            for aspect in aspects
        })

        true_topics.append(row["topic_list"])
        predicted_topics.append(topics)

        severity = analysis.get(
            "issue_severity",
            "Invalid"
        )

        true_severity.append(row["true_severity"])
        predicted_severity.append(severity)

        review_text = item.get("review_text", "")

        for aspect in aspects:

            total_evidence += 1

            if (
                aspect["evidence"]
                and aspect["evidence"] in review_text
            ):
                verified_evidence += 1

        details.append({
            "prompt_type": prompt_type,
            "review_id": review_id,
            "true_topics": "|".join(row["topic_list"]),
            "predicted_topics": "|".join(topics),
            "true_severity": row["true_severity"],
            "predicted_severity": severity,
            "schema_valid": schema_valid
        })

    y_true = mlb.transform(true_topics)
    y_pred = mlb.transform(predicted_topics)

    topic_precision = precision_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    topic_recall = recall_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    topic_f1 = f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    severity_accuracy = accuracy_score(
        true_severity,
        predicted_severity
    )

    n = len(ground_truth)

    metrics.append({
        "prompt_type": prompt_type,
        "total_reviews": n,
        "missing_reviews": missing_count,
        "topic_precision": topic_precision,
        "topic_recall": topic_recall,
        "topic_f1": topic_f1,
        "severity_accuracy": severity_accuracy,
        "json_validity": json_valid_count / n,
        "schema_validity": schema_valid_count / n,
        "fully_grounded_review_rate":
            evidence_valid_count / n,
        "total_evidence": total_evidence,
        "verified_evidence": verified_evidence,
        "evidence_grounding_rate": (
            verified_evidence / total_evidence
            if total_evidence else None
        )
    })


metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    EVALUATION_DIR / "advanced_metrics.csv",
    index=False
)

pd.DataFrame(details).to_csv(
    EVALUATION_DIR / "advanced_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 55)
print("ADVANCED PERFORMANCE EVALUATION")
print("=" * 55)

for _, row in metrics_df.iterrows():

    print("\n" + row["prompt_type"].upper())
    print("-" * 40)

    for column in metrics_df.columns:

        if column == "prompt_type":
            continue

        value = row[column]

        if pd.isna(value):
            print(f"{column}: N/A")
        elif column in [
            "total_reviews",
            "missing_reviews",
            "total_evidence",
            "verified_evidence"
        ]:
            print(f"{column}: {int(value)}")
        else:
            print(f"{column}: {value:.2%}")

print("\nAll advanced evaluation files saved!")