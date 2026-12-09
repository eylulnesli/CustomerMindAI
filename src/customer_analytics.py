import json
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUTS_DIR = BASE_DIR / "outputs"

INPUT_PATH = OUTPUTS_DIR / "few_shot_results.json"

# Load AI analysis results
results = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)

reviews = []
aspects = []
needs = []
complaints = []
actions = []

severity_weights = {
    "None": 0,
    "Low": 1,
    "Medium": 2,
    "High": 3
}

for item in results:

    # Exclude invalid structured outputs
    if not item.get("schema_valid"):
        continue

    analysis = item["analysis"]

    review_id = item["review_id"]
    severity = analysis["issue_severity"]

    reviews.append({
        "review_id": review_id,
        "rating": item["rating"],
        "overall_sentiment": analysis["overall_sentiment"],
        "issue_severity": severity,
        "evidence_valid": item["evidence_valid"]
    })

    # Extract validated aspect-level insights
    for aspect in analysis["aspects"]:

        if aspect["evidence"] not in item["review_text"]:
            continue

        aspects.append({
            "review_id": review_id,
            "topic": aspect["topic"],
            "sentiment": aspect["sentiment"],
            "evidence": aspect["evidence"],
            "issue_severity": severity,
            "severity_weight": severity_weights[severity]
        })

    # Extract customer needs
    for need in analysis["customer_needs"]:
        needs.append({
            "review_id": review_id,
            "customer_need": need
        })

    # Extract complaints
    for complaint in analysis["complaints"]:
        complaints.append({
            "review_id": review_id,
            "complaint": complaint,
            "issue_severity": severity
        })

    # Extract business recommendations
    for action in analysis["business_actions"]:
        actions.append({
            "review_id": review_id,
            "business_action": action
        })


# Convert results into DataFrames
reviews_df = pd.DataFrame(reviews)

aspects_df = pd.DataFrame(
    aspects,
    columns=[
        "review_id", "topic", "sentiment",
        "evidence", "issue_severity", "severity_weight"
    ]
)

needs_df = pd.DataFrame(
    needs,
    columns=["review_id", "customer_need"]
)

complaints_df = pd.DataFrame(
    complaints,
    columns=["review_id", "complaint", "issue_severity"]
)

actions_df = pd.DataFrame(
    actions,
    columns=["review_id", "business_action"]
)

# Sentiment distribution
sentiment_summary = (
    reviews_df["overall_sentiment"]
    .value_counts()
    .reset_index()
)

sentiment_summary.columns = ["sentiment", "count"]

# Topic frequency
topic_summary = (
    aspects_df.groupby("topic")["review_id"]
    .nunique()
    .reset_index(name="frequency")
    .sort_values("frequency", ascending=False)
)

# Negative and mixed aspects
negative_aspects = aspects_df[
    aspects_df["sentiment"].isin(["Negative", "Mixed"])
].copy()

# Avoid counting the same topic twice per review
negative_aspects = negative_aspects.drop_duplicates(
    subset=["review_id", "topic"]
)

# Issue prioritization
issue_priority = (
    negative_aspects
    .groupby("topic")
    .agg(
        complaint_frequency=("review_id", "nunique"),
        average_severity=("severity_weight", "mean"),
        priority_score=("severity_weight", "sum")
    )
    .reset_index()
    .sort_values("priority_score", ascending=False)
)

# Save analytics datasets
datasets = {
    "analytics_reviews": reviews_df,
    "analytics_aspects": aspects_df,
    "analytics_needs": needs_df,
    "analytics_complaints": complaints_df,
    "analytics_actions": actions_df,
    "sentiment_summary": sentiment_summary,
    "topic_summary": topic_summary,
    "issue_priority": issue_priority
}

for filename, dataframe in datasets.items():

    dataframe.to_csv(
        OUTPUTS_DIR / f"{filename}.csv",
        index=False,
        encoding="utf-8-sig"
    )

# Display results
print("=" * 50)
print("CUSTOMERMIND AI - CUSTOMER ANALYTICS")
print("=" * 50)

print("\nTotal processed reviews:", len(results))
print("Schema-valid reviews:", len(reviews_df))
print("Excluded reviews:", len(results) - len(reviews_df))
print("Verified aspects:", len(aspects_df))
print("Customer needs:", len(needs_df))
print("Complaints:", len(complaints_df))
print("Business actions:", len(actions_df))

print("\nSENTIMENT DISTRIBUTION:")
print(sentiment_summary.to_string(index=False))

print("\nTOPIC FREQUENCY:")
print(topic_summary.to_string(index=False))

print("\nISSUE PRIORITIZATION:")
print(issue_priority.to_string(index=False))

print("\nAll analytics files saved successfully!")