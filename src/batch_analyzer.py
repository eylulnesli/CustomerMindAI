import json
import time
import pandas as pd
from pathlib import Path

from llm_analyzer import analyze_review
from validation import validate_analysis

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLE_PATH = BASE_DIR / "data" / "sampled_reviews.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Configuration
PROMPT_TYPE = "zero_shot"
LIMIT = 30
DELAY = 5

# Output files
JSON_PATH = OUTPUTS_DIR / f"{PROMPT_TYPE}_results.json"
CSV_PATH = OUTPUTS_DIR / f"{PROMPT_TYPE}_results.csv"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(SAMPLE_PATH)

# Select reviews
df = df.head(LIMIT)

# Resume previous analysis if available
if JSON_PATH.exists():
    results = json.loads(
        JSON_PATH.read_text(encoding="utf-8")
    )
else:
    results = []

completed_ids = {
    item["review_id"]
    for item in results
    if item.get("status") == "completed"
}


def save_results():

    # Save detailed JSON results
    JSON_PATH.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # Save summary CSV
    summary = []

    for item in results:

        analysis = item.get("analysis") or {}

        summary.append({
            "review_id": item["review_id"],
            "rating": item["rating"],
            "status": item["status"],
            "overall_sentiment": analysis.get(
                "overall_sentiment"
            ),
            "issue_severity": analysis.get(
                "issue_severity"
            ),
            "json_valid": item.get("json_valid"),
            "schema_valid": item.get("schema_valid"),
            "evidence_valid": item.get("evidence_valid"),
            "evidence_accuracy": item.get(
                "evidence_accuracy"
            )
        })

    pd.DataFrame(summary).to_csv(
        CSV_PATH,
        index=False
    )


# Batch analysis
for index, review in df.iterrows():

    review_id = int(review["review_id"])

    if review_id in completed_ids:
        print(f"Skipping completed review: {review_id}")
        continue

    print("\n" + "=" * 50)
    print(f"Processing review {index + 1}/{len(df)}")
    print("Review ID:", review_id)

    try:

        # Generate AI analysis
        raw_output = analyze_review(
            review["review_text"],
            PROMPT_TYPE
        )

        # Validate AI output
        validation = validate_analysis(
            raw_output,
            review["review_text"]
        )

        record = {
            "review_id": review_id,
            "rating": int(review["rating"]),
            "review_text": review["review_text"],
            "prompt_type": PROMPT_TYPE,
            "status": "completed",
            "raw_output": raw_output,
            "json_valid": validation["json_valid"],
            "schema_valid": validation["schema_valid"],
            "evidence_valid": validation["evidence_valid"],
            "evidence_accuracy": validation["evidence_accuracy"],
            "invalid_evidence": validation["invalid_evidence"],
            "errors": validation["errors"],
            "analysis": validation["parsed_data"]
        }

        results.append(record)

        print("JSON Valid:", record["json_valid"])
        print("Schema Valid:", record["schema_valid"])
        print("Evidence Valid:", record["evidence_valid"])

        accuracy = record["evidence_accuracy"]

        if accuracy is not None:
            print(f"Evidence Accuracy: {accuracy:.2%}")

        # Save after each review
        save_results()

        print("Result saved.")

        time.sleep(DELAY)

    except Exception as e:

        print("ERROR:", str(e))
        print("Batch stopped. Previous results are saved.")
        break


print("\n" + "=" * 50)
print("BATCH PROCESS FINISHED")
print("Total saved reviews:", len(results))
print("JSON output:", JSON_PATH)
print("CSV output:", CSV_PATH)