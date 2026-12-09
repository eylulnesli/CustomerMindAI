import pandas as pd
from pathlib import Path
from validation import validate_analysis

BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLE_PATH = BASE_DIR / "data" / "sampled_reviews.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Load customer reviews
df = pd.read_csv(SAMPLE_PATH)

review = df.iloc[0]

review_id = review["review_id"]
review_text = review["review_text"]

# Test both prompt strategies
for prompt_type in ["structured", "few_shot"]:

    output_path = (
        OUTPUTS_DIR / f"{prompt_type}_{review_id}.txt"
    )

    if not output_path.exists():
        print(f"File not found: {output_path}")
        continue

    raw_output = output_path.read_text(
        encoding="utf-8"
    )

    result = validate_analysis(
        raw_output,
        review_text
    )

    print("\n" + "=" * 50)
    print("PROMPT STRATEGY:", prompt_type)
    print("=" * 50)

    print("JSON Valid:", result["json_valid"])
    print("Schema Valid:", result["schema_valid"])
    print("Evidence Valid:", result["evidence_valid"])

    accuracy = result["evidence_accuracy"]

    if accuracy is not None:
        print(f"Evidence Accuracy: {accuracy:.2%}")

    print("\nInvalid Evidence:")

    for item in result["invalid_evidence"]:
        print("Topic:", item["topic"])
        print("Evidence:", item["evidence"])
        print()

    if result["errors"]:
        print("Errors:", result["errors"])