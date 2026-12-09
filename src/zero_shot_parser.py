import json
import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "outputs" / "zero_shot_results.json"

OUTPUT_PATH = BASE_DIR / "outputs" / "zero_shot_parsed.csv"

results = json.loads(
    INPUT_PATH.read_text(encoding="utf-8")
)


def extract_sentiment(raw_output):

    # Remove Markdown formatting
    clean_text = raw_output.replace("*", "").replace("#", "")

    # Extract the overall sentiment section
    match = re.search(
        r"Overall Sentiment\s*:?\s*[-:\s]*"
        r"(Positive|Negative|Neutral|Mixed)\b",
        clean_text,
        re.IGNORECASE
    )

    if match:
        return match.group(1).capitalize()

    return "Unparsed"


parsed_results = []

for item in results:

    sentiment = extract_sentiment(item["raw_output"])

    parsed_results.append({
        "review_id": item["review_id"],
        "rating": item["rating"],
        "predicted_sentiment": sentiment,
        "raw_output": item["raw_output"]
    })


df = pd.DataFrame(parsed_results)

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 50)
print("ZERO-SHOT OUTPUT EXTRACTION")
print("=" * 50)

print("\nTotal reviews:", len(df))

print(
    "Successfully parsed:",
    df["predicted_sentiment"].ne("Unparsed").sum()
)

print(
    "Unparsed reviews:",
    df["predicted_sentiment"].eq("Unparsed").sum()
)

print("\nSENTIMENT DISTRIBUTION:")

print(df["predicted_sentiment"].value_counts())

print("\nEXTRACTED RESULTS:")

print(
    df[["review_id", "predicted_sentiment"]]
    .to_string(index=False)
)

print("\nResults saved to:", OUTPUT_PATH)