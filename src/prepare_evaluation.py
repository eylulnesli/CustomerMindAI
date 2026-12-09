import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLE_PATH = BASE_DIR / "data" / "sampled_reviews.csv"

EVALUATION_DIR = BASE_DIR / "evaluation"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = EVALUATION_DIR / "ground_truth.csv"

# Load sampled reviews
df = pd.read_csv(SAMPLE_PATH)

# Select 30 reviews for evaluation
evaluation_df = df.head(30)[
    ["review_id", "review_text"]
].copy()

# Create manual annotation columns
evaluation_df["true_sentiment"] = ""
evaluation_df["true_topics"] = ""
evaluation_df["true_severity"] = ""
evaluation_df["annotation_notes"] = ""

# Prevent overwriting manual annotations
if OUTPUT_PATH.exists():

    print("Ground truth file already exists.")
    print("Existing annotations were preserved.")

else:

    evaluation_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("Ground truth dataset created!")

print("Evaluation size:", len(evaluation_df))
print("Output file:", OUTPUT_PATH)