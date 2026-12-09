import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

GROUND_TRUTH_PATH = (
    BASE_DIR / "evaluation" / "ground_truth_our.csv"
)

df = pd.read_csv(
    GROUND_TRUTH_PATH,
    keep_default_na=False
)

print("Total reviews:", len(df))

print("\nSENTIMENT DISTRIBUTION:")
print(df["true_sentiment"].value_counts())

print("\nSEVERITY DISTRIBUTION:")
print(df["true_severity"].value_counts())

print("\nEMPTY ANNOTATIONS:")

columns = [
    "true_sentiment",
    "true_topics",
    "true_severity",
    "annotation_notes"
]

for column in columns:
    empty_count = df[column].str.strip().eq("").sum()
    print(f"{column}: {empty_count}")

print("\nDuplicate IDs:", df["review_id"].duplicated().sum())