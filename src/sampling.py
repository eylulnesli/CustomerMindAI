import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CLEANED_PATH = BASE_DIR / "data" / "cleaned_reviews.csv"
SAMPLE_PATH = BASE_DIR / "data" / "sampled_reviews.csv"

# Load cleaned dataset
df = pd.read_csv(CLEANED_PATH)

# Select 20 reviews from each rating group
sampled_df = (
    df.groupby("rating", group_keys=False)
    .sample(n=20, random_state=42)
)

# Shuffle the selected reviews
sampled_df = sampled_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save sampled dataset
sampled_df.to_csv(SAMPLE_PATH, index=False)

# Display results
print("Sampling completed successfully!")

print("\nSample size:")
print(sampled_df.shape)

print("\nRating distribution:")
print(sampled_df["rating"].value_counts().sort_index())

print("\nSample dataset saved successfully!")