import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" /
    "Womens Clothing E-Commerce Reviews.csv"
)

CLEANED_PATH = BASE_DIR / "data" / "cleaned_reviews.csv"


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def clean_data(df):
    df = df.copy()

    # Rename columns
    df = df.rename(columns={
        "Unnamed: 0": "review_id",
        "Clothing ID": "clothing_id",
        "Age": "age",
        "Title": "title",
        "Review Text": "review_text",
        "Rating": "rating",
        "Recommended IND": "recommended",
        "Positive Feedback Count": "positive_feedback_count",
        "Division Name": "division",
        "Department Name": "department",
        "Class Name": "product_class"
    })

    # Remove records without review text
    df = df.dropna(subset=["review_text"])

    # Fill missing titles
    df["title"] = df["title"].fillna("")

    # Fill missing product categories
    category_columns = [
        "division",
        "department",
        "product_class"
    ]

    df[category_columns] = (
        df[category_columns].fillna("Unknown")
    )

    # Remove unnecessary whitespace
    df["review_text"] = df["review_text"].str.strip()

    # Remove empty reviews
    df = df[df["review_text"] != ""]

    # Reset DataFrame index
    df = df.reset_index(drop=True)

    return df


if __name__ == "__main__":

    df = load_data()

    print("Original dataset shape:", df.shape)

    cleaned_df = clean_data(df)

    print("Cleaned dataset shape:", cleaned_df.shape)

    print("\nMissing values:")
    print(cleaned_df.isnull().sum())

    print("\nUnique review IDs:")
    print(cleaned_df["review_id"].is_unique)

    print("\nRating distribution:")
    print(cleaned_df["rating"].value_counts().sort_index())

    cleaned_df.to_csv(CLEANED_PATH, index=False)

    print("\nCleaned dataset saved successfully!")