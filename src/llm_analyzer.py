import os
import json
import pandas as pd
import time
from google.genai import errors
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLE_PATH = BASE_DIR / "data" / "sampled_reviews.csv"
PROMPTS_DIR = BASE_DIR / "prompts"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Load API key
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini
client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=60000
    )
)

MODEL_NAME = "gemini-3.5-flash-lite"


def analyze_review(review_text, prompt_type="structured"):

    prompt_path = PROMPTS_DIR / f"{prompt_type}.txt"

    prompt_template = prompt_path.read_text(
        encoding="utf-8"
    )

    full_prompt = (
        prompt_template
        + "\n<review>\n"
        + review_text
        + "\n</review>"
    )

    max_attempts = 5

    for attempt in range(max_attempts):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=full_prompt
            )

            if not response.text:
                raise ValueError("Empty model response")

            return response.text

        except errors.APIError as e:

            if e.code not in (500, 502, 503, 504):
                raise

            if attempt == max_attempts - 1:
                raise

            wait_time = 10 * (2 ** attempt)

            print(
                f"Temporary API error: {e.code}"
            )

            print(
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

if __name__ == "__main__":

    df = pd.read_csv(SAMPLE_PATH)

    review = df.iloc[0]

    prompt_type = "few_shot"

    print("REVIEW ID:", review["review_id"])

    print("\nORIGINAL CUSTOMER REVIEW:")
    print(review["review_text"])

    print("\nPROMPT STRATEGY:", prompt_type)

    result = analyze_review(
        review["review_text"],
        prompt_type
    )

    print("\nAI ANALYSIS:")
    print(result)

    # Save raw model output
    output_path = (
        OUTPUTS_DIR /
        f"{prompt_type}_{review['review_id']}.txt"
    )

    output_path.write_text(
        result,
        encoding="utf-8"
    )

    # Validate JSON syntax
    try:
        parsed_result = json.loads(result)

        print("\nJSON validation: SUCCESS")

    except json.JSONDecodeError:
        print("\nJSON validation: FAILED")

    print("\nACTUAL CUSTOMER RATING:")
    print(review["rating"])

    print("\nAnalysis saved successfully!")