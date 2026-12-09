import json
from typing import Literal
from pydantic import BaseModel, ValidationError, Field


# Allowed sentiment labels
Sentiment = Literal[
    "Positive",
    "Negative",
    "Neutral",
    "Mixed"
]


# Allowed topic categories
Topic = Literal[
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


# Allowed severity levels
Severity = Literal[
    "None",
    "Low",
    "Medium",
    "High"
]


# Schema for individual aspects
class Aspect(BaseModel):

    topic: Topic
    sentiment: Sentiment
    evidence: str = Field(min_length=1)


# Schema for complete review analysis
class ReviewAnalysis(BaseModel):

    overall_sentiment: Sentiment
    aspects: list[Aspect]
    customer_needs: list[str]
    complaints: list[str]
    issue_severity: Severity
    business_actions: list[str]


def validate_analysis(raw_output, review_text):

    result = {
        "json_valid": False,
        "schema_valid": False,
        "evidence_valid": False,
        "evidence_accuracy": None,
        "invalid_evidence": [],
        "errors": [],
        "parsed_data": None
    }

    # Step 1: JSON validation
    try:
        parsed = json.loads(raw_output)
        result["json_valid"] = True

    except json.JSONDecodeError as e:
        result["errors"].append(str(e))
        return result

    # Step 2: Schema validation
    try:
        analysis = ReviewAnalysis.model_validate(parsed)
        result["schema_valid"] = True

    except ValidationError as e:
        result["errors"].append(str(e))
        return result

    # Step 3: Evidence validation
    valid_count = 0
    total_count = len(analysis.aspects)

    for aspect in analysis.aspects:

        if aspect.evidence in review_text:
            valid_count += 1

        else:
            result["invalid_evidence"].append({
                "topic": aspect.topic,
                "evidence": aspect.evidence
            })

    if total_count > 0:

        result["evidence_accuracy"] = (
            valid_count / total_count
        )

        result["evidence_valid"] = (
            valid_count == total_count
        )

    result["parsed_data"] = analysis.model_dump()

    return result