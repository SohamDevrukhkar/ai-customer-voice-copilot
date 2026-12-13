"""Unit tests for Pydantic schema and labeled_sample.csv integrity."""

from pathlib import Path
import pandas as pd
import pytest
from pydantic import ValidationError

from src.schema import ReviewTag


def test_review_tag_validates_valid_payload() -> None:
    tag = ReviewTag(
        issue_type="skin_reaction_or_safety",
        sentiment="negative",
        urgency="high",
        summary="Customer experienced redness and burning after application.",
    )
    assert tag.urgency == "high"


def test_review_tag_rejects_invalid_literal() -> None:
    with pytest.raises(ValidationError):
        ReviewTag(
            issue_type="unknown_category",  # type: ignore[arg-type]
            sentiment="negative",
            urgency="low",
            summary="Invalid category.",
        )


def test_labeled_sample_matches_schema() -> None:
    sample_path = Path("data/labeled_sample.csv")
    assert sample_path.exists(), "data/labeled_sample.csv must exist for Phase 1"
    df = pd.read_csv(sample_path)
    assert len(df) == 200
    for _, row in df.iterrows():
        ReviewTag(
            issue_type=row["issue_type"],
            sentiment=row["sentiment"],
            urgency=row["urgency"],
            summary=f"Review {row['review_id']} ground-truth tag.",
        )

