"""Unit tests for data cleaning pipeline (src/clean.py)."""

from pathlib import Path
import pandas as pd
import pytest

from src.clean import clean_reviews, clean_text_for_model, strip_emojis, strip_html


def test_strip_html_and_emojis() -> None:
    raw = "  <p>Great serum! &amp; gentle &#39;glow&#39; ✨😍<br/>Love it.</p>  "
    cleaned = clean_text_for_model(raw)
    assert "<p>" not in cleaned
    assert "<br" not in cleaned
    assert "&amp;" not in cleaned
    assert "✨" not in cleaned
    assert "😍" not in cleaned
    assert cleaned == "Great serum! & gentle 'glow' Love it."


def test_clean_reviews_drops_nulls_duplicates_and_adds_fields() -> None:
    df = pd.DataFrame(
        [
            {
                "review_id": "R1",
                "product_name": "Vitamin C Brightening Serum",
                "rating": 5,
                "review_title": "Great",
                "review_text": "<b>Awesome</b> glow! ✨",
                "date": "2026-12-01",
            },
            {
                "review_id": "R1",  # duplicate id
                "product_name": "Vitamin C Brightening Serum",
                "rating": 5,
                "review_title": "Great",
                "review_text": "<b>Awesome</b> glow! ✨",
                "date": "2026-12-01",
            },
            {
                "review_id": "R2",
                "product_name": "Vitamin C Brightening Serum",
                "rating": 1,
                "review_title": "Empty",
                "review_text": "   ",  # blank
                "date": "2026-12-02",
            },
            {
                "review_id": "R3",
                "product_name": "Gentle Oat Cleanser",
                "rating": 2,
                "review_title": "Slow",
                "review_text": None,  # null
                "date": "03/12/2026",
            },
            {
                "review_id": "R4",
                "product_name": "Gentle Oat Cleanser",
                "rating": 3,
                "review_title": "Mixed",
                "review_text": "Good cleanser, slow delivery.",
                "date": "04/12/2026",
            },
        ]
    )

    cleaned, stats = clean_reviews(df)
    assert stats["raw_rows"] == 5
    assert stats["final_rows"] == 2
    assert list(cleaned["review_id"]) == ["R1", "R4"]
    assert list(cleaned["date"]) == ["2026-12-01", "2026-12-04"]
    assert cleaned.loc[0, "review_text_original"] == "<b>Awesome</b> glow! ✨"
    assert cleaned.loc[0, "review_text_clean"] == "Awesome glow!"
    assert cleaned.loc[0, "review_text_lower"] == "awesome glow!"
    assert cleaned.loc[0, "review_length"] == len("Awesome glow!")


def test_processed_dataset_exists_and_clean() -> None:
    clean_path = Path("data/processed/reviews_clean.csv")
    assert clean_path.exists()
    df = pd.read_csv(clean_path)
    assert 2000 <= len(df) <= 5000
    assert df["review_text_clean"].isna().sum() == 0
    assert df["review_id"].is_unique
    assert (df["review_length"] > 0).all()

