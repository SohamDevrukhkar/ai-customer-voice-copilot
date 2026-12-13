"""Data cleaning and text normalization pipeline for customer reviews.

Reads raw review CSVs, drops duplicates and null/blank texts, preserves original
text, produces HTML/emoji-stripped and lowercase model-input copies, parses
standardised dates, and computes review_length.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

# Covers standard Unicode emoji ranges, dingbats, variation selectors, and ZWJ.
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FAFF"  # extended-A
    "\U00002700-\U000027BF"  # dingbats
    "\U00002600-\U000026FF"  # misc symbols
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero-width joiner
    "]+",
    flags=re.UNICODE,
)

WHITESPACE_PATTERN = re.compile(r"\s+")


def strip_html(text: str) -> str:
    """Unescape HTML entities and remove HTML tags."""
    unescaped = html.unescape(text)
    soup = BeautifulSoup(unescaped, "html.parser")
    return soup.get_text(separator=" ")


def strip_emojis(text: str) -> str:
    """Remove Unicode emoji characters from text."""
    return EMOJI_PATTERN.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and trim leading/trailing spaces."""
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def clean_text_for_model(text: str) -> str:
    """Strip HTML and emojis and normalize whitespace while preserving casing."""
    without_html = strip_html(text)
    without_emojis = strip_emojis(without_html)
    return normalize_whitespace(without_emojis)


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse ISO YYYY-MM-DD first, then fall back to DD/MM/YYYY / mixed formats."""
    iso_parsed = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    needs_fallback = iso_parsed.isna()
    if needs_fallback.any():
        fallback = pd.to_datetime(
            series[needs_fallback], format="mixed", dayfirst=True, errors="coerce"
        )
        iso_parsed = iso_parsed.fillna(fallback)
    return iso_parsed.dt.strftime("%Y-%m-%d")


def clean_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw reviews dataframe and return cleaned dataframe + summary stats."""
    stats: dict[str, Any] = {"raw_rows": len(df)}

    working = df.copy()

    # Standardize text column presence & drop nulls/blanks
    if "review_text" not in working.columns:
        raise ValueError("Input dataframe must contain a 'review_text' column.")

    working = working.dropna(subset=["review_text"]).copy()
    working["review_text_original"] = working["review_text"].astype(str)
    is_blank = working["review_text_original"].str.strip().isin(["", "nan", "None", "null"])
    working = working[~is_blank].copy()
    stats["after_null_drop"] = len(working)

    # Deduplicate by review_id first if present, then exact duplicate text+product+date
    if "review_id" in working.columns:
        working = working.drop_duplicates(subset=["review_id"], keep="first")

    working["review_text_clean"] = working["review_text_original"].map(clean_text_for_model)
    working = working[working["review_text_clean"].str.len() > 0].copy()
    working["review_text_lower"] = working["review_text_clean"].str.lower()

    dedup_cols = [c for c in ["product_name", "review_text_lower", "date"] if c in working.columns]
    if dedup_cols:
        working = working.drop_duplicates(subset=dedup_cols, keep="first")
    stats["after_dedup"] = len(working)

    # Normalize date & add review_length
    if "date" not in working.columns:
        raise ValueError("Input dataframe must contain a 'date' column.")
    working["date"] = _parse_dates(working["date"])
    working = working.dropna(subset=["date"]).copy()
    stats["after_date_parse"] = len(working)

    working["review_length"] = working["review_text_clean"].str.len()
    working["word_count"] = working["review_text_clean"].str.split().str.len()

    # Keep clean column ordering
    preferred_order = [
        "review_id",
        "date",
        "product_name",
        "rating",
        "review_title",
        "review_text_original",
        "review_text_clean",
        "review_text_lower",
        "review_length",
        "word_count",
        "verified_purchase",
    ]
    ordered_cols = [c for c in preferred_order if c in working.columns]
    remaining_cols = [
        c for c in working.columns if c not in ordered_cols and c != "review_text"
    ]
    working = working[ordered_cols + remaining_cols].reset_index(drop=True)
    stats["final_rows"] = len(working)

    return working, stats


def run_cleaning(input_path: Path, output_path: Path) -> dict[str, Any]:
    """Load raw CSV, run cleaning, and persist processed CSV."""
    raw_df = pd.read_csv(input_path)
    cleaned_df, stats = clean_reviews(raw_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw customer reviews CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/skincare_reviews_raw.csv"),
        help="Path to raw reviews CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/reviews_clean.csv"),
        help="Destination path for cleaned CSV.",
    )
    args = parser.parse_args()

    stats = run_cleaning(args.input, args.output)
    print(
        f"Cleaned {stats['raw_rows']} raw rows -> {stats['final_rows']} clean rows "
        f"(after null drop: {stats['after_null_drop']}, after dedup: {stats['after_dedup']}) "
        f"-> {args.output}"
    )


if __name__ == "__main__":
    main()
