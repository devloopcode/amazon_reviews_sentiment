"""Load the raw Reviews.csv and compute simple inspection numbers.

Nothing here changes the data. It only reads and counts.
"""
from pathlib import Path

import pandas as pd

from reviews import config

EXPECTED_COLUMNS = [
    "Id", "ProductId", "UserId", "ProfileName",
    "HelpfulnessNumerator", "HelpfulnessDenominator",
    "Score", "Time", "Summary", "Text",
]


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Read Reviews.csv exactly as downloaded (no cleaning, no type changes)."""
    return pd.read_csv(path)


def check_columns(df: pd.DataFrame) -> dict:
    """Compare the real columns with the columns we expect."""
    real = list(df.columns)
    return {
        "missing_from_file": [c for c in EXPECTED_COLUMNS if c not in real],
        "unexpected_in_file": [c for c in real if c not in EXPECTED_COLUMNS],
        "same_order": real == EXPECTED_COLUMNS,
    }


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count and % of missing values (NaN) per column."""
    n_missing = df.isna().sum()
    return pd.DataFrame({
        "missing": n_missing,
        "missing_%": (n_missing / len(df) * 100).round(4),
    })


def score_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Number and % of reviews for each star rating."""
    counts = df["Score"].value_counts().sort_index()
    return pd.DataFrame({
        "count": counts,
        "%": (counts / counts.sum() * 100).round(2),
    })


def time_range(df: pd.DataFrame) -> dict:
    """Earliest and latest review date (Time is Unix seconds)."""
    t = pd.to_datetime(df["Time"], unit="s")
    return {"min": t.min(), "max": t.max()}


def text_length_summary(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Length summary in characters and in words (split on whitespace).

    Missing values are skipped (not filled), so `count` shows how many rows were measured.
    """
    s = df[column].dropna().astype(str)
    lengths = pd.DataFrame({
        "chars": s.str.len(),
        "words": s.str.split().str.len(),
    })
    return lengths.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(1)
