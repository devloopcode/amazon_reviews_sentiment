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


# ---------- Label and input text (options compared in Step 3b) ----------
LABEL_SCHEMES = {
    # scheme name -> {Score: label}; Scores not in the dict are dropped
    "binary_drop3": {1: 1, 2: 1, 4: 0, 5: 0},          # 1 = negative (the class we want to catch)
    "binary_3neg":  {1: 1, 2: 1, 3: 1, 4: 0, 5: 0},
    "three_class":  {1: 0, 2: 0, 3: 1, 4: 2, 5: 2},    # 0 = negative, 1 = neutral, 2 = positive
}


def label_counts(df: pd.DataFrame, scheme: str) -> pd.DataFrame:
    """Rows kept/dropped and class counts for one labelling scheme (nothing is changed)."""
    labels = df["Score"].map(LABEL_SCHEMES[scheme])  # NaN where the Score is dropped
    counts = labels.value_counts().sort_index()
    out = pd.DataFrame({"count": counts.astype(int), "%": (counts / counts.sum() * 100).round(2)})
    out.index = out.index.astype(int)
    out.index.name = "label"
    return out


def build_input_text(df: pd.DataFrame, mode: str) -> pd.Series:
    """Model input text. mode="text": Text_clean. mode="summary_text": Summary_clean + ". " + Text_clean.

    A missing Summary contributes nothing (no placeholder words are invented).
    """
    if mode == "text":
        return df["Text_clean"]
    if mode == "summary_text":
        summary = df["Summary_clean"].fillna("")  # only for joining; the column itself is unchanged
        return (summary + ". ").where(summary != "", "") + df["Text_clean"]
    raise ValueError(f"unknown mode: {mode}")


def make_labeled(df: pd.DataFrame, scheme: str, text_mode: str) -> pd.DataFrame:
    """Keep rows whose Score is in the scheme; add `text` (model input) and `label`.

    Only `text` is a model input. Id/UserId/ProductId/Datetime/Score are kept for
    EDA and split checks, never as features.
    """
    mapping = LABEL_SCHEMES[scheme]
    kept = df[df["Score"].isin(mapping.keys())]
    return pd.DataFrame({
        "Id": kept["Id"],
        "UserId": kept["UserId"],
        "ProductId": kept["ProductId"],
        "Datetime": kept["Datetime"],
        "Score": kept["Score"],
        "text": build_input_text(kept, text_mode),
        "label": kept["Score"].map(mapping).astype("int64"),
    }).reset_index(drop=True)
