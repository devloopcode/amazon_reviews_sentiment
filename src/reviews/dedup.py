"""Exact and near-duplicate detection.

Duplicates are removed BEFORE splitting. Otherwise the same review can land in
both train and test, and the test score is too optimistic.
Rows are always sorted by Id first, so "keep the first copy" is deterministic.
"""
import pandas as pd

RAW_COLUMNS = [
    "Id", "ProductId", "UserId", "ProfileName",
    "HelpfulnessNumerator", "HelpfulnessDenominator",
    "Score", "Time", "Summary", "Text",
]
# Same person, same moment, same text -> the same review copied to product variants.
USER_TIME_TEXT_KEYS = ["UserId", "ProfileName", "Time", "Text"]


# ---------- Keys for text-only duplicates ----------
def text_key(s: pd.Series, mode: str = "lower") -> pd.Series:
    """Comparison key for a text column (the stored text itself is not changed).

    mode="lower": lowercase only            "Great tea!" -> "great tea!"
    mode="alnum": lowercase, then keep only letters/digits, single spaces
                  (near-duplicates that differ only in punctuation/spacing)
                                            "Great tea!!" -> "great tea"
    """
    key = s.str.lower()
    if mode == "alnum":
        key = key.str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    elif mode != "lower":
        raise ValueError(f"unknown mode: {mode}")
    return key


# ---------- Inspection ----------
def full_row_duplicates(df: pd.DataFrame, columns=RAW_COLUMNS) -> int:
    """Rows identical to an earlier row in every given column."""
    return int(df.duplicated(subset=columns).sum())


def group_stats(df: pd.DataFrame, keys) -> dict:
    """How many duplicate groups exist on `keys`, and how many rows are extra copies."""
    sizes = df.groupby(keys, dropna=False).size()
    scores = df.groupby(keys, dropna=False)["Score"].nunique()
    return {
        "rows": len(df),
        "duplicate groups (size > 1)": int((sizes > 1).sum()),
        "extra copies (rows that keep-first would remove)": int(df.duplicated(subset=keys).sum()),
        "largest group": int(sizes.max()),
        "groups whose copies have different Scores": int((scores > 1).sum()),
    }


def conflicting_groups(df: pd.DataFrame, keys) -> pd.DataFrame:
    """All rows belonging to a duplicate group whose copies disagree on Score."""
    n_scores = df.groupby(keys, dropna=False)["Score"].transform("nunique")
    return df[n_scores > 1]


# ---------- Removal ----------
def drop_copies(df: pd.DataFrame, keys, conflict: str = "drop") -> pd.DataFrame:
    """Keep one row per duplicate group (lowest Id).

    conflict="drop":       groups whose copies disagree on Score are removed entirely
                           (we can't know which Score is right -> label noise)
    conflict="keep_first": keep the lowest-Id copy and its Score
    """
    out = df.sort_values("Id")
    if conflict == "drop":
        out = out.drop(conflicting_groups(out, keys).index)
    elif conflict != "keep_first":
        raise ValueError(f"unknown conflict rule: {conflict}")
    return out.drop_duplicates(subset=keys, keep="first")


def deduplicate(df: pd.DataFrame, conflict_user: str = "drop",
                text_mode: str = "alnum", conflict_text: str = "drop",
                text_col: str = "Text_clean"):
    """Full dedup pipeline. Returns (deduplicated df, list of row-count steps).

    1. same user + profile + time + text  (product-variant copies)
    2. same text alone (key from `text_mode`), across different users / times
       text_mode=None skips step 2.
    """
    log = [("start", len(df))]
    out = drop_copies(df, USER_TIME_TEXT_KEYS, conflict=conflict_user)
    log.append(("after user+time+text dedup", len(out)))
    if text_mode is not None:
        out = out.assign(_key=text_key(out[text_col], text_mode))
        out = drop_copies(out, ["_key"], conflict=conflict_text).drop(columns="_key")
        log.append(("after text-only dedup", len(out)))
    return out.reset_index(drop=True), log
