"""Tests for src/reviews/dedup.py, on tiny toy data and (when present) on the real files."""
import pandas as pd
import pytest

from reviews import config, dedup

DEDUP_FILE = config.INTERIM_DIR / "reviews_dedup.parquet"
SPLIT_FILES = [config.PROCESSED_DIR / f"{name}.parquet" for name in ("train", "val", "test")]


def toy():
    """6 rows: Ids 1-3 are one review copied to 3 products; 4/5 differ only by punctuation; 6 is unique."""
    return pd.DataFrame({
        "Id":          [3, 1, 2, 4, 5, 6],
        "ProductId":   ["P3", "P1", "P2", "P4", "P5", "P6"],
        "UserId":      ["u1", "u1", "u1", "u2", "u3", "u4"],
        "ProfileName": ["a", "a", "a", "b", "c", "d"],
        "Time":        [100, 100, 100, 200, 300, 400],
        "Score":       [5, 5, 5, 1, 1, 4],
        "Text":        ["Great tea", "Great tea", "Great tea", "Not good!", "not good", "Fine"],
        "Text_clean":  ["Great tea", "Great tea", "Great tea", "Not good!", "not good", "Fine"],
    })


def test_text_key_modes():
    s = pd.Series(["Great  Tea!!", "great tea"])
    assert dedup.text_key(s, "lower").tolist() == ["great  tea!!", "great tea"]
    assert dedup.text_key(s, "alnum").tolist() == ["great tea", "great tea"]


def test_drop_copies_keeps_lowest_id():
    out = dedup.drop_copies(toy(), dedup.USER_TIME_TEXT_KEYS)
    assert out.loc[out["Text"] == "Great tea", "Id"].tolist() == [1]


def test_conflicting_scores_are_dropped_or_kept():
    df = toy()
    df.loc[df["Id"] == 2, "Score"] = 1  # copies of "Great tea" now disagree (5 vs 1)
    dropped = dedup.drop_copies(df, dedup.USER_TIME_TEXT_KEYS, conflict="drop")
    kept = dedup.drop_copies(df, dedup.USER_TIME_TEXT_KEYS, conflict="keep_first")
    assert "Great tea" not in dropped["Text"].tolist()
    assert kept.loc[kept["Text"] == "Great tea", "Id"].tolist() == [1]


def test_deduplicate_toy_counts():
    out, log = dedup.deduplicate(toy(), text_mode="alnum")
    # 6 rows -> 4 after product-variant dedup -> 3 after near-dup ("Not good!" == "not good")
    assert [n for _, n in log] == [6, 4, 3]
    assert not dedup.text_key(out["Text_clean"], "alnum").duplicated().any()


@pytest.mark.skipif(not DEDUP_FILE.exists(), reason="reviews_dedup.parquet not created yet")
def test_no_duplicate_texts_left_in_real_data():
    df = pd.read_parquet(DEDUP_FILE, columns=["Text_clean"])
    assert not dedup.text_key(df["Text_clean"], "alnum").duplicated().any()


@pytest.mark.skipif(not all(p.exists() for p in SPLIT_FILES), reason="train/val/test not created yet (Step 4)")
def test_no_duplicate_text_across_splits():
    keys = {p.stem: set(dedup.text_key(pd.read_parquet(p)["text"], "alnum")) for p in SPLIT_FILES}
    assert not keys["train"] & keys["val"]
    assert not keys["train"] & keys["test"]
    assert not keys["val"] & keys["test"]
