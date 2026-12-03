"""Tests for src/reviews/split.py: sizes, stratification, no overlap.

Only structural checks (sizes, ids, users, class %) are done on the saved test file.
No model ever sees it before Step 12.
"""
import numpy as np
import pandas as pd
import pytest

from reviews import config, split

FILES_EXIST = all(p.exists() for p in config.SPLIT_FILES.values())


def toy(n_users=200, seed=0):
    """Toy data: 200 users with 1-5 reviews each, ~20% negatives."""
    rng = np.random.default_rng(seed)
    users = np.repeat([f"u{i}" for i in range(n_users)], rng.integers(1, 6, n_users))
    return pd.DataFrame({
        "Id": np.arange(len(users)),
        "UserId": users,
        "text": [f"review {i}" for i in range(len(users))],
        "label": (rng.random(len(users)) < 0.2).astype(int),
    })


def test_grouped_split_toy_no_user_overlap_and_complete():
    df = toy()
    s = split.grouped_split(df, n_folds=10, seed=config.SEED)
    users = [set(s[n]["UserId"]) for n in split.SPLIT_NAMES]
    assert not (users[0] & users[1]) and not (users[0] & users[2]) and not (users[1] & users[2])
    assert sorted(pd.concat(s.values())["Id"]) == sorted(df["Id"])


def test_grouped_split_is_reproducible():
    df = toy()
    a = split.grouped_split(df, seed=config.SEED)
    b = split.grouped_split(df, seed=config.SEED)
    for n in split.SPLIT_NAMES:
        assert a[n]["Id"].tolist() == b[n]["Id"].tolist()


def test_random_split_toy_sizes_and_stratification():
    df = toy(n_users=2000)
    s = split.random_split(df)
    assert sum(len(x) for x in s.values()) == len(df)
    assert abs(len(s["test"]) / len(df) - 0.1) < 0.01
    for x in s.values():
        assert abs(x["label"].mean() - df["label"].mean()) < 0.01


# ---------- Real saved files ----------
@pytest.fixture(scope="module")
def saved():
    return {n: pd.read_parquet(p, columns=["Id", "UserId", "label"]) for n, p in config.SPLIT_FILES.items()}


@pytest.mark.skipif(not FILES_EXIST, reason="split files not created yet")
def test_real_split_sizes(saved):
    total = sum(len(x) for x in saved.values())
    assert total == len(pd.read_parquet(config.LABELED_FILE, columns=["Id"]))
    assert abs(len(saved["train"]) / total - 0.8) < 0.01
    assert abs(len(saved["val"]) / total - 0.1) < 0.01
    assert abs(len(saved["test"]) / total - 0.1) < 0.01


@pytest.mark.skipif(not FILES_EXIST, reason="split files not created yet")
def test_real_split_stratified(saved):
    overall = pd.concat(saved.values())["label"].mean()
    for x in saved.values():
        assert abs(x["label"].mean() - overall) < 0.005  # within 0.5 percentage points


@pytest.mark.skipif(not FILES_EXIST, reason="split files not created yet")
def test_real_split_no_overlap(saved):
    for col in ("Id", "UserId"):
        sets = {n: set(saved[n][col]) for n in split.SPLIT_NAMES}
        assert not sets["train"] & sets["val"], col
        assert not sets["train"] & sets["test"], col
        assert not sets["val"] & sets["test"], col
