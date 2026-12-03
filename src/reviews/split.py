"""Train / validation / test split. One split, shared by classical and neural-net models."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from reviews import config, dedup

SPLIT_NAMES = ("train", "val", "test")


def random_split(df: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.1,
                 seed: int = config.SEED) -> dict:
    """Stratified random split: each split keeps the same class % as the full data."""
    train_val, test = train_test_split(df, test_size=test_frac, stratify=df["label"], random_state=seed)
    val_share = val_frac / (1 - test_frac)  # 10% of all = 1/9 of the remaining 90%
    train, val = train_test_split(train_val, test_size=val_share, stratify=train_val["label"], random_state=seed)
    return {"train": train, "val": val, "test": test}


def grouped_split(df: pd.DataFrame, group_col: str = "UserId", n_folds: int = 10,
                  seed: int = config.SEED) -> dict:
    """Stratified split grouped by `group_col`: one user never appears in two splits.

    StratifiedGroupKFold cuts the data into n_folds folds of whole groups (users),
    keeping class % similar in each fold. Fold 0 -> test, fold 1 -> val, the rest -> train.
    With n_folds=10 that's about 80 / 10 / 10.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for i, (_, idx) in enumerate(sgkf.split(df, df["label"], groups=df[group_col])):
        fold[idx] = i
    return {"test": df[fold == 0], "val": df[fold == 1], "train": df[fold >= 2]}


def summary(splits: dict) -> pd.DataFrame:
    """Rows, share of all rows, and class % per split."""
    total = sum(len(s) for s in splits.values())
    rows = []
    for name in SPLIT_NAMES:
        s = splits[name]
        rows.append({
            "split": name,
            "rows": len(s),
            "% of rows": round(100 * len(s) / total, 2),
            "negative (1)": int((s["label"] == 1).sum()),
            "% negative": round(100 * (s["label"] == 1).mean(), 2),
        })
    return pd.DataFrame(rows).set_index("split")


def overlap_report(splits: dict) -> pd.DataFrame:
    """For val and test: how many rows share a user, or a (near-)identical text, with train."""
    train_users = set(splits["train"]["UserId"])
    train_keys = set(dedup.text_key(splits["train"]["text"], "alnum"))
    rows = []
    for name in ("val", "test"):
        s = splits[name]
        same_user = s["UserId"].isin(train_users)
        same_text = dedup.text_key(s["text"], "alnum").isin(train_keys)
        rows.append({
            "split": name,
            "rows whose user is also in train": int(same_user.sum()),
            "% of split": round(100 * same_user.mean(), 2),
            "rows whose text is also in train": int(same_text.sum()),
        })
    return pd.DataFrame(rows).set_index("split")


def save_splits(splits: dict, out_dir=config.PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        splits[name].reset_index(drop=True).to_parquet(out_dir / f"{name}.parquet", index=False)
