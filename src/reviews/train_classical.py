"""Baselines, linear models and grouped cross-validation on the training set."""
import re
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from reviews import config, evaluate, text_features

# ---------- Baseline 2: a hand-written rule ----------
# Chosen from general knowledge of English, NOT from looking at validation/test.
NEGATIVE_WORDS = [
    "disappoint", "disappointed", "disappointing", "terrible", "awful", "horrible", "worst",
    "waste", "bad", "stale", "return", "returned", "refund", "not good", "not worth",
    "never again", "would not", "do not buy", "don't buy", "yuck", "gross", "disgusting",
]


class NegativeWordRule(BaseEstimator, ClassifierMixin):
    """Predict negative (1) if the text contains at least `min_hits` negative words/phrases.

    Score = number of distinct negative words found (used for PR-AUC). Learns nothing in fit().
    """

    def __init__(self, words=None, min_hits=1):
        self.words = words
        self.min_hits = min_hits

    def fit(self, X, y=None):
        words = self.words or NEGATIVE_WORDS
        self.patterns_ = [re.compile(r"\b" + re.escape(w) + r"\b") for w in words]
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        texts = pd.Series(X).str.lower()
        return np.array([sum(bool(p.search(t)) for p in self.patterns_) for t in texts])

    def predict(self, X):
        return (self.decision_function(X) >= self.min_hits).astype(int)


# ---------- Models ----------
def make_classifier(name: str, **params):
    """Classifiers compared in Step 7 (all seeded where randomness exists)."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(solver="liblinear", random_state=config.SEED, **params)
    if name == "logreg_balanced":
        return LogisticRegression(solver="liblinear", class_weight="balanced", random_state=config.SEED, **params)
    if name == "linear_svc_balanced":
        return LinearSVC(class_weight="balanced", random_state=config.SEED, **params)
    if name == "complement_nb":
        return ComplementNB(**params)
    raise ValueError(name)


def negative_scores(model, X) -> np.ndarray:
    """Higher = more likely negative. Probability if the model has one, else the decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index(1)]
    return model.decision_function(X)


# ---------- Cross-validation ----------
def cv_grid(texts: pd.Series, y: np.ndarray, groups: pd.Series, vec_settings: dict,
            model_grid: list, n_splits: int = config.CV_FOLDS, seed: int = config.SEED) -> pd.DataFrame:
    """Grouped, stratified CV on the TRAINING set.

    For each fold and each vectorizer setting, the TF-IDF vectorizer is fitted on that
    fold's training part only (no leakage), then every (model, params) in model_grid is
    trained and scored on the fold's held-out part. Equivalent to GridSearchCV over a
    Pipeline, but the vectorizer is fitted once per fold instead of once per model.

    vec_settings: {name: dict of make_vectorizer overrides}
    model_grid:   [(model_name, params_dict), ...]
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    texts = pd.Series(texts).reset_index(drop=True)
    for fold, (tr, te) in enumerate(cv.split(texts, y, groups=groups)):
        for vname, vparams in vec_settings.items():
            t0 = time.time()
            vec = text_features.make_vectorizer(**vparams)
            X_tr = vec.fit_transform(texts.iloc[tr])
            X_te = vec.transform(texts.iloc[te])
            n_terms, t_vec = len(vec.vocabulary_), time.time() - t0
            for mname, mparams in model_grid:
                t1 = time.time()
                model = make_classifier(mname, **mparams).fit(X_tr, y[tr])
                m = evaluate.binary_metrics(y[te], model.predict(X_te), negative_scores(model, X_te))
                rows.append({"fold": fold, "vectorizer": vname, "n_terms": n_terms, "model": mname,
                             "params": str(mparams), **m, "fit_s": round(time.time() - t1, 1)})
            print(f"fold {fold} | {vname:22} | {n_terms:>9,} terms | vectorizer {t_vec:4.0f}s | {len(model_grid)} models done")
    return pd.DataFrame(rows)


def summarize_cv(results: pd.DataFrame, metric: str = config.CV_SELECT_METRIC) -> pd.DataFrame:
    """Mean and std over folds for each (vectorizer, model, params), sorted by `metric`."""
    keys = ["vectorizer", "model", "params"]
    agg = results.groupby(keys).agg(
        n_terms=("n_terms", "mean"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
    ).round(4)
    agg["n_terms"] = agg["n_terms"].astype(int)
    return agg.sort_values(f"{metric}_mean", ascending=False).reset_index()
