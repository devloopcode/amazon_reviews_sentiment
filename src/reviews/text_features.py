"""TF-IDF features and scikit-learn pipelines.

The vectorizer is always fitted INSIDE a Pipeline on the training data only:
pipeline.fit(train_texts, y) learns the vocabulary and IDF weights from train;
pipeline.predict(val_texts) only *uses* them.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from reviews import config


def make_vectorizer(**overrides) -> TfidfVectorizer:
    """TfidfVectorizer with the project settings from config.py (any setting can be overridden)."""
    params = dict(
        lowercase=True,
        token_pattern=config.TFIDF_TOKEN_PATTERN,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
        max_features=config.TFIDF_MAX_FEATURES,
        dtype=np.float32,          # half the memory of float64, same results for linear models
    )
    params.update(overrides)
    return TfidfVectorizer(**params)


def make_pipeline(classifier, **vectorizer_overrides) -> Pipeline:
    """TF-IDF -> classifier, as one object. Fit it on train only."""
    return Pipeline([
        ("tfidf", make_vectorizer(**vectorizer_overrides)),
        ("clf", classifier),
    ])


def matrix_report(X) -> dict:
    """Shape, stored values, sparsity and memory of a sparse TF-IDF matrix."""
    n_cells = X.shape[0] * X.shape[1]
    mem = X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
    return {
        "shape (reviews, terms)": X.shape,
        "non-zero values": X.nnz,
        "avg non-zero terms per review": round(X.nnz / X.shape[0], 1),
        "sparsity (% zeros)": round(100 * (1 - X.nnz / n_cells), 4),
        "memory (MB, sparse)": round(mem / 1e6, 1),
        "memory if dense (GB)": round(n_cells * 4 / 1e9, 1),
    }


def idf_table(vectorizer: TfidfVectorizer) -> pd.DataFrame:
    """Every term with its IDF weight, sorted from most common (low IDF) to rarest (high IDF)."""
    terms = vectorizer.get_feature_names_out()
    return (pd.DataFrame({"term": terms, "idf": vectorizer.idf_})
            .sort_values(["idf", "term"]).reset_index(drop=True))
