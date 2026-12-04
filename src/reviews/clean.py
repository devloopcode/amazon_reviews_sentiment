"""Text cleaning and inspection helpers.

Rules: inspect before deleting, never fill missing values, never modify data/raw/.
"""
import html
import re

import pandas as pd

TAG_RE = re.compile(r"<[^>]+>")                 # anything like <br />, <a href="...">, </span>
ENTITY_RE = re.compile(r"&[a-zA-Z]+;|&#\d+;")   # HTML entities like &quot; &eacute; &#9827;
URL_RE = re.compile(r"https?://\S+|www\.\S+")
SPACE_RE = re.compile(r"\s+")


# ---------- Cleaning ----------
def clean_text(text):
    """Remove HTML tags, decode HTML entities, normalize whitespace.

    Order matters: tags are removed BEFORE decoding entities. Otherwise "&lt;3"
    becomes "<3" and could be mistaken for (part of) a tag.
    We do NOT lowercase, remove stop words, or remove punctuation here, so
    words like "not" / "no" stay ("not good" must not become "good").
    Missing values stay missing (no filling).
    """
    if pd.isna(text):
        return text
    text = TAG_RE.sub(" ", text)     # "great<br />taste" -> "great taste" (space, not "", so words don't glue)
    text = html.unescape(text)       # "&quot;yum&quot;" -> '"yum"', "caf&eacute;" -> "café"
    text = SPACE_RE.sub(" ", text)   # many spaces / newlines -> one space
    return text.strip()


def clean_series(s: pd.Series) -> pd.Series:
    """Apply clean_text to a whole column."""
    return s.map(clean_text)


# ---------- Conversions ----------
def add_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a `Datetime` column made from `Time` (Unix seconds)."""
    out = df.copy()
    out["Datetime"] = pd.to_datetime(out["Time"], unit="s")
    return out


# ---------- Inspection helpers (they only count / select, never delete) ----------
def word_count(s: pd.Series) -> pd.Series:
    """Number of whitespace-separated words (missing stays missing)."""
    return s.str.split().str.len()


def missing_or_empty(df: pd.DataFrame, column: str) -> dict:
    """Count NaN and empty/whitespace-only strings in a text column."""
    s = df[column]
    return {
        "missing (NaN)": int(s.isna().sum()),
        "empty or only spaces": int((s.dropna().str.strip() == "").sum()),
    }


def helpfulness_inconsistent(df: pd.DataFrame) -> pd.DataFrame:
    """Rows where more people found it helpful than voted at all (impossible)."""
    return df[df["HelpfulnessNumerator"] > df["HelpfulnessDenominator"]]


def html_report(s: pd.Series) -> dict:
    """How many texts contain HTML tags, HTML entities, and URLs."""
    no_tags = s.str.replace(TAG_RE, " ", regex=True)
    return {
        "texts with HTML tags": int(s.str.contains(TAG_RE).sum()),
        "texts with HTML entities": int(s.str.contains(ENTITY_RE).sum()),
        "texts with a URL (anywhere)": int(s.str.contains(URL_RE).sum()),
        "texts with a URL outside tags": int(no_tags.str.contains(URL_RE).sum()),
    }


def tag_counts(s: pd.Series) -> pd.Series:
    """Which HTML tag names appear, and how often (e.g. br, a, span)."""
    names = s.str.findall(r"<\s*/?\s*([a-zA-Z]+)").explode().dropna().str.lower()
    return names.value_counts()


def entity_counts(s: pd.Series) -> pd.Series:
    """Which HTML entities appear, and how often (e.g. &quot;)."""
    return s.str.findall(ENTITY_RE).explode().dropna().value_counts()


# ---------- Word / n-gram counting (for EDA plots only) ----------
NEGATIONS = {"not", "no", "nor", "never", "cannot"}
# Lowercase words of 2+ letters, keeping apostrophes so "don't" stays one token.
WORD_PATTERN = r"(?u)\b[a-z][a-z']+\b"


def top_ngrams(texts: pd.Series, ngram: int = 1, n: int = 20, stop_words=None, min_df: int = 5) -> pd.Series:
    """The n most frequent n-grams in `texts` (total count over all texts).

    Used ONLY for EDA plots. The models never remove stop words.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer(lowercase=True, token_pattern=WORD_PATTERN, ngram_range=(ngram, ngram),
                          stop_words=list(stop_words) if stop_words else None, min_df=min_df)
    counts = vec.fit_transform(texts).sum(axis=0).A1
    return pd.Series(counts, index=vec.get_feature_names_out()).nlargest(n)
