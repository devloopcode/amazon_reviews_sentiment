# 06 — TF-IDF preprocessing pipeline

## What we did (plain language)
We learned how text becomes numbers: **bag of words** (count words), **TF-IDF** (count words, but down-weight words that appear everywhere), and **n-grams** (also count word pairs like "not good"). We then fitted a TF-IDF vectorizer on the **training set only** and checked its vocabulary, size and sparsity. We also built the `Pipeline(TF-IDF → classifier)` object that Step 7 will train.

## Why
- Models need numbers. TF-IDF is a strong, fast, explainable way to turn text into numbers.
- **Bigrams** keep a little word order. *Tiny example:* "the tea is good" vs "the tea is not good" differ by one unigram ("not"), but bigrams add the column "not good" that names the flip directly.
- **Fit on train only:** the vocabulary and IDF weights are learned from data. Fitting them on validation or test too would leak information. Inside a Pipeline, `fit` only sees the data we pass it, including within each cross-validation fold.

## How
| File / function | What it does |
|---|---|
| `src/reviews/config.py` | `TFIDF_NGRAM_RANGE=(1, 2)`, `TFIDF_MIN_DF=5`, `TFIDF_MAX_FEATURES=200_000`, `TFIDF_TOKEN_PATTERN` (keeps "don't", digits and 1-letter words) |
| `src/reviews/text_features.py` → `make_vectorizer()` | `TfidfVectorizer` with those settings, lowercase, float32 |
| `make_pipeline(classifier)` | `Pipeline([("tfidf", ...), ("clf", classifier)])` |
| `matrix_report(X)` | Shape, non-zeros, sparsity, memory |
| `idf_table(vectorizer)` | Every term with its IDF, from most common to rarest |
| `notebooks/06_tfidf.ipynb` | Toy examples, the real fit, vocabulary checks, the Pipeline |

## Results (real output)
**Toy example** ("the tea is good", "the tea is not good", "bad tea, not good at all")
- Bag of words: 8 words, so each review becomes 8 counts.
- IDF: "good" and "tea" (in all 3 reviews) get 1.000, the lowest. "is", "not", "the" (in 2) get 1.288. "all", "at", "bad" (in 1) get 1.693, the highest.
- 1-2 grams: 17 features instead of 8. "not good" is a column (0.33 in review 2, 0.26 in review 3).
- A new review "the tea is disgusting" → only "is", "tea", "the" are used. "disgusting" isn't in the training vocabulary, so it's ignored.

**Real training set (290,579 reviews)**
- Terms in ≥ 5 reviews: 377,549. Kept the 200,000 most frequent (22,096 unigrams + 177,904 bigrams). Fit time 38 s (including the uncapped count).
- Matrix: 290,579 × 200,000, **33,477,781 non-zeros**, about 115.2 per review, **99.9424% zeros**.
- Memory: **269.0 MB sparse**, vs **232.5 GB** if stored dense.
- Most common terms (lowest IDF): the (1.189), and (1.219), i (1.252), a (1.299), to (1.379)…
- Rarest kept terms: IDF 11.788, shared by 90 terms (e.g. "vimto", "twiglets", "tongol tuna").
- In the vocabulary: "not good", "not worth", "don't", "never again", "5 stars", "one star". **Not** in it: "br", "quot", so no HTML leftovers.

**Validation (transform only, no fit)**
- Shape 36,323 × 200,000, the same columns as train.
- 2,822,234 word tokens, of which 24,119 (**0.85%**) aren't in the training unigram vocabulary. 1 validation review has no known term at all.

## What the results mean
- The vectorizer behaves as expected: function words get low weight, rare product names get high weight, and negation phrases are features.
- About 47% of terms that pass `min_df` (177,549 of 377,549) are cut by the 200k cap. Step 7 can test whether a different `min_df` or cap helps, using cross-validation on train.
- Sparse storage is what makes 200k features possible on 8 GB of RAM.
- Unknown words are rare in validation (0.85%), so the training vocabulary covers new reviews well.

## Interview line
"I used TF-IDF on word unigrams and bigrams with min_df=5 and a 200k-feature cap, fitted inside a scikit-learn Pipeline on the training set only. The matrix is 99.94% zeros, so it's stored sparse: about 270 MB instead of over 200 GB."

## Check yourself
1. Why does "the" get a low IDF and "vimto" a high one?
2. What happens to a word in a validation review that never appeared in training?
3. Why do we fit the vectorizer on train only, and how does a Pipeline guarantee that during cross-validation?
