# 03b — Define the label and the input text

## What we did (plain language)
We compared three ways of turning star ratings into a label and two choices of input text, with real counts. We also wrote down which columns the model is **not** allowed to see, and why. The user chose binary with 3 stars dropped, and Text only (see "Decision").

## Why
- **The label decides what the model learns.** *Tiny example:* a 3-star review like "tasty, but the bag was half the size pictured" is mixed. Calling it "negative" teaches the model that "tasty" can be negative.
- **The input decides what the model may rely on.** The summary ("Great olives") is a short, strong hint. It's useful, but our task is to read the review text, and many real inputs have no title.
- **Some columns would leak.** `Score` *is* the label, so using it gives F1 ≈ 1.0 and a useless model.

## How
| File / function | What it does |
|---|---|
| `src/reviews/data.py` → `LABEL_SCHEMES` | The three mappings from Score to label (label 1 = negative in the binary schemes) |
| `label_counts(df, scheme)` | Rows kept and class counts for a scheme (changes nothing) |
| `build_input_text(df, mode)` | `"text"` → `Text_clean`. `"summary_text"` → `Summary_clean + ". " + Text_clean` (a missing summary adds nothing, with no placeholder words) |
| `notebooks/03b_label_text.ipynb` | The comparisons below |

## Results (real output)
Starting point: 392,920 deduplicated rows.

**Label options**

| Option | Rows kept | Negative (label 1) | Positive (label 0) | Neutral |
|---|---|---|---|---|
| **binary, drop 3 (recommended)** | 363,225 (29,695 dropped) | 56,935 (15.67%) | 306,290 (84.33%) | n/a |
| binary, 3 = negative | 392,920 | 86,630 (22.05%) | 306,290 (77.95%) | n/a |
| three classes | 392,920 | 56,935 (14.49%) | 306,290 (77.95%) | 29,695 (7.56%) |

**Input options**
- Missing `Summary_clean` after dedup: 3 (it was 27 before dedup, and most were copies of the same review).
- Median words: Text only 56, Summary + Text 60.
- Example summaries: "Great Shake", "Excellent product", "Great olives". They're short and very direct.

**Columns not used**
- 47.6% of rows (187,115) are written by users with more than one review. 2,537 users wrote ≥ 10 reviews, and for those users a median of **90%** of their (1/2/4/5-star) reviews fall in their usual class. So a model that knew `UserId` could guess well **without reading**, and would fail on new users.
- 12,525 texts (3.19%) mention a star rating in words, e.g. "5 stars" (3,175), "one star" (1,013). That's legitimate input, but it's an easy shortcut to remember when we read the model's top words.

## What the results mean
- Binary with 3 stars dropped keeps 363,225 rows and gives a clean task. The negative class is 15.67%, so it's still imbalanced, but less extreme than 1-star alone.
- Counting 3 stars as negative adds 29,695 mixed reviews to the negative class, so negatives become noisier.
- Three classes is a harder, different task, and the neutral class is small (7.56%).
- Our features: **the review text only**, never Score, Helpfulness, UserId, ProfileName, ProductId or Time.

## Decision
**The user chose: binary, 3 stars dropped, and Text only.** In `config.py`: `LABEL_SCHEME = "binary_drop3"`, `LABEL_MAPPING = {1: 1, 2: 1, 4: 0, 5: 0}`, `NEGATIVE_LABEL = 1`, `TEXT_MODE = "text"`. Built with `data.make_labeled()`.

- Rows: 392,920 → **363,225** (29,695 three-star reviews dropped).
- Check, Score × label: Score 1 → label 1 (36,173), Score 2 → label 1 (20,762), Score 4 → label 0 (55,925), Score 5 → label 0 (250,365). No other combinations.
- Missing text 0, empty text 0.
- **Final class balance: label 0 (positive) 306,290 = 84.33%, label 1 (negative) 56,935 = 15.67%.**
- Saved: `data/interim/reviews_labeled.parquet`, 363,225 rows × 7 columns (`Id, UserId, ProductId, Datetime, Score, text, label`). Only `text` is a model input. The other columns are kept only for EDA and split checks (e.g. a grouped split by `UserId` in Step 4).

## Interview line
"I labeled 1-2 stars as negative and 4-5 as positive and dropped 3 stars as ambiguous, which I list as a limitation. The model sees only the review text: Score is the label, helpfulness votes don't exist for a new review, and user IDs would let it memorize reviewers. Frequent reviewers put about 90% of their reviews in one class."

## Check yourself
1. What would happen to the scores if `Score` were accidentally included as a feature?
2. Why is `HelpfulnessNumerator` not available when a new review is written?
3. What's the trade-off of dropping 3-star reviews?
