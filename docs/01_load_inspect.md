# 01 — Load and inspect

## What we did (plain language)
We loaded `data/raw/Reviews.csv` without changing it and measured it: size, columns, data types, missing values, duplicates, star ratings, dates, users/products, and text lengths. We only took measurements in this step and drew no conclusions yet.

## Why
Every later decision depends on what's really in the file, not on what the Kaggle page says. *Tiny example:* if we assumed 5 stars were about 50% of the data, we might use accuracy. The file shows about 64%, so a model that always says "positive" would already look good.

## How
| File / function | What it does |
|---|---|
| `src/reviews/data.py` → `load_raw()` | Reads the CSV as-is |
| `check_columns()` | Compares the real columns with the expected list |
| `missing_summary()` | Missing count and % per column |
| `score_distribution()` | Count and % per star rating |
| `time_range()` | Earliest and latest date from `Time` (Unix seconds) |
| `text_length_summary()` | Length in characters and words, with percentiles (missing values skipped, not filled) |
| `notebooks/01_load_inspect.ipynb` | Calls these functions and shows the output |

## Results (real output)
- **Shape:** 568,454 rows × 10 columns, 328.2 MB in memory.
- **Columns:** exactly the 10 expected ones, in the expected order: `Id, ProductId, UserId, ProfileName, HelpfulnessNumerator, HelpfulnessDenominator, Score, Time, Summary, Text`.
- **Dtypes:** `Id`, `HelpfulnessNumerator`, `HelpfulnessDenominator`, `Score`, `Time` → int64. `ProductId`, `UserId`, `ProfileName`, `Summary`, `Text` → str.
- **Missing values:** `ProfileName` 26 (0.0046%), `Summary` 27 (0.0047%). All other columns, including `Text`, have 0.
- **Fully duplicated rows:** 0. `Id` is unique (568,454 unique values).
- **Score distribution:**

| Score | count | % |
|---|---|---|
| 1 | 52,268 | 9.19 |
| 2 | 29,769 | 5.24 |
| 3 | 42,640 | 7.50 |
| 4 | 80,655 | 14.19 |
| 5 | 363,122 | 63.88 |

- **Date range:** 1999-10-08 to 2012-10-26.
- **Unique values:** 256,059 UserId, 218,415 ProfileName, 74,258 ProductId.
- **Reviews per user:** median 1, max 448. 175,391 users wrote exactly 1 review.
- **Reviews per product:** median 2, max 913.
- **Text length:** median 302 characters / 56 words. 95th percentile 1,202 chars / 218 words. 99th percentile 2,166 chars / 388 words. Min 12 chars / 3 words. Max 21,409 chars / 3,432 words.
- **Summary length:** median 20 characters / 4 words, max 128 chars / 42 words (568,427 non-missing).

## What the results mean
- The file matches the description (about 568k rows, 1999-2012, the same 10 columns). Even so, we checked it ourselves.
- **Strong imbalance:** 1 and 2 stars together are only 9.19% + 5.24% = 14.43% of reviews, while 5 stars alone are 63.88%. This is why we use precision, recall and F1 for negatives and PR-AUC, not accuracy.
- **Missing values are tiny** and none are in `Text`, the main input. We only count them for now (Step 2 decides).
- **0 full-row duplicates doesn't mean no duplicates.** Each row has its own `Id`, so copies under different IDs or products are invisible here. Step 3 checks them.
- **Many users appear only once, but some wrote hundreds of reviews** (max 448). With a random split, some of the same people end up in train and test. That's a point for the Step 4 split decision.
- **Lengths have a long tail:** most reviews are short (median 56 words), but a few are huge (3,432 words). A neural net max length around the 95th percentile (218 words in this raw count) would cover most reviews. We decide that on the training set in Step 9. Word counts here include HTML pieces like `<br`, so they will change slightly after cleaning.

## Interview line
"Before any cleaning, I verified the schema, missing values and the rating distribution. Only 14% of reviews are 1-2 stars, which is why I evaluate with negative-class F1 and PR-AUC instead of accuracy."

## Check yourself
1. Why can "0 fully duplicated rows" be misleading in this dataset?
2. What percentage of reviews have 5 stars, and why does that matter for the choice of metric?
3. Why might the same user writing many reviews be a problem when we split the data?
