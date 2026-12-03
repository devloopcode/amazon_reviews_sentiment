# 03 — Duplicates (before splitting)

## What we did (plain language)
We searched for duplicate reviews at three levels: identical rows, the same review copied to several products, and the same text posted again (by the same person later, or by a different account). We also checked whether copies of the same text disagree on the star rating. The user then chose option A, which removed 175,534 rows (568,454 → 392,920).

## Why
If the same text is in train and in test, the model is graded on a review it has already seen, so the score is too optimistic. *Tiny example:* one 1-star review was copied **199 times** across 38 products. With a random split, about 80% of the copies go to train and about 10% to test, so the model "knows" those test answers by heart.
We remove duplicates **before** splitting. After splitting, we could only delete copies from one side, and it's easy to forget.

## How
| File / function | What it does |
|---|---|
| `src/reviews/dedup.py` → `full_row_duplicates()` | Counts rows identical in all 10 original columns |
| `group_stats()` | Number of duplicate groups, extra copies, largest group, groups with conflicting Scores |
| `conflicting_groups()` | Rows whose copies disagree on Score |
| `text_key(mode)` | Comparison key: `"lower"` (lowercase) or `"alnum"` (lowercase, letters and digits only, for near-duplicates). The stored text isn't changed |
| `drop_copies(keys, conflict)` | Keeps the lowest-`Id` copy of each group. `conflict="drop"` removes groups whose Scores disagree |
| `deduplicate()` | Pipeline: (1) user + profile + time + text, then (2) text alone. Returns the data and the row counts |
| `tests/test_dedup.py` | Toy-data tests for every function, plus real-data tests (no duplicate text left; no shared text across train/val/test) that run once the files exist |
| `notebooks/03_dedup.ipynb` | The inspections and the options table |

## Results (real output)
- **Full-row duplicates:** 0 (`Id` is unique, so this proves little).
- **Same UserId + ProfileName + Time + Text (product-variant copies):** 57,894 groups, **174,521 extra copies = 30.70% of all rows**. The largest group has 199 copies across 38 ProductIds (a 1-star cat-food review).
- **Conflicting Scores inside those groups:** 74 groups (253 rows). Most common pairs: 4 & 5 (39 groups), 3 & 4 (13), 1 & 2 (7). A few are badly contradictory: 1 & 5 (1), 2 & 5 (1), 2 & 3 & 5 (1).
- **Text-only duplicates** (measured after removing product-variant copies, 393,933 rows): 746 groups, 813 extra copies, largest group 9, 46 groups with conflicting Scores. 700 groups come from a single user posting the same text at another time, and 46 from more than one user.
- **Near-duplicates:** the letters-and-digits key finds 892 extra copies, 79 more than the exact lowercase key. Example: two texts identical except "cost-cutting" vs "cost cutting".
- **Options (final rows, from code):**

| Option | After product-variant dedup | Final rows | Removed |
|---|---|---|---|
| **A (recommended):** drop conflicting groups, near-dup key | 393,859 | **392,920** | 175,534 |
| B: drop conflicting groups, exact lowercase key | 393,859 | 393,004 | 175,450 |
| C: keep first copy even if Scores conflict, near-dup key | 393,933 | 393,041 | 175,413 |
| D: product-variant dedup only (no text-only dedup) | 393,859 | 393,859 | 174,595 |

## What the results mean
- **Almost a third of the dataset is copies.** Without this step, the test score would be inflated by reviews the model memorized.
- Conflicting Scores on identical text show the label is noisy: the same words got 1 star and 5 stars. Dropping those few groups (74 + 46) costs very little data and removes labels we can't trust.
- The difference between options A, B and C is under 0.05% of rows. A is the safest against leakage and costs almost nothing.

## Decision
**The user chose option A.** The settings are in `config.py`: `DEDUP_CONFLICT_RULE = "drop"`, `DEDUP_TEXT_MODE = "alnum"`.

| Stage | Rows |
|---|---|
| start | 568,454 |
| after user + time + text dedup | 393,859 |
| after text-only dedup | 392,920 |
| **removed in total** | **175,534** |

Saved to `data/interim/reviews_dedup.parquet` (392,920 rows × 13 columns). Checks on the saved file: 0 duplicate texts (letters-and-digits key), 0 duplicate (UserId, ProfileName, Time, Text), `Id` unique. `pytest`: 5 passed, 1 skipped (the cross-split test waits for Step 4).

Score distribution barely moved:

| Score | count after | % after | % before |
|---|---|---|---|
| 1 | 36,173 | 9.21 | 9.19 |
| 2 | 20,762 | 5.28 | 5.24 |
| 3 | 29,695 | 7.56 | 7.50 |
| 4 | 55,925 | 14.23 | 14.19 |
| 5 | 250,365 | 63.72 | 63.88 |

So deduplication removed copies about evenly across ratings. It didn't change the class balance.

## Interview line
"About 31% of the reviews were the same text copied across product variants. I deduplicated on user, time and text, then on normalized text alone, before splitting, so no review could appear in both train and test."

## Check yourself
1. Why must duplicates be removed **before** the train/test split, not after?
2. Why does a full-row duplicate check find 0 here, even though about 31% of rows are copies?
3. Why drop duplicate groups whose copies have different star ratings instead of keeping one at random?
