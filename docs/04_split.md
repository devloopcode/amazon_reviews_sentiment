# 04 — Train / validation / test split

## What we did (plain language)
We compared two ways of splitting the 363,225 labeled reviews into **train** (to learn), **validation** (to tune and choose) and **test** (to grade once at the very end): a stratified random split, and a split grouped by reviewer. The user chose the grouped split. It's saved and used by every model.

## Why
- **Three parts, three jobs.** If we tune on the test set, we pick whatever happens to work on those exact reviews, and the final score is too optimistic. *Tiny example:* trying 50 settings and keeping the best test score is like seeing the exam questions before the exam.
- **Stratified:** every split keeps about 15.67% negatives, so the scores are comparable.
- **Grouped by user:** with a random split, about 42% of val/test reviews come from people who also have reviews in train. The model could partly recognize writers instead of reading sentiment.

## How
| File / function | What it does |
|---|---|
| `src/reviews/split.py` → `random_split()` | Two stratified `train_test_split` calls: 10% test, then 1/9 of the rest as val, so 80/10/10 |
| `grouped_split()` | `StratifiedGroupKFold(10 folds, grouped by UserId, shuffled with SEED)`: fold 0 → test, fold 1 → val, folds 2-9 → train |
| `summary()` | Rows, % of rows and % negative per split |
| `overlap_report()` | Rows in val/test whose **user** or **(near-)identical text** is also in train |
| `save_splits()` | Writes `data/processed/{train,val,test}.parquet` |
| `notebooks/04_split.ipynb` | Runs both options |

## Results (real output)
**Option 1: stratified random**

| split | rows | % rows | negatives | % negative | rows whose user is in train |
|---|---|---|---|---|---|
| train | 290,579 | 80.0 | 45,547 | 15.67 | n/a |
| val | 36,323 | 10.0 | 5,694 | 15.68 | 15,273 (42.05%) |
| test | 36,323 | 10.0 | 5,694 | 15.68 | 15,329 (42.20%) |

**Option 2: grouped by UserId (recommended)**

| split | rows | % rows | negatives | % negative | rows whose user is in train |
|---|---|---|---|---|---|
| train | 290,579 | 80.0 | 45,548 | 15.67 | n/a |
| val | 36,323 | 10.0 | 5,693 | 15.67 | 0 (0.0%) |
| test | 36,323 | 10.0 | 5,694 | 15.68 | 0 (0.0%) |

In both options, 0 val/test texts are (near-)identical to a train text. Step 3 dedup worked.

## What the results mean
- The two options have the same sizes and class balance. The **only** difference is the user overlap: about 42% vs 0%.
- With the grouped split, the test score answers the realistic question "how well does this work on reviews from **new** customers?" Scores may come out a little lower, but they're more honest.
- Cost: none in data size, and the split takes about 40 seconds to compute.

## Decision
**The user chose Option 2: stratified, grouped by UserId.** In `config.py`: `SPLIT_STRATEGY = "grouped_by_user"`, `SPLIT_GROUP_COL = "UserId"`, `SPLIT_N_FOLDS = 10`, `SEED = 42`.

Saved and re-checked on disk:

| file | shape | negatives | % negative |
|---|---|---|---|
| `data/processed/train.parquet` | 290,579 × 7 | 45,548 | 15.67 |
| `data/processed/val.parquet` | 36,323 × 7 | 5,693 | 15.67 |
| `data/processed/test.parquet` | 36,323 × 7 | 5,694 | 15.68 |

- Columns: `Id, UserId, ProductId, Datetime, Score, text, label`. **Only `text` is a model input.** The others are kept for EDA (star distribution, reviews per year) and for these checks.
- Shared Ids between splits: 0. Val/test rows whose user is in train: 0. Val/test rows whose text is in train: 0. All 363,225 labeled rows used exactly once.
- `pytest`: **12 passed** (`tests/test_dedup.py` including the cross-split text check, and `tests/test_split.py`: sizes, stratification within 0.5 points, no Id/user overlap, reproducibility).

**The test set is now locked.** It's not used again until Step 12. Tuning, thresholds, model choice and early stopping use cross-validation on train or the validation set.

## Interview line
"I used a stratified split grouped by user. Every split keeps the same 15.7% negatives, and no reviewer appears in more than one split. With a random split, 42% of test reviews came from people already seen in training."

## Check yourself
1. What is the validation set for, and why can't we use the test set for that?
2. What does "stratified" guarantee?
3. Why could a random split give an optimistic test score even after deduplication?
