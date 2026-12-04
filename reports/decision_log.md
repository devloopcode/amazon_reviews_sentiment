# Decision log

Every cleaning and modeling decision, with the reason and row counts.

| # | Step | Decision | Reason | Rows before | Rows after |
|---|---|---|---|---|---|
| 1 | 0 | Use the existing repo folder as project root (instead of a new `amazon-reviews-sentiment/` subfolder) | The repo already exists and already holds `data/raw/Reviews.csv` | n/a | n/a |
| 2 | 0 | Random seed = 42 for Python, NumPy, PyTorch (`config.SEED`) | Reproducible splits and training | n/a | n/a |
| 3 | 1 | Load raw file read-only; no rows changed | Inspection only (numbers, no decisions) | 568,454 | 568,454 |
| 4 | 2 | Add `Datetime` (from `Time`), `Text_clean`, `Summary_clean` (HTML tags removed → entities decoded → whitespace collapsed); originals kept | Model should learn from customer language, not markup; keep raw for auditing | 568,454 | 568,454 |
| 5 | 2 | Keep stop words / negations, case and punctuation in the cleaned text | Removing "not"/"no"/"never" flips meaning | 568,454 | 568,454 |
| 6 | 2 | No missing values filled (Summary: 27 missing, Text: 0) | Filling would invent text | 568,454 | 568,454 |
| 7 | 2 | Keep all rows: 2 helpfulness-inconsistent, 27 missing Summary, 4 very short (≤5 words), 185 very long (>1000 words), 529 plain URLs. (User said "next step" without changes → recommendation accepted) | Helpfulness not a feature; Text complete; short/long texts are real reviews; URLs too rare to matter | 568,454 | 568,454 |
| 8 | 3 | Remove product-variant copies: same UserId+ProfileName+Time+Text, keep lowest Id; groups whose copies disagree on Score (74) dropped entirely | Same review under several ProductIds would leak across splits; conflicting Scores = label noise | 568,454 | 393,859 |
| 9 | 3 | Remove text-only duplicates on key = lowercase letters+digits of Text_clean, keep lowest Id; groups with conflicting Scores dropped (user chose option A) | Model only sees text, so identical/near-identical text is the same input | 393,859 | 392,920 |
| 10 | 3b | Label = binary: 1-2 stars → 1 (negative), 4-5 → 0 (positive); 3-star reviews dropped (user chose option a) | 3-star reviews are often mixed and would add noise to the negative class; limitation noted for README | 392,920 | 363,225 |
| 11 | 3b | Model input = Text_clean only (no Summary); Score, Helpfulness, UserId, ProfileName, ProductId, Time never used as features (user chose "text only") | Matches the task (sentiment from review text); Summary is a shortcut not always available; other columns leak or let the model memorize users | 363,225 | 363,225 |
| 12 | 4 | Split = stratified, grouped by UserId (StratifiedGroupKFold, 10 folds, seed 42: fold 0 test, fold 1 val, 2-9 train) (user chose option 2) | A random split put ~42% of val/test reviews from users also in train; grouping estimates performance on new customers | 363,225 | train 290,579 / val 36,323 / test 36,323 |
| 13 | 4 | Test set locked until Step 12 (only structural checks: sizes, ids, users, class %) | Tuning on test would make the final score optimistic | 36,323 (test) | 36,323 (test) |
| 14 | 5 | EDA done on train only; no data changed. Stop words removed only for the frequency plots, never for modeling | Avoid test leakage into choices; frequency plots unreadable with stop words | 290,579 (train) | 290,579 (train) |
| 15 | 6 | TF-IDF: word 1-2 grams, min_df=5, max_features=200,000, token pattern keeps apostrophes/digits, lowercase, float32; fitted on train only inside a Pipeline | Bigrams capture negation; min_df removes typos; cap fits 8 GB RAM; train-only fit avoids leakage | 290,579 (train) | 290,579 (train) |
| 16 | 7 | Classical tuning: grouped (UserId) stratified 3-fold CV on train, select on mean PR-AUC. Chosen TF-IDF: 1-2 grams, min_df=2, no cap (~695k terms). Best params: logreg C=8, logreg_balanced C=32, LinearSVC C=1, ComplementNB alpha=0.1. Character n-grams skipped (optional; time/memory) | Bigrams +0.06 PR-AUC; other TF-IDF settings within ~1 std | 290,579 (train) | 290,579 (train) |
| 17 | 8 | Classical model for interpretation/final: TF-IDF(1-2, min_df=2, no cap) + logreg C=8 (best CV and validation PR-AUC). Threshold = max F1 on validation (0.3013; value stored by code in metrics.json) | Default 0.5 under-flags the minority class; threshold chosen on validation, never on test | 36,323 (val) | 36,323 (val) |
| 18 | 9 | DL pipeline: tokenizer (words incl. apostrophes, numbers, ! ?), vocab from train only (min_freq=5 -> 32,752 ids incl. <pad>/<unk>), max_len=212 (95th pct of train lengths, head truncation), batch 128, train-only seeded shuffle. Full train set kept (MPS available, data pass 2 s/epoch) | Train-only learned settings avoid leakage; 95th pct keeps 95% of reviews whole | 290,579 (train) | 290,579 (train; 14,383 truncated) |
