# 12 — Final evaluation on the test set (once)

## What we did (plain language)
We froze both final models (the classical TF-IDF + logistic regression and the 1D-CNN) and their **validation-chosen thresholds**, then opened the **test set for the first and only time**. We scored both models, compared them with the majority baseline, compared train / validation / test for each, and drew test confusion matrices and precision-recall curves. All scores are written to `reports/metrics.json` by code.

## Why
- **The test set is the honest estimate.** It contains reviews from **users never seen** in training or validation (grouped split), and nothing was tuned on it. *Tiny example:* if we had tried 3 thresholds on test and kept the best, we'd have reported the luckiest of 3 numbers.
- **Train vs validation vs test** separates two problems: memorizing training data (big train → validation drop) and overfitting our choices to validation (big validation → test drop).

## How
| File / function | What it does |
|---|---|
| `notebooks/12_test_evaluation.ipynb` | Rebuilds both models (the classical refit is deterministic, the CNN is loaded from `models/nn2_cnn_best.pt`), reads the thresholds from `metrics.json`, checks that validation PR-AUC is reproduced, then scores test once |
| `config.TEST_PREDICTIONS_FILE` | `data/processed/test_predictions.parquet`: test predictions saved on the first run. **Re-runs load this file instead of re-scoring the test set** |
| `src/reviews/plots.py` → `confusion_matrices()`, `pr_curves_compare()` | Test confusion matrices (color by % of the true class) and PR curves with the chosen points |
| `reports/metrics.json` → `step12_test`, `step12_train_val_test` | All test and train/val/test numbers |

## Results (real output)
- Thresholds read from `metrics.json`: classical **0.3013**, CNN **0.7343**. Rebuilt models reproduce validation PR-AUC exactly (0.9193 and 0.8941).
- Test set: **36,323 reviews, 5,694 negative (15.68%)**. Opened once, predictions saved.

**Test scores**

| model | threshold | precision | recall | F1 | PR-AUC | accuracy | flagged |
|---|---|---|---|---|---|---|---|
| majority (baseline) | n/a | 0.0000 | 0.0000 | 0.0000 | 0.1568 | 0.8432 | 0 |
| **TF-IDF + logreg** | 0.3013 | **0.8211** | **0.8751** | **0.8472** | **0.9236** | 0.9505 | 6,069 |
| 1D-CNN + dropout | 0.7343 | 0.8204 | 0.8281 | 0.8242 | 0.8984 | 0.9446 | 5,747 |

**Train / validation / test** (same threshold per model)

| model | F1 train | F1 val | F1 test | PR-AUC train | PR-AUC val | PR-AUC test |
|---|---|---|---|---|---|---|
| TF-IDF + logreg | 0.9687 | 0.8461 | 0.8472 | 0.9970 | 0.9193 | 0.9236 |
| 1D-CNN + dropout | 0.9075 | 0.8218 | 0.8242 | 0.9612 | 0.8941 | 0.8984 |
| majority (baseline) | 0.0000 | 0.0000 | 0.0000 | 0.1567 | 0.1567 | 0.1568 |

**Test confusion matrices**
- TF-IDF + logreg: **4,983 caught (87.5%)**, 711 missed (12.5%), 1,086 false alarms (3.5% of positive reviews), 29,543 correct positives.
- 1D-CNN: 4,715 caught (82.8%), 979 missed (17.2%), 1,032 false alarms (3.4%), 29,597 correct positives.

**PR curves:** at 19 recall levels from 0.05 to 0.95, the TF-IDF model has higher precision than the CNN at **18 of 19**.

Figures: `figures/12_1_confusion_matrices_test.png`, `figures/12_2_pr_curves_test.png`.

## What the results mean
- **Final result:** on reviews from unseen users, the TF-IDF + logistic regression model catches **87.5% of negative reviews**, and **82.1% of its flags are correct** (F1 0.847, PR-AUC 0.924), vs 0 caught by the majority baseline.
- **Validation and test agree closely** (F1 0.846 vs 0.847, PR-AUC 0.919 vs 0.924). Test is slightly *higher*, by +0.004 PR-AUC. That's too small to suggest leakage (we checked for duplicates and user overlap across splits in Steps 3-4), so our validation-based choices carried over to new reviewers.
- **There is a train → validation gap:** the classical model's train PR-AUC is 0.997 vs 0.919 on validation. With C=8 and 918,981 TF-IDF terms (counted from the saved model in Step 13) it fits training reviews almost perfectly. It still generalizes well, since validation and test are stable, but the gap means more data or stronger regularization might help a little.
- **The CNN is consistently second** on every split. The classical model remains the main model: better, faster and explainable.
- **The test set has now been used. It must not be used to change anything.** Any further change would need a new, untouched test set.

## Interview line
"On a held-out test set of 36k reviews from users never seen in training, my TF-IDF + logistic regression model reached F1 0.847 and PR-AUC 0.924 for negative reviews, catching 87.5% of them with 82% precision, using a threshold chosen on validation. Validation and test scores matched within 0.005, and the test set was used exactly once."

## Check yourself
1. Why must the threshold be chosen on validation and not on test?
2. Test PR-AUC (0.924) is slightly higher than validation (0.919). Is that a problem? What would you check if it were much higher?
3. What does the gap between train PR-AUC (0.997) and validation PR-AUC (0.919) tell you?
