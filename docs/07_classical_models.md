# 07 — Baselines and classical models

## What we did (plain language)
We built two baselines ("always positive" and a 22-word negative-word rule), then trained TF-IDF + linear models: logistic regression with and without class weights, a linear SVM and Complement Naive Bayes. We tuned their settings with **grouped 3-fold cross-validation on the training set**, refit the best version of each on all of train, and compared everything on the **validation** set. All scores are written to `reports/metrics.json` by code.

## Why
- **Baselines first:** a model is only impressive relative to something simple. *Tiny example:* "always positive" is 84.33% accurate on validation but catches 0 negative reviews.
- **The right metrics:** precision = of the reviews we flag, how many are really negative. Recall = of the real negatives, how many we catch. F1 combines both. PR-AUC scores the ranking over all thresholds (random ≈ 0.157 here).
- **CV on train for tuning:** picking settings by validation score many times slowly overfits validation. CV gives a mean ± std per setting, and validation stays a clean check.
- **Grouped by user in CV too:** the same reason as the split. A user's reviews never sit on both sides of a fold.

## How
| File / function | What it does |
|---|---|
| `src/reviews/evaluate.py` → `binary_metrics()` | Precision, recall, F1 (label 1), PR-AUC (`average_precision_score`), accuracy, number flagged |
| `save_metrics()` | Writes a section into `reports/metrics.json` |
| `src/reviews/train_classical.py` → `NegativeWordRule` | Baseline: negative if ≥ 1 of 22 hand-picked words/phrases (chosen from general knowledge, not from validation) |
| `make_classifier()` | majority, logreg, logreg_balanced, linear_svc_balanced, complement_nb (all seeded) |
| `cv_grid()` | `StratifiedGroupKFold(3, groups=UserId)` on train. In each fold, TF-IDF is fitted on the fold's train part only, then every model or setting is scored on the held-out part |
| `summarize_cv()` | Mean and std per setting, sorted by PR-AUC |
| `src/reviews/plots.py` → `model_comparison()` | F1 and PR-AUC bars, baselines in gray on the same axes, random-model line |
| `src/reviews/config.py` | `CV_FOLDS=3`, `CV_SELECT_METRIC="pr_auc"`, `CLASSICAL_TFIDF_PARAMS`, `CLASSICAL_BEST_PARAMS` |
| `notebooks/07_classical_models.ipynb` | All of the above, run end to end |

## Results (real output)
**Toy metric example:** 3 negatives, 3 flagged, 2 correct → precision 0.667, recall 0.667, F1 0.667. "Always positive" → accuracy 0.70, recall 0.

**CV stage 1:** logistic regression (balanced), 5 TF-IDF settings × C ∈ {0.5, 2, 8}, mean PR-AUC over 3 folds:

| TF-IDF setting | terms (approx.) | best C | PR-AUC (mean ± std) | F1 (mean) |
|---|---|---|---|---|
| **1-2-gram, min_df=2, no cap** | 695,330 | 8 | **0.9133 ± 0.0016** | 0.8338 |
| 1-2-gram, min_df=5, no cap | 281,294 | 8 | 0.9130 ± 0.0016 | 0.8324 |
| 1-2-gram, min_df=5, 200k cap | 200,000 | 8 | 0.9126 ± 0.0015 | 0.8312 |
| 1-2-gram, min_df=10, no cap | 154,950 | 8 | 0.9120 ± 0.0015 | 0.8303 |
| 1-gram, min_df=5 | 25,959 | 2 | 0.8533 ± 0.0019 | 0.7448 |

**CV stage 2:** model families at "1-2-gram, min_df=2, no cap" (best setting per family):

| model | best setting | PR-AUC (mean ± std) | F1 (mean) |
|---|---|---|---|
| logreg | C=8 | 0.9138 ± 0.0014 | 0.8236 |
| logreg_balanced | C=32 | 0.9133 ± 0.0015 | 0.8364 |
| linear_svc_balanced | C=1 | 0.9126 ± 0.0017 | 0.8362 |
| complement_nb | alpha=0.1 | 0.8560 ± 0.0033 | 0.7880 |

**Validation** (36,323 reviews, 15.67% negative; default threshold = 0.5 probability, or 0 for the SVM's decision value):

| model | precision | recall | F1 | PR-AUC | accuracy | flagged |
|---|---|---|---|---|---|---|
| logreg (C=8) | 0.8928 | 0.7794 | 0.8322 | **0.9193** | 0.9507 | 4,970 |
| logreg_balanced (C=32) | 0.8227 | 0.8591 | **0.8405** | 0.9170 | 0.9489 | 5,945 |
| linear_svc_balanced (C=1) | 0.8159 | 0.8625 | 0.8385 | 0.9162 | 0.9479 | 6,018 |
| complement_nb (alpha=0.1) | 0.7414 | 0.8438 | 0.7893 | 0.8582 | 0.9294 | 6,480 |
| negative-word rule (baseline) | 0.4924 | 0.4530 | 0.4719 | 0.3511 | 0.8411 | 5,238 |
| majority (baseline) | 0.0000 | 0.0000 | 0.0000 | 0.1567 | 0.8433 | 0 |

Figure: `figures/07_model_comparison.png`.

## What the results mean
- **Every TF-IDF model is far above both baselines.** The best PR-AUC is 0.919 vs 0.157 (random) and 0.351 (word rule). Accuracy barely separates them (0.84 vs 0.95), which is exactly why we don't use it.
- **Bigrams matter a lot:** unigrams only give a CV PR-AUC of 0.853 vs 0.913 with 1-2 grams. That's the biggest gain in the whole grid.
- **min_df and the cap barely matter:** all 1-2-gram settings are within 0.0013 PR-AUC, about one standard deviation. min_df=2 wins but uses 3.5× more features than the 200k cap.
- **Logistic regression and the linear SVM are tied** (differences ≤ 0.003 PR-AUC). ComplementNB is clearly weaker.
- **class_weight changes the trade-off, not the ranking:** balanced logreg flags more reviews (5,945 vs 4,970), so recall goes up (0.859 vs 0.779) and precision goes down (0.823 vs 0.893), while PR-AUC is almost unchanged (0.917 vs 0.919). In other words, it mostly moves the decision threshold. Step 8 chooses the threshold explicitly on validation.
- **Honest caveats:** the best C for balanced logreg (32) is at the edge of the grid we tried, so a larger C might be marginally better, but the gain from 8 to 32 was 0.0000 in PR-AUC. CV used 3 folds (to save time on this laptop), so std estimates are rough.
- **No sign of leakage:** F1 of about 0.84 is high but believable for star-based labels. Nothing is near 1.0.

## Interview line
"Against a majority baseline (PR-AUC 0.157) and a keyword rule (0.351), TF-IDF 1-2 grams with logistic regression reached a validation PR-AUC of 0.919 and F1 of 0.83-0.84. I tuned with grouped 3-fold CV on train; bigrams were the biggest gain, and class weights mainly shifted the precision/recall trade-off rather than improving the ranking."

## Check yourself
1. Why is the majority baseline's accuracy (0.84) high while its F1 is 0?
2. Balanced and unbalanced logistic regression have almost the same PR-AUC but different precision and recall. Why?
3. Why did we tune with cross-validation on train instead of picking the best validation score?
