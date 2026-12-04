# 08 — Classical model: threshold, interpretation, errors (validation only)

## What we did (plain language)
We took the chosen classical model (TF-IDF 1-2 grams with `min_df=2` + logistic regression C=8), trained it on train, and on **validation** only: (1) chose the probability cutoff (**threshold**) that decides "negative", (2) listed the words and phrases with the strongest weights, and (3) read and grouped 15 misclassified reviews.

## Why
- **The threshold is a business choice.** The model gives a probability, and the threshold turns it into yes/no. *Tiny example:* at 0.5 we catch 77.9% of complaints. At 0.30 we catch 87.3%, but about 1 in 5 flags is a happy customer.
- **Interpretation:** if the top features were junk (HTML, IDs, names), the model would be learning shortcuts.
- **Reading errors** explains *why* the model fails, which tells us what could help.
- **Validation only:** the test set stays untouched until Step 12.

## How
| File / function | What it does |
|---|---|
| `src/reviews/evaluate.py` → `pr_table()` | Precision, recall, F1 at every threshold (from `precision_recall_curve`) |
| `threshold_max_f1()`, `threshold_for_recall()` | Threshold with the best F1, or the highest threshold reaching a target recall |
| `confusion()` | Labeled 2×2 confusion matrix |
| `src/reviews/plots.py` → `pr_curve_with_thresholds()` | PR curve with marked thresholds, plus precision/recall/F1 vs threshold |
| `top_coefficients()` | Top 20 weights toward negative and toward positive |
| `src/reviews/config.py` | `CLASSICAL_FINAL_MODEL = "logreg"`, `CLASSICAL_THRESHOLD_RULE = "max_f1_validation"` |
| `notebooks/08_threshold_interpret.ipynb` | All of the above, plus the error sample and its grouping |

## Results (real output)
- Vocabulary on full train (`min_df=2`, no cap): **918,981** terms.
- **Threshold comparison (validation, 36,323 reviews, 5,693 negative):**

| threshold rule | threshold | precision | recall | F1 | flagged |
|---|---|---|---|---|---|
| default 0.5 | 0.5000 | 0.8928 | 0.7794 | 0.8322 | 4,970 |
| **max F1 (chosen)** | **0.3013** | **0.8213** | **0.8725** | **0.8461** | 6,048 |
| recall ≥ 0.90 | 0.2326 | 0.7788 | 0.9001 | 0.8351 | 6,579 |

PR-AUC 0.9193 (it doesn't depend on the threshold). Saved in `reports/metrics.json` → `step8_threshold_validation`.

- **Confusion matrix at 0.5:** 4,437 caught, 1,256 missed (FN), 533 false alarms (FP), 30,097 positives correctly left alone.
- **Confusion matrix at 0.3013:** 4,967 caught, 726 missed (FN), 1,081 false alarms (FP), 29,549 positives correctly left alone.
- **Top terms toward negative:** "2 stars" (18.99), "not worth" (17.48), "disappointing", "not recommend", "two stars", "terrible", "disappointed", "worst", "awful", "not"… 9 of the top 20 are bigrams.
- **Top terms toward positive:** "great" (−24.70), "delicious" (−21.44), "excellent", "perfect", "not too", "good", "love this", "wonderful", "4 stars"… plus "be disappointed", "not disappointed", "not bad". 9 of 20 are bigrams.
- "good" has weight −14.76 (positive) and "not good" +11.05 (negative). The bigram reverses the word.
- **15 errors read by hand** (8 missed negatives, 7 false alarms). The groups are human judgment (by Claude), not a statistic:

| group | missed negatives | false alarms | total |
|---|---|---|---|
| mixed review (praise + complaint) | 4 | 2 | 6 |
| mild / factual complaint (no negative words) | 3 | 0 | 3 |
| label noise (text disagrees with stars) | 0 | 3 | 3 |
| negative words about something else | 0 | 2 | 2 |
| price / shipping, not food | 1 | 0 | 1 |

Figures: `figures/08_1_pr_curve_validation.png`, `figures/08_2_top_coefficients.png`.

## What the results mean
- **Lowering the threshold from 0.5 to 0.30 raises F1** (0.832 → 0.846). It catches 530 more complaints (missed: 1,256 → 726) at the cost of 548 more false alarms (533 → 1,081), from the two confusion matrices printed in the notebook. Because the threshold was chosen on validation, validation F1 at that threshold is slightly optimistic. Step 12 gives the honest test number.
- **The model learned sentiment language, including negation:** "not worth", "not recommend" and "not good" push negative, while "not bad", "not disappointed" and "not too" push positive. That's only possible with bigrams.
- **The star-mention shortcut is real:** "2 stars", "two stars" and "4 stars" are among the strongest terms (3.19% of texts mention a rating, Step 3b). It's legitimate input, but part of the score comes from reviewers stating their rating.
- **Errors are mostly about the label, not a bug:** mixed reviews and texts that contradict their stars can't be fixed by a better bag of words. Context ("my dog died… this product works :-)") is where models that read word order may help (Step 11).

## Interview line
"I picked the threshold on validation by maximizing negative-class F1. Moving it from 0.5 to 0.30 caught 87% instead of 78% of complaints for a small precision cost. The top weights were sentiment phrases with negation, like 'not worth' vs 'not bad', and most errors I read were mixed reviews or text that disagrees with its star rating."

## Check yourself
1. Why did lowering the threshold increase recall but decrease precision?
2. Why can "not bad" push toward positive even though "bad" alone pushes toward negative?
3. Why is "2 stars" being the top negative feature not leakage, but still worth mentioning?
