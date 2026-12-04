# 10 — Small neural net and sanity checks

## What we did (plain language)
We built **Model 1**: an embedding layer, the average of the word vectors (ignoring padding) and one linear layer that outputs **one raw logit** per review. Before any real training we ran four sanity checks: shapes and devices, the starting loss, **overfitting 16 reviews**, and a speed test on real data.

## Why
- **Loss/output pairing:** 1 logit + `BCEWithLogitsLoss` (the sigmoid is inside the loss). *Tiny example:* a correct, confident logit of 10 costs 0.000045, but with an extra sigmoid it costs 0.313 and can never reach 0. That's the double-sigmoid bug.
- **Sanity checks catch bugs cheaply.** A wrong starting loss means wrong labels, loss or initialization. Failing to memorize 16 examples means the training plumbing is broken. Both are far cheaper to find now than after an hour of training.

## How
| File / function | What it does |
|---|---|
| `src/reviews/dl_models.py` → `MeanPoolClassifier` | `Embedding(vocab, 100, padding_idx=0)` → masked mean over real tokens → `Linear(100, 1)` → logits `[B]` |
| `count_parameters()` | Number of trainable weights |
| `src/reviews/dl_train.py` → `train_step()` | `model.train()`, `zero_grad` → forward → loss → `backward` → `step` |
| `batch_loss()` | Loss without training (`eval` + `no_grad`) |
| `expected_initial_loss()` | ln 2, the pos_weight-adjusted ln 2, and the "only learned the class balance" entropy |
| `src/reviews/dl_data.py` → `prepare_datasets()` | Loads `vocab.json`, recomputes `max_len` from train, builds the datasets |
| `src/reviews/plots.py` → `loss_curve()` | Loss per step (log y-axis) |
| `notebooks/10_small_nn.ipynb` | The demo and the 4 checks |

## Results (real output)
- **Loss demo:** BCEWithLogits(10, 1) = 0.000045 = BCE(sigmoid(10), 1). With a double sigmoid: 0.313274.
- **Model 1:** `Embedding(32752, 100)` + `Linear(100, 1)` = **3,275,301** trainable parameters. Vocabulary 32,752, max_len 212, device `mps`.
- **Batch/devices:** `input_ids` (128, 212) int64 on mps:0. `labels` (128,) float32 on mps:0. `logits` (128,) float32 on mps:0, the same shape as the labels. Model weights on mps:0. Untrained logits are near 0 (e.g. 0.053, −0.052, −0.084).
- **Starting loss** (train share negative 0.1567, **pos_weight = 5.380** from train counts):

| | expected | measured (20 batches) |
|---|---|---|
| no pos_weight | 0.6931 (ln 2) | 0.6866 |
| with pos_weight | 1.1690 | 1.1709 |
| only the class balance learned (reference) | 0.4342 | n/a |

- **Overfit 16 reviews** (8 negative, 8 positive, Adam lr 0.01): loss 0.714 (step 1) → 0.450 (10) → 0.00224 (50) → 0.00020 (300). **16/16 correct → PASSED.** Figure: `figures/10_overfit_tiny_batch.png`.
- **Speed on real data:** **0.0071 s per batch → about 16 s per epoch** (2,271 batches) on MPS. The weighted loss fell from 1.1642 (batches 1-20) to 1.0126 (batches 181-200) in the first 200 steps.
- Saved to `reports/metrics.json` → `step10_sanity`.

## What the results mean
- The starting losses match the theory within about 0.007, so labels, loss and output are wired correctly. **Why imbalance doesn't change the 0.693:** with logits near 0, *every* review gets probability 0.5 and costs ln 2, whatever its class. Imbalance only matters once the model starts learning: just learning "84% are positive" brings the loss to about 0.434. With pos_weight, negatives count 5.38×, which raises the starting value to about 1.17.
- The model memorized 16 reviews perfectly, so gradients flow and weights update. The plumbing works.
- At about 16 s per epoch, **full-data training is easily feasible** for Model 1. No subset is needed.
- Memorizing 16 reviews says nothing about real quality. That's measured on validation in Step 11.

## Interview line
"Before full training I ran sanity checks: the initial loss matched ln(2), and 1.17 with pos_weight; the model overfit 16 examples to a loss of 0.0002; and shapes and devices matched. I used one raw logit with BCEWithLogitsLoss, which avoids the double-sigmoid bug."

## Check yourself
1. Why must the model **not** apply a sigmoid when using `BCEWithLogitsLoss`?
2. Why is the starting loss about 0.693 even though the classes are imbalanced?
3. What would it mean if the model could **not** overfit 16 reviews?
