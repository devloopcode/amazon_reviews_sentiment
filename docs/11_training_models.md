# 11 — Training loop and a stronger model

## What we did (plain language)
We wrote a full training loop with per-epoch validation, logging, **early stopping** and a **best-model checkpoint**, and trained two neural nets on all 290,579 training reviews: **Model 1** (embedding + mean pooling, no dropout) and **Model 2** (1D-CNN with dropout). Then we compared them with the majority baseline and the classical model on the **same validation set**, and fixed each model's threshold on validation.

## Why
- **Validate every epoch:** training loss always goes down, so only validation tells us when the model stops improving. *Tiny example:* the CNN's training loss fell from 0.389 to 0.139, but its validation loss rose from 0.353 (epoch 3) to 0.503 (epoch 7).
- **Early stopping + checkpoint:** keep the best validation epoch and stop when it doesn't improve for 2 epochs.
- **Dropout:** randomly zeroes 50% of features during training (`model.train()`) and does nothing in `model.eval()` (demo in the notebook).
- **Same validation set, thresholds fixed now:** a fair comparison, and the test set is still untouched.

## How
| File / function | What it does |
|---|---|
| `src/reviews/dl_train.py` → `fit()` | Per epoch: `model.train()` loop (`zero_grad` → forward → loss → `backward` → `step`, stops on NaN), then `predict()` on a fixed train subset and on validation. Logs to `reports/training_logs/<run>.csv`, checkpoints the best validation PR-AUC to `models/<run>_best.pt`, early stopping (patience 2), reloads the best weights |
| `predict()` | `model.eval()` + `torch.no_grad()`: loss, probabilities, labels |
| `src/reviews/dl_models.py` → `CNNClassifier` | Embedding(100) → Conv1d with 100 filters each of width 3/4/5 → ReLU → max over time with padding masked → dropout 0.5 → Linear(300, 1) |
| `src/reviews/plots.py` → `training_curves()` | Train-subset vs validation loss and F1 per epoch, F1 on a 0-1 axis, best epoch marked |
| `src/reviews/config.py` | `DL_LR=1e-3`, `DL_MAX_EPOCHS`, `DL_PATIENCE=2`, `DL_SELECT_METRIC="pr_auc"`, CNN settings |
| `notebooks/11_training_models.ipynb` | Dropout demo, both trainings, curves, the comparison table |

**Monitoring trick:** "train" numbers come from a fixed random **train subset** (36,323 reviews, the size of validation) evaluated in eval mode, so train and validation are measured the same way. Both use the same `pos_weight` loss (5.380, from train counts).

**Why a CNN and not a BiLSTM:** timed on this Mac's GPU (MPS) at batch 128 × 212 tokens, a BiLSTM took 1.9033 s per batch (about 4,322 s, or 72 min, per epoch) and the CNN 0.0295 s per batch (about 67 s per epoch). In real training with dynamic padding, CNN epochs took 89-97 s including evaluation.

## Results (real output)
**Model 1: embedding + mean pooling** (3,275,301 parameters, about 15-16 s per epoch)

| epoch | train loss | val loss | train F1 | val F1 | val PR-AUC |
|---|---|---|---|---|---|
| 1 | 0.4517 | 0.4625 | 0.7217 | 0.7159 | 0.8208 |
| 3 | 0.3744 | **0.4230** | 0.7520 | 0.7295 | 0.8498 |
| **5 (best)** | 0.3435 | 0.4314 | 0.7850 | 0.7465 | **0.8508** |
| 7 (stopped) | 0.3269 | 0.4476 | 0.7927 | 0.7467 | 0.8485 |

**Model 2: 1D-CNN + dropout** (3,395,801 parameters, about 89-97 s per epoch)

| epoch | train loss | val loss | train F1 | val F1 | val PR-AUC |
|---|---|---|---|---|---|
| 1 | 0.3892 | 0.4227 | 0.7782 | 0.7627 | 0.8588 |
| 3 | 0.2554 | **0.3529** | 0.8168 | 0.7770 | 0.8903 |
| **5 (best)** | 0.1784 | 0.3892 | 0.8830 | 0.8017 | **0.8941** |
| 7 (stopped) | 0.1389 | 0.5032 | 0.9256 | 0.8140 | 0.8891 |

Full logs: `reports/training_logs/nn1_meanpool.csv`, `nn2_cnn.csv`. Figures: `figures/11_1_curves_nn1_meanpool.png`, `11_2_curves_nn2_cnn.png`.

**Validation comparison** (thresholds chosen on validation by max F1; saved in `reports/metrics.json` → `step11_validation`)

| model | PR-AUC | F1 @ default | threshold | F1 @ tuned | precision | recall |
|---|---|---|---|---|---|---|
| majority (baseline) | 0.1567 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 |
| **classical: TF-IDF + logreg** | **0.9193** | 0.8322 | 0.3013 | **0.8461** | 0.8213 | 0.8725 |
| NN1: embedding + mean pool | 0.8508 | 0.7465 | 0.7344 | 0.7810 | 0.7670 | 0.7955 |
| NN2: 1D-CNN + dropout | 0.8941 | 0.8017 | 0.7343 | 0.8218 | 0.8259 | 0.8177 |

Figure: `figures/11_3_validation_comparison.png`.

## What the results mean
- **The classical model wins.** TF-IDF + logistic regression beats both neural nets on PR-AUC (0.919 vs 0.894) and tuned F1 (0.846 vs 0.822). It's also faster to train and easier to explain. With about 290k short reviews and only small nets trained from scratch, word and phrase counts are very hard to beat.
- **Word order helps the neural nets:** the CNN (local word order) beats mean pooling (no order) by 0.043 PR-AUC. Mean pooling's 0.851 is close to unigram TF-IDF's CV score (0.853, Step 7), which makes sense, since both ignore word order.
- **Overfitting is visible:** both nets reached their lowest validation loss at epoch 3, but validation PR-AUC kept improving until epoch 5. Loss also punishes over-confidence, while PR-AUC only cares about ranking. The CNN overfits faster than Model 1 **despite** dropout (train F1 0.883 vs val 0.802 at its best epoch), because it has more ways to fit the training data.
- **Thresholds around 0.73 for the nets:** `pos_weight=5.38` makes the nets output higher "negative" probabilities overall, so their best F1 cutoff sits above 0.5. The classical model had no class weight, so its best cutoff is below 0.5 (0.30). Both choices were made on validation.
- **Final models for Step 12:** the classical TF-IDF + logreg (threshold 0.3013) and NN2, the 1D-CNN (best epoch 5, threshold 0.7343).
- **Caveat:** training on the MPS GPU isn't fully deterministic, so re-running can change the last digits even with fixed seeds.

## Optional: transformer (skipped by the user)
DistilBERT-style transfer learning was offered and **skipped (user's choice: a)**. It would need the `transformers` library, a pretrained model download and a training subset on this 8 GB Mac, and we already have a strong, explainable final model and a fair comparison. Possible future work (README).

## Interview line
"I trained a mean-pooling net and a 1D-CNN with early stopping on validation PR-AUC. The CNN reached 0.894 validation PR-AUC, beating mean pooling (0.851) thanks to local word order, but my TF-IDF logistic regression still won at 0.919. On ~290k short reviews, a well-tuned linear model on n-grams is a very strong baseline, and the simpler model is my main model."

## Check yourself
1. Why can training loss keep falling while the model is getting worse?
2. Why did validation loss bottom out at epoch 3 but PR-AUC keep improving until epoch 5?
3. Why would you pick the logistic regression over the CNN here, even if their scores were equal?
