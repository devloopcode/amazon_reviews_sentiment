# Amazon Fine Food Reviews — Negative Review Detection

Binary sentiment classification: given only the **text** of a food review, flag it as **negative** (1-2 stars) or **positive** (4-5 stars). I built and compared a classical model (TF-IDF + logistic regression) and neural networks (PyTorch), with a leakage-safe pipeline and a single, final test evaluation.

**Result:** on 36,323 reviews from users never seen in training, the final model catches **87.5%** of negative reviews, and **82.1%** of its flags are correct (F1 **0.847**, PR-AUC **0.924** for the negative class).

## Problem
Online shops get far more reviews than people can read. A model that flags unhappy reviews helps a support team find complaints quickly. Negative reviews are the minority (about 16%), so accuracy is misleading: a model that always says "positive" is 84% accurate and useless. I report **precision, recall, F1 and PR-AUC for the negative class**.

## Data
- **Source:** [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Stanford SNAP, via Kaggle). **License: CC0: Public Domain.** Citation: J. McAuley and J. Leskovec, *From amateurs to connoisseurs: modeling the evolution of user expertise through online reviews*, WWW 2013.
- 568,454 reviews from 1999-10-08 to 2012-10-26.
- **Duplicates:** the same review text is often posted for several product variants. Removing exact and near-duplicates dropped 175,534 rows (392,920 left). Without this step, copies of the same review could land in both train and test.
- **Labels:** 1-2 stars → negative (1), 4-5 stars → positive (0). 3-star reviews are ambiguous and were removed (29,695 rows). **363,225 labeled reviews**, 15.67% negative.
- **Input:** review text only (HTML tags and entities cleaned). The star score and helpfulness votes are never used as input.
- **Split:** grouped by user (no user appears in two splits), stratified by label: train 290,579 / validation 36,323 / test 36,323. Checked for 0 shared users, Ids and texts across splits.

## Approach
1. **Clean → deduplicate → label → split** (notebooks 01-04), then **EDA** (05).
2. **Classical:** TF-IDF on word 1-2-grams (fitted on train only) + linear models. Settings were chosen by **3-fold cross-validation grouped by user** on train, using PR-AUC (06-07).
3. **Threshold:** chosen to maximize F1 on **validation** (0.3013). Interpretation from model coefficients and a review of errors (08).
4. **Neural nets (PyTorch):** a vocabulary and max length (212 tokens) learned from train, class-weighted loss, sanity checks (initial loss ≈ ln 2, overfitting 16 examples), then an embedding + mean-pooling net and a **1D-CNN with dropout**, with early stopping on validation PR-AUC (09-11). A BiLSTM was timed and rejected: about 41 min per epoch on my laptop's GPU (MPS), vs about 87 s for the CNN (28× slower).
5. **Test set used once** with frozen models and thresholds (12). Then error analysis, model saving and a demo app (13).

## Results

**Test set** (36,323 reviews from unseen users, 15.68% negative; thresholds chosen on validation)

| model | precision | recall | F1 | PR-AUC |
|---|---|---|---|---|
| majority baseline ("always positive") | 0.000 | 0.000 | 0.000 | 0.157 |
| **TF-IDF + logistic regression** (threshold 0.30) | **0.821** | **0.875** | **0.847** | **0.924** |
| 1D-CNN + dropout (threshold 0.73) | 0.820 | 0.828 | 0.824 | 0.898 |

**Validation** (used for all choices)

| model | F1 (default threshold) | F1 (tuned threshold) | PR-AUC |
|---|---|---|---|
| majority baseline | 0.000 | n/a | 0.157 |
| negative-word rule baseline | 0.472 | n/a | 0.351 |
| TF-IDF + logistic regression | 0.832 | 0.846 | 0.919 |
| embedding + mean pooling | 0.747 | 0.781 | 0.851 |
| 1D-CNN + dropout | 0.802 | 0.822 | 0.894 |

**Train / validation / test** (PR-AUC): TF-IDF + logreg 0.997 / 0.919 / 0.924, 1D-CNN 0.961 / 0.894 / 0.898. The models fit the training data closely, but validation and test agree within 0.005, so the validation-based choices generalize to new reviewers.

**Test confusion counts (final model):** 4,983 negative reviews caught, 711 missed, 1,086 positive reviews wrongly flagged (3.5% of positives), 29,543 positives correctly passed.

The **classical model beats the neural nets** here. With about 290k short reviews and small networks trained from scratch, word and phrase features with a linear model are strong, fast and explainable, so it is my final model.

| | |
|---|---|
| ![Test confusion matrices](figures/12_1_confusion_matrices_test.png) | ![Test PR curves](figures/12_2_pr_curves_test.png) |
| ![Top coefficients](figures/08_2_top_coefficients.png) | ![CNN training curves](figures/11_2_curves_nn2_cnn.png) |

## What the model gets wrong (15 test errors read by hand)
| cause | count |
|---|---|
| Stars reflect price, shipping or the seller, not the food | 5 |
| Mixed review (praise and complaint together) | 4 |
| Mild or factual complaint with no negative words | 2 |
| Not a real review (a question to the seller, off-topic) | 2 |
| Sarcasm or rhetorical question | 1 |
| Negative words used positively ("NOT very sweet") | 1 |

This is a small hand-labeled sample, not a statistic. Of all 1,797 test errors of the final model, the CNN gets 1,090 (60.7%) wrong as well.

## Limitations
- **The label is the star rating, not true sentiment.** Some reviews are about delivery or price, and some ratings don't match the text.
- **3-star reviews were removed**, so the model has never seen neutral reviews, and its scores on them are not meaningful.
- **Shortcut words:** phrases like "2 stars" inside the text are among the strongest negative terms. They are legitimate input, but they would not exist in other kinds of text.
- **Domain and time:** English Amazon food reviews from 1999-2012 only. Performance on other products, platforms or languages is unknown.
- The models fit training data closely (train PR-AUC 0.997). Stronger regularization or more data might help a little.
- Neural-net training on the Apple MPS GPU isn't fully deterministic, so re-training can change the last digits.
- A pretrained transformer (e.g. DistilBERT) was not tried because of hardware limits (8 GB RAM). It's the most likely next improvement.

## How to run
```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```
1. Download `Reviews.csv` from the Kaggle page above into `data/raw/` (not included in the repo).
2. Run the notebooks in order, `notebooks/01_*.ipynb` to `notebooks/13_*.ipynb`. For example:
   `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_load_inspect.ipynb`
   Notebook 13 saves the models to `models/` (the large model files are not in the repo).
3. Tests: `.venv/bin/pytest`
4. Demo app: `.venv/bin/streamlit run app/streamlit_app.py`. Paste a review to see both models' predictions, P(negative), and the words that pushed the TF-IDF model.

## Project layout
```
src/reviews/   data loading, cleaning, dedup, split, features, models, training, evaluation, plots, predict
notebooks/     one notebook per step (01-13)
docs/          step-by-step explanations, glossary, interview Q&A
reports/       metrics.json (all scores, written by code), decision_log.md, training_logs/
figures/       all plots
models/        metadata.json, CNN vocab and config (weights created by notebook 13)
app/           Streamlit demo
tests/         pytest tests (dedup, split, DL data, app)
```
All numbers in this README come from `reports/metrics.json` and `models/metadata.json`.
