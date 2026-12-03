# 00 — Project overview

## The problem
Read a food review and predict whether it is **negative** or **positive**, using **only the text**.
A business cares most about catching unhappy customers, so the **negative class is our "positive" class for metrics (label 1)**.

## The dataset
- **Amazon Fine Food Reviews** from the Stanford Network Analysis Project (SNAP), hosted on Kaggle:
  https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
- File used: `Reviews.csv` (stored in `data/raw/`, never modified).
- Described as about 568k reviews from about 1999 to 2012. **We verify the row count, columns and dates in Step 1. Nothing here counts as checked yet.**
- **License: CC0: Public Domain.** We read this from Kaggle's dataset API (`licenseName` field). The dataset page asks you to cite:
  J. McAuley and J. Leskovec. *From amateurs to connoisseurs: modeling the evolution of user expertise through online reviews.* WWW, 2013.
- Known issues to **check** (not to trust): the same review copied under several ProductIds, HTML tags such as `<br />`, rows with HelpfulnessNumerator > HelpfulnessDenominator, and a strong skew toward 5 stars.

## The label (proposal, decided together in Step 3b)
- 1-2 stars = negative (label 1), 4-5 stars = positive (label 0), 3 stars dropped.
- The classes are imbalanced, so the main metrics are **precision, recall, F1 for the negative class, and PR-AUC**. Accuracy is never used alone: a model that always says "positive" can reach high accuracy and still catch zero negatives.

## Plan
| Step | What |
|---|---|
| 0 | Setup: folders, environment, rules, docs |
| 1 | Load and inspect (numbers only) |
| 2 | Clean (inspect before deleting, no filling of missing values) |
| 3 | Duplicates, removed **before** splitting |
| 3b | Define the label and the input text |
| 4 | Train / validation / test split (test locked) |
| 5 | EDA on the training set only |
| 6 | TF-IDF pipeline |
| 7 | Baselines, then classical models with cross-validation |
| 8 | Threshold, interpretation, error analysis (validation) |
| 9 | Deep learning data pipeline (tokenizer, vocab, DataLoaders) |
| 10 | Small neural net + sanity checks |
| 11 | Training loop, stronger model (CNN/BiLSTM), optional transformer |
| 12 | Final evaluation on test, done **once** |
| 13 | Error analysis, saved models, Streamlit demo, README |

## Why both classical ML and deep learning?
- **Classical (TF-IDF + linear model):** fast, strong on text classification, easy to explain (each word has a weight). It's the baseline any neural net has to beat.
- **Deep learning (PyTorch):** can learn word meaning and word order (e.g. "not bad at all"), but it's slower, harder to debug and needs more data and compute.
- Both models use the **same split**, so we compare them fairly. If the neural net is only a little better, the simpler model may be the right choice, and that's a good point to make in an interview.

## Hardware
Apple M3, 8 GB RAM, no CUDA GPU, **Apple MPS GPU available** (checked in Step 0). We keep neural nets small and may train on a subset. We'll decide that together in Step 9.
