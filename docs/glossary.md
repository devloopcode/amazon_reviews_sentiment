# Glossary

Plain-language definitions, each with a tiny example. New terms are added at every step.

**Virtual environment (venv):** a private folder of Python packages for one project. *Example:* `.venv/` has pandas 3.1.2 for this project. Another project can have pandas 2.x without a conflict.

**Pinned version:** an exact package version in `requirements.txt`. *Example:* `torch==2.15.0` instead of `torch`, so a future install doesn't silently get a different version.

**Random seed:** a starting number for the random number generator, so "random" results repeat. *Example:* `np.random.seed(42); np.random.rand()` gives the same number every time.

**GPU / CUDA / MPS:** a GPU does many small calculations in parallel, which makes neural nets much faster. CUDA is NVIDIA's GPU system. MPS is Apple's GPU system on M-series Macs. *Example:* on this Mac, `torch.backends.mps.is_available()` is `True`.

**Editable install (`pip install -e .`):** installs our own code as a package but points at the source folder, so edits take effect without reinstalling. *Example:* change `config.SEED`, and the next `from reviews import config` sees the new value.

**Data leakage:** information the model wouldn't have in real life sneaks into training or evaluation. *Example:* the same review sits in train and test, so the model is "graded" on something it memorized.

**DataFrame:** a table in pandas, with rows and named columns. *Example:* `df.shape == (568454, 10)` means 568,454 rows and 10 columns.

**dtype (data type):** what kind of values a column holds. *Example:* `Score` is int64 (whole numbers), `Text` is str (text). If `Score` were text, `"5" > "10"` would be True, which is wrong for numbers.

**Missing value (NaN):** an empty cell. *Example:* 27 rows have no `Summary`. We count them. We don't fill them with made-up values.

**Unix timestamp:** a date stored as the number of seconds since 1970-01-01. *Example:* `1303862400` → 2011-04-27.

**Percentile:** the value below which a given % of the data falls. *Example:* the 95th percentile of review length is 218 words, so 95% of reviews have 218 words or fewer.

**Class imbalance:** one class is much more common than the other. *Example:* 63.88% of reviews have 5 stars but only 9.19% have 1 star, so "always predict positive" looks accurate but is useless.

**HTML tag:** web-page formatting code inside `< >`. *Example:* `<br />` means "line break". It isn't a word the customer wrote.

**HTML entity:** a code for a special character. *Example:* `&quot;` means `"`, `&eacute;` means `é`, `&lt;` means `<`.

**Regular expression (regex):** a pattern for finding text. *Example:* `<[^>]+>` matches "a `<`, then anything except `>`, then `>`", which is any HTML tag.

**Stop words:** very common words (the, is, at...) often removed in text processing. *Example:* scikit-learn's list also contains "not", "no" and "never", which is why we don't remove stop words for sentiment.

**Negation:** a word that flips meaning. *Example:* "good" vs "not good". Removing "not" flips the label.

**Parquet:** a compressed, column-based file format. *Example:* unlike CSV, it remembers that `Datetime` is a date and `Score` is an integer, and it loads much faster.

**Duplicate (exact):** two rows with the same content on the columns we compare. *Example:* the same user, time and text under two ProductIds.

**Near-duplicate:** texts that differ only in tiny ways like punctuation, case or spacing. *Example:* "cost-cutting" vs "cost cutting" in an otherwise identical review.

**Label noise:** wrong or inconsistent labels. *Example:* the exact same review text stored once with 1 star and once with 5 stars.

**Label (target):** the answer the model learns to predict. *Example:* 1-2 stars → label 1 (negative), 4-5 stars → label 0 (positive).

**Feature:** an input the model uses to predict. *Example:* the words of the review text. Score is **not** a feature, because it's where the label comes from.

**Target leakage:** a feature that contains the answer, or information that isn't available at prediction time. *Example:* feeding `Score` to the model, or helpfulness votes that only exist after other people read the review.

**Train / validation / test set:** train = data the model learns from. Validation = data to compare models and tune settings. Test = data used **once** at the end for the final grade. *Example:* 290,579 / 36,323 / 36,323 reviews.

**Stratified split:** a split that keeps the class % the same in every part. *Example:* train, val and test all have about 15.67% negatives.

**Grouped split:** a split where all rows of one group (here: one user) stay together in one part. *Example:* if user A has 20 reviews, all 20 go to train, or all to val, or all to test.

**EDA (exploratory data analysis):** looking at data with plots and summaries before modeling. *Example:* a histogram showing most reviews are under 100 words.

**n-gram / bigram:** a sequence of n neighboring words. A bigram has 2. *Example:* "not good" is a bigram. "good" alone is a unigram.

**Long tail:** a few values far larger than most. *Example:* the median review is 54-63 words, but a few have over 2,000.

**Normalized histogram:** bar heights shown as % of each group instead of raw counts, so groups of different sizes can be compared. *Example:* 245,031 positive vs 45,548 negative reviews. In raw counts the negative bars would look tiny, but in % per class both shapes can be compared.

**Bag of words:** a review becomes a vector of word counts, ignoring word order. *Example:* "tea is good" → {tea: 1, is: 1, good: 1}.

**TF-IDF:** term frequency × inverse document frequency. Words frequent in one review but rare across reviews get high weights. *Example:* in our toy set, "tea" (in all 3 reviews) has IDF 1.0 and "bad" (in 1) has 1.693.

**Vocabulary:** the list of terms the vectorizer knows, learned from training data. *Example:* "disgusting" wasn't in the toy vocabulary, so it was ignored in a new review.

**min_df / max_features:** min_df = ignore terms in fewer than N reviews. max_features = keep only the N most frequent terms. *Example:* min_df=5 left 377,549 terms, and max_features kept 200,000.

**Sparse matrix:** a matrix that stores only its non-zero values. *Example:* our TF-IDF matrix is 99.94% zeros, so it takes 269 MB instead of 232.5 GB.

**Pipeline (scikit-learn):** chains preprocessing and a model into one object, so `fit` learns both from the same (training) data. *Example:* `Pipeline([("tfidf", vectorizer), ("clf", LogisticRegression())])`.

**Out-of-vocabulary (OOV) word:** a word in new text that the model never saw in training. *Example:* 0.85% of validation word tokens are OOV.

**Baseline:** a simple reference model that a real model must beat. *Example:* "always positive" scores F1 0.0 and PR-AUC 0.157 on validation.

**Precision (negative class):** of the reviews flagged as negative, the share that really are. *Example:* flag 3, 2 correct → 0.667.

**Recall (negative class):** of the truly negative reviews, the share we caught. *Example:* 3 negatives, caught 2 → 0.667.

**F1 score:** the harmonic mean of precision and recall, high only if both are high. *Example:* precision 0.9 and recall 0.1 → F1 0.18, not 0.5.

**PR-AUC (average precision):** the area under the precision-recall curve over all thresholds. It measures how well the model ranks negatives above positives. A random model scores the share of negatives. *Example:* 0.157 random vs 0.919 for our best model.

**Cross-validation (k-fold):** split the training set into k parts, train on k−1 and test on the remaining 1, k times, then average. *Example:* 3 folds → 3 scores → mean ± std.

**Regularization / C:** a penalty that keeps the model simple. In scikit-learn, **small C = strong penalty**. *Example:* C=0.5 gave PR-AUC 0.887, C=8 gave 0.913.

**class_weight="balanced":** errors on the rare class cost more during training. *Example:* with 15.7% negatives, a missed negative counts about 5.4× more than a false alarm.

**Logistic regression / Linear SVM / Naive Bayes:** linear models that give each feature (word) a weight. Logistic regression outputs probabilities, a linear SVM outputs a margin score, and Naive Bayes uses word probabilities per class.

**Decision threshold:** the probability cutoff above which we predict "negative". *Example:* at 0.30, a review with p(negative)=0.35 is flagged. At 0.50 it isn't.

**Precision-recall curve:** precision and recall for every threshold, on one plot. *Example:* our curve passes through (recall 0.87, precision 0.82) at threshold 0.30.

**Confusion matrix:** a 2×2 table of correct and wrong predictions. *Example:* 4,967 caught, 726 missed, 1,081 false alarms, 29,549 correct positives.

**False negative / false positive (for the negative class):** FN = a complaint the model missed. FP = a happy review wrongly flagged as a complaint.

**Coefficient (weight):** how strongly a feature pushes the prediction. In our model, positive = toward negative review. *Example:* "not worth" +17.48, "great" −24.70.

**Label noise:** a label that doesn't match the content. *Example:* "Very disappointed in the raise in price" with 5 stars.

**Token / tokenization:** the units a model reads, and the act of splitting text into them. *Example:* "Don't buy!" → ["don't", "buy", "!"].

**`<pad>` / `<unk>`:** special tokens. `<pad>` (id 0) fills empty space in a batch. `<unk>` (id 1) stands for any word not in the vocabulary. *Example:* "disgusting" → `<unk>` if it wasn't in the training vocabulary.

**Padding / truncation:** padding adds `<pad>` so all reviews in a batch have the same length. Truncation cuts reviews longer than `max_len`. *Example:* `max_len=212` cuts 4.95% of training reviews.

**Embedding:** a learned table with one vector per token id. *Example:* id 3 → a vector of 4 numbers that changes during training.

**Batch:** a group of examples processed together. *Example:* 128 reviews → `input_ids` of shape (128, longest length in the batch).

**Dataset / DataLoader / collate_fn (PyTorch):** a Dataset returns one example, a DataLoader groups examples into shuffled or ordered batches, and collate_fn decides how to stack them (here: pad).

**MPS:** Apple's GPU backend for PyTorch on M-series Macs. *Example:* `device = mps:0`.

**Logit:** the raw output score of a model, before turning it into a probability. *Example:* logit 0 → probability 0.5. Logit 10 → 0.99995.

**Sigmoid:** the function that turns a logit into a probability between 0 and 1. *Example:* sigmoid(0) = 0.5.

**Binary cross-entropy (BCE) / BCEWithLogitsLoss:** the loss for yes/no predictions. Confident wrong answers cost a lot, confident right ones almost nothing. BCEWithLogitsLoss applies the sigmoid itself. *Example:* label 1, logit 10 → loss 0.000045.

**pos_weight:** a multiplier on the loss of label-1 examples (our negatives), used against imbalance. *Example:* 5.38 = 245,031 positives / 45,548 negatives in train.

**Mean pooling:** averaging the word vectors of a review into one vector. *Example:* 57 words × 100 numbers → 1 × 100.

**Overfitting a tiny batch (sanity check):** training on a handful of examples until they're memorized, to prove the training code works. *Example:* 16 reviews, loss 0.0002, 16/16 correct.

**Gradient / backward / optimizer step:** the gradient says how to change each weight to lower the loss. `loss.backward()` computes it, `optimizer.step()` applies it, and `optimizer.zero_grad()` clears the old one first.

**Epoch:** one full pass over the training set. *Example:* 2,271 batches of 128 reviews.

**Learning rate:** the size of each weight update. *Example:* Adam with 0.001. Too high → loss jumps or becomes NaN. Too low → it barely moves.

**Overfitting:** improving on training data while getting worse on new data. *Example:* CNN train loss 0.178 → 0.139 while validation loss 0.389 → 0.503 (epochs 5 → 7).

**Dropout:** randomly zeroes a share of values during training, off in eval mode. *Example:* `Dropout(0.5)` on [1, 1, 1, 1] → [2, 0, 2, 0] in train mode, [1, 1, 1, 1] in eval mode.

**Early stopping / checkpoint:** stop training when the validation metric stops improving, and keep the weights from the best epoch. *Example:* the CNN's best was epoch 5, and training stopped after epoch 7.

**1D convolution (text CNN):** a filter that slides over the word vectors, 3-5 words at a time, and fires on useful phrases. Max-pooling keeps its strongest match. *Example:* a filter could learn to fire on "not worth it" anywhere in a review.

**`model.train()` / `model.eval()` / `torch.no_grad()`:** train mode turns dropout on. Eval mode turns it off. `no_grad` skips gradient bookkeeping during evaluation (faster, less memory).

**Held-out test set:** data kept aside until the very end and used once for the final, honest score. *Example:* 36,323 reviews from users not in train or validation.

**Generalization:** how well a model works on new data. *Example:* validation F1 0.846 and test F1 0.847 → our choices generalize to new reviewers.

**Operating point:** a specific threshold and its precision/recall. *Example:* threshold 0.30 → precision 0.82, recall 0.88 on test.

**Error analysis:** reading a sample of the model's mistakes and grouping them by cause. *Example:* 5 of 15 sampled test errors were reviews whose stars were about shipping or price, not the food.

**Serialization (joblib):** saving a Python object to a file so it can be loaded later unchanged. *Example:* `joblib.dump(pipe, "models/classical_tfidf_logreg.joblib")` → `joblib.load(...)` gives the same predictions.

**state_dict (PyTorch):** a dictionary of a model's weights by layer name. To reload, you build the same model in code, then call `load_state_dict`. *Example:* `{"embedding.weight": tensor(32752 × 100), ...}`.

**Model metadata:** a file saved next to a model that says how it was made: library versions, data, split, threshold, scores. *Example:* `models/metadata.json` → `"threshold": 0.3013`.

**Streamlit:** a Python library that turns a script into a small web app. *Example:* `st.text_area(...)` makes a text box, `st.button("Predict")` a button.

**Smoke test:** a quick test that the whole thing runs without crashing and gives sensible output. *Example:* the app test pastes "Not worth the money..." and checks both models say NEGATIVE.
