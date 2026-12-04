# Interview Q&A

Likely questions and short answers. It grows at every step.

## Setup / project framing

**Q: How did you make your project reproducible?**
A: A virtual environment with pinned versions in `requirements.txt`, one `config.py` for paths and the random seed (42), and seeds set for Python, NumPy and PyTorch. All numbers in the docs and README come from code that was run and are saved to `reports/metrics.json`.

**Q: Why did you build both a classical model and a neural network?**
A: TF-IDF with a linear model is a strong, fast and interpretable baseline for text. A neural net can capture word order and meaning, but it's more expensive. Training both on the same split shows whether the extra complexity pays off.

**Q: Why not use accuracy?**
A: The data is imbalanced toward positive reviews. A model that always predicts "positive" gets high accuracy but catches no negative reviews. That's why I report precision, recall and F1 for the negative class, plus PR-AUC.

## Step 1 — Load and inspect

**Q: What did you check first when you got the dataset?**
A: Shape, columns and dtypes against the expected schema, missing values per column, duplicates, the rating distribution, the date range and text lengths. 568,454 rows, 10 columns, missing values only in `ProfileName` (26) and `Summary` (27), none in `Text`.

**Q: How imbalanced is the data?**
A: 5-star reviews are 63.88%. 1-star (9.19%) and 2-star (5.24%) together are about 14%. So I treat negatives as the class to catch and measure precision, recall, F1 and PR-AUC for that class.

**Q: You found 0 duplicate rows. So no duplicates?**
A: No. Every row has a unique `Id`, so a full-row check can't find copies of the same review posted under different product IDs. I checked for those separately on (UserId, ProfileName, Time, Text) and on the text alone.

## Step 2 — Clean

**Q: What preprocessing did you do on the text?**
A: Minimal: I removed HTML tags (about 147k reviews had them, mostly `<br />`), decoded HTML entities and normalized whitespace. I kept case, punctuation and stop words for the stored text. Lowercasing happens inside the vectorizer, which is fitted on training data only.

**Q: Why not remove stop words?**
A: Standard lists like scikit-learn's contain "not", "no" and "never". Removing them turns "not good" into "good" and "No flavor at all" into "flavor", so the sentiment flips.

**Q: How did you handle missing values?**
A: I only counted them. `Text` had none, and `Summary` had 27. I didn't fill them with placeholders, because invented text could become a signal the model learns.

## Step 3 — Duplicates

**Q: Did your dataset have duplicates? How did you find them?**
A: Yes, about 31% of rows. A full-row check found 0 because every row has a unique Id. Grouping on UserId, ProfileName, Time and Text found 174,521 extra copies of reviews posted under several product variants (one review appeared 199 times). Then I checked identical and near-identical text alone, which found a few hundred more.

**Q: Why does it matter for evaluation?**
A: If a copy of a review is in train and another in test, the model is tested on something it has already seen, so the score overestimates performance on new reviews. That's why I deduplicated before splitting and wrote a test that checks no text is shared between train, validation and test.

**Q: What did you do when copies disagreed on the rating?**
A: Identical text with different star ratings is label noise, and I can't know which rating is right. I counted those groups and removed them explicitly instead of keeping a random copy.

## Step 3b — Label and input

**Q: How did you define the label?**
A: 1-2 stars = negative (label 1), 4-5 stars = positive (label 0), and 3 stars dropped because they're often mixed. I compared the alternatives with counts first. I list dropping 3 stars as a limitation, because the model never sees mixed reviews.

**Q: Why didn't you use UserId or helpfulness as features?**
A: Helpfulness votes arrive after a review is posted, so a new review doesn't have them. UserId would let the model memorize reviewers instead of reading: users with 10 or more reviews put about 90% of their reviews in one class, and that wouldn't generalize to new users.

## Step 4 — Split

**Q: How did you split your data?**
A: 80/10/10 into train, validation and test, stratified so each has about 15.7% negatives, and the same split is used for every model. I tune and choose only on validation and cross-validation, and I touch the test set once at the end.

**Q: Why consider grouping by user?**
A: With a random split, about 42% of test reviews came from users who also had reviews in train, so the model could partly recognize writers. Grouping by UserId removes that overlap, so the test score reflects new customers.

## Step 5 — EDA

**Q: What did you learn from EDA?**
A: On the training set only: 15.7% negatives. Negative reviews are slightly longer (median 63 vs 54 words). The top words are mostly topic words shared by both classes, while the top bigrams in negative reviews are negations like "not good", "not worth" and "not recommend". 78.6% of reviews are from 2010-2012, and the share of negatives rose over time.

**Q: Why EDA on the training set only?**
A: Plots influence decisions like the max sequence length or which features to use. Looking at validation or test would leak their information into those decisions and make the final score optimistic.

## Step 6 — TF-IDF

**Q: Explain TF-IDF.**
A: Each review becomes a vector with one value per term. TF is how often the term appears in the review. IDF is high for terms that appear in few reviews and low for terms like "the" that appear everywhere. Multiplying them highlights distinctive words, and each vector is normalized so long reviews don't dominate.

**Q: Why bigrams?**
A: Unigrams lose word order, so "not good" is just "not" + "good". Bigrams make "not good" its own feature. In my EDA, negation pairs were the most frequent bigrams in negative reviews.

**Q: How did you avoid leakage in preprocessing?**
A: The vectorizer is inside a scikit-learn Pipeline, so its vocabulary and IDF weights are learned only from the training data, or from the training folds during cross-validation. Validation and test are only transformed.

## Step 7 — Baselines and classical models

**Q: What were your baselines and how much did the model beat them?**
A: A majority-class baseline (always positive): 84.3% accuracy, but recall 0 and PR-AUC 0.157. A 22-word negative-keyword rule: F1 0.47, PR-AUC 0.35. TF-IDF + logistic regression reached a validation F1 of 0.83-0.84 and PR-AUC of 0.919.

**Q: How did you tune hyperparameters?**
A: Grouped, stratified 3-fold cross-validation on the training set (grouped by user), with TF-IDF refitted on each fold's training part. I tuned n-gram range, min_df and C, selected on mean PR-AUC, then refit on all of train and checked once on validation. Bigrams were the biggest gain (0.853 → 0.913 CV PR-AUC).

**Q: Did class_weight="balanced" help?**
A: It barely changed PR-AUC (0.917 vs 0.919) but shifted the trade-off: recall went from 0.78 to 0.86 and precision from 0.89 to 0.82. It mostly acts like moving the threshold, so I chose the threshold explicitly on validation instead.

## Step 8 — Threshold, interpretation, errors

**Q: How did you choose the decision threshold?**
A: On the validation set, never on test. I computed precision, recall and F1 at every threshold and picked the one with the highest negative-class F1 (0.30). Compared to 0.5, recall went from 0.78 to 0.87 and precision from 0.89 to 0.82. If missing a complaint were much more costly, I'd use the 90%-recall point (threshold 0.23, precision 0.78).

**Q: What did your model learn?**
A: The strongest negative features were phrases like "not worth", "not recommend", "disappointing" and "terrible". Positive ones were "great", "delicious", "not bad" and "not disappointed". Bigrams let it reverse words: "good" is positive and "not good" negative. It also uses reviewers' own rating mentions like "2 stars", which is legitimate input but a shortcut I report.

**Q: What kinds of errors does it make?**
A: In a hand-read sample of 15 validation errors, the most common causes were mixed reviews (praise and complaint together), mild complaints without negative words, and label noise where the text contradicts the stars. These are mostly limits of star ratings as labels, not bugs.

## Step 9 — Deep learning data pipeline

**Q: How did you prepare text for the neural network?**
A: Lowercased tokenization into words, numbers and !/?. A vocabulary of about 33k tokens from the training set only (min frequency 5), with <pad>=0 and <unk>=1. A max length of 212 tokens (95th percentile of training lengths). A PyTorch Dataset with a collate function that pads each batch to its longest review.

**Q: How did you avoid leakage in the deep learning pipeline?**
A: Everything learned from data comes from train only: the vocabulary, the max length, and later the class weights. Validation is only encoded, and its unknown words become <unk> (0.56% of tokens). Only the training loader shuffles, and the test loader isn't built until the final evaluation.

## Step 10 — Small neural net and sanity checks

**Q: Which loss and output layer did you use, and why?**
A: One raw logit with BCEWithLogitsLoss. It's a binary task, the loss applies the sigmoid internally in a numerically stable way, and it supports pos_weight for imbalance. I didn't put a sigmoid in the model: a double sigmoid caps confidence, and a correct logit of 10 would cost 0.31 instead of 0.00005.

**Q: How did you check your network before training it?**
A: I checked shapes and devices of one batch, compared the initial loss with theory (0.687 measured vs ln 2 = 0.693, and 1.171 vs 1.169 with pos_weight), and overfit 16 examples to a loss of 0.0002 with 16/16 correct. Only then did I train on the full data.

**Q: Why is the initial loss ln(2) even with imbalanced classes?**
A: An untrained model outputs logits near 0, so it predicts 0.5 for every review, and each review costs −ln(0.5) = ln 2 regardless of class. A model that only learned the class balance would reach about 0.43, so a loss that drops there and stops means it learned nothing beyond the prior.

## Step 11 — Training loop and stronger model

**Q: Describe your training loop.**
A: For each batch: model.train(), zero_grad, forward, BCEWithLogitsLoss with pos_weight from train counts, backward, step. After each epoch I evaluate in eval mode with no_grad on validation and on a fixed train subset, log loss, F1 and PR-AUC to a CSV, checkpoint the best validation PR-AUC, and stop after 2 epochs without improvement.

**Q: Did deep learning beat the classical model?**
A: No. On validation, TF-IDF + logistic regression had PR-AUC 0.919 and F1 0.846. The best neural net, a 1D-CNN, had 0.894 and 0.822. The CNN did beat a mean-pooling net (0.851), so word order helped, but with this data size and small models trained from scratch, n-gram features with a linear model were stronger, faster and more explainable.

**Q: How did you detect overfitting?**
A: By comparing train-subset and validation metrics per epoch, measured the same way in eval mode. The CNN's training loss kept falling (0.389 → 0.139) while validation loss rose after epoch 3 (0.353 → 0.503). Early stopping on validation PR-AUC kept epoch 5.

**Q: Why a CNN instead of an LSTM?**
A: I timed both on my laptop's GPU (re-measured and saved in Step 13). The BiLSTM needed about 1.07 s per batch (about 41 min per epoch), the CNN about 0.04 s (about 87 s per epoch), so the BiLSTM was 28× slower. The CNN still captures local word order like "not worth it", at a cost I could afford.

## Step 12 — Final test evaluation

**Q: What are your final results?**
A: On a held-out test set of 36,323 reviews from users not seen in training or validation, TF-IDF + logistic regression got F1 0.847, precision 0.821, recall 0.875 and PR-AUC 0.924 for the negative class, with a threshold fixed on validation. The majority baseline has F1 0 and PR-AUC 0.157. The best neural net, a 1D-CNN, got F1 0.824 and PR-AUC 0.898.

**Q: How do you know the test score is honest?**
A: Duplicates were removed before splitting, the split is grouped by user, every learned setting was fitted on train, all tuning and thresholds used CV or validation, and the test set was scored once, with predictions cached so re-runs can't change decisions. Validation and test agree within 0.005.

**Q: Is your model overfitting?**
A: It fits training data very closely (train PR-AUC 0.997 vs 0.919 validation), but validation and test are stable, so it generalizes to new reviewers. That gap suggests stronger regularization or more data might help a little.

## Step 13 — Error analysis, saving the model, demo app

**Q: What kinds of mistakes does your model make?**
A: I read a seeded random sample of 15 test errors and gave each one cause. The most common: the star rating was about price, shipping or the seller rather than the food (5), and mixed reviews with praise and a complaint together (4). Others were factual complaints with no negative words, off-topic messages, sarcasm, and negative words used positively. It's a small hand-labeled sample, not a statistic, and I didn't change the model after seeing test errors.

**Q: How did you save your models?**
A: The sklearn pipeline (TF-IDF + logistic regression) with joblib. The CNN as a state_dict plus its vocabulary and a config file (architecture, max length, threshold), because a PyTorch model is rebuilt from code and then gets its weights. I reloaded both and checked they reproduce the validation probabilities exactly (max difference 0). A metadata.json written by code stores the library versions, split, thresholds and test metrics.

**Q: How does the demo work?**
A: A Streamlit app loads the saved models once, applies the same cleaning as training, and shows P(negative) and the label from both models, plus the words that pushed the TF-IDF model (TF-IDF value × coefficient). Two pytest tests run the app headless with Streamlit's AppTest.
