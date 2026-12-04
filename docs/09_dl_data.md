# 09 — Deep learning data pipeline

## What we did (plain language)
We prepared the data for neural networks: split text into **tokens**, gave each known token an id (**vocabulary**, built from train only), chose a **maximum length** from the training lengths, and wrapped everything in a PyTorch `Dataset` and `DataLoader`. The loader gives **batches** of padded id sequences. We checked shapes, dtypes and the device, made shuffling repeatable, and wrote tests.

## Why
- Neural nets read **sequences of numbers**. Unlike TF-IDF they keep word order, so "good, not bad" ≠ "not good, bad".
- **Train-only vocabulary and max length:** both are learned from data. Using validation would leak its information. *Tiny example:* a word seen only in validation must become `<unk>`, exactly like a brand-new word in a real review.
- **Padding** makes a batch a rectangle (a tensor). **Truncation** at the 95th percentile avoids padding every batch to thousands of tokens.
- **Shuffle train only, with a seed:** training gets a varied, repeatable order, and validation predictions stay aligned with their rows.

## How
| File / function | What it does |
|---|---|
| `src/reviews/config.py` | `DL_TOKEN_PATTERN`, `DL_MIN_FREQ=5`, `DL_MAX_VOCAB=50_000`, `DL_MAX_LEN_PERCENTILE=95`, `DL_BATCH_SIZE=128`, `<pad>`=0, `<unk>`=1, `VOCAB_FILE` |
| `src/reviews/dl_data.py` → `tokenize()` | Lowercase. Words (with "don't"), numbers, `!`, `?` |
| `Vocab.build()` / `encode()` / `save()` / `load()` | Counts tokens in **train**, keeps count ≥ 5 (most frequent first), `<pad>`/`<unk>` first, unknown → `<unk>`. Saves the counts and "built_from" in its metadata |
| `choose_max_len()` | Percentile of training token lengths |
| `ReviewDataset` | Encodes and truncates each review (keeps the first `max_len` tokens). Stores all ids in one int32 array plus offsets to save memory |
| `collate_fn()` | Pads each batch to its longest review. Returns `input_ids` [B, L] long, `lengths` [B], `labels` [B] float32 |
| `make_loader()` | `DataLoader`, seeded generator, `shuffle=True` for train only |
| `tests/test_dl_data.py` | 7 tests: tokenizer, special ids, train-only vocab (val word → `<unk>`), min_freq/max_size, padding/shapes/truncation, repeatable shuffle, saved vocab built from train |
| `notebooks/09_dl_data.ipynb` | Toy examples, the real vocabulary and loaders, the batch printout, timing |

## Results (real output)
- Toy: `"Not good!! Don't buy."` → `['not', 'good', '!', '!', "don't", 'buy']`. `"the tea is disgusting"` → `[5, 3, 4, 1]` (1 = `<unk>`). A padded toy batch of shape (3, 5) → embedded (3, 5, 4). The `<pad>` vector is all zeros.
- **Vocabulary (train, 290,579 reviews, 7 s):** 102,090 distinct tokens. **32,752 ids** kept (count ≥ 5, including `<pad>`/`<unk>`). The 50,000 cap isn't reached. It covers **99.54%** of training tokens. Saved to `data/processed/vocab.json`.
- Validation tokens that become `<unk>`: **0.56%**.
- **Training token lengths:** median 57, 90th pct 157, **95th pct 212**, 99th pct 373, max 2,529.
- **max_len = 212.** 14,383 training reviews (4.95%) are truncated, losing 6.72% of training tokens. Truncated reviews are 17.80% negative vs 15.67% overall, so long reviews lean slightly negative.
- **Loaders:** 2,271 train batches and 284 val batches of 128. Stored ids: 96.6 MB.
- **One batch:** `input_ids` (128, 212) int64 on `mps:0`. `lengths` (128,) from 19 to 212. `labels` (128,) float32, 13.3% negative in this batch. **67.5% of the batch is padding.**
- The same seed gives the same first batch (True). The validation loader keeps file order (True).
- **One epoch of data loading on MPS: 2 s.**
- `pytest`: **19 passed** (all tests in the project).

## What the results mean
- The vocabulary is small (about 33k) yet covers 99.5% of text, so `min_freq=5` costs almost nothing.
- 95% of reviews fit completely. The cut tail is slightly more negative, so a model reading only the first 212 tokens may miss some late complaints, like the "good start, then bugs found" review in Step 8.
- **Padding is wasteful:** in a random batch, 67.5% of positions are padding because short and long reviews are mixed. That doesn't change the results (padding is ignored), only the speed. If training is slow, we can group reviews of similar length.
- **Hardware:** there's no CUDA, but **MPS works** and the data pipeline takes 2 s per epoch, so data loading is not a bottleneck. **Plan: train on the full training set.** Model speed is measured in Step 10. If the stronger model in Step 11 is too slow, we'll agree on a subset then.

## Interview line
"For the neural nets I built a vocabulary of about 33k tokens from the training set only (99.5% token coverage), set the max length to the 95th percentile of training lengths (212 tokens, 5% of reviews truncated), and used dynamic padding with a seeded, train-only shuffle. Unit tests check that unseen words map to <unk> and that padding and shapes are correct."

## Check yourself
1. Why must the vocabulary and `max_len` be computed from the training set only?
2. What are `<pad>` and `<unk>` for?
3. Why do we shuffle the training loader but not the validation loader?
