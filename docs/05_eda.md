# 05 — EDA on the training set only

## What we did (plain language)
We made 5 plots from the **training set only** (290,579 reviews): class balance and star ratings, review length per class, the top words and top word pairs per class, and reviews per year. Validation and test weren't opened.

## Why
- **Train only:** what we see in plots shapes our choices. Looking at test would let test information leak into those choices. *Tiny example:* noticing that test reviews are short and then picking a max length to suit them.
- **Plots catch things numbers hide:** the long tail of review lengths, the rise in negatives over time, and the fact that "good" is frequent in negative reviews too.

## How
| File / function | What it does |
|---|---|
| `src/reviews/plots.py` → `save()` | Saves to `figures/<name>.png` at dpi=150 |
| `class_balance()` | Bars per class with count and %, plus the original 1-5 star bars (3 stars shown as removed) |
| `length_by_class()` | Length histogram per class, **each class scaled to 100%**, **x-axis clipped** at the train 99th percentile |
| `top_terms_by_class()` | Side-by-side horizontal bars, negative (orange) vs positive (blue) |
| `reviews_per_year()` | Stacked bars per year, plus a separate panel with % negative (no double y-axis) |
| `src/reviews/clean.py` → `top_ngrams()` | Counts the most frequent 1- or 2-grams (stop words removed **for plots only**; apostrophes kept so "don't" stays one word) |
| `notebooks/05_eda.ipynb` | Loads train, draws and saves each plot, prints the numbers behind it |

Colors are the same in every plot: **orange = negative, blue = positive**.

## Results (real output)
**5.1 Class balance** (`figures/05_1_class_balance.png`)
- Positive 245,031 (84.33%), negative 45,548 (15.67%).
- Stars: 1 → 28,877, 2 → 16,671, 4 → 44,751, 5 → 200,280 (3 stars removed in Step 3b).

**5.2 Length per class** (`figures/05_2_length_by_class.png`), x-axis **clipped** at the 99th percentile = 369 words (2,879 reviews, 0.99%, are longer and sit in the last bin)
- Median words: positive 54, negative 63. 95th percentile: positive 207, negative 218. Max: 2,423 / 2,093.

**5.3 Top words** (`figures/05_3a_top_words.png`)
- 14 of the top 20 are shared by both classes: amazon, coffee, don't, flavor, food, good, it's, just, like, product, really, taste, tea, time.
- Only in the negative top 20: bought, box, buy, did, i'm, tried. Only in the positive top 20: best, great, little, love, price, use.

**5.4 Top bigrams** (`figures/05_3b_top_bigrams.png`), stop words removed but negations kept, so "not as good" also counts as "not good"
- 11 of the negative top 20 contain a negation: did not, does not, not good, not buy, i'm not, it's not, not sure, not like, not worth, not recommend, not taste.
- 4 of the positive top 20 do too: does not, it's not, i'm not, did not.
- The exact phrase "not good": 620 negative reviews (13.6 per 1,000) vs 407 positive reviews (1.7 per 1,000).

**5.5 Reviews per year** (`figures/05_4_reviews_per_year.png`)
- 2010-2012 make up 78.6% of train reviews. 2012 alone: 102,285 (a partial year, ending 2012-10-26). 1999-2003: under 70 reviews per year.
- % negative rises from 10.57% (2007) to 17.50% (2012). Early years are noisy (2001: 33.33% from only 6 reviews).

## What the results mean
- **Imbalance:** about 1 negative per 5.4 positives, so accuracy would mislead.
- **Length:** negative reviews are a little longer (median 63 vs 54), but the two distributions overlap heavily, so length alone is a weak hint. A neural-net max length around the 95th percentile (~210-220 words) would cut few reviews. We decide that in Step 9.
- **Words:** frequent words are mostly *topic* words (coffee, tea, taste) shared by both classes. Sentiment words (great, love, best vs bought, box, tried) differ.
- **Bigrams:** negation pairs dominate the negative list, so 1-2 grams and keeping "not" are justified. Note "does not" is also frequent in positive reviews ("does not disappoint"). A bigram alone isn't always enough.
- **Time:** the model will mostly learn 2010-2012 language. The share of negatives grew over time. That's a limitation for the README.

## Misleading-plot warnings
- Bar charts without % or with a y-axis not starting at 0 exaggerate or hide the imbalance. Ours start at 0 and are labeled with %.
- Raw-count histograms would hide the small negative class, so ours are normalized per class. The long tail would squash the plot, so ours is clipped (and says so).
- **Frequent words aren't causes of sentiment**, and they aren't even proof a word is useful: "like" is #1 in both classes.
- Early years have tiny counts, so their % negative swings wildly. Don't read trends from them.

## README sentences (drafts written by Claude; the user skipped the plot discussion and can edit them)
1. **Class balance:** Only 15.7% of training reviews are negative (1-2 stars), and 5-star reviews alone are 68.9%, so accuracy would be misleading and I evaluate on the negative class.
2. **Length:** Negative reviews are slightly longer than positive ones (median 63 vs 54 words), but the distributions overlap heavily, so length alone is a weak signal.
3. **Top words:** 14 of the 20 most frequent words are shared by both classes (e.g. "taste", "coffee"), so frequency shows the topic, not the sentiment.
4. **Top bigrams:** 11 of the 20 most frequent word pairs in negative reviews contain a negation ("not good", "not worth", "not recommend"), which is why I kept negations and used 1-2 grams.
5. **Reviews per year:** 78.6% of reviews are from 2010-2012, and the share of negatives rose from 10.6% (2007) to 17.5% (2012), so the model reflects that period.

## Interview line
"I explored only the training set. Negatives are about 16%, slightly longer than positives, and their most frequent word pairs are negations like 'not good' and 'not worth'. That's why I used 1-2 grams and never removed stop words for modeling."

## Check yourself
1. Why did we normalize the length histogram per class instead of plotting raw counts?
2. Why does "like" being the top word in negative reviews **not** mean "like" signals negativity?
3. Why is the 33% negative rate for 2001 not a meaningful trend?
