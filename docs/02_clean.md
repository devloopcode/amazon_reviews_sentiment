# 02 — Clean

## What we did (plain language)
We turned `Time` into real dates, looked at suspicious rows (missing summaries, impossible helpfulness counts, very short and very long reviews, HTML and URLs), and wrote a small cleaning function. It removes HTML tags, decodes HTML entities like `&quot;`, and tidies whitespace. We saved everything to `data/interim/reviews_clean.parquet`. **No rows were deleted and no missing values were filled.** Row removals are decided with the user (see "Open decisions").

## Why
- **HTML isn't customer language.** `<br />` shows up 647,074 times. Left in, "br" becomes a "word" the model can latch onto. *Tiny example:* if angry rants have more line breaks, the model learns that "br" means negative.
- **Keep negation words.** Standard stop-word lists remove "not", "no" and "never". *Tiny example:* "This is not good" becomes "good", and "No flavor at all" becomes "flavor". That's the opposite meaning.
- **Inspect before deleting.** The shortest review, "Not worth it", is only 3 words but carries a clear signal. Deleting short texts by rule would throw it away.
- **Don't fill missing values.** Writing "no summary" into 27 empty cells would invent words the model could learn from.

## How
| File / function | What it does |
|---|---|
| `src/reviews/clean.py` → `clean_text()` | Tags → space, then decode entities, then collapse whitespace. Missing stays missing. No lowercasing, no stop-word or punctuation removal |
| `add_datetime()` | New `Datetime` column from `Time` (Unix seconds). `Time` is kept |
| `missing_or_empty()`, `helpfulness_inconsistent()`, `word_count()`, `html_report()`, `tag_counts()`, `entity_counts()` | Inspection only: they count and select, never delete |
| `notebooks/02_clean.ipynb` | Shows the inspections, before/after examples, the negation demo, and saves the parquet |

**Order matters:** tags are removed **before** entities are decoded. Customers sometimes typed `<grin>`, which the raw file stores as `&lt;grin&gt;`. Decoding first would turn it into `<grin>`, and then the tag remover would delete it.

## Results (real output)
- `Datetime` range: 1999-10-08 → 2012-10-26.
- **Missing / empty:** `Text` has 0 missing and 0 empty. `Summary` has 27 missing (25 with Score 2, 2 with Score 3) and 0 empty strings. The 5 missing-summary rows shown are all from the same user (`A3TJPSWY2HE4BS`) with **identical text**, an early sign of duplicates (Step 3).
- **Helpfulness numerator > denominator:** 2 rows (Id 44737: 3 > 2, Score 4; Id 64422: 3 > 1, Score 5). The review texts look normal.
- **Length:** 4 texts have ≤ 5 words (e.g. "Not worth it", "they are excellent"). 185 have > 1000 words, 8 have > 2000. The 3 longest (3,432 words each, Score 3) are **the same text** under 3 Ids, another sign of duplicates.
- **HTML:** 147,324 texts contain tags (`br` 647,074, `a` 31,742, `span` 766, `p` 322). 1,856 contain entities (top: `&eacute;` 877, `&lt;` 796, `&quot;` 272). 11,785 contain a URL, but only 529 have a URL outside a tag. Most URLs sit inside `<a href="...">` links and disappear with the tag. The link's visible text (e.g. the product name) is kept.
- **After cleaning:** 354,065 texts and 8,162 summaries changed. That's more than the 147,324 with tags because entity decoding and whitespace normalization (e.g. double spaces) also count as changes. No text became empty. Median words 56 → 56, 95th percentile 218 → 216.
- **Leftover check:** 192 cleaned texts still match `<...>`. 191 of them had `&lt;` in the raw text, i.e. customers typed things like `<grin>`, `<sigh>`, `<g>`, `<source of vitamin K>`. 2 texts match an entity pattern, and both are normal text (`S&H;`, `M&C;`). So the cleaner works as designed.
- **Saved:** `data/interim/reviews_clean.parquet`, 568,454 rows × 13 columns (original 10 + `Datetime`, `Text_clean`, `Summary_clean`). Rows before 568,454, rows after 568,454.

## What the results mean
- The data is in good shape. The real problems are HTML (about a quarter of reviews) and **duplicates**, which we've already seen twice by accident. Step 3 handles them.
- The impossible helpfulness counts don't affect us, because we don't use Helpfulness as a feature.
- Missing values affect only `Summary` (27 rows), not `Text`. They matter only if we decide to use Summary as input (Step 3b).

## Open decisions (for the user)
| Question | Rows affected | Recommendation |
|---|---|---|
| Drop the rows with HelpfulnessNumerator > Denominator? | 2 | **Keep.** Helpfulness isn't a feature and the text is fine |
| Drop rows with missing Summary? | 27 | **Keep for now.** `Text` is complete. Revisit in Step 3b if we use Summary |
| Drop very short texts (≤ 5 words)? | 4 | **Keep.** They're real, clear reviews |
| Drop very long texts (> 1000 words)? | 185 | **Keep.** Long inputs are truncated per model later. Duplicates among them are handled in Step 3 |
| Plain URLs left in the text | 529 | **Keep as-is.** Too few to matter, and TF-IDF's `min_df` will ignore rare URL pieces |

## Interview line
"My cleaning is deliberately minimal. I strip HTML markup, decode entities and normalize whitespace, but keep negation words and punctuation, because removing 'not' turns 'not good' into 'good'. I inspected outliers before deciding anything and dropped no rows without a documented reason."

## Check yourself
1. Why do we remove HTML tags **before** decoding entities like `&lt;`?
2. Why don't we use a standard stop-word list for the sentiment model?
3. Why did we replace each tag with a space instead of with nothing?
