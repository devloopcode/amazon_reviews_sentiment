# Decision log

Every cleaning and modeling decision, with the reason and row counts.

| # | Step | Decision | Reason | Rows before | Rows after |
|---|---|---|---|---|---|
| 1 | 0 | Use the existing repo folder as project root (instead of a new `amazon-reviews-sentiment/` subfolder) | The repo already exists and already holds `data/raw/Reviews.csv` | n/a | n/a |
| 2 | 0 | Random seed = 42 for Python, NumPy, PyTorch (`config.SEED`) | Reproducible splits and training | n/a | n/a |
| 3 | 1 | Load raw file read-only; no rows changed | Inspection only (numbers, no decisions) | 568,454 | 568,454 |
| 4 | 2 | Add `Datetime` (from `Time`), `Text_clean`, `Summary_clean` (HTML tags removed → entities decoded → whitespace collapsed); originals kept | Model should learn from customer language, not markup; keep raw for auditing | 568,454 | 568,454 |
| 5 | 2 | Keep stop words / negations, case and punctuation in the cleaned text | Removing "not"/"no"/"never" flips meaning | 568,454 | 568,454 |
| 6 | 2 | No missing values filled (Summary: 27 missing, Text: 0) | Filling would invent text | 568,454 | 568,454 |
| 7 | 2 | Keep all rows: 2 helpfulness-inconsistent, 27 missing Summary, 4 very short (≤5 words), 185 very long (>1000 words), 529 plain URLs. (User said "next step" without changes → recommendation accepted) | Helpfulness not a feature; Text complete; short/long texts are real reviews; URLs too rare to matter | 568,454 | 568,454 |
| 8 | 3 | Remove product-variant copies: same UserId+ProfileName+Time+Text, keep lowest Id; groups whose copies disagree on Score (74) dropped entirely | Same review under several ProductIds would leak across splits; conflicting Scores = label noise | 568,454 | 393,859 |
| 9 | 3 | Remove text-only duplicates on key = lowercase letters+digits of Text_clean, keep lowest Id; groups with conflicting Scores dropped (user chose option A) | Model only sees text, so identical/near-identical text is the same input | 393,859 | 392,920 |
