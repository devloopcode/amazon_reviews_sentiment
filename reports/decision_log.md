# Decision log

Every cleaning and modeling decision, with the reason and row counts.

| # | Step | Decision | Reason | Rows before | Rows after |
|---|---|---|---|---|---|
| 1 | 0 | Use the existing repo folder as project root (instead of a new `amazon-reviews-sentiment/` subfolder) | The repo already exists and already holds `data/raw/Reviews.csv` | n/a | n/a |
| 2 | 0 | Random seed = 42 for Python, NumPy, PyTorch (`config.SEED`) | Reproducible splits and training | n/a | n/a |
| 3 | 1 | Load raw file read-only; no rows changed | Inspection only (numbers, no decisions) | 568,454 | 568,454 |
