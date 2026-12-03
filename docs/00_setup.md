# 00 — Setup

## What we did (plain language)
We created the project folders, a private Python environment with fixed package versions, a settings file (`config.py`), and the rules file (`CLAUDE.md`). We also checked which hardware PyTorch can use.

## Why
- **Virtual environment:** each project gets its own packages. Without one, upgrading pandas for project A can break project B.
- **Pinned versions** (`pandas==3.1.2`, not just `pandas`): someone who installs next year gets the same versions, so the code runs and the numbers come out the same.
- **One settings file:** if the seed or a path lives in 5 files, sooner or later one copy is different. With `config.py` there's only one place to change.
- **Random seed:** the split and model training use randomness. With a fixed seed (42), running twice gives the same numbers.

## How
| File | What it does |
|---|---|
| `CLAUDE.md` | Short version of the working rules (one step at a time, no git, never invent numbers, ...) |
| `.gitignore` | Keeps `data/`, model files, `.venv/`, caches and `kaggle.json` out of git |
| `requirements.txt` | Pinned package versions |
| `pyproject.toml` | Makes `src/reviews` an installable package, so notebooks can `from reviews import config` |
| `src/reviews/config.py` | Paths, `SEED = 42`, `set_seed()` (Python + NumPy + PyTorch), `get_device()` (cuda → mps → cpu) |

### Install (from the project root)
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # installs src/reviews in "editable" mode
```

### Get the data
Option A (manual): download `Reviews.csv` from https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews and put it at `data/raw/Reviews.csv`.
Option B (Kaggle API): set up your own Kaggle credentials (`~/.kaggle/kaggle.json`, never committed), then
`kaggle datasets download -d snap/amazon-fine-food-reviews -p data/raw --unzip`.
The raw file is never modified.

### Run everything
```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_load_inspect.ipynb   # one per step
.venv/bin/pytest                                                                              # tests
.venv/bin/streamlit run app/streamlit_app.py                                                  # demo (Step 13)
```

## Results (real output)
```
Python 3.13.7 arm64
pandas==3.1.2  numpy==2.5.5  scikit-learn==1.9.1  matplotlib==3.11.2  seaborn==0.13.2
jupyter==1.1.1  nbconvert==7.17.2  ipykernel==7.4.0  pyarrow==26.0.1  torch==2.15.0
streamlit==1.68.0  pytest==9.2.0
cuda: False
mps: True
mps test: tensor([2., 2.], device='mps:0')
RAW_FILE exists: True
device: mps
```
Machine: Apple M3, 8 GB RAM.

## What the results mean
- Every package installed and imports.
- There's no NVIDIA GPU (CUDA), but the Apple GPU (**MPS**) works: a small tensor was created on it. Small neural nets (embedding bag, small CNN/LSTM) are fine. A transformer on all ~500k reviews would be slow, so we'd use a subset.
- 8 GB of RAM is enough for the data, but we'll keep TF-IDF `max_features` reasonable and avoid unneeded copies of the data.
- `data/raw/Reviews.csv` is already in place.

## Interview line
"I pinned every dependency in a virtual environment and kept all paths and the random seed in one config file, so anyone can reproduce my numbers exactly."

## Check yourself
1. Why pin `pandas==3.1.2` instead of just writing `pandas`?
2. What would change if we didn't set a random seed?
3. Why is `data/` in `.gitignore`, and how does someone else get the data?
