"""Central settings: paths, random seed, and constants.

Every other module imports from here, so a setting is changed in ONE place.
Values marked "decided in Step N" are placeholders until we decide them together.
"""
import os
import random
from pathlib import Path

import numpy as np

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[2]  # project root (src/reviews/config.py -> up 2)
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_FILE = RAW_DIR / "Reviews.csv"

MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"
TRAINING_LOGS_DIR = REPORTS_DIR / "training_logs"
METRICS_FILE = REPORTS_DIR / "metrics.json"

# ---------- Reproducibility ----------
SEED = 42

# ---------- Plots ----------
FIG_DPI = 150

# ---------- Deduplication (decided in Step 3: option A) ----------
DEDUP_CONFLICT_RULE = "drop"   # groups whose copies disagree on Score are removed
DEDUP_TEXT_MODE = "alnum"      # text-only dedup key: lowercase, letters + digits only
DEDUP_FILE = INTERIM_DIR / "reviews_dedup.parquet"

# ---------- Label and input (decided in Step 3b) ----------
LABEL_SCHEME = "binary_drop3"   # 1-2 stars -> 1 (negative), 4-5 -> 0 (positive), 3 dropped
LABEL_MAPPING = {1: 1, 2: 1, 4: 0, 5: 0}
NEGATIVE_LABEL = 1              # the class we want to catch (used for precision/recall/F1/PR-AUC)
TEXT_MODE = "text"              # model input = Text_clean only (no Summary)
LABELED_FILE = INTERIM_DIR / "reviews_labeled.parquet"

# ---------- Split (decided in Step 4: option 2) ----------
SPLIT_STRATEGY = "grouped_by_user"   # StratifiedGroupKFold, groups = UserId
SPLIT_GROUP_COL = "UserId"
SPLIT_N_FOLDS = 10                   # fold 0 -> test, fold 1 -> val, folds 2-9 -> train (~80/10/10)
SPLIT_FILES = {name: PROCESSED_DIR / f"{name}.parquet" for name in ("train", "val", "test")}
# The test set is used ONCE, in Step 12. Never load SPLIT_FILES["test"] before that.


def set_seed(seed: int = SEED) -> None:
    """Make random results repeatable: Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)  # also seeds CUDA/MPS generators
    except ImportError:
        pass


def get_device():
    """Best available PyTorch device: CUDA GPU, Apple MPS, else CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ---------- TF-IDF (Step 6; n-gram range and min_df may be tuned with CV in Step 7) ----------
TFIDF_NGRAM_RANGE = (1, 2)        # unigrams + bigrams ("good", "not good")
TFIDF_MIN_DF = 5                  # ignore terms in fewer than 5 training reviews (typos, rare names)
TFIDF_MAX_FEATURES = 200_000      # keep the 200k most frequent terms (memory limit on 8 GB RAM)
# A token = a letter/digit followed by letters/digits/apostrophes: keeps "don't", "5", "i".
TFIDF_TOKEN_PATTERN = r"(?u)\b\w[\w']*\b"

# ---------- Classical models (Step 7) ----------
CV_FOLDS = 3          # StratifiedGroupKFold on train, grouped by UserId (same idea as the split)
CV_SELECT_METRIC = "pr_auc"   # threshold-free; the decision threshold is chosen in Step 8
# Chosen by grouped 3-fold CV on train (Step 7, selected on mean PR-AUC):
CLASSICAL_TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=2, max_features=None)
CLASSICAL_BEST_PARAMS = {
    "logreg": {"C": 8.0},
    "logreg_balanced": {"C": 32.0},
    "linear_svc_balanced": {"C": 1.0},
    "complement_nb": {"alpha": 0.1},
}

# Decision threshold for the classical model (Step 8): max F1 on validation for
# TF-IDF(1-2 gram, min_df=2) + logreg C=8. Value is written by code to reports/metrics.json
# under "step8_threshold_validation" -> read it from there, don't retype it.
CLASSICAL_FINAL_MODEL = "logreg"
CLASSICAL_THRESHOLD_RULE = "max_f1_validation"

# ---------- Deep learning data (Step 9) ----------
DL_TOKEN_PATTERN = r"[a-z0-9]+(?:'[a-z]+)?|[!?]"   # words (with "don't"), numbers, and ! ? as tokens
DL_MIN_FREQ = 5            # a word needs >= 5 occurrences in TRAIN to get its own id
DL_MAX_VOCAB = 50_000      # upper limit (incl. <pad>, <unk>)
DL_MAX_LEN_PERCENTILE = 95 # max sequence length = this percentile of TRAIN token lengths
DL_BATCH_SIZE = 128
PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1
VOCAB_FILE = PROCESSED_DIR / "vocab.json"

# ---------- Neural nets (Step 10+) ----------
DL_EMBED_DIM = 100
DL_LR = 1e-3               # Adam learning rate
DL_MAX_EPOCHS = {"meanpool": 15, "cnn": 10}
DL_PATIENCE = 2            # early stopping: stop after 2 epochs without val PR-AUC improvement
DL_SELECT_METRIC = "pr_auc"
DL_CNN_FILTERS = 100       # per kernel size
DL_CNN_KERNELS = (3, 4, 5)
DL_DROPOUT = 0.5

# ---------- Final test evaluation (Step 12) ----------
TEST_PREDICTIONS_FILE = PROCESSED_DIR / "test_predictions.parquet"   # written ONCE; re-runs reuse it

# ---------- Saved models (Step 13) ----------
CLASSICAL_MODEL_FILE = MODELS_DIR / "classical_tfidf_logreg.joblib"
CNN_STATE_FILE = MODELS_DIR / "cnn_state_dict.pt"
CNN_VOCAB_FILE = MODELS_DIR / "cnn_vocab.json"
CNN_CONFIG_FILE = MODELS_DIR / "cnn_config.json"
METADATA_FILE = MODELS_DIR / "metadata.json"
