"""Metrics for the negative class (label 1) and saving them to reports/metrics.json."""
import json

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score)

from reviews import config


def binary_metrics(y_true, y_pred, scores=None) -> dict:
    """Precision, recall, F1 for the negative class (label 1), PR-AUC from scores, accuracy for reference.

    y_pred: 0/1 predictions at some threshold. scores: higher = more likely negative
    (a probability or a decision value); needed for PR-AUC, which looks at all thresholds.
    """
    out = {
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "pr_auc": average_precision_score(y_true, scores) if scores is not None else np.nan,
        "accuracy": accuracy_score(y_true, y_pred),
        "predicted_negative": int(np.sum(y_pred)),
    }
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in out.items()}


def save_metrics(key: str, value) -> None:
    """Write value under `key` in reports/metrics.json (other keys are kept)."""
    path = config.METRICS_FILE
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


# ---------- Threshold choice (validation only) ----------
def pr_table(y_true, scores) -> "pd.DataFrame":
    """Precision, recall and F1 for every possible threshold (from the PR curve)."""
    import pandas as pd
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, scores, pos_label=1)
    p, r = precision[:-1], recall[:-1]          # the last point has no threshold
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return pd.DataFrame({"threshold": thresholds, "precision": p, "recall": r, "f1": f1})


def threshold_max_f1(y_true, scores) -> float:
    """Threshold with the highest F1 for the negative class."""
    t = pr_table(y_true, scores)
    return float(t.loc[t["f1"].idxmax(), "threshold"])


def threshold_for_recall(y_true, scores, min_recall: float) -> float:
    """Highest threshold that still reaches `min_recall` (= best precision at that recall)."""
    t = pr_table(y_true, scores)
    ok = t[t["recall"] >= min_recall]
    return float(ok["threshold"].max())


def confusion(y_true, y_pred) -> "pd.DataFrame":
    """2x2 confusion matrix with readable labels (negative class = 1)."""
    import pandas as pd
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
    return pd.DataFrame(cm, index=["true negative review (1)", "true positive review (0)"],
                        columns=["predicted negative (1)", "predicted positive (0)"])
