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
