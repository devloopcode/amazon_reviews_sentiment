"""Load the saved final models and predict / explain single reviews (used by the app and tests).

Probabilities are P(review is NEGATIVE). A review is flagged negative if P >= the threshold
chosen on validation (stored in models/metadata.json).
"""
import json

import joblib
import numpy as np
import torch

from reviews import config, dl_data, dl_models
from reviews.clean import clean_text


def load_metadata(path=config.METADATA_FILE) -> dict:
    return json.loads(path.read_text())


# ---------- Classical ----------
def load_classical(path=config.CLASSICAL_MODEL_FILE):
    return joblib.load(path)


def classical_proba(pipe, texts) -> np.ndarray:
    """P(negative) for raw texts. The same cleaning as training (HTML removed, whitespace) is applied."""
    return pipe.predict_proba([clean_text(t) for t in texts])[:, 1]


def explain_classical(pipe, text: str, top_k: int = 8) -> dict:
    """Terms in this review that pushed the prediction, as TF-IDF value x coefficient.

    Positive contribution -> toward NEGATIVE review; negative -> toward POSITIVE.
    """
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([clean_text(text)])
    if x.nnz == 0:
        return {"toward_negative": [], "toward_positive": []}
    names = vec.get_feature_names_out()[x.indices]
    contrib = x.data * clf.coef_[0][x.indices]
    order = np.argsort(contrib)
    neg = [(names[i], float(contrib[i])) for i in order[::-1][:top_k] if contrib[i] > 0]
    pos = [(names[i], float(contrib[i])) for i in order[:top_k] if contrib[i] < 0]
    return {"toward_negative": neg, "toward_positive": pos}


# ---------- CNN ----------
def load_cnn(device=None):
    """Rebuild the CNN from its config, load the state_dict and the vocabulary."""
    device = device or torch.device("cpu")
    cfg = json.loads(config.CNN_CONFIG_FILE.read_text())
    vocab = dl_data.Vocab.load(config.CNN_VOCAB_FILE)
    model = dl_models.CNNClassifier(cfg["vocab_size"], cfg["embed_dim"], cfg["n_filters"],
                                    tuple(cfg["kernel_sizes"]), cfg["dropout"])
    model.load_state_dict(torch.load(config.CNN_STATE_FILE, map_location=device))
    model.to(device).eval()
    return model, vocab, cfg


@torch.no_grad()
def cnn_proba(model, vocab, cfg, texts, device=None, batch_size: int = 256) -> np.ndarray:
    device = device or next(model.parameters()).device
    ds = dl_data.ReviewDataset([clean_text(t) for t in texts], np.zeros(len(texts)), vocab, cfg["max_len"])
    out = []
    for input_ids, lengths, _ in dl_data.make_loader(ds, shuffle=False, batch_size=batch_size):
        out.append(torch.sigmoid(model(input_ids.to(device), lengths)).cpu().numpy())
    return np.concatenate(out)
