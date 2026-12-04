"""Tokenizer, vocabulary (built from TRAIN only), Dataset, collate_fn and DataLoaders."""
import json
import re
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from reviews import config

_TOKEN_RE = re.compile(config.DL_TOKEN_PATTERN)


# ---------- Tokenizer ----------
def tokenize(text: str) -> list:
    """Lowercase, then split into words / numbers / '!' / '?'.

    "Not good!! Don't buy." -> ['not', 'good', '!', '!', "don't", 'buy']
    """
    return _TOKEN_RE.findall(text.lower())


# ---------- Vocabulary ----------
class Vocab:
    """Maps tokens <-> integer ids. id 0 = <pad>, id 1 = <unk> (unknown word)."""

    def __init__(self, itos: list, meta: dict = None):
        self.itos = list(itos)                         # id -> token
        self.stoi = {t: i for i, t in enumerate(self.itos)}  # token -> id
        self.meta = meta or {}
        assert self.itos[config.PAD_ID] == config.PAD and self.itos[config.UNK_ID] == config.UNK

    @classmethod
    def build(cls, token_lists, min_freq: int = config.DL_MIN_FREQ, max_size: int = config.DL_MAX_VOCAB,
              built_from: str = "train"):
        """Count tokens in the given (TRAINING) texts; keep those with count >= min_freq,
        most frequent first, up to max_size ids in total (including <pad> and <unk>)."""
        counts = Counter(tok for toks in token_lists for tok in toks)
        kept = [t for t, c in sorted(counts.items(), key=lambda x: (-x[1], x[0])) if c >= min_freq]
        kept = kept[: max_size - 2]
        meta = {"built_from": built_from, "n_texts": len(token_lists), "min_freq": min_freq,
                "max_size": max_size, "distinct_tokens_seen": len(counts),
                "total_tokens": sum(counts.values()),
                "tokens_covered": sum(counts[t] for t in kept)}
        return cls([config.PAD, config.UNK] + kept, meta)

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: list) -> list:
        """Tokens -> ids; unknown tokens -> <unk> id."""
        return [self.stoi.get(t, config.UNK_ID) for t in tokens]

    def save(self, path=config.VOCAB_FILE):
        path.write_text(json.dumps({"itos": self.itos, "meta": self.meta}))

    @classmethod
    def load(cls, path=config.VOCAB_FILE):
        d = json.loads(path.read_text())
        return cls(d["itos"], d["meta"])


def choose_max_len(token_lengths, percentile: int = config.DL_MAX_LEN_PERCENTILE) -> int:
    """Max sequence length = a percentile of TRAINING token lengths (rounded up)."""
    return int(np.ceil(np.percentile(token_lengths, percentile)))


# ---------- Dataset ----------
class ReviewDataset(Dataset):
    """Holds every review as token ids (already truncated to max_len) + its label.

    To save memory, all ids are stored in ONE int32 array with start offsets,
    instead of one Python list per review.
    """

    def __init__(self, texts, labels, vocab: Vocab, max_len: int):
        encoded = [vocab.encode(tokenize(t))[:max_len] for t in texts]  # truncate: keep the first max_len tokens
        lengths = np.array([max(len(e), 1) for e in encoded], dtype=np.int64)
        self.ids = np.concatenate([np.array(e if e else [config.UNK_ID], dtype=np.int32) for e in encoded])
        self.offsets = np.concatenate([[0], np.cumsum(lengths)])
        self.labels = np.asarray(labels, dtype=np.float32)
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[self.offsets[i]: self.offsets[i + 1]], self.labels[i]


def collate_fn(batch):
    """Pad a list of (ids, label) to the longest review IN THIS BATCH.

    Returns:
      input_ids: LongTensor [batch, longest]  (0 = <pad>)
      lengths:   LongTensor [batch]           (real length before padding)
      labels:    FloatTensor [batch]          (1.0 = negative, 0.0 = positive)
    """
    lengths = torch.tensor([len(ids) for ids, _ in batch], dtype=torch.long)
    input_ids = torch.full((len(batch), int(lengths.max())), config.PAD_ID, dtype=torch.long)
    for row, (ids, _) in enumerate(batch):
        input_ids[row, : len(ids)] = torch.from_numpy(ids.astype(np.int64))
    labels = torch.tensor([lab for _, lab in batch], dtype=torch.float32)
    return input_ids, lengths, labels


def make_loader(dataset: ReviewDataset, shuffle: bool, batch_size: int = config.DL_BATCH_SIZE,
                seed: int = config.SEED) -> DataLoader:
    """DataLoader. Shuffle the TRAIN loader only; the seeded generator makes the order repeatable."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn,
                      generator=generator, num_workers=0)


def prepare_datasets(splits=("train", "val")):
    """Load the saved vocabulary (built from train in Step 9), recompute max_len from TRAIN
    token lengths (deterministic), and build ReviewDatasets for the requested splits."""
    import pandas as pd

    vocab = Vocab.load()
    frames = {s: pd.read_parquet(config.SPLIT_FILES[s], columns=["text", "label"]) for s in splits}
    train_text = frames["train"]["text"] if "train" in frames else \
        pd.read_parquet(config.SPLIT_FILES["train"], columns=["text"])["text"]
    max_len = choose_max_len(train_text.map(lambda t: len(tokenize(t))))
    datasets = {s: ReviewDataset(f["text"], f["label"], vocab, max_len) for s, f in frames.items()}
    return vocab, max_len, datasets
