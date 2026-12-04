"""Tests for src/reviews/dl_data.py: vocabulary from train only, padding and shapes."""
import pandas as pd
import pytest
import torch

from reviews import config, dl_data

TRAIN = ["the tea is good", "the tea is not good", "good tea", "great tea"]
VAL = ["the coffee is good"]           # "coffee" never appears in TRAIN


def toy_vocab(min_freq=1, max_size=100):
    return dl_data.Vocab.build([dl_data.tokenize(t) for t in TRAIN], min_freq=min_freq, max_size=max_size)


def test_tokenize_keeps_negations_and_marks():
    assert dl_data.tokenize("Not good!! Don't buy.") == ["not", "good", "!", "!", "don't", "buy"]


def test_special_tokens_first():
    v = toy_vocab()
    assert v.itos[config.PAD_ID] == config.PAD and v.itos[config.UNK_ID] == config.UNK


def test_vocab_built_from_train_only():
    v = toy_vocab()
    assert "coffee" not in v.stoi
    ids = v.encode(dl_data.tokenize(VAL[0]))
    assert ids[1] == config.UNK_ID                    # "coffee" -> <unk>
    assert config.UNK_ID not in v.encode(dl_data.tokenize(TRAIN[0]))


def test_min_freq_and_max_size():
    v = toy_vocab(min_freq=2)
    assert "not" not in v.stoi and "great" not in v.stoi   # each appears once
    assert "tea" in v.stoi
    assert len(toy_vocab(max_size=4)) == 4                 # <pad>, <unk> + 2 most frequent


def test_collate_padding_shapes_and_truncation():
    v = toy_vocab()
    ds = dl_data.ReviewDataset(["good tea", "the tea is not good at all"], [0, 1], v, max_len=5)
    ids, lengths, labels = dl_data.collate_fn([ds[0], ds[1]])
    assert ids.shape == (2, 5)                     # padded to the longest (truncated) review
    assert lengths.tolist() == [2, 5]
    assert ids[0, 2:].tolist() == [config.PAD_ID] * 3
    assert (ids[1] != config.PAD_ID).all()
    assert ids.dtype == torch.long and labels.dtype == torch.float32 and labels.shape == (2,)


def test_train_loader_reproducible_and_val_not_shuffled():
    v = toy_vocab()
    texts = [f"tea {'good ' * (i % 5)}" for i in range(50)]
    ds = dl_data.ReviewDataset(texts, [i % 2 for i in range(50)], v, max_len=10)
    a = next(iter(dl_data.make_loader(ds, shuffle=True, batch_size=8)))[2]
    b = next(iter(dl_data.make_loader(ds, shuffle=True, batch_size=8)))[2]
    assert torch.equal(a, b)
    val_labels = next(iter(dl_data.make_loader(ds, shuffle=False, batch_size=8)))[2]
    assert val_labels.tolist() == [float(i % 2) for i in range(8)]


@pytest.mark.skipif(not config.VOCAB_FILE.exists(), reason="vocab.json not created yet (Step 9)")
def test_saved_vocab_was_built_from_train():
    v = dl_data.Vocab.load()
    n_train = len(pd.read_parquet(config.SPLIT_FILES["train"], columns=["label"]))
    assert v.meta["built_from"] == "train"
    assert v.meta["n_texts"] == n_train
    assert len(v) <= config.DL_MAX_VOCAB
