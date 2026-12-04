"""PyTorch models. Every model returns RAW LOGITS of shape [batch] (one number per review).

We use BCEWithLogitsLoss, which applies the sigmoid itself, so the model must NOT apply
a sigmoid. Probability of "negative" = torch.sigmoid(logit), only when we need it.
"""
import torch
from torch import nn

from reviews import config


class MeanPoolClassifier(nn.Module):
    """Model 1: embedding -> average of the word vectors (ignoring <pad>) -> linear layer -> 1 logit.

    Like a learned bag of words: word order is ignored, but word meanings are learned.
    """

    def __init__(self, vocab_size: int, embed_dim: int = config.DL_EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=config.PAD_ID)
        self.out = nn.Linear(embed_dim, 1)

    def forward(self, input_ids, lengths):
        emb = self.embedding(input_ids)                               # [B, L, D]
        mask = (input_ids != config.PAD_ID).unsqueeze(-1).float()     # [B, L, 1], 0 at padding
        mean = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # [B, D], average over real tokens only
        return self.out(mean).squeeze(-1)                             # [B] raw logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
