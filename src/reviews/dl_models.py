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


class CNNClassifier(nn.Module):
    """Model 2: embedding -> 1D convolutions (kernel sizes 3, 4, 5) -> ReLU -> max over time
    (padding masked out) -> dropout -> linear -> 1 logit.

    Each convolution filter slides over the review and acts like a learned n-gram detector
    (e.g. it can fire on "not worth it" wherever it appears). Max-pooling keeps the strongest
    match per filter. Dropout fights overfitting.
    """

    def __init__(self, vocab_size: int, embed_dim: int = config.DL_EMBED_DIM,
                 n_filters: int = config.DL_CNN_FILTERS, kernel_sizes=config.DL_CNN_KERNELS,
                 dropout: float = config.DL_DROPOUT):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=config.PAD_ID)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, n_filters, k) for k in self.kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(n_filters * len(self.kernel_sizes), 1)

    def forward(self, input_ids, lengths):
        k_max = max(self.kernel_sizes)
        if input_ids.shape[1] < k_max:  # a batch of very short reviews: pad so every kernel fits
            input_ids = nn.functional.pad(input_ids, (0, k_max - input_ids.shape[1]), value=config.PAD_ID)
        h = self.embedding(input_ids).transpose(1, 2)            # [B, D, L]
        pooled = []
        for k, conv in zip(self.kernel_sizes, self.convs):
            c = torch.relu(conv(h))                              # [B, F, L-k+1]
            n_valid = (lengths.to(c.device) - k + 1).clamp(min=1)  # windows that start inside the real text
            mask = torch.arange(c.shape[2], device=c.device)[None, :] < n_valid[:, None]
            c = c.masked_fill(~mask[:, None, :], float("-inf"))  # ignore windows made only of padding
            pooled.append(c.max(dim=2).values)                   # [B, F]
        return self.out(self.dropout(torch.cat(pooled, dim=1))).squeeze(-1)
