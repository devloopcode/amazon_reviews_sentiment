"""Training helpers (the full training loop with early stopping comes in Step 11)."""
import math

import torch


def train_step(model, batch, loss_fn, optimizer, device) -> float:
    """One update: zero_grad -> forward -> loss -> backward -> step. Returns the loss value."""
    input_ids, lengths, labels = (t.to(device) for t in batch)
    model.train()
    optimizer.zero_grad()                      # forget the gradients of the previous step
    logits = model(input_ids, lengths)         # forward pass: raw logits [B]
    loss = loss_fn(logits, labels)             # BCEWithLogitsLoss: float labels, same shape
    loss.backward()                            # compute gradients
    optimizer.step()                           # update the weights
    return loss.item()


@torch.no_grad()
def batch_loss(model, batch, loss_fn, device) -> float:
    """Loss on one batch without training (eval mode, no gradients)."""
    input_ids, lengths, labels = (t.to(device) for t in batch)
    model.eval()
    return loss_fn(model(input_ids, lengths), labels).item()


def expected_initial_loss(p_negative: float, pos_weight: float = 1.0) -> dict:
    """Reference values for BCE with logits.

    - all logits = 0 (prob 0.5 for everyone): each example costs ln 2; with pos_weight the
      negative-class (label 1) examples cost pos_weight * ln 2.
    - best constant guess (always predict prob = p_negative): the class-balance entropy,
      what a model that learned ONLY the class balance would reach (without pos_weight).
    """
    p = p_negative
    return {
        "all logits 0, no pos_weight": math.log(2),
        "all logits 0, with pos_weight": math.log(2) * (pos_weight * p + (1 - p)),
        "best constant guess, no pos_weight": -(p * math.log(p) + (1 - p) * math.log(1 - p)),
    }
