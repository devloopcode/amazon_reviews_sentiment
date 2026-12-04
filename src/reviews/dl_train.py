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


# ---------- Full training loop (Step 11) ----------
import time

import numpy as np
import pandas as pd

from reviews import config, evaluate


@torch.no_grad()
def predict(model, loader, loss_fn, device):
    """Eval mode + no gradients: mean loss, probabilities of "negative", true labels."""
    model.eval()
    losses, probs, labels = [], [], []
    for input_ids, lengths, y in loader:
        input_ids, y = input_ids.to(device), y.to(device)
        logits = model(input_ids, lengths)
        losses.append(loss_fn(logits, y).item() * len(y))
        probs.append(torch.sigmoid(logits).cpu())
        labels.append(y.cpu())
    y_all = torch.cat(labels).numpy()
    return sum(losses) / len(y_all), torch.cat(probs).numpy(), y_all


def fit(model, train_loader, val_loader, train_eval_loader, loss_fn, optimizer, device,
        max_epochs: int, patience: int, run_name: str, select_metric: str = config.DL_SELECT_METRIC):
    """Train with early stopping on a VALIDATION metric; keep the best checkpoint.

    Each epoch: one pass over train (model.train()), then evaluation (model.eval(),
    no_grad) on a fixed train subset and on validation. Per-epoch numbers are written to
    reports/training_logs/<run_name>.csv; the best weights to models/<run_name>_best.pt.
    """
    config.TRAINING_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = config.TRAINING_LOGS_DIR / f"{run_name}.csv"
    ckpt_path = config.MODELS_DIR / f"{run_name}_best.pt"
    history, best, best_epoch, bad_epochs = [], -np.inf, 0, 0
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        running = []
        for input_ids, lengths, y in train_loader:
            input_ids, y = input_ids.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(input_ids, lengths), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at epoch {epoch}: check lr, labels, inputs")
            loss.backward()
            optimizer.step()
            running.append(loss.item())
        train_time = time.time() - t0

        tr_loss, tr_p, tr_y = predict(model, train_eval_loader, loss_fn, device)
        va_loss, va_p, va_y = predict(model, val_loader, loss_fn, device)
        tr_m = evaluate.binary_metrics(tr_y, (tr_p >= 0.5).astype(int), tr_p)
        va_m = evaluate.binary_metrics(va_y, (va_p >= 0.5).astype(int), va_p)
        row = {"epoch": epoch, "train_running_loss": np.mean(running),
               "train_loss": tr_loss, "val_loss": va_loss,
               "train_f1": tr_m["f1"], "val_f1": va_m["f1"],
               "train_pr_auc": tr_m["pr_auc"], "val_pr_auc": va_m["pr_auc"],
               "val_precision": va_m["precision"], "val_recall": va_m["recall"],
               "epoch_seconds": round(time.time() - t0, 1), "train_seconds": round(train_time, 1)}
        improved = va_m[select_metric] > best
        if improved:
            best, best_epoch, bad_epochs = va_m[select_metric], epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
        row["best_so_far"] = improved
        history.append(row)
        pd.DataFrame(history).round(5).to_csv(log_path, index=False)
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f} | "
              f"train F1 {tr_m['f1']:.4f} | val F1 {va_m['f1']:.4f} | val PR-AUC {va_m['pr_auc']:.4f} | "
              f"{row['epoch_seconds']:.0f}s" + ("  <- best" if improved else ""))
        if bad_epochs >= patience:
            print(f"Early stopping: no val {select_metric} improvement for {patience} epochs.")
            break
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return pd.DataFrame(history), best_epoch, ckpt_path
