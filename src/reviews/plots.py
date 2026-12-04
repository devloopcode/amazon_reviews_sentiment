"""Plotting helpers. Every figure is saved to figures/ at dpi=150.

Colors are fixed per class in every plot: negative = orange, positive = blue.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files (works without a screen)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reviews import config

NEG_COLOR = "#f47230"   # negative class (label 1)
POS_COLOR = "#257de0"   # positive class (label 0)
NEUTRAL_COLOR = "#7a7a7a"
TEXT = "#191919"
TEXT_2 = "#666666"
CLASS_NAMES = {1: "negative (1-2 stars)", 0: "positive (4-5 stars)"}
CLASS_COLORS = {1: NEG_COLOR, 0: POS_COLOR}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
})


def save(fig, name: str):
    """Save a figure to figures/<name>.png (dpi from config) and return the path."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=config.FIG_DPI, bbox_inches="tight")
    return path


def class_balance(df: pd.DataFrame, title_suffix: str = "training set"):
    """Left: label counts with % labels. Right: original star distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})

    counts = df["label"].value_counts().reindex([0, 1])
    bars = ax1.bar([CLASS_NAMES[k] for k in counts.index], counts.values,
                   color=[CLASS_COLORS[k] for k in counts.index], width=0.6)
    for b, c in zip(bars, counts.values):
        ax1.annotate(f"{c:,}\n({100 * c / counts.sum():.1f}%)", (b.get_x() + b.get_width() / 2, c),
                     ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")
    ax1.set_title(f"Class balance ({title_suffix})")
    ax1.set_ylabel("Number of reviews")
    ax1.set_ylim(0, counts.max() * 1.18)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))

    stars = df["Score"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    colors = [NEG_COLOR, NEG_COLOR, NEUTRAL_COLOR, POS_COLOR, POS_COLOR]
    bars = ax2.bar([str(s) for s in stars.index], stars.values, color=colors, width=0.6)
    for b, c in zip(bars, stars.values):
        label = "removed\n(Step 3b)" if c == 0 else f"{c:,}\n({100 * c / stars.sum():.1f}%)"
        ax2.annotate(label, (b.get_x() + b.get_width() / 2, c), ha="center", va="bottom",
                     fontsize=9, xytext=(0, 3), textcoords="offset points", color=TEXT_2 if c == 0 else TEXT)
    ax2.set_title(f"Original star rating ({title_suffix})")
    ax2.set_xlabel("Stars")
    ax2.set_ylabel("Number of reviews")
    ax2.set_ylim(0, stars.max() * 1.18)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    fig.tight_layout()
    return fig


def length_by_class(words: pd.Series, labels: pd.Series, clip_at: float):
    """Histogram of review length (words) per class, as % of that class.

    Clipped at `clip_at` words: longer reviews are counted in the last bin.
    Each class is normalized to 100%, so the small negative class is not hidden.
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.linspace(0, clip_at, 41)
    for lab in (0, 1):
        w = words[labels == lab].clip(upper=clip_at)
        weights = np.full(len(w), 100 / len(w))
        ax.hist(w, bins=bins, weights=weights, histtype="step", linewidth=2,
                color=CLASS_COLORS[lab], label=f"{CLASS_NAMES[lab]} (median {words[labels == lab].median():.0f} words)")
    ax.set_title("Review length per class (training set)")
    ax.set_xlabel(f"Review length (words), clipped at {clip_at:.0f} (last bin = {clip_at:.0f}+)")
    ax.set_ylabel("% of reviews in the class")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def top_terms_by_class(neg: pd.Series, pos: pd.Series, title: str, xlabel: str = "Count (training set)"):
    """Two horizontal bar charts side by side: top terms for negative and positive reviews."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.28 * max(len(neg), len(pos)) + 1.4))
    for ax, s, lab in ((axes[0], neg, 1), (axes[1], pos, 0)):
        s = s.sort_values()
        ax.barh(s.index, s.values, color=CLASS_COLORS[lab], height=0.7)
        ax.set_title(CLASS_NAMES[lab].capitalize())
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:.0f}"))
    fig.suptitle(title, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return fig


def reviews_per_year(df: pd.DataFrame):
    """Top: reviews per year (stacked by class). Bottom: % negative per year (same x-axis)."""
    year = df["Datetime"].dt.year
    table = pd.crosstab(year, df["label"]).reindex(columns=[0, 1], fill_value=0)
    pct_neg = 100 * table[1] / table.sum(axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    x = table.index.astype(str)
    ax1.bar(x, table[0], color=POS_COLOR, label=CLASS_NAMES[0], width=0.7)
    ax1.bar(x, table[1], bottom=table[0], color=NEG_COLOR, label=CLASS_NAMES[1], width=0.7,
            edgecolor="white", linewidth=1)
    ax1.set_title("Reviews per year (training set)")
    ax1.set_ylabel("Number of reviews")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax1.legend(frameon=False, loc="upper left")

    ax2.plot(x, pct_neg.values, color=NEG_COLOR, linewidth=2, marker="o", markersize=5)
    ax2.set_ylabel("% negative")
    ax2.set_xlabel("Year (2012 ends on 2012-10-26)")
    ax2.set_ylim(0, max(40, pct_neg.max() * 1.15))
    fig.tight_layout()
    return fig, table, pct_neg


def model_comparison(table: pd.DataFrame, prevalence: float, baselines=("majority", "rule"), split_name="validation",
                     model_label: str = "TF-IDF model"):
    """F1 and PR-AUC per model (horizontal bars). Baselines in gray, on the same axes.

    table: index = model name, columns include 'f1' and 'pr_auc'.
    prevalence: share of negatives = PR-AUC of a random model (dashed line).
    """
    t = table.sort_values("pr_auc")
    colors = [NEUTRAL_COLOR if any(b in name for b in baselines) else POS_COLOR for name in t.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(t) + 1.6), sharey=True)
    for ax, col, title in ((axes[0], "f1", "F1 (negative class, default threshold)"), (axes[1], "pr_auc", "PR-AUC (negative class)")):
        bars = ax.barh(t.index, t[col], color=colors, height=0.6)
        for b, v in zip(bars, t[col]):
            ax.annotate(f"{v:.3f}", (v, b.get_y() + b.get_height() / 2), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.set_xlim(0, 1.08)
        ax.set_title(title)
        ax.set_xlabel(f"Score on {split_name} set (0 to 1)")
        ax.grid(axis="y", visible=False)
    axes[1].axvline(prevalence, color=TEXT_2, linestyle="--", linewidth=1)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=NEUTRAL_COLOR, label="baseline"), Patch(color=POS_COLOR, label=model_label),
                        Line2D([], [], color=TEXT_2, linestyle="--", label=f"random model PR-AUC = {prevalence:.3f}")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def pr_curve_with_thresholds(pr: pd.DataFrame, points: dict, prevalence: float, split_name="validation"):
    """Left: precision-recall curve with chosen points. Right: precision, recall, F1 vs threshold.

    pr: output of evaluate.pr_table. points: {label: threshold}.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(pr["recall"], pr["precision"], color=POS_COLOR, linewidth=2, label="logistic regression")
    ax1.axhline(prevalence, color=TEXT_2, linestyle="--", linewidth=1, label=f"random model (precision = {prevalence:.3f})")
    markers = ["o", "s", "D"]
    for (label, thr), mk in zip(points.items(), markers):
        row = pr.iloc[(pr["threshold"] - thr).abs().argmin()]
        ax1.plot(row["recall"], row["precision"], marker=mk, markersize=9, color=TEXT, linestyle="none",
                 markerfacecolor="white", markeredgewidth=2, label=f"{label}: t={thr:.2f} (P={row['precision']:.2f}, R={row['recall']:.2f})")
    ax1.set_xlim(0, 1.01); ax1.set_ylim(0, 1.03)
    ax1.set_xlabel("Recall (share of negative reviews caught)")
    ax1.set_ylabel("Precision (share of flags that are correct)")
    ax1.set_title(f"Precision-recall curve ({split_name})")
    ax1.legend(frameon=False, fontsize=8, loc="lower left")

    for col, color, style in (("precision", POS_COLOR, "-"), ("recall", NEG_COLOR, "-"), ("f1", TEXT, "--")):
        ax2.plot(pr["threshold"], pr[col], color=color, linestyle=style, linewidth=2, label=col)
    for (label, thr), mk in zip(points.items(), markers):
        ax2.axvline(thr, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax2.annotate(label, (thr, 0.03), rotation=90, fontsize=8, color=TEXT_2, xytext=(3, 0), textcoords="offset points")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.03)
    ax2.set_xlabel("Decision threshold (predicted probability of 'negative')")
    ax2.set_ylabel("Score (0 to 1)")
    ax2.set_title(f"Scores vs threshold ({split_name})")
    ax2.legend(frameon=False, loc="center right")
    fig.tight_layout()
    return fig


def top_coefficients(neg: pd.Series, pos: pd.Series):
    """Words pushing toward negative (orange, positive weights) and toward positive (blue)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.3 * max(len(neg), len(pos)) + 1.5))
    for ax, s, color, title in ((axes[0], neg.sort_values(), NEG_COLOR, "Push toward NEGATIVE"),
                                (axes[1], pos.abs().sort_values(), POS_COLOR, "Push toward POSITIVE")):
        ax.barh(s.index, s.values, color=color, height=0.7)
        ax.set_title(title)
        ax.set_xlabel("Size of logistic regression weight (|coefficient|)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Top 20 terms by logistic regression weight (TF-IDF 1-2 grams, trained on train)", fontweight="bold", color=TEXT)
    fig.tight_layout()
    return fig


def loss_curve(losses, title: str, log_y: bool = True):
    """Loss per training step (one series)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(losses) + 1), losses, color=POS_COLOR, linewidth=2)
    if log_y:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Training step (one update on the same 16 reviews)")
    ax.set_ylabel("Loss (BCE with logits)" + (", log scale" if log_y else ""))
    fig.tight_layout()
    return fig


def training_curves(history: pd.DataFrame, best_epoch: int, title: str):
    """Left: train vs validation loss per epoch. Right: train vs validation F1 (same y-scale).

    Train numbers come from a fixed train subset evaluated in eval mode, like validation.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    e = history["epoch"]
    for ax, tr, va, ylabel in ((ax1, "train_loss", "val_loss", "Loss (BCE with pos_weight)"),
                               (ax2, "train_f1", "val_f1", "F1, negative class (threshold 0.5)")):
        ax.plot(e, history[tr], color=POS_COLOR, linewidth=2, marker="o", markersize=5, label="train (subset)")
        ax.plot(e, history[va], color=NEG_COLOR, linewidth=2, marker="s", markersize=5, label="validation")
        ax.axvline(best_epoch, color=TEXT_2, linestyle="--", linewidth=1, label=f"best epoch ({best_epoch}, by val PR-AUC)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(e)
        ax.legend(frameon=False, fontsize=8)
    ax2.set_ylim(0, 1.0)   # full 0-1 scale: no truncated axis
    ax1.set_title("Loss per epoch")
    ax2.set_title("F1 per epoch")
    fig.suptitle(title, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return fig


SERIES = ["#257de0", "#6a4ce2"]   # model 1 / model 2 in comparison plots (not class colors)


def confusion_matrices(cms: dict, split_name="test"):
    """One 2x2 confusion matrix per model, with counts and % of the true class (row)."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#eef4fc", "#1f5fae"])
    fig, axes = plt.subplots(1, len(cms), figsize=(5.6 * len(cms), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        values = cm.to_numpy()
        row_pct = values / values.sum(axis=1, keepdims=True) * 100
        ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{values[i, j]:,}\n({row_pct[i, j]:.1f}% of row)", ha="center", va="center",
                        fontsize=10, color="white" if row_pct[i, j] > 60 else TEXT)
        ax.set_xticks([0, 1], ["predicted\nnegative", "predicted\npositive"])
        ax.set_yticks([0, 1], ["true\nnegative", "true\npositive"])
        ax.grid(False)
        ax.set_title(name, fontsize=11)
    fig.suptitle(f"Confusion matrices on the {split_name} set (thresholds chosen on validation)", fontweight="bold", color=TEXT)
    fig.tight_layout()
    return fig


def pr_curves_compare(curves: dict, prevalence: float, split_name="test"):
    """PR curves of several models on one axis, each with its chosen-threshold point.

    curves: {name: (pr_table DataFrame, chosen threshold)}
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for (name, (pr, thr)), color in zip(curves.items(), SERIES):
        ax.plot(pr["recall"], pr["precision"], color=color, linewidth=2, label=name)
        row = pr.iloc[(pr["threshold"] - thr).abs().argmin()]
        ax.plot(row["recall"], row["precision"], marker="o", markersize=9, color=color, markerfacecolor="white",
                markeredgewidth=2, linestyle="none",
                label=f"  threshold {thr:.2f}: P={row['precision']:.2f}, R={row['recall']:.2f}")
    ax.axhline(prevalence, color=TEXT_2, linestyle="--", linewidth=1, label=f"random model (precision = {prevalence:.3f})")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall (share of negative reviews caught)")
    ax.set_ylabel("Precision (share of flags that are correct)")
    ax.set_title(f"Precision-recall curves on the {split_name} set")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig
