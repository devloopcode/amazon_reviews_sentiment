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


def model_comparison(table: pd.DataFrame, prevalence: float, baselines=("majority", "rule"), split_name="validation"):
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
    fig.legend(handles=[Patch(color=NEUTRAL_COLOR, label="baseline"), Patch(color=POS_COLOR, label="TF-IDF model"),
                        Line2D([], [], color=TEXT_2, linestyle="--", label=f"random model PR-AUC = {prevalence:.3f}")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
