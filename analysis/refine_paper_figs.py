"""Regenerate selected paper figures from cached mining tables.

The seed-stability panel was originally drawn as bars on a truncated y-axis.
This script redraws it as a point-and-line plot (appropriate for a zoomed
scale) and orders the per-class recall panel from hardest to easiest class
as stated in the manuscript caption.

Run:  python analysis/refine_paper_figs.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "_results_local" / "paper_outputs"
FIG = OUT / "figures"
PAPER_FIG = REPO / "paper" / "figures"

FOCUS = ["msstat_convnext", "dca_convnext", "gabor_convnext", "convnext_nano",
         "sym_convnext", "convnext_tiny", "kolam_hybrid"]
COLORS = plt.cm.tab20(np.linspace(0, 1, 12))
MODEL_STYLE = {
    "convnext_tiny": ("#2b6cb0", "o"),
    "dca_convnext": ("#2f9e44", "s"),
    "msstat_convnext": ("#e8590c", "^"),
}


def seed_plot() -> None:
    df = pd.read_csv(OUT / "tables" / "seed_stability_points.csv")
    df = df[df.model.isin(MODEL_STYLE)].copy()
    seed_order = [42, 7, 21]
    models = ["convnext_tiny", "dca_convnext", "msstat_convnext"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metric in zip(axes, ["acc", "f1"]):
        x = np.arange(len(seed_order))
        for model in models:
            sub = df[df.model == model].set_index("seed").loc[seed_order]
            color, marker = MODEL_STYLE[model]
            ax.plot(x, sub[metric].values, "-", color=color, lw=2.0, zorder=2)
            ax.plot(x, sub[metric].values, marker, color=color, ms=8,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3,
                    label=model)
            ax.axhline(sub[metric].mean(), color=color, ls=":", lw=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"seed {s}" for s in seed_order])
        ax.set_ylabel("accuracy (%)" if metric == "acc" else "macro-F1 (%)")
        vals = df[metric].values
        span = float(vals.max() - vals.min())
        ax.set_ylim(vals.min() - 0.3 * span, vals.max() + 0.3 * span)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_title("Accuracy")
    axes[1].set_title("Macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Seed sensitivity (dotted = three-seed mean)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for out in (FIG, PAPER_FIG):
        fig.savefig(out / "fig_seed_stability.png", dpi=220)
    plt.close(fig)


def per_class_plot() -> None:
    df = pd.read_csv(OUT / "tables" / "per_class_recall_ci.csv")
    sub_df = df[df.model.isin(FOCUS)]
    order = (sub_df.groupby("class")["recall"].mean()
             .sort_values(ascending=True).index.tolist())
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(FOCUS)
    for j, name in enumerate(FOCUS):
        s = sub_df[sub_df.model == name].set_index("class").loc[order]
        ax.errorbar(np.arange(len(order)) + (j - len(FOCUS) / 2) * width,
                    s["recall"], yerr=[s["recall"] - s["lo"], s["hi"] - s["recall"]],
                    fmt="o", ms=4, lw=1.4, capsize=2, label=name,
                    color=COLORS[j])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_xlabel("class (ordered by mean recall across the seven models)")
    ax.set_ylabel("per-class recall (%) with 95% Wilson CI")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    for out in (FIG, PAPER_FIG):
        fig.savefig(out / "fig_per_class_recall.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    seed_plot()
    per_class_plot()
    print("regenerated fig_seed_stability.png and fig_per_class_recall.png")
