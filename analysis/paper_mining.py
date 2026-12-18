"""Mine the completed Kolam benchmark into paper-ready figures and tables.

Inputs : the curated analysis bundle extracted to _results_local/kolam_analysis
         (models/*/fold_*_data.npz with labels/preds/probs/feats/test_idx),
         the raw dataset (kolam_folders) and duplicate_groups.json.
Outputs: _results_local/paper_figs/*.png + *.csv + mining_summary.md

Run:  python analysis/paper_mining.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.manifold import TSNE

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPO = Path(__file__).resolve().parents[1]
ANALYSIS = REPO / "_results_local" / "kolam_analysis"
MODELS_DIR = ANALYSIS / "models"
DATA_DIR = REPO / "kolam_folders"
GROUPS_JSON = ANALYSIS / "duplicate_groups.json"
OUT = REPO / "_results_local" / "paper_outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for _d in (OUT, FIG, TAB):
    _d.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

FOCUS = ["msstat_convnext", "dca_convnext", "gabor_convnext", "convnext_nano",
         "sym_convnext", "convnext_tiny", "kolam_hybrid"]
CLASSES = ["butterfly", "cow", "creeper", "elephant", "fish", "flower",
           "footprint", "geometric", "kambi", "loops", "om", "peacock"]
SUPERGROUPS = {
    "animal": {"butterfly", "cow", "elephant", "fish", "peacock"},
    "symbol": {"footprint", "om"},
    "geometric": {"geometric", "kambi", "loops"},
    "floral": {"creeper", "flower"},
}
CLASS_TO_GROUP = {c: g for g, cs in SUPERGROUPS.items() for c in cs}
PALETTE = plt.cm.tab20(np.linspace(0, 1, len(CLASSES)))
COLOR = {c: PALETTE[i] for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------- dataset order
def scan_dataset(data_root: Path):
    """Reproduce KolamFullDataset._scan_images ordering (class dirs sorted, files sorted)."""
    valid = {".jpg", ".jpeg", ".png", ".bmp"}
    subdirs = [d for d in sorted(data_root.iterdir()) if d.is_dir()]
    rel_paths, targets = [], []
    classes = sorted(d.name for d in subdirs)
    c2i = {c: i for i, c in enumerate(classes)}
    for c_dir in subdirs:
        for f in sorted(c_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid:
                rel_paths.append(f.relative_to(data_root).as_posix())
                targets.append(c2i[c_dir.name])
    return classes, np.array(targets), rel_paths


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def macro_f1(y, p, k):
    tp = np.bincount(y[y == p], minlength=k).astype(float)
    denom = np.bincount(p, minlength=k) + np.bincount(y, minlength=k)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0).mean() * 100)


# ---------------------------------------------------------------- load results
def load_all():
    models = {}
    ref_idx = None
    for mdir in sorted(MODELS_DIR.iterdir()):
        files = sorted(mdir.glob("fold_*_data.npz"), key=lambda p: int(p.stem.split("_")[1]))
        if len(files) != 5:
            print(f"[!] skipping {mdir.name}: {len(files)} folds")
            continue
        ys, ps, probs, idx, feats = [], [], [], [], []
        for f in files:
            d = np.load(f)
            ys.append(d["labels"]); ps.append(d["preds"])
            probs.append(d["probs"]); idx.append(d["test_idx"])
            feats.append(d["feats"])
        y = np.concatenate(ys); p = np.concatenate(ps)
        pr = np.concatenate(probs); ix = np.concatenate(idx)
        ft = np.concatenate(feats)
        if ref_idx is None:
            ref_idx = ix
        assert np.array_equal(ix, ref_idx), f"{mdir.name}: held-out order differs"
        models[mdir.name] = {"y": y, "p": p, "probs": pr, "idx": ix, "feats": ft}
    return models


# ---------------------------------------------------------------- 1. sanity + mining tables
def pooled_tables(models, targets, rel_paths, cluster_of):
    rows = []
    for name, m in models.items():
        y, p = m["y"], m["p"]
        correct = p == y
        # cross-supergroup error rate
        err = ~correct
        tg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in y])
        pg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in p])
        cross = float((tg[err] != pg[err]).mean() * 100) if err.any() else float("nan")
        rows.append({
            "model": name,
            "n": len(y),
            "accuracy": 100 * correct.mean(),
            "macro_f1": macro_f1(y, p, len(CLASSES)),
            "mean_conf": float(m["probs"].max(1).mean()),
            "cross_group_err_pct": cross,
            "errors": int(err.sum()),
        })
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(TAB / "pooled_summary.csv", index=False)

    # duplicate-cluster sanity inside pooled test sets
    sizes = np.bincount(cluster_of)
    n_multi = int((sizes > 1).sum())
    n_multi_imgs = int(sizes[sizes > 1].sum())
    return df, n_multi, n_multi_imgs


def confusion_pairs(models, top=12):
    lines = ["# Top confusion pairs (pooled held-out, all 5 folds)", ""]
    for name in FOCUS:
        m = models[name]
        y, p = m["y"], m["p"]
        pairs = Counter(zip(y[p != y].tolist(), p[p != y].tolist()))
        lines.append(f"## {name}")
        lines.append("| true | pred | count | % of model errors |")
        lines.append("| :--- | :--- | ---: | ---: |")
        n_err = int((p != y).sum())
        for (t, pr), c in pairs.most_common(top):
            lines.append(f"| {CLASSES[t]} | {CLASSES[pr]} | {c} | {100 * c / n_err:.1f}% |")
        lines.append("")
    (TAB / "confusion_pairs.md").write_text("\n".join(lines), encoding="utf-8")


def per_class_recall(models):
    rows = []
    for name, m in models.items():
        y, p = m["y"], m["p"]
        for ci, c in enumerate(CLASSES):
            k = int((y == ci).sum())
            hit = int(((y == ci) & (p == ci)).sum())
            r, lo, hi = wilson_ci(hit, k)
            rows.append({"model": name, "class": c, "support": k,
                         "recall": 100 * r, "lo": 100 * lo, "hi": 100 * hi})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "per_class_recall_ci.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    order = df.groupby("class")["recall"].mean().sort_values(ascending=True).index.tolist()
    width = 0.8 / len(FOCUS)
    for j, name in enumerate(FOCUS):
        sub = df[df.model == name].set_index("class").loc[order]
        ax.errorbar(np.arange(len(order)) + (j - len(FOCUS) / 2) * width,
                    sub["recall"], yerr=[sub["recall"] - sub["lo"], sub["hi"] - sub["recall"]],
                    fmt="o", ms=4, lw=1.4, capsize=2, label=name, color=PALETTE[j])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_xlabel("class (ordered by mean recall across the seven models)")
    ax.set_ylabel("per-class recall (%) with 95% Wilson CI")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_class_recall.png", dpi=200)
    plt.close(fig)
    return df


# ---------------------------------------------------------------- 2. selective prediction
def selective_prediction(models):
    rows, curves = [], {}
    for name, m in models.items():
        conf = m["probs"].max(1)
        correct = (m["p"] == m["y"]).astype(float)
        order = np.argsort(-conf)
        c_sorted, corr_sorted = conf[order], correct[order]
        n = len(c_sorted)
        cum_acc = np.cumsum(corr_sorted) / np.arange(1, n + 1)
        risk = 1 - cum_acc
        coverage = np.arange(1, n + 1) / n
        aurc = float(risk.mean())
        e_aurc = float((risk - (1 - np.sort(corr_sorted)[::-1].cumsum() / np.arange(1, n + 1))).mean())
        # review budget: the largest prefix of most-confident images whose
        # cumulative accuracy still meets the target (cum_acc is non-monotonic)
        def review_budget(target):
            hits = np.flatnonzero(cum_acc >= target)
            return float(coverage[hits[-1]]) if len(hits) else 0.0
        cov95 = review_budget(0.95)
        cov90 = review_budget(0.90)
        rows.append({"model": name, "accuracy": 100 * correct.mean(), "aurc": aurc,
                     "e_aurc": e_aurc, "coverage@acc95": 100 * cov95,
                     "coverage@acc90": 100 * cov90,
                     "risk@cov80": float(risk[int(0.8 * n) - 1]),
                     "n_auto@acc95": int(cov95 * n)})
        curves[name] = (coverage, risk)
    df = pd.DataFrame(rows).sort_values("aurc")
    df.to_csv(TAB / "selective_prediction.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for j, name in enumerate(FOCUS):
        cov, risk = curves[name]
        ax.plot(cov, risk, lw=1.8, label=name, color=PALETTE[j])
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.text(0.99, 0.052, "95% accuracy (5% error)", fontsize=8, color="0.35",
            ha="right", va="bottom")
    ax.set_xlabel("coverage (fraction of images auto-accepted)")
    ax.set_ylabel("error rate on accepted images")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.22)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_risk_coverage.png", dpi=220)
    plt.close(fig)
    return df


# ---------------------------------------------------------------- 3. misclassification gallery
def misclass_gallery(models, targets, rel_paths, cluster_of, per_model=8):
    """One diverse, deduplicated gallery of confident errors for the focus model."""
    name = "msstat_convnext"
    m = models[name]
    conf = m["probs"].max(1)
    wrong = np.where(m["p"] != m["y"])[0]
    order = wrong[np.argsort(-conf[wrong])]
    seen_clusters, picked = set(), []
    for i in order:
        cl = cluster_of[m["idx"][i]]
        if cl in seen_clusters:
            continue
        seen_clusters.add(cl)
        picked.append(i)
        if len(picked) >= per_model:
            break
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    for ax, i in zip(axes.ravel(), picked):
        cl_i = int(cluster_of[m["idx"][i]])
        img_path = DATA_DIR / rel_paths[int(m["idx"][i])]
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{CLASSES[m['y'][i]]} → {CLASSES[m['p'][i]]}  ({conf[i]:.2f})",
                     fontsize=9, color="firebrick")
        ax.axis("off")
        rows.append({"model": name, "image": rel_paths[int(m["idx"][i])],
                     "true": CLASSES[m["y"][i]], "pred": CLASSES[m["p"][i]],
                     "confidence": float(conf[i]), "cluster": cl_i})
    for ax in axes.ravel()[len(picked):]:
        ax.axis("off")
    fig.suptitle(f"{name}: confident held-out misclassifications (one per duplicate cluster)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig_misclass_gallery.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TAB / "misclass_gallery_msstat.csv", index=False)


# ---------------------------------------------------------------- 4. cost / accuracy Pareto
def parse_benchmark_table():
    text = (ANALYSIS / "reports" / "benchmark_table.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        mm = re.match(r"\|\s*\*{0,2}([\w\d_]+)\*{0,2}\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|"
                      r"\s*([\d.]+)\s*±\s*([\d.]+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|", line)
        if mm:
            rows.append({"model": mm.group(1), "res": int(mm.group(2)),
                         "params_m": float(mm.group(3)), "latency_ms": float(mm.group(4)),
                         "acc": float(mm.group(5)), "acc_sd": float(mm.group(6)),
                         "f1": float(mm.group(7)), "f1_sd": float(mm.group(8))})
    return pd.DataFrame(rows)


def pareto_plot(df):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for _, r in df.iterrows():
        emphasise = r["model"] in ("convnext_nano", "msstat_convnext", "convnext_tiny")
        ax.scatter(r["params_m"], r["acc"], s=90 if emphasise else 45,
                   zorder=3, color=COLOR.get(r["model"], "steelblue")
                   if r["model"] in COLOR else "steelblue",
                   edgecolor="k" if emphasise else "none", linewidths=0.8)
        ax.annotate(r["model"], (r["params_m"], r["acc"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7.5)
    # Pareto frontier (max accuracy for given params)
    df2 = df.sort_values("params_m")
    front = [df2.iloc[0]]
    for _, r in df2.iloc[1:].iterrows():
        if r["acc"] > front[-1]["acc"]:
            front.append(r)
    fx = [r["params_m"] for r in front]; fy = [r["acc"] for r in front]
    ax.step(fx, fy, where="post", color="grey", lw=1.2, ls="--", alpha=0.8, zorder=1)
    ax.set_xlabel("parameters (M)")
    ax.set_ylabel("held-out accuracy (%)")
    ax.grid(alpha=0.3)
    ax.set_xlim(2.5, 37.5)
    ax.set_ylim(24, 88.5)
    # fan out labels for the crowded 27-29 M cluster; annotate others in place
    offsets = {
        "convnext_nano":   ((16.0, 86.1), None),
        "convnext_tiny":   ((24.0, 86.8), (27.8, 84.1)),
        "msstat_convnext": ((30.2, 87.4), (28.1, 85.8)),
        "dca_convnext":    ((30.2, 86.5), (27.9, 85.6)),
        "gabor_convnext":  ((30.2, 85.6), (27.9, 85.4)),
        "sym_convnext":    ((30.2, 84.7), (27.9, 85.1)),
        "taxo_convnext":   ((30.2, 83.8), (27.9, 85.0)),
        "kolam_hybrid":    ((30.2, 82.6), (32.0, 83.9)),
        "convnext_tiny_224": ((30.2, 81.4), (27.8, 83.0)),
        "vit_small":       ((21.2, 81.8), None),
        "efficientnet_b4": ((16.0, 78.5), None),
        "dcam_net":        ((20.5, 75.5), None),
        "efficientnet_b0": ((4.6, 66.0), None),
        "multiscale_dcca": ((9.5, 28.6), None),
    }
    # clear initial annotations, then draw the curved packed layout
    ax.clear()
    ax.grid(alpha=0.3)
    ax.set_xlabel("parameters (M)"); ax.set_ylabel("held-out accuracy (%)")
    ax.set_xlim(2.5, 37.5); ax.set_ylim(24, 88.5)
    ax.step(fx, fy, where="post", color="grey", lw=1.2, ls="--", alpha=0.8, zorder=1)
    for _, r in df.iterrows():
        emphasise = r["model"] in ("msstat_convnext", "convnext_nano", "sym_convnext")
        ax.scatter(r["params_m"], r["acc"], s=100 if emphasise else 45,
                   zorder=3, color=COLOR.get(r["model"], "steelblue")
                   if r["model"] in COLOR else "steelblue",
                   edgecolor="k" if emphasise else "none", linewidths=0.8)
        tpos, tail = offsets.get(r["model"], ((r["params_m"] + 0.4, r["acc"] + 0.7), None))
        ax.annotate(r["model"], xy=(tail if tail is not None else (r["params_m"], r["acc"])),
                    xytext=tpos, textcoords="data", fontsize=7.5,
                    arrowprops=(dict(arrowstyle="-", color="0.55", lw=0.6,
                                     shrinkA=1.5, shrinkB=3)
                                if tail is not None else None),
                    va="center", ha="left" if tpos[0] >= r["params_m"] or tail else "right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pareto_cost_accuracy.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- 5. seed stability
def seed_stability():
    text = (ANALYSIS / "reports" / "seed_summary.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        mm = re.match(r"\|\s*(\w+)\s*\|\s*(\S+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
        if mm and mm.group(2) in ("kolam_results_final", "kolam_results_final_seed7",
                                  "kolam_results_final_seed21"):
            seed = {"kolam_results_final": 42, "kolam_results_final_seed7": 7,
                    "kolam_results_final_seed21": 21}[mm.group(2)]
            rows.append({"model": mm.group(1), "seed": seed,
                         "acc": float(mm.group(3)), "f1": float(mm.group(4))})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "seed_stability_points.csv", index=False)
    three = [m for m in ("convnext_tiny", "dca_convnext", "msstat_convnext")
             if m in set(df.model)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    seed_order = [42, 7, 21]
    style = {
        "convnext_tiny": ("#2b6cb0", "o"),
        "dca_convnext": ("#2f9e44", "s"),
        "msstat_convnext": ("#e8590c", "^"),
    }
    for ax, metric in zip(axes, ["acc", "f1"]):
        x = np.arange(len(seed_order))
        for model in three:
            sub = df[df.model == model].set_index("seed").loc[seed_order]
            color, marker = style[model]
            ax.plot(x, sub[metric].values, "-", color=color, lw=2.0, zorder=2)
            ax.plot(x, sub[metric].values, marker, color=color, ms=8,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3,
                    label=model)
            ax.axhline(sub[metric].mean(), color=color, ls=":", lw=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"seed {s}" for s in seed_order])
        ax.set_ylabel("accuracy (%)" if metric == "acc" else "macro-F1 (%)")
        vals = df[df.model.isin(three)][metric].values
        span = float(vals.max() - vals.min())
        ax.set_ylim(vals.min() - 0.3 * span, vals.max() + 0.3 * span)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_title("Accuracy"); axes[1].set_title("Macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Seed sensitivity (dotted = three-seed mean)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig_seed_stability.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- 6. calibration
def calibration(models):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rows = []
    for j, name in enumerate(FOCUS):
        m = models[name]
        conf = m["probs"].max(1)
        correct = (m["p"] == m["y"]).astype(float)
        # match diagnostics.py: 15 equal-width bins on top-1 confidence
        edges = np.linspace(0.0, 1.0, 16)
        bins = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, 14)
        accs, confs = [], []
        ece = 0.0
        for b in range(15):
            sel = bins == b
            if sel.sum() == 0:
                continue
            accs.append(correct[sel].mean()); confs.append(conf[sel].mean())
            ece += sel.sum() / len(conf) * abs(correct[sel].mean() - conf[sel].mean())
        rows.append({"model": name, "ece_10bin": ece})
        axes[0].plot(confs, accs, "o-", lw=1.5, ms=4, label=name, color=PALETTE[j])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_xlabel("predicted confidence"); axes[0].set_ylabel("observed accuracy")
    axes[0].set_title("reliability (top-1 confidence)")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)

    df = pd.read_csv(ANALYSIS / "reports" / "diagnostics_metrics.csv")
    sub = df[df.model.isin(FOCUS)].set_index("model").loc[FOCUS]
    x = np.arange(len(FOCUS))
    axes[1].bar(x - 0.2, sub["ece"], 0.4, label="ECE", color=PALETTE[0])
    axes[1].bar(x + 0.2, sub["brier"], 0.4, label="Brier", color=PALETTE[1])
    axes[1].set_xticks(x); axes[1].set_xticklabels(FOCUS, rotation=30, ha="right", fontsize=8)
    axes[1].set_title("calibration metrics"); axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_calibration.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TAB / "calibration_recomputed.csv", index=False)


# ---------------------------------------------------------------- 7. t-SNE
def tsne_panels(models, targets):
    for name in ["convnext_tiny", "msstat_convnext"]:
        feats = models[name]["feats"]
        if feats.shape[0] != len(targets):
            print(f"[!] tsne skipped for {name}: feats {feats.shape}")
            continue
        emb = TSNE(n_components=2, perplexity=30, init="pca",
                   random_state=0).fit_transform(feats)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        for ci, c in enumerate(CLASSES):
            sel = models[name]["y"] == ci
            ax.scatter(emb[sel, 0], emb[sel, 1], s=6, color=COLOR[c], label=c, alpha=0.75, lw=0)
        ax.set_title(f"t-SNE of penultimate features — {name}")
        ax.legend(fontsize=7, markerscale=1.6, ncol=2, loc="best", framealpha=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(FIG / f"fig_tsne_{name}.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------- 8. cross-group error bar
def supergroup_errors(models):
    names = sorted(models)
    vals = []
    for name in names:
        m = models[name]
        err = m["p"] != m["y"]
        tg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in m["y"]])
        pg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in m["p"]])
        vals.append(100 * (tg[err] != pg[err]).mean())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(names, vals, color="steelblue", edgecolor="k", linewidth=0.4)
    ax.axhline(75, color="grey", ls=":", lw=1)
    ax.set_ylabel("errors that cross a supergroup (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_cross_supergroup_errors.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 9. pooled confusion + delta recall
def confusion_fig(models):
    import seaborn as sns
    names = ["convnext_tiny", "msstat_convnext"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, name in zip(axes, names):
        m = models[name]
        cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=float)
        np.add.at(cm, (m["y"], m["p"]), 1)
        cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        sns.heatmap(cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1,
                    xticklabels=CLASSES, yticklabels=CLASSES,
                    cbar_kws={"shrink": 0.8}, square=True,
                    annot=True, fmt=".2f", annot_kws={"size": 6})
        ax.set_title(f"{name} (row-normalised, pooled held-out)")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_confusion_pooled.png", dpi=200)
    plt.close(fig)


def delta_recall_fig(models):
    a = models["msstat_convnext"]; b = models["convnext_tiny"]
    rows = []
    for ci, c in enumerate(CLASSES):
        for tag, m in (("msstat", a), ("tiny", b)):
            k = int((m["y"] == ci).sum())
            hit = int(((m["y"] == ci) & (m["p"] == ci)).sum())
            rows.append({"class": c, "model": tag, "recall": 100 * hit / max(k, 1), "support": k})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="class", columns="model", values="recall").loc[CLASSES]
    piv["delta"] = piv["msstat"] - piv["tiny"]
    piv.to_csv(TAB / "delta_recall_msstat_vs_tiny.csv")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [COLOR[c] for c in CLASSES]
    ax.bar(CLASSES, piv["delta"], color=colors, edgecolor="k", linewidth=0.4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Δ recall: msstat − convnext_tiny (pp)")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_delta_recall_msstat_vs_tiny.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    classes, targets, rel_paths = scan_dataset(DATA_DIR)
    assert classes == CLASSES, classes
    mapping = json.loads(GROUPS_JSON.read_text(encoding="utf-8"))
    next_id = 10_000_000
    cluster_of = np.empty(len(rel_paths), dtype=np.int64)
    for i, pth in enumerate(rel_paths):
        if pth in mapping:
            cluster_of[i] = int(mapping[pth])
        else:
            next_id += 1
            cluster_of[i] = next_id

    print("[*] loading 14 models x 5 folds ...")
    models = load_all()
    print(f"[+] loaded {len(models)} models, N={len(next(iter(models.values()))['y'])} pooled images")

    df, n_multi, n_multi_imgs = pooled_tables(models, targets, rel_paths, cluster_of)
    print(df.to_string(index=False))
    print(f"[i] {n_multi} duplicate clusters ({n_multi_imgs} images) in the pooled test set")

    confusion_pairs(models)
    per_class_recall(models)
    sel = selective_prediction(models)
    print("\nselective prediction:")
    print(sel.to_string(index=False))
    misclass_gallery(models, targets, rel_paths, cluster_of)
    pareto_plot(parse_benchmark_table())
    seed_stability()
    calibration(models)
    supergroup_errors(models)
    print("[*] t-SNE (2 models, ~2-4 min) ...")
    tsne_panels(models, targets)
    confusion_fig(models)
    delta_recall_fig(models)

    print(f"\n[+] all outputs written to {OUT}")


if __name__ == "__main__":
    main()
