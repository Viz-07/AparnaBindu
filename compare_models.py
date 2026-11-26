"""
Paired statistical comparison of the benchmarked models (numpy / scipy only, no GPU).

Reads fold_k_data.npz from every model folder in --results_dir (written by kfold_benchmark.py),
pools the held-out predictions of all folds (every image is predicted exactly once, by a model
that never trained on it), and reports for each model:

  * pooled accuracy / macro-F1 with a 95% bootstrap CI,
  * per-fold macro-F1 mean ± std (as in the main table),
  * paired comparison against --reference: bootstrap CI of the macro-F1 difference
    (same resampled images for both models) and an exact McNemar test on per-image correctness.

Interpretation guide: if the CI of a difference contains 0 (or McNemar p > 0.05), the data do
not support calling one model better than the other.  Bootstrap treats images as independent;
if near-duplicates remain in the data the CIs are too narrow (run check_duplicates.py).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def macro_f1(y, p, k):
    tp = np.bincount(y[y == p], minlength=k).astype(float)
    denom = np.bincount(p, minlength=k) + np.bincount(y, minlength=k)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def load_model(model_dir: Path):
    files = sorted(model_dir.glob("fold_*_data.npz"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        return None
    ys, ps, idx, fold_f1 = [], [], [], []
    for f in files:
        d = np.load(f)
        if "preds" not in d.files:
            return None  # produced by an older script version
        ys.append(d["labels"]); ps.append(d["preds"]); idx.append(d["test_idx"])
    k = int(max(np.concatenate(ys).max(), np.concatenate(ps).max())) + 1
    for y, p in zip(ys, ps):
        fold_f1.append(macro_f1(y, p, k) * 100)
    return {"y": np.concatenate(ys), "p": np.concatenate(ps), "idx": np.concatenate(idx),
            "fold_f1": np.array(fold_f1), "k": k, "n_folds": len(files)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="benchmark_results_v2")
    ap.add_argument("--reference", default="convnext_tiny", help="Model every other model is compared against")
    ap.add_argument("--models", nargs="+", default=None, help="Only compare these model folders (skip unfinished ones)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.results_dir)
    models = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if args.models and d.name not in args.models:
            continue
        m = load_model(d)
        if m is not None:
            models[d.name] = m
    if not models:
        raise SystemExit("No fold_*_data.npz with predictions found. Re-run kfold_benchmark.py (v2).")

    names = list(models)
    ref_idx = models[names[0]]["idx"]
    for n in names[1:]:
        if not np.array_equal(models[n]["idx"], ref_idx):
            raise SystemExit(f"{n} was evaluated on different held-out images/order than {names[0]}; "
                             "paired comparison is invalid (different seed, folds or groups).")
    y = models[names[0]]["y"]
    k = models[names[0]]["k"]
    N = len(y)
    ref = args.reference if args.reference in models else names[0]

    rng = np.random.default_rng(args.seed)
    boot = rng.integers(0, N, size=(args.n_boot, N))  # SAME resamples for every model -> paired

    stats = {}
    for n, m in models.items():
        correct = (m["p"] == y)
        f1_boot = np.array([macro_f1(y[b], m["p"][b], k) for b in boot]) * 100
        acc_boot = correct[boot].mean(axis=1) * 100
        stats[n] = {"correct": correct, "f1_boot": f1_boot, "acc_boot": acc_boot,
                    "acc": correct.mean() * 100, "f1": macro_f1(y, m["p"], k) * 100}

    lines = [
        f"### Pooled held-out performance, N = {N} images (95% bootstrap CI, {args.n_boot} resamples)",
        "",
        "| Model | Accuracy (%) | Macro-F1 (%) | Per-fold macro-F1 (mean ± std) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for n in names:
        s, m = stats[n], models[n]
        a_lo, a_hi = np.percentile(s["acc_boot"], [2.5, 97.5])
        f_lo, f_hi = np.percentile(s["f1_boot"], [2.5, 97.5])
        lines.append(f"| {n} | {s['acc']:.2f} [{a_lo:.2f}, {a_hi:.2f}] | {s['f1']:.2f} [{f_lo:.2f}, {f_hi:.2f}] | "
                     f"{m['fold_f1'].mean():.2f} ± {m['fold_f1'].std(ddof=1) if len(m['fold_f1']) > 1 else 0:.2f} |")

    lines += ["", f"### Paired comparison against `{ref}`", "",
              "| Model | Δ macro-F1 (pts) [95% CI] | Δ accuracy (pts) | McNemar b / c | McNemar p | Verdict |",
              "| :--- | :---: | :---: | :---: | :---: | :--- |"]
    for n in names:
        if n == ref:
            continue
        d_f1 = stats[n]["f1_boot"] - stats[ref]["f1_boot"]
        lo, hi = np.percentile(d_f1, [2.5, 97.5])
        b = int((stats[ref]["correct"] & ~stats[n]["correct"]).sum())   # ref right, model wrong
        c = int((~stats[ref]["correct"] & stats[n]["correct"]).sum())   # ref wrong, model right
        p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
        if lo > 0 and p < 0.05:
            verdict = "better than reference"
        elif hi < 0 and p < 0.05:
            verdict = "worse than reference"
        else:
            verdict = "no reliable difference"
        lines.append(f"| {n} | {stats[n]['f1'] - stats[ref]['f1']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                     f"{stats[n]['acc'] - stats[ref]['acc']:+.2f} | {b} / {c} | {p:.3g} | {verdict} |")
    lines += ["", "Note: with several models compared against one reference, apply a multiple-comparison "
              "correction (e.g. Holm) before claiming any single difference is significant."]

    report = "\n".join(lines)
    print(report)
    (root / "model_comparison.md").write_text(report)
    print(f"\n[+] Saved {root / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
