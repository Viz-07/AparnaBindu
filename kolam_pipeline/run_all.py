"""
One-command reproduction of the Kolam benchmark, in the canonical order.

    duplicates  ->  audit  ->  benchmark  ->  diagnostics  ->  statistics

Every number reported in the paper is produced by this chain from the raw image folders, so a
reviewer can re-run it and get the same artifacts. The heavy step (the nested k-fold benchmark)
needs a GPU (Colab); the rest is CPU-only. Everything is written into --out_dir, and each stage
records its inputs (see run_manifest.json written by the benchmark).

Run from the repository root:
    python -m kolam_pipeline.run_all --data_dir kolam_folders --out_dir kolam_results_final
    python -m kolam_pipeline.run_all --data_dir kolam_folders --out_dir kolam_results_final --skip_benchmark
        (re-run only the CPU analyses on an existing benchmark)
"""
import argparse
import subprocess
import sys
from pathlib import Path

try:  # Windows consoles default to cp1252 and cannot print the ✓ below
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from kolam_pipeline.models.custom_models import PAPER_ROSTER

DEFAULT_MODELS = list(PAPER_ROSTER)

# Repository root = the folder that contains the kolam_pipeline/ package.
REPO_ROOT = Path(__file__).resolve().parents[1]


def cuda_available() -> bool:
    """True if this interpreter can actually run torch on a GPU."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def run(module: str, *args):
    """Run one pipeline module as a subprocess (cwd = repo root so -m and relative paths work)."""
    cmd = [sys.executable, "-m", module, *[str(a) for a in args]]
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def complete_models(results_dir: Path, n_folds: int):
    """Model folders that have all n_folds prediction dumps (used for the paired statistics)."""
    names = []
    for d in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if len(list(d.glob("fold_*_data.npz"))) == n_folds:
            names.append(d.name)
    return names


def main():
    ap = argparse.ArgumentParser(description="Reproduce the full Kolam benchmark pipeline")
    ap.add_argument("--data_dir", default="kolam_folders")
    ap.add_argument("--out_dir", default="kolam_results_final")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--reference", default="convnext_tiny")
    ap.add_argument("--skip_benchmark", action="store_true",
                    help="Skip the (GPU) training step; only re-run the CPU analyses")
    ap.add_argument("--no_pretrained", action="store_true", help="Smoke test only (no weight download)")
    ap.add_argument("--no_save_weights", action="store_true",
                    help="Do not keep per-fold final weights (mid-fold resume checkpoints are always written)")
    ap.add_argument("--ckpt_every", type=int, default=5,
                    help="Mid-fold resume checkpoint interval in epochs (0 disables)")
    ap.add_argument("--require_cuda", action="store_true",
                    help="Fail fast instead of training on CPU (use whenever --skip_benchmark is off)")
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # 1. Detect near-duplicate / label-conflict clusters from the raw images.
    run("kolam_pipeline.duplicates.check_duplicates", "--data_dir", args.data_dir, "--out_dir", out)

    # 2. Adjudicate class-spanning clusters (keeps conservative grouping elsewhere).
    run("kolam_pipeline.duplicates.duplicate_audit", "--data_dir", args.data_dir,
        "--raw_groups_json", out / "duplicate_groups.json", "--out_dir", out)

    # 3. Train + evaluate every architecture under identical conditions (GPU).
    if not args.skip_benchmark:
        if args.require_cuda and not cuda_available():
            sys.exit("[x] --require_cuda was given but no CUDA device is available to this Python.\n"
                     "    In Colab: Runtime > Change runtime type > Hardware accelerator > GPU.\n"
                     "    Check `torch.cuda.is_available()` and `torch.version.cuda` (a CPU-only torch build\n"
                     "    reports cuda=None even on a GPU machine).")
        bench = ["kolam_pipeline.benchmark.kfold_benchmark", "--data_dir", args.data_dir,
                 "--output_dir", out, "--groups_json", out / "duplicate_groups.json",
                 "--models", *args.models, "--folds", args.folds,
                 "--ckpt_every", args.ckpt_every]
        if args.no_pretrained:
            bench.append("--no_pretrained")
        if not args.no_save_weights:
            bench.append("--save_weights")
        if args.require_cuda:
            bench.append("--require_cuda")
        run(*bench)

    # 4. Calibration / top-2 / supergroup diagnostics (CPU).
    if not any(out.glob("*/fold_*_data.npz")):
        sys.exit(f"[x] No benchmark predictions in {out}; run once without --skip_benchmark first.")
    run("kolam_pipeline.benchmark.diagnostics", "--results_dir", out, "--data_dir", args.data_dir)

    # 5. Paired statistics with Holm correction (CPU).
    done = complete_models(out, args.folds)
    if not done:
        sys.exit("[x] No model with a complete set of folds found; run without --skip_benchmark first.")
    ref = args.reference if args.reference in done else done[0]
    run("kolam_pipeline.benchmark.compare_models", "--results_dir", out,
        "--reference", ref, "--models", *done)

    print(f"\n[✓] Pipeline complete. All artifacts in: {out}")


if __name__ == "__main__":
    main()
