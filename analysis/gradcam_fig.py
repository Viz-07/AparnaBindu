"""Grad-CAM comparison figures across models (FestivalNet-style), computed on held-out images.

Same-image comparison within each group: every model in a group is evaluated on the SAME
images, taken from the held-out fold whose weights exist locally for all group members.

  group fold1 : convnext_tiny, msstat_convnext, kolam_hybrid      (model_fold_1.pth)
  group fold4 : sym_convnext, taxo_convnext, dca_convnext,
                gabor_convnext, convnext_nano                     (model_fold_4.pth)

Images: 4 class-diverse images that every model in the group classifies correctly
(kambi / om / butterfly / geometric) + 1 disagreement image (>=1 model wrong).
CAM is computed for each model's own predicted class.

Run:  python analysis/gradcam_fig.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import albumentations as A
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from kolam_pipeline.benchmark.kfold_benchmark import build_model  # noqa: E402
from analysis.paper_mining import scan_dataset, CLASSES  # noqa: E402

ANALYSIS = REPO / "_results_local" / "kolam_analysis"
MODELS_DIR = ANALYSIS / "models"
WEIGHTS = REPO / "_results_local" / "weights"
DATA_DIR = REPO / "kolam_folders"
FIG = REPO / "_results_local" / "paper_outputs" / "figures"
TAB = REPO / "_results_local" / "paper_outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

GROUPS = [
    {"fold": 1, "name": "fold1", "models": ["convnext_tiny", "msstat_convnext", "kolam_hybrid"]},
    {"fold": 4, "name": "fold4", "models": ["sym_convnext", "taxo_convnext", "dca_convnext",
                                            "gabor_convnext", "convnext_nano"]},
]
PICK_CLASSES = ["kambi", "om", "butterfly", "geometric"]
N_DIVerse = len(PICK_CLASSES)
IMGSIZE = 380

torch.set_num_threads(max(1, os.cpu_count() - 1))


def target_module(model):
    """Last spatial stage: plain timm baseline -> model.stages_3; custom/hybrid -> backbone.
    Handles both timm layouts (nested `stages` Sequential and flat `stages_N` FeatureListNet)."""
    owner = model.backbone if hasattr(model, "backbone") else model
    stage_mods = [m for n, m in owner.named_children() if n.startswith("stages")]
    if stage_mods:
        return stage_mods[-1]
    raise RuntimeError(f"no stages* child found on {type(owner).__name__}")


def make_transform():
    return A.Compose([
        A.LongestMaxSize(max_size=IMGSIZE, p=1.0),
        A.PadIfNeeded(min_height=IMGSIZE, min_width=IMGSIZE, border_mode=0, fill=0, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def gradcam(model, x):
    acts = {}

    def hook(_m, _i, out):
        out.retain_grad()
        acts["a"] = out

    h = target_module(model).register_forward_hook(hook)
    logits = model(x)
    cls = int(logits.argmax(1).item())
    model.zero_grad(set_to_none=True)
    logits[0, cls].backward()
    h.remove()
    A_ = acts["a"]
    w = A_.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * A_).sum(dim=1))[0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = F.interpolate(cam[None, None], size=(IMGSIZE, IMGSIZE),
                        mode="bilinear", align_corners=False)[0, 0].detach().numpy()
    probs = torch.softmax(logits[0], 0).detach().numpy()
    return cls, float(probs[cls]), cam


def denorm(x):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (x[0] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def main():
    classes, targets, rel_paths = scan_dataset(DATA_DIR)
    tf = make_transform()

    # load per-fold predictions for every model in every group
    fold_preds = {}   # (group_idx, model) -> dict(idx, y, p, conf)
    loaded = {}
    for gi, g in enumerate(GROUPS):
        for mname in g["models"]:
            d = np.load(MODELS_DIR / mname / f"fold_{g['fold']}_data.npz")
            probs = d["probs"]
            fold_preds[(gi, mname)] = {
                "idx": d["test_idx"], "y": d["labels"], "p": d["preds"],
                "conf": probs.max(1),
            }

    rows_csv = []
    for gi, g in enumerate(GROUPS):
        names = g["models"]
        fp = {m: fold_preds[(gi, m)] for m in names}
        idx = fp[names[0]]["idx"]
        y = fp[names[0]]["y"]
        assert all(np.array_equal(fp[m]["idx"], idx) for m in names)

        all_correct = np.all([fp[m]["p"] == y for m in names], axis=0)
        any_wrong = ~all_correct
        minconf = np.min([np.where(fp[m]["p"] == y, fp[m]["conf"], -1) for m in names], axis=0)

        chosen = []
        for cname in PICK_CLASSES:
            ci = classes.index(cname)
            cand = np.where(all_correct & (y == ci))[0]
            if not len(cand):
                cand = np.where(all_correct)[0]  # fall back to any jointly-correct image
            chosen.append(int(cand[np.argmax(minconf[cand])]))
        wrong_cand = np.where(any_wrong)[0]
        if len(wrong_cand):
            # most confidently-wrong image across the group
            wrong_conf = np.max([np.where(fp[m]["p"] != y, fp[m]["conf"], -1) for m in names], axis=0)
            chosen.append(int(wrong_cand[np.argmax(wrong_conf[wrong_cand])]))
        chosen = sorted(set(chosen))[: N_DIVese if False else (N_DIVerse + 1)]

        n_models = len(names)
        fig, axes = plt.subplots(n_models + 1, len(chosen),
                                 figsize=(3.1 * len(chosen), 3.0 * (n_models + 1)))
        axes = np.atleast_2d(axes)
        for ci_col, i_local in enumerate(chosen):
            img_path = DATA_DIR / rel_paths[int(idx[i_local])]
            pil = np.array(__import__("PIL.Image", fromlist=["Image"]).open(img_path).convert("RGB"))
            x = tf(image=pil)["image"].unsqueeze(0)
            true_c = CLASSES[int(y[i_local])]

            ax = axes[0, ci_col]
            ax.imshow(pil)
            ax.set_title(f"true: {true_c}", fontsize=10)
            ax.axis("off")

            for ri, mname in enumerate(names, start=1):
                model = loaded.setdefault(mname, None)
                if model is None:
                    model = build_model(mname, len(classes), pretrained=False)
                    sd = torch.load(WEIGHTS / mname / f"model_fold_{g['fold']}.pth",
                                    map_location="cpu", weights_only=True)
                    model.load_state_dict(sd, strict=True)
                    model.eval()
                    loaded[mname] = model
                cls, conf, cam = gradcam(model, x)
                pred_c = CLASSES[cls]
                ok = cls == int(y[i_local])
                ax = axes[ri, ci_col]
                ax.imshow(denorm(x))
                ax.imshow(cam, cmap="jet", alpha=0.45)
                ax.set_title(f"{mname}\n{pred_c} ({conf:.2f})" + ("" if ok else "  ✗"),
                             fontsize=8, color="firebrick" if not ok else "k")
                ax.axis("off")
                rows_csv.append({"group": g["name"], "fold": g["fold"],
                                 "image": rel_paths[int(idx[i_local])], "true": true_c,
                                 "model": mname, "pred": pred_c,
                                 "confidence": round(conf, 4), "correct": ok})

        fig.suptitle(f"Grad-CAM on held-out fold {g['fold']} images (same images for all "
                     f"models in the group; CAM of each model's own predicted class)",
                     fontsize=12, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.975])
        fig.savefig(FIG / f"fig_gradcam_{g['name']}.png", dpi=180)
        plt.close(fig)
        print(f"[+] wrote fig_gradcam_{g['name']}.png")

    import pandas as pd
    pd.DataFrame(rows_csv).to_csv(TAB / "gradcam_chosen_images.csv", index=False)
    print(f"[+] all Grad-CAM outputs written ({len(rows_csv)} cells)")


if __name__ == "__main__":
    main()
