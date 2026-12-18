"""
Nested 5-Fold Cross-Validation Benchmark for Kolam classification  (protocol v2)
================================================================================

Protocol (identical for every architecture):
  * Outer loop : stratified K-fold over ALL images (train/val/test folders are pooled).
                 The held-out fold is touched ONLY once per fold, after training, for the
                 reported metrics.  It is never used for early stopping or model selection.
  * Inner split: ~15% of each outer-training portion is held out as an inner validation set.
                 It drives early stopping (patience) and best-checkpoint selection (macro-F1).
  * Same optimiser, schedule, warm-up, label smoothing, class weights, drop-out / drop-path,
    batch size, seed and splits for every model.  Only the architecture differs.
  * Optional duplicate-aware splitting (--groups_json from the duplicate check) so that
    near-identical scraped images never straddle train / test.
  * Per-fold and mid-fold checkpointing: re-running the same command resumes after a Colab
    disconnect (mid-fold resume state is written every --ckpt_every epochs).

Saved per fold: confusion matrix, penultimate features, true labels, predictions, class
probabilities and the held-out indices (so compare_models can run paired statistics).
"""

import sys
import os
import time
import json
import random
import pickle
import hashlib
import argparse
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, roc_curve, auc, f1_score,
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import timm

from kolam_pipeline.data.kolam_dataset import KolamAugmentationPolicy
from kolam_pipeline.data.kolam_splits import (
    dataset_fingerprint, groups_fingerprint, load_groups, make_inner_split, make_outer_splits,
)
from kolam_pipeline.models.kolam_hybrid_model import KolamConvNeXtViT
from kolam_pipeline.models.custom_models import build_custom_model, PAPER_ROSTER, DEPRECATED_NAMES

try:  # Windows consoles default to cp1252 and cannot print ± / ✓
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROTOCOL_VERSION = "v2-nested"

# Regularisation shared by every pretrained baseline (the hybrid keeps its own internal
# transformer dropout, but its head dropout / drop-path are set to the same values).
HEAD_DROP = 0.2
DROP_PATH = 0.1


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(obj, path: Path) -> None:
    """Write a checkpoint via a temp file so a disconnect cannot leave a half-written .pth."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# -------------------------------------------------------------
# Dataset (cached in RAM, deterministic ordering)
# -------------------------------------------------------------
class KolamFullDataset(Dataset):
    """
    Scans and pre-loads/caches images to avoid disk I/O bottlenecks.
    """
    def __init__(self, data_root: str, img_size: int = 380, preload: bool = True):
        self.data_root = Path(data_root)
        self.img_size = img_size
        self.aug_policy = KolamAugmentationPolicy(img_size=img_size)
        
        self.samples = []
        self.classes = []
        self._scan_images()
        
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for i, c in enumerate(self.classes)}
        self.targets = [s[1] for s in self.samples]

        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        self.val_transform = A.Compose([
            A.LongestMaxSize(max_size=img_size, p=1.0),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, fill=0, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # Preload into RAM if requested (~3000 images is < 1.5 GB in memory).
        # Decoding 3.2k images straight off Drive costs minutes, and every model cell
        # would pay it again, so the decoded arrays are cached on local disk.
        self.preloaded_images = []
        if preload:
            cache_path = self._preload_cache_path()
            cached = False
            if cache_path.exists():
                try:
                    t0 = time.time()
                    with open(cache_path, "rb") as fh:
                        self.preloaded_images = pickle.load(fh)
                    if len(self.preloaded_images) == len(self.samples):
                        cached = True
                        print(f"[+] Preloaded {len(self.preloaded_images)} images from cache "
                              f"in {time.time() - t0:.1f}s: {cache_path}")
                    else:
                        print(f"[!] Preload cache holds {len(self.preloaded_images)} images, "
                              f"expected {len(self.samples)}; rebuilding.")
                        self.preloaded_images = []
                except Exception as exc:
                    print(f"[!] Preload cache unusable ({exc}); rebuilding.")
                    self.preloaded_images = []

            if not cached:
                print(f"[*] Preloading {len(self.samples)} images into memory for maximum GPU throughput...")
                t0 = time.time()
                for i, (fpath, _, _) in enumerate(self.samples, 1):
                    with Image.open(fpath) as img:
                        img = img.convert("RGB")
                        w, h = img.size
                        scale = img_size / max(w, h)
                        if scale < 1.0:  # downscale once; the pipeline resizes to img_size anyway
                            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
                        self.preloaded_images.append(np.array(img))
                    if i % 250 == 0 or i == len(self.samples):
                        elapsed = time.time() - t0
                        remaining = elapsed / i * (len(self.samples) - i)
                        print(f"    {i}/{len(self.samples)} decoded "
                              f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s left)", flush=True)
                print("[+] Preloading complete!")
                self._write_preload_cache(cache_path)
        else:
            self.preloaded_images = None

    @staticmethod
    def _preload_cache_root() -> Path:
        """Local (non-Drive) scratch dir for the decoded-image cache."""
        root = os.environ.get("KOLAM_PRELOAD_CACHE")
        if root:
            return Path(root)
        return Path(tempfile.gettempdir()) / "kolam_preload_cache"

    def _preload_cache_path(self) -> Path:
        """One cache file per (image list, resolution). Never shared across resolutions."""
        h = hashlib.sha1()
        h.update(f"v1|img_size={self.img_size}|n={len(self.samples)}".encode("utf-8"))
        for fpath, _, _ in self.samples:
            h.update(Path(fpath).relative_to(self.data_root).as_posix().encode("utf-8"))
        return self._preload_cache_root() / f"preload_{self.img_size}_{h.hexdigest()[:12]}.pkl"

    def _write_preload_cache(self, cache_path: Path) -> None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(cache_path.name + ".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(self.preloaded_images, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache_path)
            size_mb = cache_path.stat().st_size / 2**20
            print(f"[+] Cached decoded images ({size_mb:.0f} MB) -> {cache_path}")
        except Exception as exc:  # a cache is an optimisation; never fail the run for it
            print(f"[!] Could not write preload cache ({exc}); continuing without it.")

    def _scan_images(self):
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        subdirs = [d for d in sorted(self.data_root.iterdir()) if d.is_dir()]
        has_splits = any(d.name in ["train", "val", "test"] for d in subdirs)
        
        found_classes = set()
        if has_splits:
            for split_name in ["train", "val", "test"]:
                split_path = self.data_root / split_name
                if not split_path.exists():
                    continue
                for c_dir in sorted(split_path.iterdir()):
                    if c_dir.is_dir():
                        found_classes.add(c_dir.name)
            self.classes = sorted(list(found_classes))
            class_to_idx = {c: i for i, c in enumerate(self.classes)}
            
            for split_name in ["train", "val", "test"]:
                split_path = self.data_root / split_name
                if not split_path.exists():
                    continue
                for c_dir in sorted(split_path.iterdir()):
                    if c_dir.is_dir():
                        c_idx = class_to_idx[c_dir.name]
                        for f in sorted(c_dir.iterdir()):
                            if f.suffix.lower() in valid_exts:
                                self.samples.append((f, c_idx, c_dir.name))
        else:
            self.classes = sorted([d.name for d in subdirs])
            class_to_idx = {c: i for i, c in enumerate(self.classes)}
            for c_dir in subdirs:
                c_idx = class_to_idx[c_dir.name]
                for f in sorted(c_dir.iterdir()):
                    if f.suffix.lower() in valid_exts:
                        self.samples.append((f, c_idx, c_dir.name))

    def __len__(self):
        return len(self.samples)

    def get_image(self, idx: int) -> Tuple[np.ndarray, int, str]:
        if self.preloaded_images is not None:
            image = self.preloaded_images[idx]
            _, c_idx, c_name = self.samples[idx]
        else:
            fpath, c_idx, c_name = self.samples[idx]
            with Image.open(fpath) as img:
                image = np.array(img.convert("RGB"))
        return image, c_idx, c_name


class FoldDataset(Dataset):
    """Wraps subset indices and applies training or validation transforms."""
    def __init__(self, base_dataset: KolamFullDataset, indices: List[int], is_train: bool):
        self.base = base_dataset
        self.indices = indices
        self.is_train = is_train

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        image, c_idx, c_name = self.base.get_image(idx)
        
        if self.is_train:
            transform = self.base.aug_policy.get_policy(c_name)
        else:
            transform = self.base.val_transform

        augmented = transform(image=image)
        return augmented["image"], c_idx


# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------
# Explicit per-model input resolution (the 224 resolution control must stay exactly 224).
_INPUT_SIZES = {
    # baselines in the paper roster
    "convnext_tiny": 380, "convnext_tiny_224": 224, "convnext_nano": 380,
    "vit_small": 384, "efficientnet_b0": 224, "efficientnet_b4": 380,
    # showcase hybrid
    "kolam_hybrid": 380,
    # prior-work re-implementations
    # multiscale_dcca: 224 (its Fig. 1 grid starts at 224).  dcam_net: 380 because EfficientNet-B4
    # is ImageNet-pretrained at 380; its 7x7 DCAM representation is enforced by adaptive pooling
    # (Table 2), so the attention stage is the same at either resolution.
    "multiscale_dcca": 224, "dcam_net": 380,
    # in-house designs
    "sym_convnext": 380, "msstat_convnext": 380, "gabor_convnext": 380,
    "taxo_convnext": 380, "dca_convnext": 380, "kolamnext_full": 380,
    # legacy names kept buildable for old notebooks / shell history
    "festivalnet_style": 224, "kolamnetv2_style": 380,
    "convnext_atto": 380, "efficientnet_b1": 240, "swin_tiny": 224,
    "aparnabindu": 380, "aparnabindu_nano": 380, "aparnabindu_atto": 380,
    "aparnabindu_vitinit": 380,
}

# timm model names for the plain baselines.
_TIMM_ALIASES = {
    "convnext_tiny": "convnext_tiny", "convnext_nano": "convnext_nano", "convnext_atto": "convnext_atto",
    "convnext_tiny_224": "convnext_tiny",
    "vit_small": "vit_small_patch16_384", "swin_tiny": "swin_tiny_patch4_window7_224",
    "efficientnet_b0": "efficientnet_b0", "efficientnet_b1": "efficientnet_b1",
    "efficientnet_b4": "efficientnet_b4",
}

# hybrid variants differ only by their backbone width.
_HYBRID_BACKBONES = {
    "kolam_hybrid": "convnext_tiny",
    # legacy aliases (old result folders / shell history)
    "aparnabindu": "convnext_tiny", "aparnabindu_nano": "convnext_nano", "aparnabindu_atto": "convnext_atto",
}


def get_model_input_size(model_name: str) -> int:
    """Per-model input resolution (kept explicit so the 224 resolution control is exact)."""
    name = model_name.lower()
    if name in _INPUT_SIZES:
        return _INPUT_SIZES[name]
    # tolerant fallbacks for ad-hoc names
    if "swin" in name:
        return 224
    if "convnext" in name:
        return 380
    if "vit" in name:
        return 384
    if "b4" in name:
        return 380
    if "b1" in name:
        return 240
    if "b0" in name:
        return 224
    return 380


def extract_penultimate_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled pre-classifier features. timm models: forward_head(pre_logits=True), which is
    correct for NHWC (Swin), token (ViT) and NCHW (CNN) outputs alike. Hybrid: fused vector."""
    if hasattr(model, "get_parameter_groups"):
        return model.forward_features(x)
    return model.forward_head(model.forward_features(x), pre_logits=True)


def benchmark_model_speed(model: nn.Module, device: torch.device, input_size=(1, 3, 380, 380)) -> Tuple[float, float, float]:
    model.eval()
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    dummy_input = torch.randn(*input_size, device=device)
    
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
            
    if device.type == "cuda":
        torch.cuda.synchronize()
        
    iters = 30
    start = time.time()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(dummy_input)
            if device.type == "cuda":
                torch.cuda.synchronize()
    total_time = time.time() - start
    
    latency_ms = (total_time / iters) * 1000
    fps = iters / total_time
    return total_params, latency_ms, fps


# -------------------------------------------------------------
# Model construction (equal regularisation for all baselines)
# -------------------------------------------------------------
def _timm(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    return timm.create_model(
        name, pretrained=pretrained, num_classes=num_classes,
        drop_rate=HEAD_DROP, drop_path_rate=DROP_PATH,
    )


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    name = DEPRECATED_NAMES.get(model_name.lower(), model_name.lower())
    # 1. custom / re-implemented architectures (see models/custom_models.py)
    custom = build_custom_model(name, num_classes, pretrained, HEAD_DROP, DROP_PATH)
    if custom is not None:
        return custom
    # 2. plain timm baselines
    if name in _TIMM_ALIASES:
        return _timm(_TIMM_ALIASES[name], num_classes, pretrained)
    # 3. legacy / tolerant matching
    if name in _HYBRID_BACKBONES:
        return KolamConvNeXtViT(
            num_classes=num_classes, backbone_name=_HYBRID_BACKBONES[name],
            head_dropout=HEAD_DROP, drop_path_rate=DROP_PATH, pretrained=pretrained,
        )
    if "hybrid" in name or "aparnabindu" in name:
        return KolamConvNeXtViT(
            num_classes=num_classes, backbone_name="convnext_tiny",
            head_dropout=HEAD_DROP, drop_path_rate=DROP_PATH, pretrained=pretrained,
        )
    if "convnext" in name:
        return _timm("convnext_tiny", num_classes, pretrained)
    if "vit" in name:
        try:
            return _timm("vit_small_patch16_384", num_classes, pretrained)
        except Exception:
            return _timm("vit_small_patch16_224", num_classes, pretrained)
    if "swin" in name:
        return _timm("swin_tiny_patch4_window7_224", num_classes, pretrained)
    if "efficientnet_b1" in name or "efficient_b1" in name:
        return _timm("efficientnet_b1", num_classes, pretrained)
    if "efficientnet_b4" in name or "efficient_b4" in name:
        return _timm("efficientnet_b4", num_classes, pretrained)
    raise ValueError(f"Unknown model architecture: {model_name}")


def build_optimizer(model: nn.Module, lr: float, head_lr_mult: float, weight_decay: float):
    """Same rule for every model: pretrained body at `lr`, newly initialised layers at
    `lr * head_lr_mult`.  For the hybrid, 'new layers' = projection + ViT blocks + head."""
    head_lr = lr * head_lr_mult
    if hasattr(model, "get_parameter_groups"):
        return AdamW(model.get_parameter_groups(backbone_lr=lr, head_lr=head_lr, weight_decay=weight_decay))
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head = [p for p in model.parameters() if id(p) in head_ids]
    body = [p for p in model.parameters() if id(p) not in head_ids]
    return AdamW([
        {"params": body, "lr": lr, "weight_decay": weight_decay},
        {"params": head, "lr": head_lr, "weight_decay": weight_decay},
    ])


def build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    if 0 < warmup_epochs < epochs:
        return SequentialLR(
            optimizer,
            [LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs),
             CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-7)],
            milestones=[warmup_epochs],
        )
    return CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)


def _fit_size(images: torch.Tensor, size: int) -> torch.Tensor:
    if images.shape[-1] != size or images.shape[-2] != size:
        images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
    return images


# -------------------------------------------------------------
# Diagnostic plots (fold 1)
# -------------------------------------------------------------
def plot_learning_curves(history: Dict[str, list], model_name: str, save_path: Path, best_epoch: int = None):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train loss", lw=2)
    ax1.plot(epochs, history["val_loss"], "r-s", label="Inner-val loss", lw=2)
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train acc (augmented)", lw=2)
    ax2.plot(epochs, history["val_acc"], "r-s", label="Inner-val acc", lw=2)
    if best_epoch:
        for ax in (ax1, ax2):
            ax.axvline(best_epoch, color="green", ls="--", label=f"Selected epoch ({best_epoch})")
    ax1.set_title(f"{model_name.upper()} - Loss", fontsize=12, fontweight="bold")
    ax2.set_title(f"{model_name.upper()} - Accuracy", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Loss")
    ax2.set_ylabel("Accuracy (%)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# -------------------------------------------------------------
# Evaluation helper
# -------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, criterion, device, target_img_size, collect_feats: bool = False):
    model.eval()
    use_amp = device.type == "cuda"
    loss_sum, n = 0.0, 0
    preds, labels_all, probs, feats = [], [], [], []
    first = None
    for images, labels in loader:
        images = _fit_size(images.to(device, non_blocking=True), target_img_size)
        labels_d = labels.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels_d)
            if collect_feats:
                feats.append(extract_penultimate_features(model, images).float().cpu().numpy())
        logits = logits.float()
        if first is None:
            first = images[:1].clone()
        loss_sum += loss.item() * images.size(0)
        n += images.size(0)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels_all.append(labels.numpy())
    out = {
        "loss": loss_sum / max(1, n),
        "preds": np.concatenate(preds),
        "labels": np.concatenate(labels_all),
        "probs": np.concatenate(probs),
        "sample": first,
    }
    out["acc"] = float((out["preds"] == out["labels"]).mean() * 100.0)
    out["macro_f1"] = float(f1_score(out["labels"], out["preds"], average="macro", zero_division=0) * 100.0)
    out["feats"] = np.concatenate(feats) if collect_feats else None
    return out


# -------------------------------------------------------------
# One fold: train with early stopping on the INNER val set, report on the held-out fold
# -------------------------------------------------------------
def train_and_eval_fold(
    model: nn.Module,
    fit_loader: DataLoader,
    inner_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_img_size: int,
    epochs: int,
    lr: float,
    head_lr_mult: float,
    weight_decay: float,
    patience: int,
    min_delta: float,
    warmup_epochs: int,
    ckpt_path: Path = None,
    ckpt_every: int = 5,
) -> Dict:
    optimizer = build_optimizer(model, lr, head_lr_mult, weight_decay)
    scheduler = build_scheduler(optimizer, epochs, warmup_epochs)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_epoch, best_weights, bad_epochs = None, 0, None, 0
    stopped_early = False
    start_epoch = 1

    # Mid-fold resume: a Colab disconnect costs at most `ckpt_every` epochs of one fold.
    if ckpt_path is not None and ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            # A runtime killed mid-write (or a half-copied Drive file) leaves a truncated
            # checkpoint; torch then raises EOFError. Start the fold fresh instead of dying.
            print(f"  [!] Ignoring unreadable checkpoint {ckpt_path.name} ({type(exc).__name__}: {exc}); "
                  f"starting fold {1} from scratch.")
            try:
                ckpt_path.unlink()
            except OSError:
                pass
            ckpt = None
        if ckpt is not None:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if scaler is not None and ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            history = ckpt["history"]
            best_f1, best_epoch = ckpt["best_f1"], ckpt["best_epoch"]
            best_weights, bad_epochs = ckpt["best_weights"], ckpt["bad_epochs"]
            start_epoch = int(ckpt["epoch"]) + 1
            print(f"  [~] Resumed {ckpt_path.name}: epoch {ckpt['epoch']} already done, "
                  f"best inner-val F1 {best_f1:.2f}; continuing at {start_epoch}/{epochs}")

    def _save_ckpt():
        if ckpt_path is None:
            return
        _atomic_torch_save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "history": history,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "best_weights": best_weights,
            "bad_epochs": bad_epochs,
        }, ckpt_path)

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in fit_loader:
            images = _fit_size(images.to(device, non_blocking=True), target_img_size)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_cuda):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()

        val = predict(model, inner_loader, criterion, device, target_img_size)
        tr_loss, tr_acc = loss_sum / max(1, total), 100.0 * correct / max(1, total)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["val_macro_f1"].append(val["macro_f1"])

        # A new best must beat the previous best inner-val macro-F1 by min_delta, so noise-level
        # wiggles neither reset patience nor get selected (which would stretch training into overfitting).
        f1 = val["macro_f1"]
        improved = best_f1 is None or f1 > best_f1 + min_delta
        if improved:
            best_f1, best_epoch, bad_epochs = f1, epoch, 0
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1

        gap = tr_acc - val["acc"]
        print(f"  [Ep {epoch:02d}/{epochs:02d}] {time.time() - t0:5.1f}s | "
              f"train loss {tr_loss:.3f} acc {tr_acc:5.1f} | inner-val loss {val['loss']:.3f} "
              f"acc {val['acc']:5.1f} F1 {val['macro_f1']:5.1f} | gap {gap:+5.1f} "
              f"{'* best' if improved else f'(no improvement {bad_epochs}/{patience})'}")

        if bad_epochs >= patience:
            stopped_early = True
            print(f"  [!] Early stopping at epoch {epoch}; restoring epoch {best_epoch}.")
            _save_ckpt()
            break

        if ckpt_path is not None and ckpt_every > 0 and epoch % ckpt_every == 0:
            _save_ckpt()

    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    # ---- the ONLY look at the held-out fold ----
    test = predict(model, test_loader, criterion, device, target_img_size, collect_feats=True)
    y, p, probs = test["labels"], test["preds"], test["probs"]
    n_cls = probs.shape[1]
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, average="weighted", zero_division=0)
    try:
        macro_auc = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(n_cls)))
    except Exception:
        macro_auc = float("nan")

    metrics = {
        "accuracy": float(accuracy_score(y, p) * 100.0),
        "macro_f1": float(fm * 100.0),
        "macro_precision": float(pm * 100.0),
        "macro_recall": float(rm * 100.0),
        "weighted_f1": float(fw * 100.0),
        "weighted_precision": float(pw * 100.0),
        "weighted_recall": float(rw * 100.0),
        "macro_auc": float(0.0 if np.isnan(macro_auc) else macro_auc * 100.0),
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history["train_loss"])),
        "inner_val_macro_f1": float(history["val_macro_f1"][best_epoch - 1]),
    }
    return {
        "metrics": metrics,
        "cm": confusion_matrix(y, p, labels=list(range(n_cls))),
        "feats": test["feats"], "labels": y, "preds": p, "probs": probs,
        "history": history, "best_epoch": best_epoch, "stopped_early": stopped_early,
        "sample_tensor": test["sample"],
    }



# -------------------------------------------------------------
# Remaining diagnostic plots
# -------------------------------------------------------------
def plot_roc_auc_curves(y_true: np.ndarray, y_probs: np.ndarray, class_names: List[str], model_name: str, save_path: Path):
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        if np.sum(y_true_bin[:, i]) > 0:
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        else:
            fpr[i] = np.array([0.0, 1.0])
            tpr[i] = np.array([0.0, 1.0])
            roc_auc[i] = 0.5

    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    plt.figure(figsize=(10, 8))
    plt.plot(fpr["micro"], tpr["micro"], label=f"Micro-avg (AUC = {roc_auc['micro']:.3f})", color="deeppink", linestyle=":", lw=3)
    plt.plot(fpr["macro"], tpr["macro"], label=f"Macro-avg (AUC = {roc_auc['macro']:.3f})", color="navy", linestyle=":", lw=3)
    colors = plt.cm.tab20(np.linspace(0, 1, n_classes))
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=1.5, label=f"{class_names[i]} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.5)
    plt.title(f"{model_name.upper()} Multi-Class ROC Curves", fontsize=14, fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_attention_rollout_analysis(model, sample_tensor: torch.Tensor, save_path: Path):
    model.eval()
    device = sample_tensor.device
    with torch.no_grad():
        _, attn_weights_list, (H_feat, W_feat) = model.forward_features(sample_tensor, return_attn=True)
        n_layers = len(attn_weights_list)
        fig, axes = plt.subplots(1, n_layers + 1, figsize=(4 * (n_layers + 1), 4))
        inv_img = sample_tensor[0].cpu().permute(1, 2, 0).numpy()
        inv_img = (inv_img * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
        inv_img = np.clip(inv_img, 0, 1)
        axes[0].imshow(inv_img)
        axes[0].set_title("Input Kolam Image", fontsize=11, fontweight="bold")
        axes[0].axis("off")
        seq_len = attn_weights_list[0].size(-1)
        rollout = torch.eye(seq_len, device=device).unsqueeze(0)
        for l_idx, attn in enumerate(attn_weights_list):
            eye = torch.eye(seq_len, device=device).unsqueeze(0)
            attn_norm = (0.5 * attn + 0.5 * eye)
            attn_norm = attn_norm / attn_norm.sum(dim=-1, keepdim=True)
            rollout = torch.bmm(attn_norm, rollout)
            layer_cls_map = rollout[0, 0, 1:].reshape(1, 1, H_feat, W_feat)
            layer_heat = F.interpolate(layer_cls_map, size=(inv_img.shape[0], inv_img.shape[1]), mode="bilinear").squeeze().cpu().numpy()
            layer_heat = (layer_heat - layer_heat.min()) / (layer_heat.max() - layer_heat.min() + 1e-8)
            axes[l_idx + 1].imshow(inv_img)
            axes[l_idx + 1].imshow(layer_heat, cmap="jet", alpha=0.55)
            axes[l_idx + 1].set_title(f"Rollout Layer {l_idx + 1}", fontsize=11, fontweight="bold")
            axes[l_idx + 1].axis("off")
        plt.suptitle("Aparnabindu Hierarchical Attention Rollout Dependency Analysis", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()


def generate_class_attention_maps(model, dataset, val_indices, class_names, save_path, samples_per_class: int = 3):
    model.eval()
    device = next(model.parameters()).device
    class_samples = {i: [] for i in range(len(class_names))}
    for idx in val_indices:
        _, c_idx, _ = dataset.get_image(idx)
        if len(class_samples[c_idx]) < samples_per_class:
            class_samples[c_idx].append(idx)
        if all(len(v) == samples_per_class for v in class_samples.values()):
            break
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, samples_per_class, figsize=(3.8 * samples_per_class, 3.2 * n_classes))
    for c_idx in range(n_classes):
        indices = class_samples[c_idx]
        for s_idx in range(samples_per_class):
            ax = axes[c_idx, s_idx] if n_classes > 1 else axes[s_idx]
            if s_idx < len(indices):
                orig_img, _, c_name = dataset.get_image(indices[s_idx])
                val_t = dataset.val_transform(image=orig_img)["image"].unsqueeze(0).to(device)
                heatmap = model.compute_attention_rollout(val_t)[0].cpu().numpy()
                h_orig, w_orig, _ = orig_img.shape
                heat_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w_orig, h_orig), Image.Resampling.BILINEAR)) / 255.0
                ax.imshow(orig_img)
                ax.imshow(heat_resized, cmap="jet", alpha=0.5)
                ax.set_title(f"{c_name} (Sample {s_idx + 1})", fontsize=10, fontweight="bold")
            ax.axis("off")
    plt.suptitle("Aparnabindu Attention Maps (3 Examples / Class)", fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(save_path, dpi=250)
    plt.close()


def generate_tsne_plot(tsne_data: dict, class_names: list, out_path: Path):
    try:
        from sklearn.manifold import TSNE
        print("[*] Generating t-SNE feature cluster visualization...")
        n_models = len(tsne_data)
        if n_models == 0:
            return
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
        if n_models == 1:
            axes = [axes]

        for ax, (m_name, (feats, labels)) in zip(axes, tsne_data.items()):
            if feats is None or len(feats) < 10:
                continue
            feats = np.nan_to_num(feats)
            tsne = TSNE(n_components=2, perplexity=min(30, max(5, len(feats) // 10)), random_state=42)
            embedded = tsne.fit_transform(feats)
            ax.scatter(embedded[:, 0], embedded[:, 1], c=labels, cmap="tab20", s=15, alpha=0.7)
            ax.set_title(f"t-SNE Embeddings: {m_name}")
            ax.set_xticks([])
            ax.set_yticks([])

        plt.tight_layout()
        plt.savefig(out_path / "tsne_feature_clusters.png", dpi=300)
        plt.close()
        print(f"[+] Saved t-SNE plot to: {out_path / 'tsne_feature_clusters.png'}")
    except Exception as e:
        print(f"[-] Could not generate t-SNE plot: {e}")




# -------------------------------------------------------------
# Main benchmark pipeline with state persistence
# -------------------------------------------------------------
def run_benchmark(
    data_dir: str,
    output_dir: str = "kolam_results_final",
    models_to_test: List[str] = None,
    num_folds: int = 5,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 5e-5,
    head_lr_mult: float = 5.0,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
    patience: int = 6,
    min_delta: float = 0.5,
    warmup_epochs: int = 1,
    val_frac: float = 0.15,
    seed: int = 42,
    groups_json: str = None,
    workers: int = 2,
    pretrained: bool = True,
    save_weights: bool = False,
    ckpt_every: int = 5,
    img_size: int = 380,
):
    if models_to_test is None:
        models_to_test = list(PAPER_ROSTER)
    # Old names resolve to the canonical ones so folders, sizes and resume keys stay consistent.
    models_to_test = [DEPRECATED_NAMES.get(str(m).lower(), m) for m in models_to_test]

    seed_everything(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for sub in ("learning_curves", "roc_auc", "confusion_matrix", "per_class"):
        (out_path / sub).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[*] Device: cuda ({torch.cuda.get_device_name(0)}, "
              f"{props.total_memory / 2**30:.1f} GB) | torch {torch.__version__} | "
              f"protocol: {PROTOCOL_VERSION}")
    else:
        print(f"[*] Device: cpu | torch {torch.__version__} | protocol: {PROTOCOL_VERSION}")
        print("[!] No CUDA device: every epoch is ~30-70x slower than on a GPU. "
              "A full 14-model x 5-fold run is not practical here.")

    dataset = KolamFullDataset(data_dir, img_size=img_size, preload=True)
    n_cls = len(dataset.classes)
    targets = np.array(dataset.targets)
    rel_paths = [Path(s[0]).relative_to(dataset.data_root).as_posix() for s in dataset.samples]
    groups = load_groups(groups_json, rel_paths)
    print(f"[*] {len(dataset)} images, {n_cls} classes, per-class counts: "
          f"{dict(zip(dataset.classes, np.bincount(targets, minlength=n_cls).tolist()))}")
    print(f"[*] Duplicate-aware splitting: {'ON (' + groups_json + ')' if groups is not None else 'OFF'}")

    outer_splits = make_outer_splits(targets, num_folds, seed, groups)

    config = {
        "num_folds": num_folds, "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "head_lr_mult": head_lr_mult, "weight_decay": weight_decay,
        "label_smoothing": label_smoothing, "patience": patience, "warmup_epochs": warmup_epochs,
        "min_delta": min_delta,
        "val_frac": val_frac, "seed": seed, "groups_json": groups_json, "pretrained": pretrained,
        "groups_fingerprint": groups_fingerprint(groups_json),
        "img_size": img_size, "dataset_fingerprint": dataset_fingerprint(rel_paths),
    }

    checkpoint_file = out_path / "benchmark_checkpoint.json"
    saved_state = {}
    if checkpoint_file.exists():
        saved_state = json.loads(checkpoint_file.read_text(encoding="utf-8"))
        if saved_state.get("protocol") != PROTOCOL_VERSION:
            legacy = out_path / "benchmark_checkpoint_legacy.json"
            checkpoint_file.rename(legacy)
            print(f"[!] Old-protocol checkpoint moved to {legacy.name}; its numbers are NOT comparable. Starting fresh.")
            saved_state = {}
        elif saved_state.get("config") != config:
            diff = {k: (saved_state["config"].get(k), config[k]) for k in config if saved_state["config"].get(k) != config[k]}
            sys.exit(f"[x] Existing checkpoint in {out_path} used different settings (saved, current): {diff}\n"
                     f"    Use a new --output_dir, or restore the original settings to resume.")
    saved_state["protocol"] = PROTOCOL_VERSION
    saved_state["config"] = config

    def _dump():
        checkpoint_file.write_text(json.dumps(saved_state, indent=2), encoding="utf-8")

    all_results = saved_state.get("all_results", {})
    tsne_data = {}

    for model_name in models_to_test:
        print("\n" + "=" * 70 + f"\n Benchmarking: {model_name.upper()}\n" + "=" * 70)
        model_dir = out_path / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        fold_metrics = saved_state.get(f"{model_name}_folds", [])

        if model_name in all_results and len(fold_metrics) == num_folds:
            print(f"[✓] {model_name} already completed. Skipping.")
            f1_file = model_dir / "fold_1_data.npz"
            if f1_file.exists():
                d = np.load(f1_file)
                tsne_data[model_name] = (d["feats"], d["labels"])
            continue

        model_img_size = get_model_input_size(model_name)
        tmp = build_model(model_name, n_cls, pretrained=pretrained).to(device)
        params_m, latency_ms, fps = benchmark_model_speed(tmp, device, (1, 3, model_img_size, model_img_size))
        del tmp
        if device.type == "cuda":
            torch.cuda.empty_cache()

        all_fold_cms, saved_feats, saved_labels = [], None, None

        for fold in range(1, num_folds + 1):
            test_idx = outer_splits[fold - 1][1]
            fold_file = model_dir / f"fold_{fold}_data.npz"

            if fold <= len(fold_metrics) and fold_file.exists():
                print(f"[✓] Fold {fold}/{num_folds} already done; loading.")
                stale = model_dir / f"fold_{fold}_last.pth"
                if stale.exists():
                    stale.unlink()
                d = np.load(fold_file)
                all_fold_cms.append(d["cm"])
                if saved_feats is None:
                    saved_feats, saved_labels = d["feats"], d["labels"]
                continue

            # A half-finished fold must not leave stale metrics behind
            fold_metrics = fold_metrics[: fold - 1]

            fit_idx, inner_idx = make_inner_split(
                outer_splits[fold - 1][0], targets, val_frac, seed + fold, groups)
            print(f"\n--- {model_name} | fold {fold}/{num_folds} | fit {len(fit_idx)} / inner-val {len(inner_idx)} "
                  f"/ held-out {len(test_idx)} ---")

            counts = np.bincount(targets[fit_idx], minlength=n_cls)
            cw = len(fit_idx) / (n_cls * np.maximum(counts, 1).astype(float))
            criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(cw).to(device), label_smoothing=label_smoothing)

            def _loader(idx, train):
                return DataLoader(
                    FoldDataset(dataset, idx, is_train=train), batch_size=batch_size, shuffle=train,
                    num_workers=workers, pin_memory=device.type == "cuda",
                    persistent_workers=workers > 0, drop_last=train)

            seed_everything(seed + fold)
            model = build_model(model_name, n_cls, pretrained=pretrained).to(device)
            res = train_and_eval_fold(
                model, _loader(fit_idx, True), _loader(inner_idx, False), _loader(test_idx, False),
                criterion, device, model_img_size, epochs, lr, head_lr_mult, weight_decay,
                patience, min_delta, warmup_epochs,
                ckpt_path=model_dir / f"fold_{fold}_last.pth", ckpt_every=ckpt_every)
            m = res["metrics"]
            print(f"--> Fold {fold} held-out | Acc {m['accuracy']:.2f}% | Macro-F1 {m['macro_f1']:.2f}% "
                  f"| best epoch {m['best_epoch']}/{m['epochs_run']} run")

            if fold == 1:
                plot_learning_curves(res["history"], model_name, out_path / "learning_curves" / f"{model_name}.png", res["best_epoch"])
                plot_roc_auc_curves(res["labels"], res["probs"], dataset.classes, model_name, out_path / "roc_auc" / f"{model_name}.png")
                if ("kolam_hybrid" in model_name.lower() or "aparnabindu" in model_name.lower()) \
                        and res["sample_tensor"] is not None:
                    plot_attention_rollout_analysis(model, res["sample_tensor"], out_path / "attention_rollout_analysis.png")
                    generate_class_attention_maps(model, dataset, test_idx, dataset.classes, out_path / "attention_maps_3_per_class.png")
                json.dump(res["history"], open(model_dir / "fold_1_history.json", "w"))

            np.savez_compressed(fold_file, cm=res["cm"], feats=res["feats"], labels=res["labels"],
                                preds=res["preds"], probs=res["probs"], test_idx=test_idx)
            if save_weights:
                torch.save(model.state_dict(), model_dir / f"model_fold_{fold}.pth")
            # The fold is durable now; the mid-fold resume file is no longer needed.
            resume_file = model_dir / f"fold_{fold}_last.pth"
            if resume_file.exists():
                resume_file.unlink()

            fold_metrics.append(m)
            all_fold_cms.append(res["cm"])
            if saved_feats is None:
                saved_feats, saved_labels = res["feats"], res["labels"]
            saved_state[f"{model_name}_folds"] = fold_metrics
            _dump()

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        summary = {"params_m": round(params_m, 2), "img_size": model_img_size,
                   "latency_ms": round(latency_ms, 2), "fps": round(fps, 1)}
        for k in fold_metrics[0].keys():
            vals = [fm[k] for fm in fold_metrics]
            summary[f"{k}_mean"] = round(float(np.mean(vals)), 2)
            summary[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2)
        all_results[model_name] = summary
        saved_state["all_results"] = all_results
        _dump()
        tsne_data[model_name] = (saved_feats, saved_labels)

        # Aggregate confusion matrix + per-class report (pooled over the 5 held-out folds)
        avg_cm = np.sum(all_fold_cms, axis=0)
        norm_cm = avg_cm.astype("float") / np.maximum(avg_cm.sum(axis=1)[:, np.newaxis], 1)
        plt.figure(figsize=(10, 8))
        sns.heatmap(norm_cm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=dataset.classes, yticklabels=dataset.classes)
        plt.title(f"Normalized Confusion Matrix - {model_name} (pooled held-out folds)")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(out_path / "confusion_matrix" / f"{model_name}.png", dpi=300)
        plt.close()

        tp = np.diag(avg_cm).astype(float)
        prec = tp / np.maximum(avg_cm.sum(axis=0), 1)
        rec = tp / np.maximum(avg_cm.sum(axis=1), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        with open(out_path / "per_class" / f"{model_name}.csv", "w", encoding="utf-8") as f:
            f.write("class,support,precision,recall,f1\n")
            for i, c in enumerate(dataset.classes):
                f.write(f"{c},{int(avg_cm[i].sum())},{prec[i]:.4f},{rec[i]:.4f},{f1[i]:.4f}\n")

    (out_path / "benchmark_summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    md_table = generate_markdown_table(all_results, num_folds)
    (out_path / "benchmark_table.md").write_text(md_table, encoding="utf-8")
    print("\n" + md_table)
    generate_tsne_plot(tsne_data, dataset.classes, out_path)
    write_run_manifest(out_path, config=config, dataset=dataset, targets=targets,
                       groups_json=groups_json, groups=groups, outer_splits=outer_splits,
                       models_to_test=models_to_test, all_results=all_results, n_cls=n_cls)
    print(f"\n[done] Results in: {out_path.resolve()}\n"
          f"       Next: python -m kolam_pipeline.benchmark.compare_models --results_dir {out_path}")
    return all_results


def generate_markdown_table(results: Dict[str, dict], num_folds: int = 5) -> str:
    lines = [
        f"### Nested {num_folds}-Fold Cross-Validation (held-out folds, mean ± std over folds)",
        "",
        "| Architecture | Res | Params (M) | Latency (ms) | Accuracy (%) | Macro F1 | Macro P | Macro R | Weighted F1 | Weighted P | Weighted R | Macro AUC | Best epoch |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    def pm(s, k):
        return f"{s[k + '_mean']} ± {s[k + '_std']}"
    for name, s in results.items():
        lines.append(
            f"| **{name}** | {s.get('img_size', '')} | {s['params_m']} | {s['latency_ms']} | {pm(s, 'accuracy')} | {pm(s, 'macro_f1')} | "
            f"{pm(s, 'macro_precision')} | {pm(s, 'macro_recall')} | {pm(s, 'weighted_f1')} | "
            f"{pm(s, 'weighted_precision')} | {pm(s, 'weighted_recall')} | {pm(s, 'macro_auc')} | {s['best_epoch_mean']} |")
    return "\n".join(lines)


def _sha256_indices(arr) -> str:
    """Short, stable hash of an index array (lets a reviewer re-derive the held-out folds)."""
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()[:16]


def _library_versions() -> Dict[str, str]:
    import platform
    versions = {"python": platform.python_version()}
    for mod in ("numpy", "torch", "torchvision", "timm", "sklearn", "matplotlib", "PIL"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            versions[mod] = "not installed"
    return versions


def _git_commit() -> str:
    try:
        import subprocess
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        commit = rev.stdout.strip() or "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        return commit + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def write_run_manifest(out_path: Path, *, config: Dict, dataset, targets: np.ndarray,
                       groups_json, groups, outer_splits, models_to_test: List[str],
                       all_results: Dict, n_cls: int) -> Path:
    """Write run_manifest.json: the provenance record that makes the numbers checkable.

    It pins everything a reviewer needs to reproduce the run - the exact dataset (file-list
    fingerprint + per-class counts), the exact duplicate grouping (content SHA-256), the fold
    definition (per-fold held-out index hashes) and the software/commit - so no result can be
    silently attributed to a different dataset or grouping.
    """
    from collections import Counter
    n_images = int(len(dataset))
    if groups is not None:
        counts = Counter(np.asarray(groups).tolist())
        clusters = {g: c for g, c in counts.items() if c > 1}
    else:
        clusters = {}
    manifest = {
        "protocol": PROTOCOL_VERSION,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        "library_versions": _library_versions(),
        "hardware": {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_cuda": torch.version.cuda if torch.cuda.is_available() else None,
        },
        "dataset": {
            "dir": str(getattr(dataset, "data_root", "")),
            "n_images": n_images,
            "n_classes": int(n_cls),
            "classes": list(dataset.classes),
            "per_class_counts": dict(zip(dataset.classes, np.bincount(targets, minlength=n_cls).tolist())),
            "fingerprint": config.get("dataset_fingerprint"),
        },
        "duplicate_grouping": {
            "enabled": groups is not None,
            "path": groups_json,
            "sha256": config.get("groups_fingerprint"),
            "n_clusters_ge2": len(clusters),
            "n_images_in_clusters": int(sum(clusters.values())),
        },
        "split": {
            "method": "StratifiedGroupKFold" if groups is not None else "StratifiedKFold",
            "n_folds": len(outer_splits),
            "seed": config.get("seed"),
            "fold_test_index_sha256": {f"fold_{i + 1}": _sha256_indices(te)
                                       for i, (_, te) in enumerate(outer_splits)},
            "fold_test_sizes": [int(len(te)) for _, te in outer_splits],
        },
        "models_requested": list(models_to_test),
        "models_with_results": sorted(all_results.keys()),
        "config": config,
    }
    path = out_path / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[+] Wrote provenance manifest: {path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Nested k-fold benchmark for Kolam classification")
    ap.add_argument("--data_dir", type=str, default="kolam_processed")
    ap.add_argument("--output_dir", type=str, default="kolam_results_final")
    ap.add_argument("--models", nargs="+", default=list(PAPER_ROSTER))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30, help="Maximum epochs (early stopping usually ends sooner)")
    ap.add_argument("--patience", type=int, default=6, help="Epochs without inner-val improvement before stopping")
    ap.add_argument("--min_delta", type=float, default=0.5, help="Min macro-F1 gain (points) to count as an improvement")
    ap.add_argument("--warmup_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="LR of the pretrained body")
    ap.add_argument("--head_lr_mult", type=float, default=5.0, help="LR multiplier for newly initialised layers")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--val_frac", type=float, default=0.15, help="Inner-val fraction of each outer-training set")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--groups_json", type=str, default=None, help="Output of kolam_pipeline.duplicates.check_duplicates (duplicate-aware splits)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--save_weights", action="store_true", help="Keep per-fold final model weights")
    ap.add_argument("--ckpt_every", type=int, default=5,
                    help="Write a mid-fold resume checkpoint every N epochs (0 disables)")
    ap.add_argument("--no_pretrained", action="store_true", help="Smoke tests only (no weight download)")
    ap.add_argument("--require_cuda", action="store_true",
                    help="Refuse to start without a GPU (a 21-model x 5-fold run takes days on CPU)")
    args = ap.parse_args()

    if args.require_cuda and not torch.cuda.is_available():
        sys.exit("[x] --require_cuda was given but no CUDA device is available.\n"
                 "    In Colab: Runtime > Change runtime type > Hardware accelerator > GPU, then re-run.\n"
                 "    (Installed torch may also be a CPU-only build: check torch.version.cuda.)")

    run_benchmark(
        data_dir=args.data_dir, output_dir=args.output_dir, models_to_test=args.models,
        num_folds=args.folds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        head_lr_mult=args.head_lr_mult, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing, patience=args.patience,
        min_delta=args.min_delta,
        warmup_epochs=args.warmup_epochs, val_frac=args.val_frac, seed=args.seed,
        groups_json=args.groups_json, workers=args.workers, pretrained=not args.no_pretrained,
        save_weights=args.save_weights, ckpt_every=args.ckpt_every,
    )
