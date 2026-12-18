"""Shape / API / roster smoke test for the paper models.

Run from the repository root (CPU is enough):

    python -m kolam_pipeline.models.smoke_test                 # random weights, offline
    python -m kolam_pipeline.models.smoke_test --pretrained    # downloads ImageNet weights

It checks exactly the contract ``kfold_benchmark.py`` relies on:

* ``PAPER_ROSTER`` is the trimmed 14-model set: no duplicates, and every name is buildable and
  has an explicit input resolution;
* deprecated CLI names still resolve to a canonical roster name;
* ``forward(x)``          -> ``[B, num_classes]`` logits (no softmax, so CrossEntropyLoss works)
* ``forward_features(x)`` -> ``[B, D]`` penultimate vector (used by t-SNE)
* ``get_parameter_groups(...)`` covers every trainable parameter exactly once
* one backward pass produces finite gradients
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from kolam_pipeline.models.custom_models import (
    build_custom_model, PAPER_ROSTER, CUSTOM_MODELS, DEPRECATED_NAMES,
)

# Custom models in the roster that expose the BaseCustomModel API.
CUSTOM_ROSTER = (
    "multiscale_dcca", "dcam_net",
    "sym_convnext", "msstat_convnext", "gabor_convnext", "taxo_convnext", "dca_convnext",
)
EXPECTED_ROSTER_SIZE = 14

# Intentionally excluded from the roster (kept buildable for old notebooks / ablations).
NOT_IN_ROSTER = {
    "convnext_atto", "efficientnet_b1", "swin_tiny",
    "aparnabindu", "aparnabindu_vitinit", "aparnabindu_nano", "aparnabindu_atto",
    "kolamnext_full",
}


def check_roster() -> None:
    """Assert the roster, input-size map and build dispatch agree with each other."""
    from kolam_pipeline.benchmark.kfold_benchmark import (
        _INPUT_SIZES, _TIMM_ALIASES, _HYBRID_BACKBONES,
    )

    assert len(PAPER_ROSTER) == EXPECTED_ROSTER_SIZE, \
        f"PAPER_ROSTER has {len(PAPER_ROSTER)} models, expected {EXPECTED_ROSTER_SIZE}"
    assert len(set(PAPER_ROSTER)) == len(PAPER_ROSTER), "PAPER_ROSTER contains duplicates"

    for name in PAPER_ROSTER:
        assert name in _INPUT_SIZES, f"{name}: no explicit input size"
        buildable = name in CUSTOM_MODELS or name in _TIMM_ALIASES or name in _HYBRID_BACKBONES
        assert buildable, f"{name}: not reachable from build_model()"

    for old, new in DEPRECATED_NAMES.items():
        assert new in PAPER_ROSTER, f"deprecated alias {old} -> {new}, but {new} is not in the roster"

    leaked = NOT_IN_ROSTER & set(PAPER_ROSTER)
    assert not leaked, f"models that must stay out of the roster are present: {sorted(leaked)}"

    print(f"[ok] roster integrity: {len(PAPER_ROSTER)} models, unique, all buildable")


def check(model_name: str, num_classes: int, pretrained: bool) -> None:
    model = build_custom_model(model_name, num_classes, pretrained=pretrained,
                               head_drop=0.2, drop_path=0.1)
    assert model is not None, f"{model_name} is not a registered custom model"
    model.train()

    # The benchmark feeds 224 for the resolution control and the per-model size otherwise.
    from kolam_pipeline.benchmark.kfold_benchmark import get_model_input_size
    sizes = sorted({get_model_input_size(model_name), 224})

    for size in sizes:
        x = torch.randn(2, 3, size, size)
        feats = model.forward_features(x)
        logits = model(x)
        assert feats.ndim == 2, f"{model_name}: features must be [B, D], got {tuple(feats.shape)}"
        assert logits.shape == (2, num_classes), \
            f"{model_name}: logits must be [2, {num_classes}], got {tuple(logits.shape)}"
        # logits must be raw scores, not probabilities
        assert not torch.allclose(logits.sum(1), torch.ones(2), atol=1e-3)
        loss = nn.CrossEntropyLoss()(logits, torch.randint(0, num_classes, (2,)))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads), \
            f"{model_name}: non-finite gradients"
        model.zero_grad(set_to_none=True)

    grouped = [p for g in model.get_parameter_groups(backbone_lr=5e-5, head_lr=2.5e-4,
                                                     weight_decay=0.05) for p in g["params"]]
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(grouped) == len(trainable), f"{model_name}: parameter groups drop or duplicate weights"
    assert len({id(p) for p in grouped}) == len(grouped), \
        f"{model_name}: a parameter appears in more than one group"

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[ok] {model_name:<18} feats {tuple(feats.shape)}  logits {tuple(logits.shape)}  "
          f"params {n_params:.2f}M  sizes {sizes}")


def check_hybrid(num_classes: int, pretrained: bool) -> None:
    """The ConvNeXt-ViT hybrid uses timm's get_classifier path instead of BaseCustomModel."""
    from kolam_pipeline.benchmark.kfold_benchmark import build_model, get_model_input_size
    model = build_model("kolam_hybrid", num_classes, pretrained=pretrained).train()
    size = get_model_input_size("kolam_hybrid")
    x = torch.randn(2, 3, size, size)
    feats, logits = model.forward_features(x), model(x)
    assert feats.ndim == 2, f"kolam_hybrid: features must be [B, D], got {tuple(feats.shape)}"
    assert logits.shape == (2, num_classes), f"kolam_hybrid: bad logits {tuple(logits.shape)}"
    nn.CrossEntropyLoss()(logits, torch.randint(0, num_classes, (2,))).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), "kolam_hybrid: non-finite gradients"
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[ok] {'kolam_hybrid':<18} feats {tuple(feats.shape)}  logits {tuple(logits.shape)}  "
          f"params {n_params:.2f}M  sizes [{size}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Shape/API/roster smoke test for the Kolam models")
    ap.add_argument("--num_classes", type=int, default=12, help="this dataset has 12 classes")
    ap.add_argument("--pretrained", action="store_true", help="use ImageNet weights (downloads)")
    ap.add_argument("--skip_hybrid", action="store_true", help="skip the ConvNeXt-ViT forward pass")
    args = ap.parse_args()

    check_roster()
    for name in CUSTOM_ROSTER:
        check(name, args.num_classes, args.pretrained)
    if not args.skip_hybrid:
        check_hybrid(args.num_classes, args.pretrained)


if __name__ == "__main__":
    main()
