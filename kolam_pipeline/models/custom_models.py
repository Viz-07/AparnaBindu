"""
Custom architectures and prior-work re-creations for the Kolam benchmark.

Every model here follows the exact model API the harness expects (see kfold_benchmark.py):

  * ``forward(x)``            -> class logits [B, num_classes]
  * ``forward_features(x)``   -> penultimate feature vector [B, D]   (used for t-SNE)
  * ``get_parameter_groups(...)`` -> differential LRs (backbone low, new layers high)

so a single uniform training loop can drive all of them.

Naming / honesty notes
----------------------
* ``festivalnet_style`` and ``kolamnetv2_style`` are **our approximations** of the prior work,
  reimplemented from the described method (not the authors' code). They are deliberately tuned
  with the same recipe as every other model so the comparison is fair.
* ``sym_convnext`` (M1) .. ``kolamnext_full`` (M7) are the "exotic" designs from the roster;
  each targets a specific, measured failure mode (see the module-level docstrings).
* Supergroup indices for the taxonomy models assume the dataset's class order, i.e.
  ``sorted(os.listdir(kolam_folders))`` = CLASS_ORDER below.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from kolam_pipeline.models.kolam_hybrid_model import KolamConvNeXtViT

# Class order produced by the dataset loader (alphabetical folder names).
CLASS_ORDER = ["butterfly", "cow", "creeper", "elephant", "fish", "flower",
               "footprint", "geometric", "kambi", "loops", "om", "peacock"]

# 12 fine classes -> 4 semantic supergroups (same grouping as diagnostics.py).
SUPERGROUP_OF_CLASS = {
    "animal": {"butterfly", "cow", "elephant", "fish", "peacock"},
    "symbol": {"footprint", "om"},
    "geometric": {"geometric", "kambi", "loops"},
    "floral": {"creeper", "flower"},
}
SUPERGROUPS = list(SUPERGROUP_OF_CLASS)
_GROUP_INDEX = {g: i for i, g in enumerate(SUPERGROUPS)}
# index of each class (in CLASS_ORDER) -> its supergroup index
CLASS_TO_GROUP = [next(_GROUP_INDEX[g] for g, members in SUPERGROUP_OF_CLASS.items()
                       if c in members) for c in CLASS_ORDER]
N_GROUPS = len(SUPERGROUPS)

CONVNEXT = "convnext_tiny"


# --------------------------------------------------------------------------- #
# small building blocks
# --------------------------------------------------------------------------- #
def _convnext(pretrained: bool, head_drop: float, drop_path: float, name: str = CONVNEXT) -> nn.Module:
    """ConvNeXt backbone without its classifier (forward_features -> [B,C,H,W])."""
    return timm.create_model(name, pretrained=pretrained, num_classes=0,
                             drop_rate=head_drop, drop_path_rate=drop_path)


def _conv_bn_act(cin, cout, k=3, s=1, p=None):
    p = k // 2 if p is None else p
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class _SE(nn.Module):
    """Squeeze-and-excitation channel gate."""
    def __init__(self, c, r=16):
        super().__init__()
        hidden = max(8, c // r)
        self.fc = nn.Sequential(nn.Linear(c, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, c))

    def forward(self, x):  # x: [B,C,H,W]
        s = x.mean((2, 3))
        s = torch.sigmoid(self.fc(s))
        return x * s.unsqueeze(-1).unsqueeze(-1)


class _CBAM(nn.Module):
    """Channel + spatial attention (CBAM-style)."""
    def __init__(self, c, r=16):
        super().__init__()
        hidden = max(8, c // r)
        self.mlp = nn.Sequential(nn.Linear(c, hidden), nn.SiLU(inplace=True), nn.Linear(hidden, c))
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        avg, mx = x.mean((2, 3)), torch.amax(x, dim=(2, 3))
        ch = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).unsqueeze(-1).unsqueeze(-1)
        x = x * ch
        spa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True),
                                                    torch.amax(x, dim=1, keepdim=True)], 1)))
        return x * spa


class _ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = _conv_bn_act(cin, cout, 3, stride)
        self.conv2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.short = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                      if (cin != cout or stride != 1) else nn.Identity())
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.short(x))


def _gabor_kernel(ksize, sigma, theta, lambd, gamma=0.5):
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float32)
    x, y = np.meshgrid(ax, ax)
    xr = x * np.cos(theta) + y * np.sin(theta)
    yr = -x * np.sin(theta) + y * np.cos(theta)
    g = np.exp(-(xr ** 2 + gamma ** 2 * yr ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * xr / lambd)
    g -= g.mean()
    n = np.sqrt((g ** 2).sum()) + 1e-8
    return (g / n).astype(np.float32)


def _gabor_bank(n_orient=8, n_scale=3, ksize=15):
    ks = []
    for s in range(n_scale):
        sigma = 2.0 + 2.0 * s
        for o in range(n_orient):
            ks.append(_gabor_kernel(ksize, sigma, np.pi * o / n_orient, lambd=sigma * 1.5))
    return torch.tensor(np.stack(ks), dtype=torch.float32).unsqueeze(1)  # [F,1,k,k]


def _symmetry_vector(x, branch, fft_bins):
    """Log-magnitude FFT of the grayscale image, average-pooled to isqrt(fft_bins)^2."""
    side = int(round(fft_bins ** 0.5))
    g = x.mean(1, keepdim=True).float()                       # grayscale
    spec = torch.log1p(torch.fft.rfft2(g, norm="ortho").abs())
    return branch(F.adaptive_avg_pool2d(spec, (side, side)).flatten(1))


def _ms_stat_features(fmap, proj, scales):
    """Multi-scale mean & std of a 1x1-projected feature map, concatenated."""
    f = proj(fmap)
    outs = []
    for s in scales:
        mean = F.adaptive_avg_pool2d(f, s)
        std = (F.adaptive_avg_pool2d(f * f, s) - mean * mean).clamp_min(1e-6).sqrt()
        outs += [mean.flatten(1), std.flatten(1)]
    return torch.cat(outs, dim=1)


# --------------------------------------------------------------------------- #
# base
# --------------------------------------------------------------------------- #
class BaseCustomModel(nn.Module):
    """Shared plumbing: logits via ``classify(forward_features(x))`` and backbone/head LR groups."""

    def forward_features(self, x) -> torch.Tensor:  # pragma: no cover - overridden
        raise NotImplementedError

    def classify(self, feats) -> torch.Tensor:  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, x):
        return self.classify(self.forward_features(x))

    def get_parameter_groups(self, backbone_lr: float = 1e-5, head_lr: float = 2e-4,
                             weight_decay: float = 0.05):
        backbone, head = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (backbone if "backbone" in name else head).append(p)
        groups = []
        if backbone:
            groups.append({"params": backbone, "lr": backbone_lr, "weight_decay": weight_decay})
        groups.append({"params": head, "lr": head_lr, "weight_decay": weight_decay})
        return groups


# --------------------------------------------------------------------------- #
# prior-work re-creations
# --------------------------------------------------------------------------- #
class FestivalNetStyle(BaseCustomModel):
    """Approximate re-creation of FestivalNet: a compact scratch CNN with CBAM attention.

    Trained from scratch (no ImageNet weights), matching the original's from-scratch setting.
    """
    def __init__(self, num_classes, pretrained=False, head_drop=0.2, drop_path=0.1,
                 widths=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(_conv_bn_act(3, widths[0], 3, 2), _conv_bn_act(widths[0], widths[0], 3, 1))
        self.stage1 = _ResBlock(widths[0], widths[1], 2)
        self.stage2 = _ResBlock(widths[1], widths[2], 2)
        self.stage3 = _ResBlock(widths[2], widths[3], 2)
        self.attn = _CBAM(widths[3])
        self.drop = nn.Dropout(head_drop)
        self.head = nn.Linear(widths[3], num_classes)

    def forward_features(self, x):
        f = self.attn(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        return f.mean((2, 3))

    def classify(self, feats):
        return self.head(self.drop(feats))


class KolamNetV2Style(BaseCustomModel):
    """Approximate re-creation of KolamNetV2: EfficientNet-B4 backbone + SE attention head."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=pretrained, num_classes=0,
                                          drop_rate=head_drop, drop_path_rate=drop_path)
        c = self.backbone.num_features
        self.attn = _SE(c)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, num_classes)

    def forward_features(self, x):
        f = self.attn(self.backbone.forward_features(x))
        return self.norm(self.backbone.forward_head(f, pre_logits=True))

    def classify(self, feats):
        return self.head(feats)


# --------------------------------------------------------------------------- #
# exotic designs
# --------------------------------------------------------------------------- #
class SymConvNeXt(BaseCustomModel):
    """M1 - symmetry spectrum: ConvNeXt + a cheap Fourier/reflection symmetry branch."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1,
                 fft_bins=64, branch_dim=128):
        super().__init__()
        self.backbone = _convnext(pretrained, head_drop, drop_path)
        c = self.backbone.num_features
        self.fft_bins = fft_bins
        self.branch = nn.Sequential(nn.Linear(fft_bins, branch_dim), nn.GELU(),
                                    nn.Dropout(head_drop), nn.Linear(branch_dim, branch_dim))
        self.norm = nn.LayerNorm(c + branch_dim)
        self.head = nn.Linear(c + branch_dim, num_classes)

    def _symmetry(self, x):
        return _symmetry_vector(x, self.branch, self.fft_bins)

    def forward_features(self, x):
        pooled = self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)
        return self.norm(torch.cat([pooled, self._symmetry(x)], dim=1))

    def classify(self, feats):
        return self.head(feats)


class MsStatConvNeXt(BaseCustomModel):
    """M2 - multi-scale mean & std pooling (texture-sensitive; targets kambi/om/fish)."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1,
                 proj_dim=256, scales=(1, 2, 3)):
        super().__init__()
        self.backbone = _convnext(pretrained, head_drop, drop_path)
        c = self.backbone.num_features
        self.proj = nn.Conv2d(c, proj_dim, 1)
        self.scales = tuple(scales)
        d = proj_dim * sum(s * s for s in self.scales) * 2
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, num_classes)

    def forward_features(self, x):
        fmap = self.backbone.forward_features(x)
        return self.norm(_ms_stat_features(fmap, self.proj, self.scales))

    def classify(self, feats):
        return self.head(feats)


class GaborConvNeXt(BaseCustomModel):
    """M3 - fixed Gabor (line-structure) stream, colour-independent; targets butterfly/fish."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1,
                 n_orient=8, n_scale=3, ksize=15, branch_dim=128):
        super().__init__()
        self.backbone = _convnext(pretrained, head_drop, drop_path)
        c = self.backbone.num_features
        self.register_buffer("gabor", _gabor_bank(n_orient, n_scale, ksize))
        n_gab = self.gabor.shape[0]
        self.branch = nn.Sequential(nn.Linear(n_gab * 16, branch_dim), nn.GELU(),
                                    nn.Dropout(head_drop), nn.Linear(branch_dim, branch_dim))
        self.norm = nn.LayerNorm(c + branch_dim)
        self.head = nn.Linear(c + branch_dim, num_classes)

    def _lines(self, x):
        g = x.mean(1, keepdim=True).float()
        g = F.interpolate(g, size=(128, 128), mode="bilinear", align_corners=False)
        resp = F.conv2d(g, self.gabor.to(g.dtype)).abs()
        return self.branch(F.adaptive_avg_pool2d(resp, (4, 4)).flatten(1))  # n_gab*16

    def forward_features(self, x):
        pooled = self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)
        return self.norm(torch.cat([pooled, self._lines(x)], dim=1))

    def classify(self, feats):
        return self.head(feats)


class TaxoConvNeXt(BaseCustomModel):
    """M4 - hierarchical head (supergroup -> class) for taxonomy-aware prediction/calibration."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1, n_groups=N_GROUPS):
        super().__init__()
        self.backbone = _convnext(pretrained, head_drop, drop_path)
        c = self.backbone.num_features
        self.num_classes = num_classes
        self.n_groups = n_groups
        self.group_head = nn.Linear(c, n_groups)
        self.class_head = nn.Linear(c, n_groups * num_classes)

    def forward_features(self, x):
        return self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)

    def classify(self, feats):
        log_p_group = F.log_softmax(self.group_head(feats), dim=1).unsqueeze(2)          # [B,G,1]
        log_p_class = F.log_softmax(self.class_head(feats).view(-1, self.n_groups,
                                                                self.num_classes), dim=2)  # [B,G,C]
        return torch.logsumexp(log_p_group + log_p_class, dim=1)                          # [B,C]


class DcaConvNeXt(BaseCustomModel):
    """M5 - FestivalNet-style channel+spatial attention on ConvNeXt, zero-initialised residual."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1):
        super().__init__()
        self.backbone = _convnext(pretrained, head_drop, drop_path)
        c = self.backbone.num_features
        self.attn = _CBAM(c)
        self.alpha = nn.Parameter(torch.zeros(1))    # starts as identity
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, num_classes)

    def forward_features(self, x):
        f = self.backbone.forward_features(x)
        f = f + self.alpha * (self.attn(f) - f)
        return self.norm(self.backbone.forward_head(f, pre_logits=True))

    def classify(self, feats):
        return self.head(feats)


class KolamNextFull(BaseCustomModel):
    """M7 - M1 + M2 + M4 combined (symmetry + multi-scale stats + hierarchical head)."""
    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1,
                 proj_dim=256, scales=(1, 2), fft_bins=64, n_groups=N_GROUPS):
        super().__init__()
        self.backbone = _convnext(pretrained, head_drop, drop_path)
        c = self.backbone.num_features
        self.sym = nn.Sequential(nn.Linear(fft_bins, 128), nn.GELU(), nn.Dropout(head_drop), nn.Linear(128, 128))
        self.fft_bins = fft_bins
        self.proj = nn.Conv2d(c, proj_dim, 1)
        self.scales = tuple(scales)
        ms_dim = proj_dim * sum(s * s for s in self.scales) * 2
        self.ms_norm = nn.LayerNorm(ms_dim)
        fused = c + 128 + ms_dim
        self.norm = nn.LayerNorm(fused)
        self.num_classes = num_classes
        self.n_groups = n_groups
        self.group_head = nn.Linear(fused, n_groups)
        self.class_head = nn.Linear(fused, n_groups * num_classes)

    def _symmetry(self, x):
        return _symmetry_vector(x, self.sym, self.fft_bins)

    def _ms(self, fmap):
        return self.ms_norm(_ms_stat_features(fmap, self.proj, self.scales))

    def forward_features(self, x):
        fmap = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(fmap, pre_logits=True)
        feats = torch.cat([pooled, self._symmetry(x), self._ms(fmap)], dim=1)
        return self.norm(feats)

    def classify(self, feats):
        log_p_group = F.log_softmax(self.group_head(feats), dim=1).unsqueeze(2)
        log_p_class = F.log_softmax(self.class_head(feats).view(-1, self.n_groups,
                                                                self.num_classes), dim=2)
        return torch.logsumexp(log_p_group + log_p_class, dim=1)


# --------------------------------------------------------------------------- #
# M6 - hybrid initialised from pretrained ViT-Small blocks
# --------------------------------------------------------------------------- #
def build_aparnabindu_vitinit(num_classes, pretrained=True, head_drop=0.2, drop_path=0.15):
    """M6 - the ConvNeXt+ViT hybrid but with the transformer blocks initialised from a
    pretrained ViT-Small, testing the 'hybrid hypothesis' head-on."""
    model = KolamConvNeXtViT(num_classes=num_classes, backbone_name=CONVNEXT, vit_dim=384,
                             vit_depth=2, vit_heads=6, head_dropout=head_drop,
                             drop_path_rate=drop_path, pretrained=pretrained)
    if pretrained:
        _init_blocks_from_vit_small(model)
    return model


def _init_blocks_from_vit_small(model):
    try:
        vit = timm.create_model("vit_small_patch16_384", pretrained=True, num_classes=0)
    except Exception as exc:  # no weights available -> keep the random init
        print(f"[!] vit_small init unavailable ({exc}); using default init")
        return
    for i, blk in enumerate(model.blocks):
        src = vit.blocks[i % len(vit.blocks)]
        with torch.no_grad():
            blk.norm1.load_state_dict(src.norm1.state_dict())
            blk.norm2.load_state_dict(src.norm2.state_dict())
            blk.attn.in_proj_weight.copy_(src.attn.qkv.weight)
            blk.attn.in_proj_bias.copy_(src.attn.qkv.bias)
            blk.attn.out_proj.weight.copy_(src.attn.proj.weight)
            blk.attn.out_proj.bias.copy_(src.attn.proj.bias)
            blk.mlp.fc1.load_state_dict(src.mlp.fc1.state_dict())
            blk.mlp.fc2.load_state_dict(src.mlp.fc2.state_dict())


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
# name -> (class, kwargs) with signature (num_classes, pretrained, head_drop, drop_path)
CUSTOM_MODELS: Dict[str, type] = {
    "festivalnet_style": FestivalNetStyle,
    "kolamnetv2_style": KolamNetV2Style,
    "sym_convnext": SymConvNeXt,
    "msstat_convnext": MsStatConvNeXt,
    "gabor_convnext": GaborConvNeXt,
    "taxo_convnext": TaxoConvNeXt,
    "dca_convnext": DcaConvNeXt,
    "kolamnext_full": KolamNextFull,
}
# Ordered roster for the paper: essential anchors + novelty first, filler/small baselines last,
# so a checkpoint-resumed run always has the important comparisons done earliest.
PAPER_ROSTER = [
    # core comparison set (run first)
    "convnext_tiny", "efficientnet_b0", "festivalnet_style", "kolamnetv2_style",
    "taxo_convnext", "msstat_convnext", "sym_convnext", "dca_convnext",
    # extended set
    "convnext_nano", "convnext_atto", "convnext_tiny_224", "efficientnet_b1", "efficientnet_b4",
    "vit_small", "swin_tiny", "gabor_convnext", "aparnabindu_vitinit", "kolamnext_full",
    "aparnabindu", "aparnabindu_nano", "aparnabindu_atto",
]


def build_custom_model(model_name: str, num_classes: int, pretrained: bool = True,
                       head_drop: float = 0.2, drop_path: float = 0.1):
    """Build a custom / re-created model by CLI name, or return None if unknown."""
    name = model_name.lower()
    if name == "aparnabindu_vitinit":
        return build_aparnabindu_vitinit(num_classes, pretrained, head_drop, drop_path)
    cls = CUSTOM_MODELS.get(name)
    if cls is None:
        return None
    return cls(num_classes=num_classes, pretrained=pretrained, head_drop=head_drop, drop_path=drop_path)
