"""
Custom architectures and prior-work re-creations for the Kolam benchmark.

Every model here follows the exact model API the harness expects (see kfold_benchmark.py):

  * ``forward(x)``            -> class logits [B, num_classes]
  * ``forward_features(x)``   -> penultimate feature vector [B, D]   (used for t-SNE)
  * ``get_parameter_groups(...)`` -> differential LRs (backbone low, new layers high)

so a single uniform training loop can drive all of them.

Naming / honesty notes
----------------------
* ``festivalnet_style`` and ``kolamnetv2_style`` are re-implementations of the prior work from
  their published equations, tables and architecture figures (not the authors' code).  They are
  tuned with the same recipe as every other model so the comparison is fair.  The docstrings of
  the two classes list exactly which details are taken from the paper and which are our choices.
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

try:  # timm >= 0.9
    from timm.layers import DropPath as _DropPath
except ImportError:  # pragma: no cover - older timm
    from timm.models.layers import DropPath as _DropPath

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

    # Parameter-name prefix marking pretrained feature-extractor weights. Models trained from
    # scratch set this to ``()`` so every weight uses the (higher) head learning rate.
    feature_prefixes = ("backbone",)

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
            (backbone if name.startswith(self.feature_prefixes) else head).append(p)
        groups = []
        if backbone:
            groups.append({"params": backbone, "lr": backbone_lr, "weight_decay": weight_decay})
        groups.append({"params": head, "lr": head_lr, "weight_decay": weight_decay})
        return groups


# --------------------------------------------------------------------------- #
# prior-work re-implementations
# --------------------------------------------------------------------------- #
# FestivalNet - Sasithradevi A. et al., "FestivalNet: a deep learning architecture to classify
#               the Indian heritage art-rangoli", npj Heritage Science 13:687 (2025),
#               doi:10.1038/s40494-025-02229-1.
# KolamNetV2  - Sasithradevi A. et al., "KolamNetV2: efficient attention-based deep learning
#               network for tamil heritage art-kolam classification", Heritage Science 12:60
#               (2024), doi:10.1186/s40494-024-01167-8.
#
# These are OUR re-implementations, not the authors' released models: they are trained from the
# papers' equations and architecture figures under this repo's identical recipe.  The canonical
# CLI names are therefore mechanism-based (multiscale_dcca, dcam_net) and the paper names appear
# only in this citation block and the class docstrings.
# The building blocks below follow the papers' equations and their architecture figures; the
# class docstrings record every place where the papers are ambiguous or self-contradictory.


def _conv1x1_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class _ChannelGate(nn.Module):
    """Squeeze-and-excitation gate: GAP -> FC -> ReLU -> FC -> sigmoid, applied per channel.

    FestivalNet Eq. (2) (SE block) and Eqs. (7)-(8) (channel attention); both are written with
    ReLU (``delta``) in the paper, hence the explicit ReLU instead of the module-level SiLU.
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):  # x: [B, C, H, W]
        s = self.fc2(F.relu(self.fc1(x.mean((2, 3)))))
        return x * torch.sigmoid(s).unsqueeze(-1).unsqueeze(-1)


class _FusedMBConv(nn.Module):
    """FestivalNet Fused-MBConv, Eqs. (1)-(5) and Fig. 2.

    3x3 conv (+BN, Swish) -> SE recalibration -> 1x1 conv (+BN) -> add the block input.
    Eq. (5) is ``Y_MB = Y_1x1 + X`` with no activation after the sum, so none is added here.
    A 1x1 projection shortcut is only used when the width or stride changes (never happens in
    the paper's layout, where every fused block keeps 32 channels).
    """

    def __init__(self, cin, cout, stride=1, expansion=1.0, reduction=16, drop_path=0.0):
        super().__init__()
        mid = max(8, int(round(cout * expansion)))
        self.conv3 = _conv_bn_act(cin, mid, 3, stride)
        self.se = _ChannelGate(mid, reduction)
        self.conv1 = _conv1x1_bn(mid, cout)
        self.shortcut = (nn.Identity() if cin == cout and stride == 1 else
                         nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                       nn.BatchNorm2d(cout)))
        self.drop = _DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        y = self.conv1(self.se(self.conv3(x)))
        return self.drop(y) + self.shortcut(x)


class _CCBlock(nn.Module):
    """One "CC Block" of a FestivalNet dense attention block (Fig. 3, right panel).

    1x1 conv + Swish (Eq. 6) -> channel attention (Eqs. 7-8) -> residual add of the input.
    The residual is what keeps the projected feature ``Y_1`` and the recalibrated ``Y_CA``
    distinct instead of overwriting one with the other, matching both Fig. 3 and Eqs. (8)-(10).
    """

    def __init__(self, cin, cout, reduction=16, drop_path=0.0):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False),
                                     nn.BatchNorm2d(cout), nn.SiLU(inplace=True))
        self.gate = _ChannelGate(cout, reduction)
        self.shortcut = nn.Identity() if cin == cout else _conv1x1_bn(cin, cout)
        self.drop = _DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.gate(self.project(x))) + self.shortcut(x)


class _DCCA(nn.Module):
    """FestivalNet dense custom channel attention block, Eqs. (6)-(11) and Fig. 3.

    Three iteratively refined CC blocks with dense (all previous outputs) connectivity, then
    ``Concat(Y_1, Y_2, Y_3)`` (Eq. 10) and the fusion convolution (Eq. 11).

    Eq. (11) specifies a 3x3 fusion kernel while Fig. 3 labels the box "Conv 1x1"; the equation
    is followed by default and ``fusion_kernel=1`` reproduces the figure variant.
    """

    def __init__(self, cin, cout, reduction=16, fusion_kernel=3, drop_path=0.0):
        super().__init__()
        self.stage1 = _CCBlock(cin, cout, reduction, drop_path)
        self.stage2 = _CCBlock(cout, cout, reduction, drop_path)
        self.stage3 = _CCBlock(2 * cout, cout, reduction, drop_path)
        self.fusion = nn.Sequential(
            nn.Conv2d(3 * cout, cout, fusion_kernel, padding=fusion_kernel // 2, bias=False),
            nn.BatchNorm2d(cout))

    def forward(self, x):
        y1 = self.stage1(x)
        y2 = self.stage2(y1)
        y3 = self.stage3(torch.cat([y1, y2], dim=1))    # dense: sees both earlier stages
        return self.fusion(torch.cat([y1, y2, y3], dim=1))


class _ParallelSpatialChannelAttention(nn.Module):
    """Parallel channel + spatial attention (KolamNetV2 PSCM, Eqs. (3)-(4) and Fig. 6).

    CAM: average *and* maximum pooled descriptors through one shared MLP (Eq. 3).
    SAM: channel-wise average *and* maximum maps through a single convolution (Eq. 4).
    The branches are computed independently -- the paper explicitly replaces the usual
    sequential CAM->SAM order with a parallel one -- and their re-weighted maps are summed.
    ``residual=True`` additionally adds the pre-attention feature, as drawn in Fig. 6.
    """

    def __init__(self, channels, reduction=16, kernel_size=7, residual=False):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, channels))
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.residual = residual

    def forward(self, x):
        avg, mx = x.mean((2, 3)), torch.amax(x, dim=(2, 3))
        channel = torch.sigmoid(self.mlp(avg) + self.mlp(mx)).unsqueeze(-1).unsqueeze(-1)
        spatial = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True),
                                                        torch.amax(x, dim=1, keepdim=True)], 1)))
        out = x * channel + x * spatial
        return out + x if self.residual else out


class MultiscaleDCCANet(BaseCustomModel):
    """Re-creation of FestivalNet (npj Heritage Science, 2025), trained from scratch.

    Layout taken from Fig. 1: conv stem (224 -> 112, 32ch) -> two fused MBConv blocks at
    112 -> max-pool 2x2 (-> 56) -> one fused MBConv -> max-pool 2x2 (-> 28) -> two DCCA (128ch)
    -> max-pool 2x2 (-> 14) -> two DCCA (128ch) -> two DCCA (192ch, same resolution)
    -> max-pool 2x2 (-> 7) -> two DCCA (256ch) -> dual attention -> GAP -> FC.

    Paper caveats, kept explicit:
      * the prose describes the attention stages as 2 + 4 + 2 while Fig. 1 shows four groups of
        two with an extra 192-channel stage at 14x14.  Both readings total eight blocks; the
        figure is followed here because it also fixes the widths/resolutions.  The per-stage
        depth is exposed as ``dcca_depths`` so the prose variant can be explored.
      * the dual-attention internals are only described as "spatial + channel"; the parallel
        CAM/SAM form used for PSCM (same authors) is reused and documented as our choice.
      * the original trains from scratch at 256x256 with Adam (lr 1e-3); the harness supplies
        its own from-scratch recipe and input size, so only the architecture is reproduced.
    """

    feature_prefixes = ()          # trained from scratch: every weight uses the head LR

    def __init__(self, num_classes, pretrained=False, head_drop=0.2, drop_path=0.1,
                 widths=(128, 128, 192, 256), dcca_depths=(2, 2, 2, 2), reduction=16,
                 fusion_kernel=3):
        super().__init__()
        assert len(widths) == len(dcca_depths) == 4, "FestivalNet has four attention stages"
        assert all(d >= 1 for d in dcca_depths), "every attention stage needs at least one block"

        self.stem = _conv_bn_act(3, 32, 3, 2)                      # 224 -> 112
        self.mb1 = _FusedMBConv(32, 32, drop_path=drop_path)
        self.mb2 = _FusedMBConv(32, 32, drop_path=drop_path)
        self.pool1 = nn.MaxPool2d(2)                               # 112 -> 56
        self.mb3 = _FusedMBConv(32, 32, drop_path=drop_path)
        self.pool2 = nn.MaxPool2d(2)                               #  56 -> 28

        cin = 32
        stages = []
        for cout, depth in zip(widths, dcca_depths):
            stages.append(nn.Sequential(*[
                _DCCA(cin if i == 0 else cout, cout, reduction, fusion_kernel, drop_path)
                for i in range(depth)]))
            cin = cout
        self.stages = nn.ModuleList(stages)
        self.down = nn.ModuleList([nn.MaxPool2d(2),      # 28 -> 14
                                   nn.Identity(),        # 14 -> 14 (128 -> 192 channels)
                                   nn.MaxPool2d(2)])     # 14 -> 7

        self.dual_attention = _ParallelSpatialChannelAttention(cin, reduction, residual=False)
        self.drop = nn.Dropout(head_drop)
        self.head = nn.Linear(cin, num_classes)

    def forward_features(self, x):
        x = self.stem(x)
        x = self.mb2(self.mb1(x))
        x = self.mb3(self.pool1(x))
        for i, stage in enumerate(self.stages):
            if i:
                x = self.down[i - 1](x)
            x = stage(x)
        x = self.dual_attention(x)
        return x.mean((2, 3))

    def classify(self, feats):
        return self.head(self.drop(feats))

    def get_parameter_groups(self, backbone_lr: float = 1e-5, head_lr: float = 2e-4,
                             weight_decay: float = 0.05):
        """One group at the (higher) head LR: there is no pretrained body to freeze."""
        params = [p for p in self.parameters() if p.requires_grad]
        return [{"params": params, "lr": head_lr, "weight_decay": weight_decay}]


class _Unit3(nn.Module):
    """KolamNetV2 Unit 3 (Fig. 5): GAP -> BN -> Conv2D -> Conv2D on the 1x1 descriptor.

    The two convolutions operate on the squeezed channel vector, so the unit is a learned
    channel gate.  Fig. 6 always places it inside a residual sum -- ``x + Unit3(f(x))`` --
    which is the only dimensionally valid way to read the diagram.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.norm = nn.BatchNorm2d(channels)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        d = self.norm(F.adaptive_avg_pool2d(x, 1))
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(d))))


class _ProjectionShortcut(nn.Module):
    """Identity when shapes already match, otherwise 1x1 conv + BN and nearest resampling.

    Fig. 6 draws plain identity skips, but EfficientNet stages change both resolution and
    width, so a projection is required for those skips to be valid.
    """

    def __init__(self, cin, cout):
        super().__init__()
        self.op = nn.Identity() if cin == cout else _conv1x1_bn(cin, cout)

    def forward(self, x, ref):
        y = self.op(x)
        if y.shape[-2:] != ref.shape[-2:]:
            y = F.interpolate(y, size=ref.shape[-2:], mode="nearest")
        return y


class _DCAM(nn.Module):
    """KolamNetV2 dense channel attention module (Eq. 2, Figs. 4/6, Table 2).

    Every 1x1-conv layer receives the concatenation of *all* earlier feature maps (Eq. 2), the
    resulting dense block is recalibrated by channel attention and compressed back to the
    paper's 512-channel representation.
    """

    def __init__(self, channels=512, growth_rate=128, layers=3, reduction=16):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(layers):
            cin = channels + i * growth_rate
            self.layers.append(nn.Sequential(nn.Conv2d(cin, growth_rate, 1, bias=False),
                                             nn.BatchNorm2d(growth_rate),
                                             nn.ReLU(inplace=True)))
        total = channels + layers * growth_rate
        self.gate = _ChannelGate(total, reduction)
        self.compress = nn.Sequential(nn.Conv2d(total, channels, 1, bias=False),
                                      nn.BatchNorm2d(channels), nn.SiLU(inplace=True))

    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            feats.append(layer(torch.cat(feats, dim=1)))
        return self.compress(self.gate(torch.cat(feats, dim=1)))


class DCAMNet(BaseCustomModel):
    """Re-creation of KolamNetV2 (Heritage Science, 2024) with a pretrained EfficientNet-B4.

    Follows Fig. 6 and Table 2: the seven EfficientNet-B4 stages form the seven blocks, each
    followed by Unit-3 channel gates inside the residual sums drawn in Fig. 6; the last stage is
    projected to 512 channels at 7x7, refined by two DCAMs, then by the parallel CAM/SAM PSCM,
    globally pooled and classified.

    Paper caveats, kept explicit:
      * the prose mentions "two DCAMs at each level ... decoder output after the up sampling
        process"; neither Fig. 4, Fig. 6 nor Table 2 contains a decoder, an upsampling step or
        more than the two final 7x7 DCAMs, so the figures/table are implemented.
      * Fig. 5's Unit 3 only produces a channel descriptor, hence its use as a gate.
      * growth rate (128) and the number of dense layers (3) inside a DCAM are not specified.
      * the original reports 13 classes and 224x224 inputs; the head follows ``num_classes``
        (12 for this dataset) and the B4-native 380x380 input is used, with adaptive pooling to
        the 7x7 attention grid of Table 2.
    """

    feature_prefixes = ("backbone.",)

    def __init__(self, num_classes, pretrained=True, head_drop=0.2, drop_path=0.1,
                 attention_channels=512, attention_size=7, growth_rate=128, dense_layers=3,
                 reduction=16, spatial_kernel=7):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=pretrained,
                                          num_classes=0, global_pool="", drop_path_rate=drop_path)
        stem_ch, stage_ch = self._probe_channels()

        self.unit3 = nn.ModuleList([_Unit3(c) for c in stage_ch])
        self.skip = nn.ModuleList([_ProjectionShortcut(cin, cout) for cin, cout
                                   in zip([stem_ch] + stage_ch[:-1], stage_ch)])
        # Blocks 2-7 carry a second Unit 3 with its own residual (Fig. 6).
        self.unit3_extra = nn.ModuleList([_Unit3(c) for c in stage_ch[1:]])

        self.attention_size = attention_size
        self.project = nn.Sequential(nn.Conv2d(stage_ch[-1], attention_channels, 1, bias=False),
                                     nn.BatchNorm2d(attention_channels), nn.SiLU(inplace=True))
        self.dense_attention = nn.Sequential(
            _DCAM(attention_channels, growth_rate, dense_layers, reduction),
            _DCAM(attention_channels, growth_rate, dense_layers, reduction))
        self.pscm = _ParallelSpatialChannelAttention(attention_channels, reduction,
                                                     spatial_kernel, residual=True)
        self.norm = nn.LayerNorm(attention_channels)
        self.drop = nn.Dropout(head_drop)
        self.head = nn.Linear(attention_channels, num_classes)

    @torch.no_grad()
    def _probe_channels(self):
        """Widths of the stem and of the seven backbone stages (resolution-independent)."""
        was_training = self.backbone.training
        self.backbone.eval()
        x = self.backbone.bn1(self.backbone.conv_stem(torch.zeros(1, 3, 64, 64)))
        stem_ch = x.shape[1]
        stage_ch = []
        for block in self.backbone.blocks:
            x = block(x)
            stage_ch.append(x.shape[1])
        self.backbone.train(was_training)
        return stem_ch, stage_ch

    def _features(self, x):
        x = self.backbone.bn1(self.backbone.conv_stem(x))
        for i, block in enumerate(self.backbone.blocks):
            f = block(x)
            x = self.skip[i](x, f) + self.unit3[i](f)
            if i:
                x = x + self.unit3_extra[i - 1](x)
        return x

    def forward_features(self, x):
        x = self._features(x)
        x = F.adaptive_avg_pool2d(x, (self.attention_size, self.attention_size))
        x = self.project(x)
        x = self.dense_attention(x)
        x = self.pscm(x)
        return self.norm(x.mean((2, 3)))

    def classify(self, feats):
        return self.head(self.drop(feats))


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
    """M7 - M1 + M2 + M4 combined (symmetry + multi-scale stats + hierarchical head).

    Deliberately not in ``PAPER_ROSTER``: it has no published counterpart, so it is only an
    optional "everything on" ablation and should not compete for a main-table column.
    """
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
    "multiscale_dcca": MultiscaleDCCANet,
    "dcam_net": DCAMNet,
    "sym_convnext": SymConvNeXt,
    "msstat_convnext": MsStatConvNeXt,
    "gabor_convnext": GaborConvNeXt,
    "taxo_convnext": TaxoConvNeXt,
    "dca_convnext": DcaConvNeXt,
    # Not in PAPER_ROSTER: M1+M2+M4 combined, kept for the optional combined ablation.
    "kolamnext_full": KolamNextFull,
}
# Old names -> canonical names.  Keeps stale notebook cells / shell history working while making
# it obvious that the published architectures are re-implementations rather than released weights.
DEPRECATED_NAMES: Dict[str, str] = {
    "festivalnet_style": "multiscale_dcca",
    "kolamnetv2_style": "dcam_net",
    "aparnabindu": "kolam_hybrid",
}
# Ordered roster for the paper: anchors + showcase candidates first, breadth baselines last, so a
# checkpoint-resumed run always has the important comparisons done earliest.
PAPER_ROSTER = [
    # anchors + showcase candidates (run first)
    "convnext_tiny", "kolam_hybrid", "dcam_net", "multiscale_dcca",
    # resolution control
    "convnext_tiny_224",
    # in-house designs (M1-M5; names unchanged)
    "sym_convnext", "msstat_convnext", "gabor_convnext", "taxo_convnext", "dca_convnext",
    # architecture breadth / efficiency
    "convnext_nano", "efficientnet_b0", "efficientnet_b4", "vit_small",
]


def build_custom_model(model_name: str, num_classes: int, pretrained: bool = True,
                       head_drop: float = 0.2, drop_path: float = 0.1):
    """Build a custom / re-implemented model by CLI name, or return None if unknown."""
    name = model_name.lower()
    resolved = DEPRECATED_NAMES.get(name)
    if resolved is not None and resolved != name:
        print(f"[!] Model '{model_name}' was renamed to '{resolved}'; using '{resolved}'.")
        name = resolved
    if name == "aparnabindu_vitinit":
        return build_aparnabindu_vitinit(num_classes, pretrained, head_drop, drop_path)
    cls = CUSTOM_MODELS.get(name)
    if cls is None:
        return None
    return cls(num_classes=num_classes, pretrained=pretrained, head_drop=head_drop, drop_path=drop_path)
