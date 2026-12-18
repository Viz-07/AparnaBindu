import torch
import torch.nn as nn
import torch.nn.functional as F

import timm  # pip install timm


# ---------------------------------------------
# DropPath (Stochastic Depth) implementation
# ---------------------------------------------
class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    From: https://arxiv.org/abs/1603.09382
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        # Work with broadcastable shape
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        return x / keep_prob * random_tensor


# ---------------------------------------------
# Transformer / ViT Blocks
# ---------------------------------------------
class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        attn_drop=0.1,
        proj_drop=0.2,
        drop_path=0.1,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_drop,
            batch_first=True,  # so we can use [B, N, D]
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=proj_drop)

    def forward(self, x, return_attn: bool = False):
        # x: [B, N, D]
        # Self-attention
        x_norm = self.norm1(x)
        if return_attn:
            attn_out, attn_weights = self.attn(
                x_norm, x_norm, x_norm, need_weights=True, average_attn_weights=True
            )
        else:
            attn_out, _ = self.attn(
                x_norm, x_norm, x_norm, need_weights=False
            )
            attn_weights = None

        x = x + self.drop_path(attn_out)
        # MLP
        x_norm2 = self.norm2(x)
        mlp_out = self.mlp(x_norm2)
        x = x + self.drop_path(mlp_out)

        if return_attn:
            return x, attn_weights
        return x


# ---------------------------------------------
# ConvNeXt + ViT hybrid for Kolam (CLI name: kolam_hybrid)
# ---------------------------------------------
class KolamConvNeXtViT(nn.Module):
    """
    ConvNeXt-ViT hybrid architecture:
      - ConvNeXt backbone (ImageNet pretrained) as hierarchical CNN feature extractor
      - Lightweight ViT-style Transformer on top of the feature map (11x11 tokens for 380x380
        input; ConvNeXt stride is 32 with floor rounding)
      - Classification head for Kolam categories with Attention Rollout explainability
    """

    def __init__(
        self,
        num_classes: int = 12,
        backbone_name: str = "convnext_tiny",
        vit_dim: int = 384,
        vit_depth: int = 2,
        vit_heads: int = 6,
        vit_mlp_ratio: float = 4.0,
        attn_drop: float = 0.1,
        proj_drop: float = 0.2,
        drop_path_rate: float = 0.15,
        head_dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.vit_dim = vit_dim
        self.vit_depth = vit_depth

        # ---------------------------------------------
        # ConvNeXt-Tiny backbone as feature extractor
        # ---------------------------------------------
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=[3],
        )
        self.backbone_out_channels = self.backbone.feature_info.channels()[-1]  # 768

        # ---------------------------------------------
        # Projection: backbone channels -> ViT dim
        # ---------------------------------------------
        self.proj = nn.Linear(self.backbone_out_channels, vit_dim)
        self.proj_dropout = nn.Dropout(proj_drop)

        # ---------------------------------------------
        # CLS token + positional embeddings
        # ---------------------------------------------
        self.max_patches = 196
        self.seq_len = self.max_patches + 1  # + CLS

        self.cls_token = nn.Parameter(torch.zeros(1, 1, vit_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, vit_dim))

        # Initialize tokens
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # ---------------------------------------------
        # Transformer encoder (ViT)
        # ---------------------------------------------
        dpr = torch.linspace(0, drop_path_rate, vit_depth).tolist()

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=vit_dim,
                    num_heads=vit_heads,
                    mlp_ratio=vit_mlp_ratio,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    drop_path=dpr[i],
                )
                for i in range(vit_depth)
            ]
        )
        self.norm = nn.LayerNorm(vit_dim)

        # ---------------------------------------------
        # Residual CNN Feature Fusion (Direct ConvNeXt skip)
        # ---------------------------------------------
        self.cnn_pool = nn.AdaptiveAvgPool2d(1)
        self.cnn_proj = nn.Linear(self.backbone_out_channels, vit_dim)
        self.fusion_norm = nn.LayerNorm(vit_dim)

        # ---------------------------------------------
        # Classification head
        # ---------------------------------------------
        self.head_norm = nn.LayerNorm(vit_dim)
        self.head_dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(vit_dim, num_classes)

    def forward_features(self, x, return_attn: bool = False):
        """
        Extract penultimate CLS features and optionally layer attention matrices.
        Combines ConvNeXt global representation with ViT relational attention.
        """
        features = self.backbone(x)[0]  # [B, C, H', W']
        B, C, H, W = features.shape

        # Global average pooled ConvNeXt representation
        cnn_feat = self.cnn_proj(self.cnn_pool(features).flatten(1))  # [B, vit_dim]

        # Flatten spatial dims: [B, C, H, W] -> [B, H*W, C]
        x_tokens = features.reshape(B, C, H * W).permute(0, 2, 1)  # [B, N, C]
        x_tokens = self.proj_dropout(self.proj(x_tokens))          # [B, N, vit_dim]

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)              # [B, 1, vit_dim]
        x_tokens = torch.cat((cls_tokens, x_tokens), dim=1)        # [B, 1+N, vit_dim]

        # Add positional encoding
        seq_len = x_tokens.size(1)
        x_tokens = x_tokens + self.pos_embed[:, :seq_len, :]

        attn_weights_list = []
        for blk in self.blocks:
            if return_attn:
                x_tokens, attn_w = blk(x_tokens, return_attn=True)
                attn_weights_list.append(attn_w)
            else:
                x_tokens = blk(x_tokens, return_attn=False)

        x_tokens = self.norm(x_tokens)
        cls_out = x_tokens[:, 0]  # [B, vit_dim]

        # Residual Feature Fusion: Pretrained CNN features + Global ViT Attention
        fused_out = self.fusion_norm(cnn_feat + cls_out)

        if return_attn:
            return fused_out, attn_weights_list, (H, W)
        return fused_out

    def forward(self, x):
        fused_out = self.forward_features(x)
        x = self.head_norm(fused_out)
        x = self.head_dropout(x)
        logits = self.head(x)
        return logits

    def compute_attention_rollout(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes Attention Rollout across all ViT layers.
        Recursively combines attention matrices accounting for residual connections:
            A_rollout = A_L * A_{L-1} * ... * A_1
        where A_l = 0.5 * Attention_l + 0.5 * Identity.

        Returns:
            heatmaps: [B, H_orig, W_orig] normalized attention masks in [0, 1].
        """
        self.eval()
        B, _, H_img, W_img = x.shape
        with torch.no_grad():
            _, attn_weights_list, (feat_H, feat_W) = self.forward_features(x, return_attn=True)

            # Initialize identity rollout
            seq_len = attn_weights_list[0].size(-1)
            rollout = torch.eye(seq_len, device=x.device).unsqueeze(0).repeat(B, 1, 1)

            for attn in attn_weights_list:
                # Add residual identity connection and renormalize
                eye = torch.eye(seq_len, device=x.device).unsqueeze(0)
                attn_with_residual = 0.5 * attn + 0.5 * eye
                attn_norm = attn_with_residual / attn_with_residual.sum(dim=-1, keepdim=True)
                rollout = torch.bmm(attn_norm, rollout)

            # CLS token's attention to all image tokens (excluding CLS itself)
            cls_attention = rollout[:, 0, 1:]  # [B, feat_H * feat_W]
            cls_attention = cls_attention.reshape(B, 1, feat_H, feat_W)

            # Interpolate to original image spatial resolution
            heatmaps = F.interpolate(
                cls_attention, size=(H_img, W_img), mode="bilinear", align_corners=False
            ).squeeze(1)

            # Min-Max normalize each image's heatmap
            for b in range(B):
                h_min = heatmaps[b].min()
                h_max = heatmaps[b].max()
                if h_max > h_min:
                    heatmaps[b] = (heatmaps[b] - h_min) / (h_max - h_min)
                else:
                    heatmaps[b] = torch.zeros_like(heatmaps[b])

        return heatmaps

    def get_parameter_groups(self, backbone_lr: float = 1e-5, head_lr: float = 2e-4, weight_decay: float = 0.05):
        """
        Differential learning rates:
          - Pretrained ConvNeXt backbone trains with lower LR to prevent catastrophic forgetting
          - Scratch ViT transformer blocks, projection, and classifier head train with higher LR
        """
        backbone_params = []
        head_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        return [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
