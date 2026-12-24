"""
diffusion.py
------------
Implements a Conditional UNet denoiser with sinusoidal timestep embeddings,
class label conditioning, residual blocks, skip connections, and bottleneck
self-attention for 28x28 MNIST diffusion modeling.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps, dim):
    """
    Create sinusoidal timestep embeddings of shape (B, dim).
    """
    device = timesteps.device
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
    )
    args = timesteps[:, None].float() * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class SelfAttention2d(nn.Module):
    """Lightweight multi-head self-attention for 2D feature maps (used at 7x7 bottleneck)."""

    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        h_norm = self.norm(x).view(b, c, h * w).transpose(1, 2)  # (B, H*W, C)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm, need_weights=False)
        attn_out = attn_out.transpose(1, 2).view(b, c, h, w)
        return x + attn_out


class ResidualBlock(nn.Module):
    """Convolutional residual block conditioned on timestep and class label embeddings."""

    def __init__(self, in_channels, out_channels, time_dim, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

        self.time_emb = nn.Linear(time_dim, out_channels)
        self.label_emb = nn.Embedding(num_classes, out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, t_emb, y):
        h = F.silu(self.norm1(self.conv1(x)))
        cond = self.time_emb(t_emb)[:, :, None, None] + self.label_emb(y)[:, :, None, None]
        h = h + cond
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.shortcut(x)


class ConditionalUNet(nn.Module):
    """
    Encoder-decoder Conditional UNet that predicts additive Gaussian noise eps
    given noisy image x_t (B, 1, 28, 28), diffusion timestep t (B,), and digit label y (B,).
    """

    def __init__(self, num_classes=10, img_channels=1, base_channels=64, time_dim=128):
        super().__init__()
        self.num_classes = num_classes
        self.img_channels = img_channels
        self.base_channels = base_channels
        self.time_dim = time_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Encoder (28 -> 14 -> 7)
        self.down1 = ResidualBlock(img_channels, base_channels, time_dim, num_classes)
        self.down2 = ResidualBlock(base_channels, base_channels * 2, time_dim, num_classes)
        self.down3 = ResidualBlock(base_channels * 2, base_channels * 4, time_dim, num_classes)

        # Bottleneck (7x7) with self-attention
        self.mid1 = ResidualBlock(base_channels * 4, base_channels * 4, time_dim, num_classes)
        self.mid_attn = SelfAttention2d(base_channels * 4, num_heads=4)
        self.mid2 = ResidualBlock(base_channels * 4, base_channels * 4, time_dim, num_classes)

        # Decoder with skip connections (7 -> 14 -> 28)
        self.up3 = ResidualBlock(base_channels * 6, base_channels * 2, time_dim, num_classes)
        self.up2 = ResidualBlock(base_channels * 3, base_channels, time_dim, num_classes)
        self.up1 = ResidualBlock(base_channels + img_channels, base_channels, time_dim, num_classes)

        self.out_norm = nn.GroupNorm(8, base_channels)
        self.output = nn.Conv2d(base_channels, img_channels, kernel_size=1)

    def forward(self, x, t, y):
        t_emb = self.time_mlp(timestep_embedding(t, self.time_dim))

        # Downsampling path
        h1 = self.down1(x, t_emb, y)                      # (B, C, 28, 28)
        h2 = self.down2(F.avg_pool2d(h1, 2), t_emb, y)    # (B, 2C, 14, 14)
        h3 = self.down3(F.avg_pool2d(h2, 2), t_emb, y)    # (B, 4C, 7, 7)

        # Bottleneck
        h_mid = self.mid1(h3, t_emb, y)
        h_mid = self.mid_attn(h_mid)
        h_mid = self.mid2(h_mid, t_emb, y)

        # Upsampling path with skip connections
        h = F.interpolate(h_mid, size=h2.shape[-2:], mode="nearest")
        h = self.up3(torch.cat([h, h2], dim=1), t_emb, y)  # (B, 2C, 14, 14)

        h = F.interpolate(h, size=h1.shape[-2:], mode="nearest")
        h = self.up2(torch.cat([h, h1], dim=1), t_emb, y)  # (B, C, 28, 28)

        h = self.up1(torch.cat([h, x], dim=1), t_emb, y)   # (B, C, 28, 28)

        return self.output(F.silu(self.out_norm(h)))
