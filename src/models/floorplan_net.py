"""FloorPlanNet: Multi-Task Residual U-Net + ASPP + SE Attention (oneDNN/ONNX Optimized).

Takes 6-channel pure raster input tiles:
  [R, G, B, Inverted_Gray, Normalized_Sobel_AbsX, Normalized_Sobel_AbsY]
Outputs two pixel-level heads:
  1. seg_logits (B, 5, H, W):
     0 = background / clutter (furniture, stairs, hatching, dimensions, grid lines)
     1 = structural wall
     2 = RCC column / pier
     3 = door assembly (swing arc + leaf + opening)
     4 = window / ventilator / glazing strip
  2. dist_pred (B, 1, H, W):
     Normalized Euclidean Distance Transform inside structural walls [0..1]
"""

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_6channel_input(image_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (H, W, 3) into float32 (6, H, W) tensor-ready array."""
    rgb_f = image_rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    inv_gray = 1.0 - gray

    gx = cv2.Sobel(inv_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inv_gray, cv2.CV_32F, 0, 1, ksize=3)
    abs_gx = np.clip(np.abs(gx) / 2.0, 0.0, 1.0)
    abs_gy = np.clip(np.abs(gy) / 2.0, 0.0, 1.0)

    stacked = np.stack(
        [rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2], inv_gray, abs_gx, abs_gy],
        axis=0,
    )
    return stacked.astype(np.float32)


class SqueezeExcite(nn.Module):
    """Channel attention block highlighting structural strokes over clutter."""

    def __init__(self, channels: int, reduction: int = 6):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResConvBlock(nn.Module):
    """Residual Conv-BN-ReLU block with SE attention (fuses cleanly in ONNXRuntime)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.proj = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SqueezeExcite(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.se(out)
        return self.act(out + residual)


class ASPPBottleneck(nn.Module):
    """Atrous Spatial Pyramid Pooling capturing multi-scale wall & door-arc context."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.fuse(cat)


class FloorPlanNet(nn.Module):
    """Multi-Task Architectural Floor Plan Segmentation & Wall Distance Network."""

    def __init__(self, in_channels: int = 6, num_classes: int = 5, base_ch: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.enc1 = ResConvBlock(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResConvBlock(c2, c3)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResConvBlock(c3, c4)

        self.aspp = ASPPBottleneck(c4, c4)

        self.dec3 = ResConvBlock(c4 + c3, c3)
        self.dec2 = ResConvBlock(c3 + c2, c2)
        self.dec1 = ResConvBlock(c2 + c1, c1)

        self.seg_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, num_classes, kernel_size=1),
        )
        self.dist_head = nn.Sequential(
            nn.Conv2d(c1, max(8, c1 // 2), kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(max(8, c1 // 2)),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, c1 // 2), 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.aspp(e4)

        u3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        seg_logits = self.seg_head(d1)
        dist_pred = self.dist_head(d1)
        return seg_logits, dist_pred
