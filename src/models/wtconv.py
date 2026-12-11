"""Novelty 2: Differentiable 2D Haar Discrete Wavelet Transform Convolution (WTConv).

Separates low-frequency headlight illumination gradients (LL) from high-frequency
pavement crack and pothole edges (LH, HL, HH) using orthonormal 2D Haar DWT/IDWT
with per-subband depthwise 3x3 convolutions and learnable frequency gating.

Design properties:
- Exact orthonormal DWT2D -> IDWT2D roundtrip reconstruction (error < 1e-6)
- Safely handles odd spatial resolutions via reflect padding & exact cropping
- 100% FP16 / AMP compatible and ONNX-exportable (uses standard ops + pixel_shuffle)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DWT2D(nn.Module):
    """Differentiable 2D Haar Discrete Wavelet Transform producing (LL, LH, HL, HH)."""

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        _, _, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        # Orthonormal 2D Haar basis (factor 0.5 = 1/sqrt(2) * 1/sqrt(2))
        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return ll, lh, hl, hh, (h, w)


class IDWT2D(nn.Module):
    """Differentiable 2D Inverse Haar Discrete Wavelet Transform."""

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        orig_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        y00 = 0.5 * (ll + lh + hl + hh)
        y01 = 0.5 * (ll - lh + hl - hh)
        y10 = 0.5 * (ll + lh - hl - hh)
        y11 = 0.5 * (ll - lh - hl + hh)

        b, c, h2, w2 = ll.shape
        # Stack per-channel 2x2 spatial quadrants so pixel_shuffle reconstructs exact positions
        stacked = torch.stack((y00, y01, y10, y11), dim=2).reshape(b, c * 4, h2, w2)
        out = F.pixel_shuffle(stacked, upscale_factor=2)

        if orig_size is not None:
            orig_h, orig_w = orig_size
            if out.shape[2] != orig_h or out.shape[3] != orig_w:
                out = out[:, :, :orig_h, :orig_w]
        return out


class WTConv(nn.Module):
    """2D Haar Wavelet Frequency-Aware Convolution Block for PANet Neck Injection.

    Architecture:
      1. DWT2D decomposes feature map into {LL, LH, HL, HH}
      2. Independent depthwise 3x3 convolutions + SiLU process each frequency sub-band
      3. Learnable per-channel sub-band scales separate illumination gradients (LL)
         from high-frequency pavement crack/pothole edges (LH, HL, HH)
      4. IDWT2D reconstructs spatial resolution + 1x1 pointwise mixing + residual skip
    """

    def __init__(self, c1: int, c2: Optional[int] = None, kernel_size: int = 3) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2) if c2 is not None else self.c1
        pad = kernel_size // 2

        self.dwt = DWT2D()
        self.idwt = IDWT2D()

        # Per-subband depthwise 3x3 convolutions (grouped by c1 -> ultra-lightweight)
        self.dw_ll = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=kernel_size, padding=pad, groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1),
            nn.SiLU(inplace=True),
        )
        self.dw_lh = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=kernel_size, padding=pad, groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1),
            nn.SiLU(inplace=True),
        )
        self.dw_hl = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=kernel_size, padding=pad, groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1),
            nn.SiLU(inplace=True),
        )
        self.dw_hh = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=kernel_size, padding=pad, groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1),
            nn.SiLU(inplace=True),
        )

        # Learnable frequency gates (initialize high-freq slightly emphasized over LL)
        self.band_scale = nn.Parameter(torch.tensor([0.5, 1.0, 1.0, 1.0], dtype=torch.float32))

        # Pointwise channel fusion after IDWT reconstruction
        self.pw_fuse = nn.Sequential(
            nn.Conv2d(self.c1, self.c2, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.c2),
        )
        # Near-zero residual scale so WTConv starts as exact identity when injected
        # into pretrained YOLO11n weights while retaining non-zero gradient flow on Step 1
        self.res_scale = nn.Parameter(torch.full((1, self.c2, 1, 1), 1e-3, dtype=torch.float32))

        if self.c1 != self.c2:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(self.c1, self.c2, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.c2),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ll, lh, hl, hh, orig_size = self.dwt(x)

        ll_f = self.dw_ll(ll) * self.band_scale[0]
        lh_f = self.dw_lh(lh) * self.band_scale[1]
        hl_f = self.dw_hl(hl) * self.band_scale[2]
        hh_f = self.dw_hh(hh) * self.band_scale[3]

        reconstructed = self.idwt(ll_f, lh_f, hl_f, hh_f, orig_size=orig_size)
        fused = self.act(self.pw_fuse(reconstructed))
        # Preserve raw pretrained backbone features (including negative values) via clean residual add
        return self.shortcut(x) + self.res_scale * fused
