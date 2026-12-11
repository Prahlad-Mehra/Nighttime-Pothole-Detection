"""M2 Baseline & M3 Branch C: Self-contained 7-layer symmetric Zero-DCE++ (DCE-Net).

Implements:
- 7-layer symmetric DCE-Net (~79,416 parameters) predicting 8 iterative pixel-wise curves
- Optional scale-factor curve estimation for real-time speed (Zero-DCE++ design)
- 4 self-supervised zero-reference losses:
    1. Spatial Consistency Loss (L_spa)
    2. Exposure Control Loss (L_exp, E = 0.6)
    3. Color Constancy Loss (L_col)
    4. Illumination Smoothness Total Variation Loss (L_tv)
- Self-supervised trainer saving checkpoints/zero_dce.pt + fast OpenCV BGR enhancer wrapper
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from configs.paths import CHECKPOINTS_DIR, EXPERIMENTS_CONFIG_PATH, load_yaml
from src.utils.reproducibility import get_torch_device, seed_everything

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 7-Layer Symmetric DCE-Net (~79,416 params)
# ---------------------------------------------------------------------------

class DCENet(nn.Module):
    """Self-contained 7-layer symmetric Deep Curve Estimation Network (79,416 params)."""

    def __init__(self, num_channels: int = 32, num_iterations: int = 8, scale_factor: int = 1) -> None:
        super().__init__()
        self.num_iterations = int(num_iterations)
        self.scale_factor = max(1, int(scale_factor))

        self.e_conv1 = nn.Conv2d(3, num_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv3 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv4 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv5 = nn.Conv2d(num_channels * 2, num_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv6 = nn.Conv2d(num_channels * 2, num_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.e_conv7 = nn.Conv2d(num_channels * 2, 3 * self.num_iterations, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Enhance input tensor x in [0, 1] -> returns (enhanced_img, curve_params A)."""
        h, w = x.shape[2], x.shape[3]
        if self.scale_factor > 1 and h >= self.scale_factor * 4 and w >= self.scale_factor * 4:
            x_in = F.interpolate(
                x,
                size=(h // self.scale_factor, w // self.scale_factor),
                mode="bilinear",
                align_corners=False,
            )
        else:
            x_in = x

        x1 = self.relu(self.e_conv1(x_in))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curves = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        if curves.shape[2] != h or curves.shape[3] != w:
            curves = F.interpolate(curves, size=(h, w), mode="bilinear", align_corners=False)

        enhanced = x
        for r in torch.split(curves, 3, dim=1):
            enhanced = enhanced + r * (enhanced * enhanced - enhanced)

        enhanced = torch.clamp(enhanced, 0.0, 1.0)
        return enhanced, curves


# ---------------------------------------------------------------------------
# Four Zero-Reference Self-Supervised Losses
# ---------------------------------------------------------------------------

class SpatialConsistencyLoss(nn.Module):
    """Preserves local structural differences between input and enhanced image."""

    def __init__(self) -> None:
        super().__init__()
        kernel_left = torch.tensor([[[[0, 0, 0], [-1, 1, 0], [0, 0, 0]]]], dtype=torch.float32)
        kernel_right = torch.tensor([[[[0, 0, 0], [0, 1, -1], [0, 0, 0]]]], dtype=torch.float32)
        kernel_up = torch.tensor([[[[0, -1, 0], [0, 1, 0], [0, 0, 0]]]], dtype=torch.float32)
        kernel_down = torch.tensor([[[[0, 0, 0], [0, 1, 0], [0, -1, 0]]]], dtype=torch.float32)
        self.register_buffer("w_left", kernel_left)
        self.register_buffer("w_right", kernel_right)
        self.register_buffer("w_up", kernel_up)
        self.register_buffer("w_down", kernel_down)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org: torch.Tensor, enh: torch.Tensor) -> torch.Tensor:
        org_mean = torch.mean(org, dim=1, keepdim=True)
        enh_mean = torch.mean(enh, dim=1, keepdim=True)
        org_pool = self.pool(org_mean)
        enh_pool = self.pool(enh_mean)

        loss = 0.0
        for w in (self.w_left, self.w_right, self.w_up, self.w_down):
            d_org = F.conv2d(org_pool, w, padding=1)
            d_enh = F.conv2d(enh_pool, w, padding=1)
            loss = loss + torch.pow(d_org - d_enh, 2)
        return torch.mean(loss)


class ExposureControlLoss(nn.Module):
    """Drives local 16x16 patch brightness toward target exposure E = 0.6."""

    def __init__(self, patch_size: int = 16, mean_val: float = 0.6) -> None:
        super().__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = float(mean_val)

    def forward(self, enh: torch.Tensor) -> torch.Tensor:
        gray = torch.mean(enh, dim=1, keepdim=True)
        pooled = self.pool(gray)
        return torch.mean(torch.pow(pooled - self.mean_val, 2))


class ColorConstancyLoss(nn.Module):
    """Gray-World color constancy regularizer preventing color casts."""

    def forward(self, enh: torch.Tensor) -> torch.Tensor:
        mean_rgb = torch.mean(enh, dim=(2, 3))
        mr, mg, mb = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
        d_rg = torch.pow(mr - mg, 2)
        d_rb = torch.pow(mr - mb, 2)
        d_gb = torch.pow(mg - mb, 2)
        return torch.mean(torch.sqrt(d_rg * d_rg + d_rb * d_rb + d_gb * d_gb + 1e-8))


class IlluminationSmoothnessLoss(nn.Module):
    """Total variation penalty enforcing spatial smoothness of curve parameter maps."""

    def forward(self, curves: torch.Tensor) -> torch.Tensor:
        b, c, h, w = curves.shape
        count_h = max(1, (h - 1) * w)
        count_w = max(1, h * (w - 1))
        h_tv = torch.pow(curves[:, :, 1:, :] - curves[:, :, : h - 1, :], 2).sum()
        w_tv = torch.pow(curves[:, :, :, 1:] - curves[:, :, :, : w - 1], 2).sum()
        return 2.0 * (h_tv / count_h + w_tv / count_w) / (b * c)


class ZeroDCELoss(nn.Module):
    """Combined zero-reference self-supervised loss for Zero-DCE++."""

    def __init__(
        self,
        exposure_target: float = 0.6,
        w_spa: float = 1.0,
        w_exp: float = 10.0,
        w_col: float = 5.0,
        w_tv: float = 200.0,
    ) -> None:
        super().__init__()
        self.l_spa = SpatialConsistencyLoss()
        self.l_exp = ExposureControlLoss(patch_size=16, mean_val=exposure_target)
        self.l_col = ColorConstancyLoss()
        self.l_tv = IlluminationSmoothnessLoss()
        self.w_spa = w_spa
        self.w_exp = w_exp
        self.w_col = w_col
        self.w_tv = w_tv

    def forward(
        self,
        org: torch.Tensor,
        enh: torch.Tensor,
        curves: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        spa = self.l_spa(org, enh)
        exp = self.l_exp(enh)
        col = self.l_col(enh)
        tv = self.l_tv(curves)
        total = self.w_spa * spa + self.w_exp * exp + self.w_col * col + self.w_tv * tv
        components = {
            "total": float(total.item()),
            "spatial": float(spa.item()),
            "exposure": float(exp.item()),
            "color": float(col.item()),
            "tv": float(tv.item()),
        }
        return total, components


# ---------------------------------------------------------------------------
# Dataset, Trainer & Inference Wrapper
# ---------------------------------------------------------------------------

class _UnlabeledImageDataset(Dataset):
    """Loads raw nighttime road images resized to img_size for Zero-DCE++ self-supervised training."""

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, image_dir: Path, img_size: int = 256) -> None:
        self.paths = sorted(
            p for p in Path(image_dir).rglob("*") if p.is_file() and p.suffix.lower() in self.IMAGE_EXTS
        )
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = cv2.imread(str(self.paths[idx]))
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return tensor


def train_zero_dce(
    train_image_dir: Path,
    checkpoint_path: Path = CHECKPOINTS_DIR / "zero_dce.pt",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    img_size: Optional[int] = None,
    seed: int = 42,
    force_cpu: bool = False,
    resume: bool = True,
) -> Path:
    """Train 7-layer DCE-Net self-supervised on unlabeled nighttime images and save checkpoint."""
    if resume and checkpoint_path.exists():
        logger.info("Zero-DCE++ checkpoint already exists at %s — skipping training.", checkpoint_path)
        return checkpoint_path

    cfg = load_yaml(EXPERIMENTS_CONFIG_PATH).get("zero_dce", {})
    epochs = int(epochs if epochs is not None else cfg.get("epochs", 15))
    batch_size = int(batch_size if batch_size is not None else cfg.get("batch_size", 16))
    lr = float(lr if lr is not None else cfg.get("lr", 1e-4))
    img_size = int(img_size if img_size is not None else cfg.get("img_size", 256))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("grad_clip_norm", 0.1))
    num_iter = int(cfg.get("num_iterations", 8))
    exp_target = float(cfg.get("exposure_target", 0.6))
    lw = cfg.get("loss_weights", {})

    seed_everything(seed)
    device = get_torch_device(force_cpu=force_cpu)

    dataset = _UnlabeledImageDataset(train_image_dir, img_size=img_size)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found for Zero-DCE++ training in {train_image_dir}")

    workers = 2 if device.type == "cuda" else 0
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = DCENet(num_channels=32, num_iterations=num_iter, scale_factor=1).to(device)
    criterion = ZeroDCELoss(
        exposure_target=exp_target,
        w_spa=float(lw.get("spatial", 1.0)),
        w_exp=float(lw.get("exposure", 10.0)),
        w_col=float(lw.get("color", 5.0)),
        w_tv=float(lw.get("illumination_tv", 200.0)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    history: List[float] = []
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for batch in tqdm(loader, desc=f"Zero-DCE++ Epoch {epoch}/{epochs}", leave=False):
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            enh, curves = model(batch)
            loss, _ = criterion(batch, enh, curves)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            running_loss += float(loss.item()) * batch.size(0)

        avg_loss = running_loss / len(dataset)
        history.append(avg_loss)
        logger.info("Zero-DCE++ Epoch %d/%d - loss: %.4f", epoch, epochs, avg_loss)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_channels": 32,
            "num_iterations": num_iter,
            "history": history,
        },
        checkpoint_path,
    )
    logger.info("Saved Zero-DCE++ checkpoint -> %s", checkpoint_path)
    return checkpoint_path


class ZeroDCEEnhancer:
    """Fast inference wrapper around DCENet operating on OpenCV BGR uint8 images."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
        scale_factor: int = 2,
        use_fp16: bool = True,
    ) -> None:
        self.device = device or get_torch_device()
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.model = DCENet(num_channels=32, num_iterations=8, scale_factor=scale_factor).to(self.device)

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            self.model.load_state_dict(state_dict)

        self.model.eval()
        if self.use_fp16:
            self.model.half()

    @torch.inference_mode()
    def enhance(self, image_bgr: np.ndarray) -> np.ndarray:
        """Enhance a single BGR uint8 image -> returns BGR uint8 image."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() / 255.0 if self.use_fp16 else tensor.float() / 255.0

        enhanced, _ = self.model(tensor)
        out_rgb = (
            enhanced.squeeze(0).float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0
        ).round().astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.enhance(image_bgr)
