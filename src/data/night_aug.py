"""Physics-informed nighttime augmentation for Stage 1 daytime-to-night transfer.

Simulates realistic automotive nighttime degradation without shifting bounding boxes:
  1. Gamma darkening (gamma ~ U(1.8, 3.2))
  2. Radial elliptical headlight-cone falloff mask
  3. Poisson-Gaussian camera shot + read noise
  4. Directional vehicle motion blur (kernel_size in {3, 5, 7})
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from configs.paths import write_yolo_dataset_yaml


class NightAugmenter:
    """Physics-informed synthetic nighttime transform for RGB/BGR uint8 road images."""

    def __init__(
        self,
        apply_prob: float = 0.50,
        gamma_range: Tuple[float, float] = (1.8, 3.2),
        headlight_prob: float = 0.70,
        noise_prob: float = 0.65,
        motion_blur_prob: float = 0.45,
        blur_kernels: Sequence[int] = (3, 5, 7),
        seed: Optional[int] = None,
    ) -> None:
        self.apply_prob = apply_prob
        self.gamma_range = gamma_range
        self.headlight_prob = headlight_prob
        self.noise_prob = noise_prob
        self.motion_blur_prob = motion_blur_prob
        self.blur_kernels = tuple(int(k) for k in blur_kernels)
        self.rng = np.random.default_rng(seed)

    def apply_gamma(self, img_float: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
        """Apply nonlinear gamma darkening (values in [0, 1])."""
        g = float(gamma if gamma is not None else self.rng.uniform(*self.gamma_range))
        return np.power(np.clip(img_float, 0.0, 1.0), g)

    def apply_headlight_cone(self, img_float: np.ndarray) -> np.ndarray:
        """Apply a radial elliptical headlight-cone falloff mask originating from bottom-center."""
        h, w = img_float.shape[:2]
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

        # Headlight beam center near lower-middle road horizon
        cx = float(self.rng.uniform(0.42, 0.58))
        cy = float(self.rng.uniform(0.72, 0.92))
        rx = float(self.rng.uniform(0.32, 0.52))
        ry = float(self.rng.uniform(0.35, 0.60))

        dist_sq = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
        ambient_floor = float(self.rng.uniform(0.12, 0.30))
        beam_gain = float(self.rng.uniform(0.85, 1.15))

        mask = ambient_floor + (beam_gain - ambient_floor) * np.exp(-0.75 * dist_sq)
        mask = np.clip(mask, ambient_floor, 1.15)[:, :, None]
        return np.clip(img_float * mask, 0.0, 1.0)

    def apply_poisson_gaussian_noise(self, img_float: np.ndarray) -> np.ndarray:
        """Add realistic low-light CMOS shot (Poisson) + read (Gaussian) noise."""
        peak = float(self.rng.uniform(35.0, 110.0))
        shot = self.rng.poisson(np.clip(img_float, 0.0, 1.0) * peak).astype(np.float32) / peak
        read_sigma = float(self.rng.uniform(0.008, 0.030))
        read = self.rng.normal(0.0, read_sigma, size=img_float.shape).astype(np.float32)
        return np.clip(shot + read, 0.0, 1.0)

    def apply_directional_motion_blur(
        self,
        img_uint8: np.ndarray,
        kernel_size: Optional[int] = None,
        angle_deg: Optional[float] = None,
    ) -> np.ndarray:
        """Apply directional linear motion blur simulating moving dashcam capture."""
        k = int(kernel_size if kernel_size is not None else self.rng.choice(self.blur_kernels))
        if k < 3:
            return img_uint8
        if k % 2 == 0:
            k += 1

        angle = float(angle_deg if angle_deg is not None else self.rng.uniform(-25.0, 25.0))
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        rot_mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot_mat, (k, k))
        s = kernel.sum()
        if s > 0:
            kernel /= s
        return cv2.filter2D(img_uint8, -1, kernel)

    def transform(self, image: np.ndarray, force: bool = False) -> np.ndarray:
        """Apply the full physics-informed nighttime transform to a uint8 BGR/RGB image."""
        if not force and self.rng.random() > self.apply_prob:
            return image.copy()

        img_f = image.astype(np.float32) / 255.0
        img_f = self.apply_gamma(img_f)

        if force or self.rng.random() < self.headlight_prob:
            img_f = self.apply_headlight_cone(img_f)

        if force or self.rng.random() < self.noise_prob:
            img_f = self.apply_poisson_gaussian_noise(img_f)

        out_u8 = np.clip(np.round(img_f * 255.0), 0, 255).astype(np.uint8)

        if force or self.rng.random() < self.motion_blur_prob:
            out_u8 = self.apply_directional_motion_blur(out_u8)

        return out_u8

    def __call__(self, image: np.ndarray, force: bool = False) -> np.ndarray:
        return self.transform(image, force=force)


def create_stage1_night_augmented_dataset(
    day_dataset_dir: Path,
    output_dir: Path,
    apply_prob: float = 0.50,
    seed: int = 42,
) -> Path:
    """Create a Stage 1 training view of day_rdd2022 where 50% of train images receive NightAug.

    Validation images remain untouched so Stage 1 val mAP is measured consistently,
    and labels are preserved identically since NightAug is purely photometric/blur.
    """
    marker = output_dir / ".night_aug_ready"
    yaml_path = output_dir / "dataset.yaml"
    if marker.exists() and yaml_path.exists():
        return yaml_path

    augmenter = NightAugmenter(apply_prob=apply_prob, seed=seed)

    for split in ("train", "val"):
        src_img_dir = day_dataset_dir / "images" / split
        src_lbl_dir = day_dataset_dir / "labels" / split
        dst_img_dir = output_dir / "images" / split
        dst_lbl_dir = output_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        if not src_img_dir.exists():
            continue

        img_paths = sorted(p for p in src_img_dir.iterdir() if p.is_file())
        for img_path in tqdm(img_paths, desc=f"Stage1 NightAug [{split}]", leave=False):
            dst_img = dst_img_dir / img_path.name
            src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
            dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"

            if split == "train":
                img = cv2.imread(str(img_path))
                if img is not None:
                    aug_img = augmenter(img, force=False)
                    cv2.imwrite(str(dst_img), aug_img)
                else:
                    shutil.copy2(img_path, dst_img)
            else:
                shutil.copy2(img_path, dst_img)

            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)

    write_yolo_dataset_yaml(
        output_path=yaml_path,
        root_dir=output_dir,
        train_rel="images/train",
        val_rel="images/val",
        test_rel=None,
    )
    marker.write_text("ok\n", encoding="utf-8")
    return yaml_path
