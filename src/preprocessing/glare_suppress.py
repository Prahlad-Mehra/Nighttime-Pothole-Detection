"""Branch B: HSV Wet-Asphalt & Oncoming Headlight Specular Glare Suppression."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class GlareSuppressor:
    """Suppresses specular glare via HSV highlight masking, Telea inpainting, and gentle CLAHE."""

    def __init__(
        self,
        v_thresh: int = 235,
        s_thresh: int = 40,
        inpaint_radius: int = 3,
        clahe_clip_limit: float = 1.5,
        clahe_tile_grid: Tuple[int, int] = (8, 8),
        max_inpaint_ratio: float = 0.12,
        road_roi_top_frac: float = 0.30,
    ) -> None:
        self.v_thresh = int(v_thresh)
        self.s_thresh = int(s_thresh)
        self.inpaint_radius = int(inpaint_radius)
        self.max_inpaint_ratio = float(max_inpaint_ratio)
        self.road_roi_top_frac = float(road_roi_top_frac)
        self._clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip_limit),
            tileGridSize=(int(clahe_tile_grid[0]), int(clahe_tile_grid[1])),
        )
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def build_glare_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        """Compute binary uint8 specular highlight mask on the lower road ROI (V > v_thresh & S < s_thresh)."""
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 2] > self.v_thresh) & (hsv[:, :, 1] < self.s_thresh)).astype(np.uint8) * 255
        h = image_bgr.shape[0]
        y0 = int(round(h * self.road_roi_top_frac)) if h >= 20 else 0
        if y0 > 0:
            mask[:y0, :] = 0
        return cv2.dilate(mask, self._dilate_kernel, iterations=1)

    def suppress(self, image_bgr: np.ndarray) -> np.ndarray:
        """Apply HSV highlight masking + Telea inpainting + gentle LAB CLAHE (clipLimit=1.5)."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected BGR uint8 image of shape (H, W, 3)")

        mask = self.build_glare_mask(image_bgr)
        mask_ratio = float((mask > 0).mean())

        if 0.0 < mask_ratio <= self.max_inpaint_ratio:
            # Inpaint specular blobs at half-res if image is large to preserve real-time FPS
            h, w = image_bgr.shape[:2]
            if max(h, w) > 640:
                small_img = cv2.resize(image_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                small_mask = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
                inpainted_small = cv2.inpaint(small_img, small_mask, self.inpaint_radius, cv2.INPAINT_TELEA)
                inpainted_up = cv2.resize(inpainted_small, (w, h), interpolation=cv2.INTER_LINEAR)
                work = image_bgr.copy()
                work[mask > 0] = inpainted_up[mask > 0]
            else:
                work = cv2.inpaint(image_bgr, mask, self.inpaint_radius, cv2.INPAINT_TELEA)
        elif mask_ratio > self.max_inpaint_ratio:
            # Extreme overexposure: soft luminance compression instead of heavy inpainting
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
            v = hsv[:, :, 2]
            v = np.where(mask > 0, 180.0 + 0.25 * (v - 180.0), v)
            hsv[:, :, 2] = np.clip(v, 0.0, 255.0)
            work = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        else:
            work = image_bgr.copy()

        # Gentle LAB-space CLAHE to recover nearby wet pavement texture without noise blow-up
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self._clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.suppress(image_bgr)
