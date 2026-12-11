"""M1 Baseline: Unconditional Classical Enhancement (3x3 Median Filter + LAB-space CLAHE)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class ClassicalEnhancer:
    """Applies a 3x3 Median Filter followed by LAB-space CLAHE to every frame."""

    def __init__(
        self,
        median_ksize: int = 3,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
    ) -> None:
        self.median_ksize = int(median_ksize)
        self.clip_limit = float(clip_limit)
        self.tile_grid_size = (int(tile_grid_size[0]), int(tile_grid_size[1]))
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )

    def enhance(self, image_bgr: np.ndarray) -> np.ndarray:
        """Enhance a BGR uint8 image using 3x3 Median + LAB L-channel CLAHE."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected BGR uint8 image of shape (H, W, 3)")

        denoised = cv2.medianBlur(image_bgr, self.median_ksize)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self._clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.enhance(image_bgr)
