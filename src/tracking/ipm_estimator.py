"""Novelty 3: 4-Point Inverse Perspective Mapping (IPM) Physical Pothole Area Estimator.

Projects image-plane pothole bounding boxes onto a metric ground-plane coordinate
system (meters) using a 4-point planar homography to estimate:
  - Physical width (cm)
  - Physical longitudinal depth/length (cm)
  - Estimated road surface area (m^2)
  - Severity tier ("Minor", "Moderate", "Severe")
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from configs.paths import EXPERIMENTS_CONFIG_PATH, load_yaml


@dataclass
class PhysicalPotholeEstimate:
    """Metric physical size estimation for a single pothole detection."""

    width_cm: float
    length_cm: float
    area_m2: float
    severity: str


class IPMAreaEstimator:
    """4-point homography Inverse Perspective Mapping physical size estimator."""

    def __init__(
        self,
        src_norm_points: Optional[Sequence[Sequence[float]]] = None,
        ground_width_m: float = 3.6,
        ground_depth_m: float = 12.0,
        max_width_cm: float = 350.0,
        max_length_cm: float = 400.0,
    ) -> None:
        if src_norm_points is None:
            cfg = load_yaml(EXPERIMENTS_CONFIG_PATH).get("ipm", {})
            src_norm_points = cfg.get(
                "src_norm_points",
                [[0.32, 0.62], [0.68, 0.62], [0.95, 0.96], [0.05, 0.96]],
            )
            ground_width_m = float(cfg.get("ground_width_m", ground_width_m))
            ground_depth_m = float(cfg.get("ground_depth_m", ground_depth_m))

        self.src_norm_points = np.asarray(src_norm_points, dtype=np.float32).reshape(4, 2)
        self.ground_width_m = float(ground_width_m)
        self.ground_depth_m = float(ground_depth_m)
        self.max_width_cm = float(max_width_cm)
        self.max_length_cm = float(max_length_cm)

        # Metric ground rectangle corners in meters:
        # top-left (0, depth), top-right (width, depth), bottom-right (width, 0), bottom-left (0, 0)
        self._dst_metric = np.array(
            [
                [0.0, self.ground_depth_m],
                [self.ground_width_m, self.ground_depth_m],
                [self.ground_width_m, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float32,
        )
        self._cached_size: Optional[Tuple[int, int]] = None
        self._H: Optional[np.ndarray] = None

    def get_homography(self, image_width: int, image_height: int) -> np.ndarray:
        """Compute (and cache) the 3x3 pixel-to-meter homography matrix H."""
        size = (int(image_width), int(image_height))
        if self._cached_size == size and self._H is not None:
            return self._H

        src_px = self.src_norm_points.copy()
        src_px[:, 0] *= float(image_width)
        src_px[:, 1] *= float(image_height)
        self._H = cv2.getPerspectiveTransform(src_px, self._dst_metric)
        self._cached_size = size
        return self._H

    def pixel_to_ground(
        self,
        points_xy: np.ndarray,
        image_width: int,
        image_height: int,
    ) -> np.ndarray:
        """Project pixel coordinates (N, 2) onto metric ground coordinates (N, 2) in meters."""
        H = self.get_homography(image_width, image_height)
        pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(pts, H)
        return warped.reshape(-1, 2)

    @staticmethod
    def classify_severity(area_m2: float) -> str:
        """Classify pothole road hazard severity from estimated physical surface area."""
        if area_m2 >= 0.25:
            return "Severe"
        if area_m2 >= 0.08:
            return "Moderate"
        return "Minor"

    def estimate_bbox(
        self,
        bbox_xyxy: Tuple[float, float, float, float],
        image_width: int,
        image_height: int,
    ) -> PhysicalPotholeEstimate:
        """Estimate physical width (cm), length (cm), and elliptical surface area (m^2).

        Uses the bottom-edge road contact segment [(x1, y2), (x2, y2)] for width and
        projects the vertical center span [(xc, y2), (xc, y1_clamped)] for depth.
        """
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        # Clamp top y slightly below vanishing horizon to prevent homography singularity
        horizon_y = float(np.min(self.src_norm_points[:, 1]) * image_height)
        safe_y1 = max(y1, horizon_y * 0.88)
        safe_y2 = max(y2, safe_y1 + 2.0)
        xc = 0.5 * (x1 + x2)

        pts_px = np.array(
            [
                [x1, safe_y2],
                [x2, safe_y2],
                [xc, safe_y2],
                [xc, safe_y1],
            ],
            dtype=np.float32,
        )
        pts_m = self.pixel_to_ground(pts_px, image_width=image_width, image_height=image_height)

        width_m = float(np.linalg.norm(pts_m[1] - pts_m[0]))
        length_m = float(np.linalg.norm(pts_m[3] - pts_m[2]))

        width_cm = float(np.clip(width_m * 100.0, 1.0, self.max_width_cm))
        length_cm = float(np.clip(length_m * 100.0, 1.0, self.max_length_cm))

        # Elliptical pothole footprint approximation: pi/4 * width * length
        area_m2 = float(np.pi / 4.0 * (width_cm / 100.0) * (length_cm / 100.0))

        return PhysicalPotholeEstimate(
            width_cm=round(width_cm, 1),
            length_cm=round(length_cm, 1),
            area_m2=round(area_m2, 4),
            severity=self.classify_severity(area_m2),
        )
