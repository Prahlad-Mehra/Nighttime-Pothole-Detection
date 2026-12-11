"""Novelty 1: Rec. 601 Luminance & HSV Glare Adaptive Router (<1.5 ms/frame gate).

Dispatches every frame dynamically to prevent over-enhancement on bright dusk/streetlit scenes
while suppressing wet-asphalt glare and lifting pitch-black rural shadows:
  - Branch A (Bypass):             L >= tau_high AND R_glare <= tau_glare  -> untouched RGB
  - Branch B (Glare Suppression):  R_glare > tau_glare                     -> HSV mask + Telea + CLAHE(1.5)
  - Branch C (Deep Shadow Lift):   L < tau_high AND R_glare <= tau_glare   -> Zero-DCE++ + bilateral denoise
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from configs.paths import EXPERIMENTS_CONFIG_PATH, load_yaml
from src.preprocessing.glare_suppress import GlareSuppressor
from src.preprocessing.zero_dce import ZeroDCEEnhancer


@dataclass
class RoutingDecision:
    """Per-frame router telemetry for logging, Gradio UI badges, and reporting."""

    branch: str            # "bypass" | "glare_suppress" | "deep_shadow_lift"
    branch_label: str      # Human-readable label
    luminance: float       # Rec. 601 L in [0, 255]
    glare_ratio: float     # Fraction of specular pixels in [0, 1]
    gate_ms: float         # Routing gate latency in milliseconds
    total_ms: float        # Gate + branch enhancement latency in milliseconds


class AdaptiveIlluminationRouter:
    """Rec. 601 Luminance & HSV Specular Glare Adaptive Preprocessing Router."""

    BRANCH_BYPASS = "bypass"
    BRANCH_GLARE = "glare_suppress"
    BRANCH_SHADOW = "deep_shadow_lift"

    BRANCH_LABELS = {
        BRANCH_BYPASS: "Branch A: Bypass (Natural Contrast)",
        BRANCH_GLARE: "Branch B: Specular Glare Suppressed",
        BRANCH_SHADOW: "Branch C: Zero-DCE++ Shadow Lift",
    }

    def __init__(
        self,
        zero_dce_ckpt: Optional[Path] = None,
        tau_high: float = 105.0,
        tau_glare: float = 0.04,
        glare_v_thresh: int = 235,
        glare_s_thresh: int = 40,
        clahe_glare_clip: float = 1.5,
        bilateral_d: int = 5,
        bilateral_sigma_color: float = 35.0,
        bilateral_sigma_space: float = 35.0,
        zero_dce_enhancer: Optional[ZeroDCEEnhancer] = None,
        gate_downsample_width: int = 160,
    ) -> None:
        self.tau_high = float(tau_high)
        self.tau_glare = float(tau_glare)
        self.glare_v_thresh = int(glare_v_thresh)
        self.glare_s_thresh = int(glare_s_thresh)
        self.bilateral_d = int(bilateral_d)
        self.bilateral_sigma_color = float(bilateral_sigma_color)
        self.bilateral_sigma_space = float(bilateral_sigma_space)
        self.gate_downsample_width = int(gate_downsample_width)

        self.glare_suppressor = GlareSuppressor(
            v_thresh=self.glare_v_thresh,
            s_thresh=self.glare_s_thresh,
            clahe_clip_limit=clahe_glare_clip,
        )
        # Gentle LAB CLAHE used after Zero-DCE++ in Branch C to preserve sharp asphalt crack edges
        self._shadow_clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        self._zero_dce = zero_dce_enhancer
        self._zero_dce_ckpt = zero_dce_ckpt

    @classmethod
    def from_config(
        cls,
        zero_dce_ckpt: Optional[Path] = None,
        zero_dce_enhancer: Optional[ZeroDCEEnhancer] = None,
    ) -> "AdaptiveIlluminationRouter":
        """Instantiate router using parameters from configs/experiments.yaml."""
        cfg = load_yaml(EXPERIMENTS_CONFIG_PATH).get("adaptive_router", {})
        return cls(
            zero_dce_ckpt=zero_dce_ckpt,
            tau_high=float(cfg.get("tau_high", 105.0)),
            tau_glare=float(cfg.get("tau_glare", 0.04)),
            glare_v_thresh=int(cfg.get("glare_v_thresh", 235)),
            glare_s_thresh=int(cfg.get("glare_s_thresh", 40)),
            clahe_glare_clip=float(cfg.get("clahe_glare_clip", 1.5)),
            bilateral_d=int(cfg.get("bilateral_d", 5)),
            bilateral_sigma_color=float(cfg.get("bilateral_sigma_color", 35.0)),
            bilateral_sigma_space=float(cfg.get("bilateral_sigma_space", 35.0)),
            zero_dce_enhancer=zero_dce_enhancer,
        )

    @property
    def zero_dce(self) -> ZeroDCEEnhancer:
        """Lazily initialize Zero-DCE++ so Branch A/B frames never pay GPU init overhead."""
        if self._zero_dce is None:
            self._zero_dce = ZeroDCEEnhancer(checkpoint_path=self._zero_dce_ckpt)
        return self._zero_dce

    def compute_gate_metrics(self, image_bgr: np.ndarray) -> Tuple[float, float, float]:
        """Ultra-fast (<1.5 ms) Rec. 601 luminance & HSV glare ratio computation."""
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        if w > self.gate_downsample_width:
            scale = self.gate_downsample_width / float(w)
            probe = cv2.resize(
                image_bgr,
                (self.gate_downsample_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            probe = image_bgr

        # Rec. 601 luminance: L = 0.299*R + 0.587*G + 0.114*B (OpenCV BGR order)
        # cv2.cvtColor BGR2GRAY implements exact BT.601 weights in optimized SIMD C++
        gray = cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY)
        luminance = float(gray.mean())

        # Evaluate specular glare strictly on lower 70% road ROI (excluding sky/overhead streetlamps)
        ph = probe.shape[0]
        y0 = int(round(ph * 0.30)) if ph >= 20 else 0
        hsv = cv2.cvtColor(probe[y0:, :, :], cv2.COLOR_BGR2HSV)
        glare_mask = (hsv[:, :, 2] > self.glare_v_thresh) & (hsv[:, :, 1] < self.glare_s_thresh)
        glare_ratio = float(glare_mask.mean())
        gate_ms = (time.perf_counter() - t0) * 1000.0
        return luminance, glare_ratio, gate_ms

    def select_branch(self, luminance: float, glare_ratio: float) -> str:
        """Apply the 3-way adaptive routing rule.

        Glare check takes priority on wet/headlight frames; otherwise luminance gates
        between natural-contrast Bypass (Branch A) and Zero-DCE++ Shadow Lift (Branch C).
        """
        if glare_ratio > self.tau_glare:
            return self.BRANCH_GLARE
        if luminance >= self.tau_high:
            return self.BRANCH_BYPASS
        return self.BRANCH_SHADOW

    def calibrate_thresholds(
        self,
        val_image_paths: Sequence[Path],
        default_tau_high: float = 105.0,
        default_tau_glare: float = 0.04,
    ) -> Dict[str, float]:
        """Auto-calibrate tau_high and tau_glare on night_unified/val luminance distribution.

        Anchors thresholds within physically bounded ranges so extreme dataset skew cannot
        disable any branch:
          - tau_high clamped to [85.0, 125.0] (around upper quartile of nighttime luminance)
          - tau_glare clamped to [0.025, 0.065] (around 85th percentile of glare ratio)
        """
        lums = []
        glares = []
        for p in val_image_paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            lum, glare, _ = self.compute_gate_metrics(img)
            lums.append(lum)
            glares.append(glare)

        if len(lums) < 10:
            self.tau_high = default_tau_high
            self.tau_glare = default_tau_glare
        else:
            q75_lum = float(np.percentile(lums, 75))
            q85_glare = float(np.percentile(glares, 85))
            self.tau_high = float(np.clip(0.5 * default_tau_high + 0.5 * q75_lum, 85.0, 125.0))
            self.tau_glare = float(np.clip(0.5 * default_tau_glare + 0.5 * q85_glare, 0.025, 0.065))

        return {"tau_high": round(self.tau_high, 3), "tau_glare": round(self.tau_glare, 5)}

    def process(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, RoutingDecision]:
        """Route and enhance a single BGR uint8 frame, returning (enhanced_bgr, telemetry)."""
        t_start = time.perf_counter()
        luminance, glare_ratio, gate_ms = self.compute_gate_metrics(image_bgr)
        branch = self.select_branch(luminance, glare_ratio)

        if branch == self.BRANCH_BYPASS:
            out = image_bgr.copy()
        elif branch == self.BRANCH_GLARE:
            out = self.glare_suppressor.suppress(image_bgr)
        else:
            # Deep shadow lift: Zero-DCE++ illumination recovery + gentle LAB CLAHE
            # (preserves crisp pavement crack edges rather than heavy bilateral blurring)
            lifted = self.zero_dce.enhance(image_bgr)
            lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_eq = self._shadow_clahe.apply(l_chan)
            out = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        decision = RoutingDecision(
            branch=branch,
            branch_label=self.BRANCH_LABELS[branch],
            luminance=round(luminance, 3),
            glare_ratio=round(glare_ratio, 5),
            gate_ms=round(gate_ms, 4),
            total_ms=round(total_ms, 4),
        )
        return out, decision

    def __call__(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, RoutingDecision]:
        return self.process(image_bgr)
