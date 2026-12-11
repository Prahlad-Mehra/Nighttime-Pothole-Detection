"""EigenCAM Visual Attention Map Generator for M0 (YOLO11n) vs M3 (YOLO11n-WTConv).

Computes first principal component (SVD) of neck activation maps via clean PyTorch
forward hooks — compatible with both standard YOLO11n and YOLO11n-WTConv on CPU & GPU
without fragile tuple-unpacking failures.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


class YOLO11EigenCAM:
    """Self-contained EigenCAM explainer for Ultralytics YOLO11n & YOLO11n-WTConv."""

    def __init__(
        self,
        yolo_model,
        target_layer: Optional[nn.Module] = None,
        imgsz: int = 640,
    ) -> None:
        self.yolo_model = yolo_model
        self.nn_model = yolo_model.model if hasattr(yolo_model, "model") else yolo_model
        self.imgsz = int(imgsz)
        self.target_layer = target_layer or self._select_default_layer()
        self._activation: Optional[torch.Tensor] = None

    def _select_default_layer(self) -> nn.Module:
        """Select the last PANet neck feature block immediately before Detect head."""
        layers = getattr(self.nn_model, "model", None)
        if layers is not None and len(layers) >= 4:
            # Layer -2 is the last C3k2 neck block before Detect (-1); -4 is P4 neck fusion
            return layers[-4]
        # Fallback: last Conv2d module
        convs = [m for m in self.nn_model.modules() if isinstance(m, nn.Conv2d)]
        if not convs:
            raise RuntimeError("Could not find a target convolutional layer for EigenCAM.")
        return convs[-1]

    def _hook(self, _module: nn.Module, _inputs, output) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        self._activation = tensor.detach().float()

    @staticmethod
    def _eigen_projection(activations: torch.Tensor) -> np.ndarray:
        """Compute first principal component spatial map (EigenCAM) via SVD."""
        # activations: (1, C, H, W)
        act = activations[0]
        c, h, w = act.shape
        reshaped = act.reshape(c, h * w)
        reshaped = reshaped - reshaped.mean(dim=1, keepdim=True)

        try:
            u, _, _ = torch.linalg.svd(reshaped, full_matrices=False)
            proj = (u[:, 0:1].T @ reshaped).reshape(h, w)
        except RuntimeError:
            # Safe fallback if degenerate zero activation map
            proj = reshaped.mean(dim=0).reshape(h, w)

        cam = proj.cpu().numpy()
        # Orient sign so strong positive activations remain positive
        if np.abs(cam.min()) > np.abs(cam.max()):
            cam = -cam
        cam = np.maximum(cam, 0.0)
        denom = cam.max() - cam.min()
        if denom > 1e-8:
            cam = (cam - cam.min()) / denom
        else:
            cam = np.zeros_like(cam)
        return cam.astype(np.float32)

    @torch.inference_mode()
    def generate(
        self,
        image_bgr: np.ndarray,
        alpha: float = 0.45,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate (overlay_bgr, heatmap_0_1) for a BGR uint8 image."""
        orig_h, orig_w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

        device = next(self.nn_model.parameters()).device
        dtype = next(self.nn_model.parameters()).dtype
        tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype) / 255.0

        self._activation = None
        handle = self.target_layer.register_forward_hook(self._hook)
        try:
            self.nn_model.eval()
            _ = self.nn_model(tensor)
        finally:
            handle.remove()

        if self._activation is None:
            cam_resized = np.zeros((orig_h, orig_w), dtype=np.float32)
        else:
            cam_small = self._eigen_projection(self._activation)
            cam_resized = cv2.resize(cam_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        heatmap_u8 = np.clip(np.round(cam_resized * 255.0), 0, 255).astype(np.uint8)
        color_map = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image_bgr, 1.0 - alpha, color_map, alpha, 0.0)
        return overlay, cam_resized
