"""Novelty 2: YOLO11n-WTConv Wrapper injecting WTConv blocks before PANet neck fusion.

Strategy:
- Registers WTConv cleanly with Ultralytics' module & task parser namespaces so YAML
  architecture building, checkpoint saving/reloading, and ONNX export all work seamlessly.
- Injects WTConv blocks on the P3 (stride 8), P4 (stride 16), and P5 (stride 32)
  backbone feature maps immediately before PANet multi-scale neck fusion.
- Supports partial pretrained weight transfer from standard YOLO11n (Stage 1 -> Stage 2 M3).
- Logs exact parameter count and GFLOPs comparison against standard YOLO11n.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from configs.paths import CONFIGS_DIR
from src.models.wtconv import WTConv

logger = logging.getLogger(__name__)

# YOLO11n architecture with WTConv injected on P3 (layer 4), P4 (layer 6), and P5 (layer 10)
# immediately prior to PANet neck fusion layers.
YOLO11N_WTCONV_YAML_CONTENT = """# YOLO11n-WTConv: Frequency-Aware Nighttime Pothole Detector (Novelty 2)
# Injects 2D Haar WTConv blocks on P3, P4, and P5 feature maps prior to PANet neck fusion.
nc: 1
scales:
  n: [0.50, 0.25, 1024]

backbone:
  # [from, repeats, module, args]
  - [-1, 1, Conv, [64, 3, 2]]           # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]          # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]   # 2
  - [-1, 1, Conv, [256, 3, 2]]          # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]   # 4  (P3 raw backbone output)
  - [-1, 1, Conv, [512, 3, 2]]          # 5-P4/16
  - [-1, 2, C3k2, [512, True]]          # 6  (P4 raw backbone output)
  - [-1, 1, Conv, [1024, 3, 2]]         # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]         # 8
  - [-1, 1, SPPF, [1024, 5]]            # 9
  - [-1, 2, C2PSA, [1024]]              # 10 (P5 raw backbone output)

head:
  # WTConv Frequency Decomposition Blocks before PANet Neck Fusion
  # Scaled YOLO11n channels: P3=128 (layer 4), P4=128 (layer 6), P5=256 (layer 10)
  - [4, 1, WTConv, [128]]               # 11 (P3 wavelet-filtered)
  - [6, 1, WTConv, [128]]               # 12 (P4 wavelet-filtered)
  - [10, 1, WTConv, [256]]              # 13 (P5 wavelet-filtered)

  # Top-down PANet FPN
  - [13, 1, nn.Upsample, [None, 2, "nearest"]]  # 14
  - [[-1, 12], 1, Concat, [1]]                  # 15 cat WTConv(P4)
  - [-1, 2, C3k2, [512, False]]                 # 16

  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]  # 17
  - [[-1, 11], 1, Concat, [1]]                  # 18 cat WTConv(P3)
  - [-1, 2, C3k2, [256, False]]                 # 19 (P3/8-small)

  # Bottom-up PANet
  - [-1, 1, Conv, [256, 3, 2]]                  # 20
  - [[-1, 16], 1, Concat, [1]]                  # 21 cat head P4
  - [-1, 2, C3k2, [512, False]]                 # 22 (P4/16-medium)

  - [-1, 1, Conv, [512, 3, 2]]                  # 23
  - [[-1, 13], 1, Concat, [1]]                  # 24 cat WTConv(P5)
  - [-1, 2, C3k2, [1024, True]]                 # 25 (P5/32-large)

  - [[19, 22, 25], 1, Detect, [nc]]             # 26 Detect(P3, P4, P5)
"""

YOLO11N_WTCONV_YAML_PATH: Path = CONFIGS_DIR / "yolo11n-wtconv.yaml"


def ensure_yolo11_wtconv_yaml(yaml_path: Path = YOLO11N_WTCONV_YAML_PATH) -> Path:
    """Write configs/yolo11n-wtconv.yaml (updating if outdated)."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    desired = YOLO11N_WTCONV_YAML_CONTENT.strip() + "\n"
    if not yaml_path.exists() or yaml_path.read_text(encoding="utf-8") != desired:
        yaml_path.write_text(desired, encoding="utf-8")
    return yaml_path


def register_wtconv_with_ultralytics() -> None:
    """Register WTConv into Ultralytics module and parse_model registries.

    Must be called before constructing or loading a YOLO11n-WTConv model so
    Ultralytics' parse_model passes (c1, c2) properly and torch.load resolves WTConv.
    """
    import ultralytics.nn.modules as ul_modules
    import ultralytics.nn.tasks as ul_tasks

    setattr(ul_modules, "WTConv", WTConv)
    setattr(ul_tasks, "WTConv", WTConv)

    # Ensure parse_model routes WTConv through the standard (c1, c2) base_modules branch
    if hasattr(ul_tasks, "base_modules"):
        # base_modules is a frozenset or set in Ultralytics 8.3+
        if isinstance(ul_tasks.base_modules, frozenset):
            ul_tasks.base_modules = ul_tasks.base_modules | frozenset({WTConv})
        elif isinstance(ul_tasks.base_modules, set):
            ul_tasks.base_modules.add(WTConv)

    # Patch parse_model safely if this Ultralytics version checks an inline tuple instead of base_modules
    if not getattr(ul_tasks, "_wtconv_patched", False):
        orig_parse_model = ul_tasks.parse_model

        def _patched_parse_model(d, ch, verbose=True):
            # Make WTConv available in ul_tasks globals during YAML eval
            ul_tasks.WTConv = WTConv
            return orig_parse_model(d, ch, verbose=verbose)

        ul_tasks.parse_model = _patched_parse_model
        ul_tasks._wtconv_patched = True


def transfer_matching_weights(target_model: nn.Module, source_weights_path: Path) -> Tuple[int, int]:
    """Transfer all backbone (0..10) & shifted neck/head (14..26 <- 11..23) weights cleanly.

    CRITICAL: Shifted head layers (dst_idx >= 14) MUST map exclusively from src_idx = dst_idx - 3
    (never direct key match, because e.g. dst model.16 != src model.16).
    Returns (num_transferred_tensors, total_target_tensors).
    """
    from ultralytics import YOLO

    src_yolo = YOLO(str(source_weights_path))
    src_sd = src_yolo.model.state_dict()
    dst_sd = target_model.state_dict()

    transferred = 0
    new_sd = dict(dst_sd)

    for dst_key, dst_tensor in dst_sd.items():
        parts = dst_key.split(".")
        if len(parts) >= 3 and parts[0] == "model" and parts[1].isdigit():
            dst_idx = int(parts[1])
            if dst_idx in (11, 12, 13):
                # New WTConv frequency blocks — keep fresh near-identity initialization
                continue
            src_idx = dst_idx if dst_idx <= 10 else dst_idx - 3
            src_key = ".".join(["model", str(src_idx)] + parts[2:])
            if src_key in src_sd and src_sd[src_key].shape == dst_tensor.shape:
                new_sd[dst_key] = src_sd[src_key].clone()
                transferred += 1
        elif dst_key in src_sd and src_sd[dst_key].shape == dst_tensor.shape:
            new_sd[dst_key] = src_sd[dst_key].clone()
            transferred += 1

    target_model.load_state_dict(new_sd, strict=True)
    logger.info("Transferred %d/%d matching tensors from %s -> YOLO11n-WTConv", transferred, len(dst_sd), source_weights_path)
    return transferred, len(dst_sd)


def build_yolo11_wtconv(
    pretrained_weights: Optional[Path] = None,
    yaml_path: Path = YOLO11N_WTCONV_YAML_PATH,
):
    """Build an Ultralytics YOLO instance backed by YOLO11n-WTConv."""
    from ultralytics import YOLO

    register_wtconv_with_ultralytics()
    cfg_path = ensure_yolo11_wtconv_yaml(yaml_path)
    yolo = YOLO(str(cfg_path))

    if pretrained_weights is not None and Path(pretrained_weights).exists():
        transfer_matching_weights(yolo.model, Path(pretrained_weights))
    return yolo


def load_yolo_model(weights_path: Path, is_wtconv: bool = False):
    """Safely load either standard YOLO11n or YOLO11n-WTConv checkpoint."""
    from ultralytics import YOLO

    if is_wtconv or "wtconv" in str(weights_path).lower() or "m3" in str(weights_path).lower():
        register_wtconv_with_ultralytics()
    return YOLO(str(weights_path))


def get_model_complexity(yolo_model, imgsz: int = 640) -> Dict[str, float]:
    """Compute exact parameter count (M) and GFLOPs for a YOLO model."""
    from ultralytics.utils.torch_utils import get_flops

    nn_model = yolo_model.model if hasattr(yolo_model, "model") else yolo_model
    total_params = sum(p.numel() for p in nn_model.parameters())
    trainable_params = sum(p.numel() for p in nn_model.parameters() if p.requires_grad)
    wtconv_params = sum(
        p.numel() for m in nn_model.modules() if isinstance(m, WTConv) for p in m.parameters()
    )
    try:
        gflops = float(get_flops(nn_model, imgsz=imgsz))
    except Exception:
        gflops = 0.0

    return {
        "total_params": int(total_params),
        "params_m": round(total_params / 1e6, 4),
        "trainable_params": int(trainable_params),
        "wtconv_params": int(wtconv_params),
        "gflops": round(gflops, 3),
    }


def compare_yolo11n_vs_wtconv(imgsz: int = 640) -> Dict[str, Dict[str, float]]:
    """Log and return exact parameter & GFLOPs comparison between standard YOLO11n and YOLO11n-WTConv."""
    from ultralytics import YOLO

    base = YOLO("yolo11n.yaml")
    wt = build_yolo11_wtconv(pretrained_weights=None)
    base_stats = get_model_complexity(base, imgsz=imgsz)
    wt_stats = get_model_complexity(wt, imgsz=imgsz)
    delta = {
        "delta_params": wt_stats["total_params"] - base_stats["total_params"],
        "delta_params_pct": round(
            100.0 * (wt_stats["total_params"] - base_stats["total_params"]) / max(1, base_stats["total_params"]), 2
        ),
        "delta_gflops": round(wt_stats["gflops"] - base_stats["gflops"], 3),
    }
    logger.info("YOLO11n vs YOLO11n-WTConv: base=%s | wtconv=%s | delta=%s", base_stats, wt_stats, delta)
    return {"yolo11n": base_stats, "yolo11n_wtconv": wt_stats, "delta": delta}
