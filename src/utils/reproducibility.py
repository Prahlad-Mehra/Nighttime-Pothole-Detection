"""Global reproducibility and VRAM-adaptive hardware execution utilities."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass(frozen=True)
class HardwareProfile:
    """Training configuration automatically adapted to available GPU VRAM."""

    profile_name: str
    device: str
    gpu_name: str
    vram_gb: float
    batch_size: int
    nominal_batch_size: int
    workers: int
    amp: bool
    use_disk_cache: bool


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # Keeps cuDNN fast on T4 while retaining reproducible data splits & init
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_hardware_profile(
    override_vram_gb: Optional[float] = None,
    force_cpu: bool = False,
) -> HardwareProfile:
    """Inspect GPU VRAM and return optimal batch size, workers, and AMP settings.

    - Colab Tesla T4 (>= 12 GB VRAM): batch=16, nbs=64, workers=4, amp=True
    - Mid-range GPU (8-12 GB VRAM):   batch=12, nbs=32, workers=2, amp=True
    - Local Laptop (< 8 GB VRAM):     batch=8,  nbs=32, workers=2, amp=True, disk cache
    - CPU fallback:                   batch=4,  nbs=16, workers=0, amp=False
    """
    if force_cpu or (override_vram_gb is None and not torch.cuda.is_available()):
        return HardwareProfile(
            profile_name="cpu",
            device="cpu",
            gpu_name="CPU",
            vram_gb=0.0,
            batch_size=4,
            nominal_batch_size=16,
            workers=0,
            amp=False,
            use_disk_cache=True,
        )

    if override_vram_gb is not None:
        vram_gb = float(override_vram_gb)
        gpu_name = f"SimulatedGPU-{vram_gb:.1f}GB"
    else:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024.0 ** 3)
        gpu_name = props.name

    if vram_gb >= 32.0:
        return HardwareProfile(
            profile_name="colab_a100_high_vram",
            device="0",
            gpu_name=gpu_name,
            vram_gb=round(vram_gb, 2),
            batch_size=32,
            nominal_batch_size=64,
            workers=8,
            amp=True,
            use_disk_cache=True,
        )
    if vram_gb >= 20.0:
        return HardwareProfile(
            profile_name="colab_l4_high_vram",
            device="0",
            gpu_name=gpu_name,
            vram_gb=round(vram_gb, 2),
            batch_size=24,
            nominal_batch_size=64,
            workers=4,
            amp=True,
            use_disk_cache=True,
        )
    if vram_gb >= 12.0:
        return HardwareProfile(
            profile_name="colab_t4_high_vram",
            device="0",
            gpu_name=gpu_name,
            vram_gb=round(vram_gb, 2),
            batch_size=16,
            nominal_batch_size=64,
            workers=4,
            amp=True,
            use_disk_cache=True,
        )
    if vram_gb >= 8.0:
        return HardwareProfile(
            profile_name="mid_vram",
            device="0",
            gpu_name=gpu_name,
            vram_gb=round(vram_gb, 2),
            batch_size=12,
            nominal_batch_size=32,
            workers=2,
            amp=True,
            use_disk_cache=True,
        )
    return HardwareProfile(
        profile_name="low_vram_laptop",
        device="0",
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2),
        batch_size=8,
        nominal_batch_size=32,
        workers=2,
        amp=True,
        use_disk_cache=True,
    )


def get_torch_device(force_cpu: bool = False) -> torch.device:
    """Return torch.device('cuda') if available and not forced to CPU."""
    if not force_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
