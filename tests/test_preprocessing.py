"""Tests for M1 CLAHE, M2 Zero-DCE++ (79k params & 4 losses), Glare Suppression & Novelty 1 Adaptive Router."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.data.build_splits import write_yolo_txt
from src.preprocessing.adaptive_router import AdaptiveIlluminationRouter
from src.preprocessing.classical import ClassicalEnhancer
from src.preprocessing.glare_suppress import GlareSuppressor
from src.preprocessing.precache_datasets import _precache_split_tree
from src.preprocessing.zero_dce import DCENet, ZeroDCEEnhancer, ZeroDCELoss, train_zero_dce


def test_classical_enhancer_m1():
    # Low-contrast structured dark road scene (asphalt gradient + darker pothole depression)
    y_grad = np.linspace(18, 42, 160, dtype=np.uint8)[:, None]
    dark = np.repeat(y_grad[:, :, None], 200, axis=1)
    dark = np.repeat(dark, 3, axis=2)
    cv2.ellipse(dark, (100, 110), (30, 15), 0, 0, 360, (10, 10, 10), -1)

    out = ClassicalEnhancer().enhance(dark)
    assert out.shape == dark.shape
    assert out.dtype == np.uint8
    # CLAHE should expand local contrast (higher std) on low-contrast dark road
    assert out.std() > dark.std()


def test_zero_dce_architecture_losses_and_micro_train(tmp_path: Path):
    model = DCENet(num_channels=32, num_iterations=8, scale_factor=1)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 79_416, f"Expected exact 79,416 params for 7-layer DCE-Net, got {n_params}"

    x = torch.rand(2, 3, 64, 64)
    enh, curves = model(x)
    assert enh.shape == x.shape
    assert curves.shape == (2, 24, 64, 64)
    assert float(enh.detach().min()) >= 0.0 and float(enh.detach().max()) <= 1.0

    # Verify scale_factor=2 fast inference preserves exact spatial shape (including odd sizes)
    fast_model = DCENet(num_channels=32, num_iterations=8, scale_factor=2)
    x_odd = torch.rand(1, 3, 65, 77)
    enh_odd, _ = fast_model(x_odd)
    assert enh_odd.shape == x_odd.shape

    # Verify all 4 zero-reference losses & gradient flow
    criterion = ZeroDCELoss()
    loss, parts = criterion(x, enh, curves)
    assert torch.isfinite(loss) and float(loss) > 0.0
    for k in ("spatial", "exposure", "color", "tv"):
        assert k in parts and np.isfinite(parts[k])
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Verify 1-epoch self-supervised trainer + checkpoint save/reload on 4 tiny images
    img_dir = tmp_path / "train_imgs"
    img_dir.mkdir()
    for i in range(4):
        im = np.full((64, 64, 3), 20 + i * 5, dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"im_{i}.jpg"), im)

    ckpt = train_zero_dce(
        train_image_dir=img_dir,
        checkpoint_path=tmp_path / "zero_dce.pt",
        epochs=1,
        batch_size=2,
        img_size=64,
        force_cpu=True,
        resume=False,
    )
    assert ckpt.exists()

    enhancer = ZeroDCEEnhancer(checkpoint_path=ckpt, device=torch.device("cpu"), use_fp16=False)
    sample = np.full((96, 128, 3), 25, dtype=np.uint8)
    out = enhancer.enhance(sample)
    assert out.shape == sample.shape and out.dtype == np.uint8


def test_glare_suppressor_reduces_specular_blob():
    img = np.full((160, 200, 3), 35, dtype=np.uint8)
    # Specular oncoming glare / wet road reflection in lower road ROI (y >= 48)
    cv2.circle(img, (100, 110), 16, (255, 255, 255), -1)

    gs = GlareSuppressor()
    mask = gs.build_glare_mask(img)
    assert (mask > 0).sum() > 500

    out = gs.suppress(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    # Specular center should be significantly attenuated by Telea inpainting
    assert out[110, 100].mean() < 200.0


def test_adaptive_router_three_branches_and_fast_gate(tmp_path: Path):
    zdce = ZeroDCEEnhancer(checkpoint_path=None, device=torch.device("cpu"), use_fp16=False)
    router = AdaptiveIlluminationRouter(zero_dce_enhancer=zdce, tau_high=105.0, tau_glare=0.04)

    # Branch A: Dusk / bright urban -> Bypass (exact copy!)
    bright = np.full((320, 480, 3), 135, dtype=np.uint8)
    out_a, dec_a = router.process(bright)
    assert dec_a.branch == AdaptiveIlluminationRouter.BRANCH_BYPASS
    assert np.array_equal(out_a, bright)

    # Branch B: Wet-asphalt specular glare in road ROI (>4% bright low-saturation pixels)
    glare = np.full((320, 480, 3), 30, dtype=np.uint8)
    glare[150:260, 100:260] = (255, 255, 255)
    out_b, dec_b = router.process(glare)
    assert dec_b.branch == AdaptiveIlluminationRouter.BRANCH_GLARE
    assert out_b.shape == glare.shape

    # Branch C: Unlit pitch-black rural high-beam frame -> Zero-DCE++ + bilateral
    dark = np.full((320, 480, 3), 18, dtype=np.uint8)
    out_c, dec_c = router.process(dark)
    assert dec_c.branch == AdaptiveIlluminationRouter.BRANCH_SHADOW
    assert out_c.shape == dark.shape

    # Gate latency check (average across 20 runs after warmup should be < 2.5 ms even on laptop CPU)
    gate_times = [router.compute_gate_metrics(dark)[2] for _ in range(20)]
    assert np.median(gate_times) < 2.5

    # Verify threshold calibration clamps within safe physical ranges
    val_paths = []
    for i in range(12):
        p = tmp_path / f"v_{i}.jpg"
        cv2.imwrite(str(p), np.full((64, 64, 3), 20 + i * 12, dtype=np.uint8))
        val_paths.append(p)
    cal = router.calibrate_thresholds(val_paths)
    assert 85.0 <= cal["tau_high"] <= 125.0
    assert 0.025 <= cal["tau_glare"] <= 0.065


def test_precache_split_tree_with_router_telemetry(tmp_path: Path):
    src = tmp_path / "src_data"
    dst = tmp_path / "cache_m3"
    for split in ("train", "val", "test"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        p = src / "images" / split / "frame_0.jpg"
        cv2.imwrite(str(p), np.full((64, 64, 3), 25, dtype=np.uint8))
        write_yolo_txt(src / "labels" / split / "frame_0.txt", [(0, 0.5, 0.5, 0.2, 0.2)])

    zdce = ZeroDCEEnhancer(checkpoint_path=None, device=torch.device("cpu"), use_fp16=False)
    router = AdaptiveIlluminationRouter(zero_dce_enhancer=zdce)
    res = _precache_split_tree(src, dst, "m3", router, record_router_telemetry=True)

    assert Path(res["dataset_yaml"]).exists()
    tel = pd.read_csv(dst / "router_telemetry.csv")
    assert len(tel) == 3
    assert set(tel["split"]) == {"train", "val", "test"}
