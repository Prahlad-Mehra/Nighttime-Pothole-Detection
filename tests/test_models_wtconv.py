"""Tests for Novelty 2: 2D Haar DWT/IDWT, WTConv, YOLO11n-WTConv build, weight transfer & ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.models.wtconv import DWT2D, IDWT2D, WTConv
from src.models.yolo11_wtconv import (
    build_yolo11_wtconv,
    compare_yolo11n_vs_wtconv,
    load_yolo_model,
    transfer_matching_weights,
)


def test_haar_dwt_idwt_exact_roundtrip_even_and_odd():
    dwt = DWT2D()
    idwt = IDWT2D()

    for shape in [(2, 8, 32, 32), (1, 16, 63, 79), (2, 4, 21, 14)]:
        x = torch.randn(*shape)
        ll, lh, hl, hh, orig_size = dwt(x)
        recon = idwt(ll, lh, hl, hh, orig_size=orig_size)
        assert recon.shape == x.shape
        assert torch.allclose(x, recon, atol=1e-5), f"DWT/IDWT roundtrip mismatch for shape {shape}"


def test_wtconv_forward_and_gradients():
    # Same channels & odd spatial size
    block = WTConv(32, 32)
    x = torch.randn(2, 32, 41, 53, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert block.band_scale.grad is not None and float(block.band_scale.grad.abs().sum()) > 0
    assert block.res_scale.grad is not None

    # Channel projection c1 != c2
    proj_block = WTConv(32, 64)
    y2 = proj_block(torch.randn(1, 32, 20, 20))
    assert y2.shape == (1, 64, 20, 20)


def test_yolo11n_wtconv_build_forward_transfer_save_reload_and_onnx(tmp_path: Path):
    from ultralytics import YOLO

    # 1. Build YOLO11n-WTConv from YAML and verify 3 WTConv blocks injected before PANet neck
    wt_yolo = build_yolo11_wtconv(pretrained_weights=None, yaml_path=tmp_path / "yolo11n-wtconv.yaml")
    wt_blocks = [m for m in wt_yolo.model.modules() if isinstance(m, WTConv)]
    assert len(wt_blocks) == 3, f"Expected 3 WTConv blocks (P3, P4, P5), found {len(wt_blocks)}"

    # 2. Forward pass check at 640x640
    wt_yolo.model.eval()
    with torch.inference_mode():
        dummy = torch.randn(1, 3, 640, 640)
        preds = wt_yolo.model(dummy)
    assert preds is not None

    # 3. Complexity comparison against standard YOLO11n
    comp = compare_yolo11n_vs_wtconv(imgsz=640)
    assert comp["yolo11n_wtconv"]["wtconv_params"] > 0
    assert comp["delta"]["delta_params"] > 0

    # 4. Weight transfer from a standard YOLO11n checkpoint
    base_yolo = YOLO("yolo11n.yaml")
    base_ckpt = tmp_path / "base_yolo11n.pt"
    base_yolo.save(str(base_ckpt))
    transferred, total = transfer_matching_weights(wt_yolo.model, base_ckpt)
    assert transferred > 150, f"Expected >150 transferred tensors from YOLO11n, got {transferred}/{total}"

    # 5. Checkpoint save -> reload roundtrip
    wt_ckpt = tmp_path / "m3_wtconv_test.pt"
    wt_yolo.save(str(wt_ckpt))
    reloaded = load_yolo_model(wt_ckpt, is_wtconv=True)
    assert len([m for m in reloaded.model.modules() if isinstance(m, WTConv)]) == 3

    # 6. ONNX export & ONNX Runtime CPU execution check
    exported = Path(reloaded.export(format="onnx", imgsz=320, simplify=False, opset=17))
    assert exported.exists()
    sess = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {in_name: np.random.rand(1, 3, 320, 320).astype(np.float32)})
    assert len(ort_out) >= 1 and ort_out[0].shape[0] == 1
