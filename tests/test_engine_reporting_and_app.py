"""Tests for Trainer resume/freeze logic, Evaluator AP/FPR, EigenCAM, Report Artifacts, Gradio UI & CLIs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.app import PotholeDemoEngine, build_gradio_app
from src.engine.evaluator import (
    compute_ap_at_iou,
    compute_map50_95,
    evaluate_hard_negatives_fpr,
)
from src.engine.gradcam import YOLO11EigenCAM
from src.engine.trainer import TwoStageTrainer, _make_backbone_freeze_callback
from src.models.yolo11_wtconv import build_yolo11_wtconv
from src.reporting.export_artifacts import export_all_report_artifacts
from src.utils.reproducibility import get_hardware_profile


def test_trainer_resume_and_skip_logic(tmp_path: Path):
    trainer = TwoStageTrainer(
        checkpoints_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        hw_profile=get_hardware_profile(force_cpu=True),
    )

    # 1. Fresh run
    done, last_pt = trainer._resolve_resume_state("M3_seed42", tmp_path / "ckpts" / "M3_seed42_best.pt", resume=True)
    assert done is False and last_pt is None

    # 2. Interrupted run with last.pt present
    interrupted = tmp_path / "runs" / "M3_seed42" / "weights" / "last.pt"
    interrupted.parent.mkdir(parents=True)
    interrupted.write_bytes(b"fake")
    done, last_pt = trainer._resolve_resume_state("M3_seed42", tmp_path / "ckpts" / "M3_seed42_best.pt", resume=True)
    assert done is False and last_pt == interrupted

    # 3. Completed run with final best.pt present -> skipped
    final_best = tmp_path / "ckpts" / "M3_seed42_best.pt"
    final_best.write_bytes(b"done")
    done, last_pt = trainer._resolve_resume_state("M3_seed42", final_best, resume=True)
    assert done is True and last_pt is None


def test_backbone_freeze_callback():
    dummy_model = nn.Module()
    dummy_model.model = nn.ModuleList([nn.Linear(4, 4) for _ in range(8)])
    cb = _make_backbone_freeze_callback(freeze_epochs=8, freeze_layers=5)

    # Epoch 0 (1-based epoch 1): layers 0..4 frozen, 5..7 trainable
    cb(SimpleNamespace(epoch=0, model=dummy_model))
    for i in range(5):
        assert all(not p.requires_grad for p in dummy_model.model[i].parameters())
    for i in range(5, 8):
        assert all(p.requires_grad for p in dummy_model.model[i].parameters())

    # Epoch 8 (1-based epoch 9): all layers unfrozen
    cb(SimpleNamespace(epoch=8, model=dummy_model))
    for i in range(8):
        assert all(p.requires_grad for p in dummy_model.model[i].parameters())


def test_ap_map50_95_and_hard_negative_fpr(tmp_path: Path):
    gt = {
        "img1": np.array([[10, 10, 50, 50], [100, 100, 150, 150]], dtype=np.float32),
        "img2": np.array([[20, 20, 60, 60]], dtype=np.float32),
    }
    perfect_preds = {
        "img1": np.array([[10, 10, 50, 50, 0.95], [100, 100, 150, 150, 0.90]], dtype=np.float32),
        "img2": np.array([[20, 20, 60, 60, 0.88]], dtype=np.float32),
    }
    res = compute_map50_95(gt, perfect_preds, conf_thresh_prf=0.25)
    assert res["map50"] == 1.0
    assert res["map50_95"] == 1.0
    assert res["precision"] == 1.0 and res["recall"] == 1.0 and res["f1"] == 1.0

    empty_res = compute_ap_at_iou(gt, {"img1": np.empty((0, 5)), "img2": np.empty((0, 5))})
    assert empty_res["ap"] == 0.0

    # Mock YOLO model returning 1 false positive on first 2 frames and 0 on next 2 -> FPR = 0.5/frame
    hn_dir = tmp_path / "hard_neg"
    (hn_dir / "images").mkdir(parents=True)
    for i in range(4):
        cv2.imwrite(str(hn_dir / "images" / f"hn_{i}.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))

    class _MockBoxes:
        def __init__(self, xyxy, conf):
            self.xyxy = xyxy
            self.conf = conf

        def __len__(self):
            return len(self.xyxy)

    class _MockYOLO:
        def __init__(self):
            self.calls = 0

        def predict(self, **_kwargs):
            self.calls += 1
            if self.calls <= 2:
                boxes = _MockBoxes(
                    xyxy=torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
                    conf=torch.tensor([0.6]),
                )
            else:
                boxes = None
            return [SimpleNamespace(boxes=boxes)]

    fpr = evaluate_hard_negatives_fpr(_MockYOLO(), hard_neg_dir=hn_dir)
    assert fpr["num_frames"] == 4
    assert fpr["total_fp"] == 2
    assert fpr["fpr_per_frame"] == 0.5


def test_eigencam_on_yolo11n_and_wtconv(tmp_path: Path):
    from ultralytics import YOLO

    img = np.random.randint(0, 255, size=(240, 320, 3), dtype=np.uint8)
    for model in (YOLO("yolo11n.yaml"), build_yolo11_wtconv(yaml_path=tmp_path / "wt.yaml")):
        cam = YOLO11EigenCAM(model, imgsz=160)
        overlay, heatmap = cam.generate(img)
        assert overlay.shape == img.shape and overlay.dtype == np.uint8
        assert heatmap.shape == img.shape[:2]
        assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0


def test_report_artifacts_export_all_tables_and_figures(tmp_path: Path):
    def _mock_eval(m50: float, fps: float):
        return {
            "overall": {
                "map50": m50,
                "map50_95": m50 * 0.65,
                "precision": m50,
                "recall": m50 * 0.95,
                "f1": m50 * 0.97,
                "pr_recall": [0.0, 0.5, 1.0],
                "pr_precision": [1.0, m50, 0.0],
            },
            "per_regime": {
                "wet_glare": {"map50": m50 - 0.05},
                "unlit_rural": {"map50": m50 - 0.03},
                "urban_streetlight": {"map50": m50 + 0.02},
                "dusk_twilight": {"map50": m50 + 0.04},
            },
            "hard_negatives": {"fpr_per_frame": max(0.02, 0.25 - m50 * 0.2)},
            "complexity": {"params_m": 2.6, "gflops": 6.5},
            "latency": {"preprocess_ms": 1.2, "detector_pt_ms": 6.0, "total_fps_pt": fps, "total_fps_onnx": fps * 1.15},
        }

    eval_reports = {
        "M0": _mock_eval(0.70, 140.0),
        "M1": _mock_eval(0.73, 110.0),
        "M2": _mock_eval(0.76, 85.0),
        "M3": _mock_eval(0.84, 105.0),
    }
    ds_summary = {
        "day_rdd2022": {"train_images": 2000, "val_images": 350, "total_images": 2350},
        "night_unified": {
            "train_images": 3200,
            "val_images": 700,
            "test_images": 700,
            "total_images": 4600,
            "test_regime_counts": {"wet_glare": 150, "unlit_rural": 250, "urban_streetlight": 200, "dusk_twilight": 100},
        },
        "bucko_conditions": {"Clear_weather": 400, "Sunset": 380, "Evening": 410, "Night": 420, "Rain": 382},
        "hard_negatives": {"hard_negative_images": 300},
    }
    bucko_cv = {
        "M0": {"Evening": 0.72, "Night": 0.65, "Rain": 0.61},
        "M3": {"Evening": 0.81, "Night": 0.79, "Rain": 0.77},
    }
    ablations = [
        {"ID": "A0", "Configuration": "Night-only", "mAP@50": 0.62, "mAP@50:95": 0.35, "F1": 0.61, "Hard-Neg FPR": 0.24},
        {"ID": "A6", "Configuration": "Full M3 + Tracker", "mAP@50": 0.84, "mAP@50:95": 0.54, "F1": 0.82, "Hard-Neg FPR": 0.04},
    ]
    dummy = np.full((80, 100, 3), 40, dtype=np.uint8)
    qual_rows = [("Unlit Rural", [dummy] * 5), ("Wet Glare", [dummy] * 5)]
    gradcam_panels = [("Wet Glare", dummy, dummy, dummy)]

    out_dir = tmp_path / "report_artifacts"
    export_all_report_artifacts(
        eval_reports=eval_reports,
        dataset_summary=ds_summary,
        bucko_cv_results=bucko_cv,
        ablation_rows=ablations,
        qualitative_rows=qual_rows,
        gradcam_panels=gradcam_panels,
        out_dir=out_dir,
    )

    for stem in [
        "table1_dataset_summary",
        "table2_main_comparison",
        "table3_illumination_and_bucko",
        "table4_ablation_study",
    ]:
        assert (out_dir / f"{stem}.csv").exists()
        assert (out_dir / f"{stem}.tex").exists()

    for fig in [
        "fig1_router_breakdown.png",
        "fig2_regime_comparison.png",
        "fig3_qualitative_grid.png",
        "fig4_gradcam_attention.png",
        "fig5_pr_and_fps_pareto.png",
    ]:
        p = out_dir / fig
        assert p.exists() and p.stat().st_size > 1000


def test_gradio_app_and_cli_scripts(tmp_path: Path):
    demo = build_gradio_app(checkpoints_dir=tmp_path / "empty_ckpts")
    assert demo is not None

    engine = PotholeDemoEngine(checkpoints_dir=tmp_path / "empty_ckpts")
    rgb = np.full((120, 160, 3), 25, dtype=np.uint8)
    proc, det, telemetry, df = engine.run_image(rgb, model_key="M3", conf_thresh=0.25)
    assert proc.shape == rgb.shape and det.shape == rgb.shape
    assert "Router Decision" in telemetry
    assert len(df) == 0

    for script in ["scripts/run_dataprep.py", "scripts/run_smoketest.py", "scripts/run_experiments.py"]:
        res = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{script} --help failed: {res.stderr}"
