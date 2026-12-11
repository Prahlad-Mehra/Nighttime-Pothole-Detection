"""Step 2: Fast 2-Epoch End-to-End Smoke Test (<3 mins on Colab T4 GPU).

Verifies the entire pipeline end-to-end before launching the 3-hour full experiment run:
  1. Checks hardware profile & WTConv parameter/GFLOPs comparison
  2. Samples a micro-subset (or builds a synthetic micro-dataset if --synthetic is passed)
  3. Trains Zero-DCE++ for 2 epochs
  4. Runs 2-epoch Stage 1 + 2-epoch Stage 2 (M0 and M3 YOLO11n-WTConv)
  5. Verifies evaluation, Hard-Neg FPR, EigenCAM, Tracker, IPM, and Report artifact export
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import NIGHT_UNIFIED_DIR, write_yolo_dataset_yaml
from src.data.build_splits import classify_illumination_regime, compute_illumination_metrics, write_yolo_txt
from src.data.night_aug import NightAugmenter
from src.engine.evaluator import evaluate_hard_negatives_fpr, evaluate_manifest_stratified
from src.engine.gradcam import YOLO11EigenCAM
from src.engine.trainer import TwoStageTrainer
from src.models.yolo11_wtconv import compare_yolo11n_vs_wtconv, load_yolo_model
from src.preprocessing.adaptive_router import AdaptiveIlluminationRouter
from src.preprocessing.classical import ClassicalEnhancer
from src.preprocessing.zero_dce import ZeroDCEEnhancer, train_zero_dce
from src.reporting.export_artifacts import export_all_report_artifacts
from src.tracking.ipm_estimator import IPMAreaEstimator
from src.tracking.temporal_tracker import TemporalPotholeTracker
from src.utils.reproducibility import get_hardware_profile, seed_everything

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_smoketest")


def _create_micro_dataset(
    root: Path,
    n_train: int = 16,
    n_val: int = 8,
    n_test: int = 8,
    force_synthetic: bool = False,
) -> dict:
    """Create either a sampled real micro-subset (if data/processed exists) or synthetic frames."""
    rng = np.random.default_rng(42)
    real_train = NIGHT_UNIFIED_DIR / "images" / "train"
    use_real = (not force_synthetic) and real_train.exists() and len(list(real_train.glob("*"))) >= n_train

    manifest_rows = []
    for split, count in [("train", n_train), ("val", n_val), ("test", n_test)]:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        if use_real and (NIGHT_UNIFIED_DIR / "images" / split).exists():
            src_imgs = sorted((NIGHT_UNIFIED_DIR / "images" / split).iterdir())[:count]
            for i, sp in enumerate(src_imgs):
                dp = img_dir / sp.name
                shutil.copy2(sp, dp)
                sl = NIGHT_UNIFIED_DIR / "labels" / split / f"{sp.stem}.txt"
                dl = lbl_dir / f"{sp.stem}.txt"
                if sl.exists():
                    shutil.copy2(sl, dl)
                else:
                    write_yolo_txt(dl, [])
                if split == "test":
                    im = cv2.imread(str(dp))
                    lum, glare = compute_illumination_metrics(im)
                    manifest_rows.append(
                        {
                            "image_path": str(dp.as_posix()),
                            "label_path": str(dl.as_posix()),
                            "regime": classify_illumination_regime(lum, glare),
                        }
                    )
        else:
            # Generate realistic multi-regime synthetic frames (dark, glare, urban, dusk)
            for i in range(count):
                mode = i % 4
                if mode == 0:  # unlit rural
                    img = rng.integers(5, 35, size=(320, 320, 3), dtype=np.uint8)
                elif mode == 1:  # wet glare
                    img = rng.integers(20, 60, size=(320, 320, 3), dtype=np.uint8)
                    cv2.circle(img, (160, 80), 55, (255, 255, 255), -1)
                elif mode == 2:  # urban streetlight
                    img = rng.integers(55, 95, size=(320, 320, 3), dtype=np.uint8)
                else:  # dusk
                    img = rng.integers(120, 175, size=(320, 320, 3), dtype=np.uint8)

                # Draw a dark pothole ellipse
                cv2.ellipse(img, (160, 220), (35, 20), 0, 0, 360, (12, 12, 12), -1)
                dp = img_dir / f"smoke_{split}_{i:03d}.jpg"
                dl = lbl_dir / f"smoke_{split}_{i:03d}.txt"
                cv2.imwrite(str(dp), img)
                write_yolo_txt(dl, [(0, 0.5, 0.6875, 0.22, 0.125)])
                if split == "test":
                    lum, glare = compute_illumination_metrics(img)
                    manifest_rows.append(
                        {
                            "image_path": str(dp.as_posix()),
                            "label_path": str(dl.as_posix()),
                            "regime": classify_illumination_regime(lum, glare),
                        }
                    )

    manifest_csv = root / "test_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
    yaml_path = write_yolo_dataset_yaml(root / "dataset.yaml", root)

    # Hard negatives micro folder
    hn_dir = root / "hard_negatives"
    (hn_dir / "images").mkdir(parents=True, exist_ok=True)
    (hn_dir / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(4):
        im = rng.integers(10, 50, size=(320, 320, 3), dtype=np.uint8)
        cv2.imwrite(str(hn_dir / "images" / f"hn_{i}.jpg"), im)
        write_yolo_txt(hn_dir / "labels" / f"hn_{i}.txt", [])

    return {"dataset_yaml": yaml_path, "test_manifest": manifest_csv, "hard_neg_dir": hn_dir, "use_real": use_real}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2-epoch end-to-end smoke test for Colab T4 verification.")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per smoke stage (default: 2)")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic micro-dataset even if real data exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(42)
    hw = get_hardware_profile()
    logger.info("Smoke test starting on %s", hw)

    # 1. Verify YOLO11n vs YOLO11n-WTConv architecture & complexity
    comp = compare_yolo11n_vs_wtconv(imgsz=640)
    logger.info("Complexity check passed: %s", comp)

    with tempfile.TemporaryDirectory(prefix="pothole_smoketest_") as tmp_str:
        tmp = Path(tmp_str)
        data_root = tmp / "micro_data"
        info = _create_micro_dataset(
            data_root,
            n_train=12,
            n_val=6,
            n_test=8,
            force_synthetic=args.synthetic,
        )
        logger.info("Micro-dataset ready (real_data=%s)", info["use_real"])

        # 2. Verify NightAug + M1 + Zero-DCE++ 2-epoch training + Adaptive Router
        sample_img = cv2.imread(str(next((data_root / "images" / "test").iterdir())))
        _ = NightAugmenter(apply_prob=1.0, seed=42)(sample_img, force=True)
        _ = ClassicalEnhancer()(sample_img)

        zdce_ckpt = tmp / "checkpoints" / "zero_dce.pt"
        train_zero_dce(
            train_image_dir=data_root / "images" / "train",
            checkpoint_path=zdce_ckpt,
            epochs=args.epochs,
            batch_size=min(8, hw.batch_size),
            img_size=128,
            seed=42,
            resume=False,
        )
        router = AdaptiveIlluminationRouter.from_config(zero_dce_ckpt=zdce_ckpt)
        proc_img, dec = router.process(sample_img)
        logger.info("Adaptive Router check passed: %s", dec)

        # 3. Verify 2-epoch Stage 1 -> Stage 2 M0 & M3 (YOLO11n-WTConv)
        trainer = TwoStageTrainer(
            checkpoints_dir=tmp / "checkpoints",
            runs_dir=tmp / "runs",
            hw_profile=hw,
        )
        s1_ckpt = trainer.train_stage1(
            seed=42,
            use_night_aug=False,
            epochs_override=args.epochs,
            day_dataset_dir=data_root,
            resume=False,
        )
        m0_out = trainer.train_stage2_variant(
            variant_name="M0",
            pipeline="m0",
            use_wtconv=False,
            init_weights=s1_ckpt,
            dataset_yaml=info["dataset_yaml"],
            seed=42,
            epochs_override=args.epochs,
            freeze_epochs_override=1,
            resume=False,
            export_onnx=True,
        )
        m3_out = trainer.train_stage2_variant(
            variant_name="M3",
            pipeline="m3",
            use_wtconv=True,
            init_weights=s1_ckpt,
            dataset_yaml=info["dataset_yaml"],
            seed=42,
            epochs_override=args.epochs,
            freeze_epochs_override=1,
            resume=False,
            export_onnx=True,
        )

        # 4. Verify evaluation, Hard-Neg FPR, EigenCAM, Tracker & IPM, Report Export
        m0_model = load_yolo_model(m0_out["best_pt"], is_wtconv=False)
        m3_model = load_yolo_model(m3_out["best_pt"], is_wtconv=True)

        m0_strat = evaluate_manifest_stratified(m0_model, info["test_manifest"], imgsz=320)
        m3_strat = evaluate_manifest_stratified(m3_model, info["test_manifest"], imgsz=320)
        m3_hn = evaluate_hard_negatives_fpr(m3_model, info["hard_neg_dir"], imgsz=320)
        logger.info("M0 overall=%s | M3 overall=%s | M3 HardNeg=%s", m0_strat["overall"]["map50"], m3_strat["overall"]["map50"], m3_hn)

        m0_cam, _ = YOLO11EigenCAM(m0_model, imgsz=320).generate(sample_img)
        m3_cam, _ = YOLO11EigenCAM(m3_model, imgsz=320).generate(proc_img)
        assert m0_cam.shape == sample_img.shape and m3_cam.shape == proc_img.shape

        tracker = TemporalPotholeTracker()
        for _ in range(5):
            tracks = tracker.update(np.array([[120, 200, 195, 240, 0.85]], dtype=np.float32))
        assert len(tracks) == 1
        est = IPMAreaEstimator().estimate_bbox(tracks[0].bbox_xyxy, 320, 320)
        logger.info("Tracker + IPM check passed: track=%s | est=%s", tracks[0], est)

        fake_reports = {
            "M0": {"overall": m0_strat["overall"], "per_regime": m0_strat["per_group"], "hard_negatives": m3_hn, "complexity": comp["yolo11n"], "latency": {"preprocess_ms": 0.0, "detector_pt_ms": 5.0, "total_fps_pt": 200.0, "total_fps_onnx": 220.0}},
            "M3": {"overall": m3_strat["overall"], "per_regime": m3_strat["per_group"], "hard_negatives": m3_hn, "complexity": comp["yolo11n_wtconv"], "latency": {"preprocess_ms": 1.2, "detector_pt_ms": 5.5, "total_fps_pt": 149.0, "total_fps_onnx": 165.0}},
        }
        exported = export_all_report_artifacts(
            eval_reports=fake_reports,
            dataset_summary={},
            gradcam_panels=[("Smoke Scene", sample_img, m0_cam, m3_cam)],
            out_dir=tmp / "report_artifacts",
        )
        logger.info("Report artifact export passed: %s", list(exported.keys()))

    logger.info("=== ALL SMOKE TESTS PASSED SUCCESSFULLY! Ready for full Colab training. ===")


if __name__ == "__main__":
    main()
