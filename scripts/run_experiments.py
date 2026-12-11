"""Step 3: Full Experiment Runner — Stage 1, Stage 2 (M0–M3), Bučko 2-Fold CV, Ablations & Report Export.

Disconnect-safe for Google Colab T4:
    python scripts/run_experiments.py --seeds 42 --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import (
    BUCKO_FOLDS_DIR,
    CACHE_M3_DIR,
    CHECKPOINTS_DIR,
    EXPERIMENTS_CONFIG_PATH,
    NIGHT_UNIFIED_DIR,
    REPORT_ARTIFACTS_DIR,
    ensure_dirs,
    load_yaml,
)
from src.engine.evaluator import (
    benchmark_temporal_tracker_on_bucko,
    evaluate_manifest_stratified,
    evaluate_model_complete,
)
from src.engine.gradcam import YOLO11EigenCAM
from src.engine.trainer import TwoStageTrainer
from src.models.yolo11_wtconv import compare_yolo11n_vs_wtconv, load_yolo_model
from src.preprocessing.adaptive_router import AdaptiveIlluminationRouter
from src.preprocessing.classical import ClassicalEnhancer
from src.preprocessing.zero_dce import ZeroDCEEnhancer
from src.reporting.export_artifacts import export_all_report_artifacts
from src.utils.reproducibility import get_hardware_profile, seed_everything

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_experiments")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full M0–M3 training, Bučko 2-fold CV, ablations, and report export.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds to run (default: 42)")
    parser.add_argument("--resume", action="store_true", help="Skip completed runs & resume interrupted last.pt checkpoints")
    parser.add_argument("--skip-bucko", action="store_true", help="Skip Bučko 2-fold video cross-validation")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip A0, A1, A4 extra ablation runs")
    parser.add_argument("--models", type=str, nargs="+", default=["M0", "M1", "M2", "M3"], help="Main models to train/eval")
    return parser.parse_args()


def _build_preprocessors(zero_dce_ckpt: Path) -> Dict[str, Optional[object]]:
    zdce = ZeroDCEEnhancer(checkpoint_path=zero_dce_ckpt if zero_dce_ckpt.exists() else None)
    router = AdaptiveIlluminationRouter.from_config(zero_dce_ckpt=zero_dce_ckpt, zero_dce_enhancer=zdce)
    return {
        "M0": None,
        "M1": ClassicalEnhancer(),
        "M2": zdce,
        "M3": router,
    }


def _draw_detections(image_bgr: np.ndarray, model, conf: float = 0.25) -> np.ndarray:
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(3, int(round(min(h, w) / 140)))
    font_scale = max(0.85, min(h, w) / 420.0)
    res = model.predict(source=image_bgr, imgsz=640, conf=conf, iou=0.60, verbose=False)
    boxes = res[0].boxes
    if boxes is not None and len(boxes) > 0:
        for box, score in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            label = f"{score:.2f}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), thick)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            ty = max(th + 8, y1 - 4)
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + baseline), (0, 0, 0), -1)
            cv2.putText(vis, label, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thick)
    return vis


def _build_qualitative_and_gradcam(
    model_ckpts: Dict[str, Path],
    preprocessors: Dict[str, Optional[object]],
) -> tuple[list, list]:
    """Generate Fig 3 (4x5 qualitative grid) and Fig 4 (EigenCAM M0 vs M3) inputs."""
    manifest_path = NIGHT_UNIFIED_DIR / "test_manifest.csv"
    if not manifest_path.exists():
        return [], []

    df = pd.read_csv(manifest_path)
    loaded = {
        k: load_yolo_model(p, is_wtconv=(k == "M3"))
        for k, p in model_ckpts.items()
        if p is not None and Path(p).exists()
    }
    if "M0" not in loaded or "M3" not in loaded:
        return [], []

    regimes = [
        ("Unlit Rural", "unlit_rural"),
        ("Wet Glare", "wet_glare"),
        ("Urban Street", "urban_streetlight"),
        ("Dusk", "dusk_twilight"),
    ]
    qual_rows = []
    gradcam_panels = []
    cam_m0 = YOLO11EigenCAM(loaded["M0"])
    cam_m3 = YOLO11EigenCAM(loaded["M3"])

    for label, reg in regimes:
        sub = df[df["regime"] == reg]
        if sub.empty:
            continue
        # Prefer an image with at least 1 GT pothole
        pos = sub[sub["num_potholes"] > 0] if "num_potholes" in sub.columns else sub
        row = pos.iloc[0] if not pos.empty else sub.iloc[0]
        raw = cv2.imread(str(row["image_path"]))
        if raw is None:
            continue

        row_imgs = [raw]
        for mk in ["M0", "M1", "M2", "M3"]:
            if mk in loaded:
                proc = preprocessors[mk](raw) if preprocessors.get(mk) is not None else raw
                proc = proc[0] if isinstance(proc, tuple) else proc
                row_imgs.append(_draw_detections(proc, loaded[mk]))
            else:
                row_imgs.append(raw)
        qual_rows.append((label, row_imgs))

        if reg in ("wet_glare", "unlit_rural"):
            m3_proc = preprocessors["M3"].process(raw)[0] if preprocessors.get("M3") else raw
            ov_m0, _ = cam_m0.generate(raw)
            ov_m3, _ = cam_m3.generate(m3_proc)
            gradcam_panels.append((label, raw, ov_m0, ov_m3))

    return qual_rows, gradcam_panels


def run_for_seed(seed: int, args: argparse.Namespace) -> None:
    seed_everything(seed)
    ensure_dirs()
    cfg = load_yaml(EXPERIMENTS_CONFIG_PATH)
    hw = get_hardware_profile()
    logger.info("=== Starting Seed %d on %s ===", seed, hw)

    # Log exact YOLO11n vs YOLO11n-WTConv parameter & GFLOPs delta
    comp = compare_yolo11n_vs_wtconv(imgsz=int(cfg["project"]["imgsz"]))
    (REPORT_ARTIFACTS_DIR / "model_complexity_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    trainer = TwoStageTrainer(hw_profile=hw)
    preprocessors = _build_preprocessors(CHECKPOINTS_DIR / "zero_dce.pt")

    # 1. Stage 1 Shared Pretraining (RDD2022 + 50% NightAug)
    stage1_ckpt = trainer.train_stage1(seed=seed, use_night_aug=True, resume=args.resume)

    # 2. Stage 2 Aligned Fine-Tuning & Evaluation for M0–M3
    eval_reports: Dict[str, Dict] = {}
    model_ckpts: Dict[str, Path] = {}

    for m_key in args.models:
        m_cfg = cfg["models"][m_key]
        eval_json = REPORT_ARTIFACTS_DIR / f"eval_{m_key}_seed{seed}.json"

        out = trainer.train_stage2_variant(
            variant_name=m_key,
            pipeline=m_cfg["pipeline"],
            use_wtconv=bool(m_cfg["use_wtconv"]),
            init_weights=stage1_ckpt,
            seed=seed,
            resume=args.resume,
            export_onnx=True,
        )
        model_ckpts[m_key] = out["best_pt"]

        if args.resume and eval_json.exists():
            logger.info("[%s] Loading existing evaluation JSON %s", m_key, eval_json)
            eval_reports[m_key] = json.loads(eval_json.read_text(encoding="utf-8"))
        else:
            eval_reports[m_key] = evaluate_model_complete(
                model_key=m_key,
                weights_path=out["best_pt"],
                pipeline=m_cfg["pipeline"],
                is_wtconv=bool(m_cfg["use_wtconv"]),
                onnx_path=out.get("best_onnx"),
                preprocessor=preprocessors.get(m_key),
                seed=seed,
                save_json=True,
            )

    # 3. Bučko 2-Fold Video Cross-Validation + Temporal Tracker Benchmark
    bucko_cv_summary: Dict[str, Dict[str, float]] = {}
    tracker_bench: Dict = {}
    if not args.skip_bucko and (BUCKO_FOLDS_DIR / "fold1" / "dataset.yaml").exists():
        bucko_ckpts = trainer.train_bucko_2fold_cv(stage1_ckpt=stage1_ckpt, seed=seed, resume=args.resume)
        for m_key in ("M0", "M3"):
            cond_scores: Dict[str, List[float]] = {"Evening": [], "Night": [], "Rain": []}
            for fold in ("fold1", "fold2"):
                ckpt = bucko_ckpts.get(m_key, {}).get(fold)
                if ckpt is None or not Path(ckpt).exists():
                    continue
                manifest = (CACHE_M3_DIR / "bucko_folds" / fold / "fold_manifest.csv") if m_key == "M3" else (BUCKO_FOLDS_DIR / fold / "fold_manifest.csv")
                if not manifest.exists():
                    continue
                mdl = load_yolo_model(ckpt, is_wtconv=(m_key == "M3"))
                res = evaluate_manifest_stratified(mdl, manifest, group_col="condition", split_filter="val")
                for cond in ("Evening", "Night", "Rain"):
                    if cond in res["per_group"]:
                        cond_scores[cond].append(float(res["per_group"][cond]["map50"]))

                if m_key == "M3" and fold == "fold1":
                    tracker_bench = benchmark_temporal_tracker_on_bucko(mdl, manifest)
                    (REPORT_ARTIFACTS_DIR / f"tracker_benchmark_seed{seed}.json").write_text(
                        json.dumps(tracker_bench, indent=2), encoding="utf-8"
                    )

            bucko_cv_summary[m_key] = {
                cond: round(float(np.mean(vals)), 4) if vals else 0.0
                for cond, vals in cond_scores.items()
            }
        (REPORT_ARTIFACTS_DIR / f"bucko_2fold_seed{seed}.json").write_text(
            json.dumps(bucko_cv_summary, indent=2), encoding="utf-8"
        )

    # 4. Stepwise Ablation Study (A0 -> A6)
    ablation_rows: List[Dict] = []
    if not args.skip_ablations:
        def _eval_or_load(name: str, ckpt: Path, pipe: str, is_wt: bool, prep=None) -> Dict:
            ej = REPORT_ARTIFACTS_DIR / f"eval_{name}_seed{seed}.json"
            if args.resume and ej.exists():
                return json.loads(ej.read_text(encoding="utf-8"))
            return evaluate_model_complete(name, ckpt, pipe, is_wt, preprocessor=prep, seed=seed)

        # A0: Night-only YOLO11n (no Stage 1)
        a0_out = trainer.train_stage2_variant("A0_night_only", "m0", False, init_weights=None, seed=seed, resume=args.resume, export_onnx=False)
        a0_eval = _eval_or_load("A0_night_only", a0_out["best_pt"], "m0", False)

        # A1: Two-stage Day-only (no NightAug) -> Raw M0
        s1_day_ckpt = trainer.train_stage1(seed=seed, use_night_aug=False, resume=args.resume)
        a1_out = trainer.train_stage2_variant("A1_day_no_aug", "m0", False, init_weights=s1_day_ckpt, seed=seed, resume=args.resume, export_onnx=False)
        a1_eval = _eval_or_load("A1_day_no_aug", a1_out["best_pt"], "m0", False)

        # A4: Adaptive Router WITHOUT WTConv
        a4_out = trainer.train_stage2_variant("A4_router_only", "m3", False, init_weights=stage1_ckpt, seed=seed, resume=args.resume, export_onnx=False)
        a4_eval = _eval_or_load("A4_router_only", a4_out["best_pt"], "m3", False, prep=preprocessors["M3"])

        def _row(code: str, desc: str, rep: Dict, extra_note: str = "") -> Dict:
            ov = rep.get("overall", {})
            hn = rep.get("hard_negatives", {})
            return {
                "ID": code,
                "Configuration": desc,
                "mAP@50": ov.get("map50", 0.0),
                "mAP@50:95": ov.get("map50_95", 0.0),
                "F1": ov.get("f1", 0.0),
                "Hard-Neg FPR": hn.get("fpr_per_frame", 0.0),
                "Notes": extra_note,
            }

        ablation_rows = [
            _row("A0", "Night-only YOLO11n (no Stage 1)", a0_eval),
            _row("A1", "Two-Stage M0 (Day RDD2022, no NightAug)", a1_eval),
            _row("A2", "A1 + Physics-Informed Night Augmentation (M0)", eval_reports.get("M0", {})),
            _row("A3", "A2 + Unconditional Zero-DCE++ (M2)", eval_reports.get("M2", {})),
            _row("A4", "A2 + Rec. 601 Adaptive Router (no WTConv)", a4_eval),
            _row("A5", "A4 + WTConv Frequency Neck (M3 Single-Frame)", eval_reports.get("M3", {})),
            _row(
                "A6",
                "A5 + ByteTrack K=5 Hysteresis Tracker (Full M3)",
                eval_reports.get("M3", {}),
                extra_note=f"IDF1={tracker_bench.get('temporal_tracker', {}).get('idf1', 'N/A')}, "
                           f"FP/1k={tracker_bench.get('temporal_tracker', {}).get('fp_per_1000_frames', 'N/A')}",
            ),
        ]

    # 5. Qualitative Grid, EigenCAM & Final Publication Report Export
    qual_rows, gradcam_panels = _build_qualitative_and_gradcam(model_ckpts, preprocessors)
    exported = export_all_report_artifacts(
        eval_reports=eval_reports,
        bucko_cv_results=bucko_cv_summary if bucko_cv_summary else None,
        ablation_rows=ablation_rows if ablation_rows else None,
        qualitative_rows=qual_rows if qual_rows else None,
        gradcam_panels=gradcam_panels if gradcam_panels else None,
        out_dir=REPORT_ARTIFACTS_DIR,
    )
    logger.info("Exported report artifacts for seed %d: %s", seed, list(exported.keys()))


def main() -> None:
    args = parse_args()
    for seed in args.seeds:
        run_for_seed(seed=seed, args=args)


if __name__ == "__main__":
    main()
