"""Two-stage aligned trainer with hardware auto-scaling and disconnect-safe Colab resume.

Implements:
- Stage 1: Shared Daytime (RDD2022) + 50% Physics-Informed Night Augmentation (40 epochs)
- Stage 2: Strictly aligned Real-Night fine-tuning for M0, M1, M2, M3 (35 epochs)
  with backbone layers 0..4 frozen during epochs 1..8 and Mosaic/MixUp disabled for epochs 26..35
- Bučko 2-Fold Video Cross-Validation (25 epochs/fold) for M0 vs M3
- Ablation runs (A0-A5) and automatic ONNX export
- Disconnect-safe --resume: skips completed runs and resumes interrupted last.pt checkpoints
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Dict, Optional

from configs.paths import (
    BUCKO_FOLDS_DIR,
    CACHE_M3_DIR,
    CHECKPOINTS_DIR,
    DAY_RDD2022_DIR,
    EXPERIMENTS_CONFIG_PATH,
    RUNS_DIR,
    get_pipeline_cache_dir,
    load_yaml,
)
from src.data.night_aug import create_stage1_night_augmented_dataset
from src.models.yolo11_wtconv import build_yolo11_wtconv, register_wtconv_with_ultralytics
from src.utils.reproducibility import HardwareProfile, get_hardware_profile, seed_everything

logger = logging.getLogger(__name__)


def _make_backbone_freeze_callback(freeze_epochs: int, freeze_layers: int):
    """Return an Ultralytics on_train_epoch_start callback that freezes layers 0..freeze_layers-1
    during epochs 1..freeze_epochs and unfreezes all layers thereafter."""
    prefix_list = tuple(f"model.{i}." for i in range(freeze_layers))

    def _on_train_epoch_start(trainer) -> None:
        epoch_1based = int(getattr(trainer, "epoch", 0)) + 1
        should_freeze = epoch_1based <= freeze_epochs
        for name, param in trainer.model.named_parameters():
            if name.startswith(prefix_list):
                param.requires_grad = not should_freeze
        if epoch_1based == 1 and freeze_epochs > 0:
            logger.info("Freezing backbone layers 0..%d for epochs 1..%d", freeze_layers - 1, freeze_epochs)
        elif epoch_1based == freeze_epochs + 1 and freeze_epochs > 0:
            logger.info("Unfreezing full backbone at epoch %d", epoch_1based)

    return _on_train_epoch_start


class TwoStageTrainer:
    """Disconnect-safe, VRAM-adaptive trainer for M0–M3, Bučko CV, and A0–A6 ablations."""

    def __init__(
        self,
        checkpoints_dir: Path = CHECKPOINTS_DIR,
        runs_dir: Path = RUNS_DIR,
        hw_profile: Optional[HardwareProfile] = None,
        config_path: Path = EXPERIMENTS_CONFIG_PATH,
    ) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.runs_dir = Path(runs_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = load_yaml(config_path)
        self.hw = hw_profile or get_hardware_profile()

    def _resolve_resume_state(
        self,
        run_name: str,
        final_best_ckpt: Path,
        resume: bool,
    ) -> tuple[bool, Optional[Path]]:
        """Check whether a run is already completed or has an interrupted last.pt to resume.

        Returns: (already_complete, resume_last_pt_or_None)
        """
        if resume and final_best_ckpt.exists():
            logger.info("[%s] Final checkpoint exists at %s — skipping training.", run_name, final_best_ckpt)
            return True, None

        last_pt = self.runs_dir / run_name / "weights" / "last.pt"
        if resume and last_pt.exists():
            logger.info("[%s] Found interrupted checkpoint %s — resuming training.", run_name, last_pt)
            return False, last_pt

        return False, None

    @staticmethod
    def _export_onnx_safe(best_pt: Path, dst_onnx: Path, imgsz: int, is_wtconv: bool = False) -> Optional[Path]:
        """Export a trained YOLO checkpoint to ONNX format (tries opset=17 then default opset)."""
        from ultralytics import YOLO

        if is_wtconv:
            register_wtconv_with_ultralytics()

        for opset in (17, None):
            try:
                model = YOLO(str(best_pt))
                kwargs = {"format": "onnx", "imgsz": imgsz, "simplify": False}
                if opset is not None:
                    kwargs["opset"] = opset
                exported = Path(model.export(**kwargs))
                if exported.exists():
                    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(exported, dst_onnx)
                    logger.info("Exported ONNX model -> %s", dst_onnx)
                    return dst_onnx
            except Exception as exc:
                logger.warning("ONNX export (opset=%s) failed for %s: %s", opset, best_pt, exc)
        return None

    @staticmethod
    def _resume_train_safe(model, last_pt: Path) -> None:
        """Resume Ultralytics training safely, handling checkpoints that already finished all epochs."""
        try:
            model.train(resume=True)
        except AssertionError as exc:
            if "nothing to resume" in str(exc).lower() or "finished" in str(exc).lower():
                logger.info("Checkpoint %s already finished all epochs — proceeding to save best.pt.", last_pt)
            else:
                raise

    def train_stage1(
        self,
        seed: int = 42,
        use_night_aug: bool = True,
        epochs_override: Optional[int] = None,
        day_dataset_dir: Path = DAY_RDD2022_DIR,
        resume: bool = True,
    ) -> Path:
        """Stage 1: Shared Daytime RDD2022 (+ 50% NightAug) Pretraining."""
        from ultralytics import YOLO

        tag = "stage1_shared" if use_night_aug else "stage1_day_only"
        run_name = f"{tag}_seed{seed}"
        final_ckpt = self.checkpoints_dir / f"{run_name}_best.pt"

        done, last_pt = self._resolve_resume_state(run_name, final_ckpt, resume=resume)
        if done:
            return final_ckpt

        seed_everything(seed)
        s1_cfg = self.cfg["stage1"]
        imgsz = int(self.cfg["project"]["imgsz"])
        epochs = int(epochs_override if epochs_override is not None else s1_cfg["epochs"])

        if use_night_aug:
            aug_dir = day_dataset_dir.parent / f"day_rdd2022_nightaug_s{seed}"
            data_yaml = create_stage1_night_augmented_dataset(
                day_dataset_dir=day_dataset_dir,
                output_dir=aug_dir,
                apply_prob=float(self.cfg["night_aug"]["apply_prob"]),
                seed=seed,
            )
        else:
            data_yaml = day_dataset_dir / "dataset.yaml"

        if last_pt is not None:
            model = YOLO(str(last_pt))
            self._resume_train_safe(model, last_pt)
        else:
            model = YOLO(str(s1_cfg["model"]))
            model.train(
                data=str(data_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=self.hw.batch_size,
                nbs=self.hw.nominal_batch_size,
                workers=self.hw.workers,
                device=self.hw.device,
                amp=self.hw.amp,
                optimizer=str(s1_cfg["optimizer"]),
                lr0=float(s1_cfg["lr0"]),
                lrf=float(s1_cfg["lrf"]),
                cos_lr=bool(s1_cfg["cos_lr"]),
                weight_decay=float(s1_cfg["weight_decay"]),
                warmup_epochs=float(s1_cfg["warmup_epochs"]),
                close_mosaic=min(int(s1_cfg["close_mosaic"]), max(0, epochs - 1)),
                seed=seed,
                project=str(self.runs_dir),
                name=run_name,
                exist_ok=True,
                verbose=True,
            )

        best_src = self.runs_dir / run_name / "weights" / "best.pt"
        if not best_src.exists():
            best_src = self.runs_dir / run_name / "weights" / "last.pt"
        shutil.copy2(best_src, final_ckpt)
        logger.info("Stage 1 complete -> %s", final_ckpt)
        return final_ckpt

    def train_stage2_variant(
        self,
        variant_name: str,
        pipeline: str,
        use_wtconv: bool = False,
        init_weights: Optional[Path] = None,
        dataset_yaml: Optional[Path] = None,
        seed: int = 42,
        epochs_override: Optional[int] = None,
        freeze_epochs_override: Optional[int] = None,
        resume: bool = True,
        export_onnx: bool = True,
    ) -> Dict[str, Optional[Path]]:
        """Stage 2: Strictly aligned Real-Night fine-tuning for M0, M1, M2, M3, or ablations."""
        from ultralytics import YOLO

        run_name = f"{variant_name}_seed{seed}"
        final_ckpt = self.checkpoints_dir / f"{run_name}_best.pt"
        final_onnx = self.checkpoints_dir / f"{run_name}_best.onnx"

        done, last_pt = self._resolve_resume_state(run_name, final_ckpt, resume=resume)
        if done:
            if export_onnx and not final_onnx.exists():
                self._export_onnx_safe(final_ckpt, final_onnx, int(self.cfg["project"]["imgsz"]), is_wtconv=use_wtconv)
            return {"best_pt": final_ckpt, "best_onnx": final_onnx if final_onnx.exists() else None}

        seed_everything(seed)
        s2_cfg = self.cfg["stage2"]
        imgsz = int(self.cfg["project"]["imgsz"])
        epochs = int(epochs_override if epochs_override is not None else s2_cfg["epochs"])
        freeze_epochs = int(freeze_epochs_override if freeze_epochs_override is not None else s2_cfg["freeze_epochs"])
        freeze_layers = int(s2_cfg["freeze_layers"])
        close_mosaic = min(int(s2_cfg["close_mosaic"]), max(0, epochs - 1))

        if dataset_yaml is None:
            data_dir = get_pipeline_cache_dir(pipeline)
            dataset_yaml = data_dir / "dataset.yaml"

        if last_pt is not None:
            if use_wtconv:
                register_wtconv_with_ultralytics()
            model = YOLO(str(last_pt))
            if freeze_epochs > 0:
                model.add_callback("on_train_epoch_start", _make_backbone_freeze_callback(freeze_epochs, freeze_layers))
            self._resume_train_safe(model, last_pt)
        else:
            if use_wtconv:
                model = build_yolo11_wtconv(pretrained_weights=init_weights)
            elif init_weights is not None and Path(init_weights).exists():
                model = YOLO(str(init_weights))
            else:
                model = YOLO(str(self.cfg["stage1"]["model"]))

            if freeze_epochs > 0:
                model.add_callback("on_train_epoch_start", _make_backbone_freeze_callback(freeze_epochs, freeze_layers))

            model.train(
                data=str(dataset_yaml),
                epochs=epochs,
                imgsz=imgsz,
                batch=self.hw.batch_size,
                nbs=self.hw.nominal_batch_size,
                workers=self.hw.workers,
                device=self.hw.device,
                amp=self.hw.amp,
                optimizer=str(s2_cfg["optimizer"]),
                lr0=float(s2_cfg["lr0"]),
                lrf=float(s2_cfg["lrf"]),
                cos_lr=bool(s2_cfg["cos_lr"]),
                weight_decay=float(s2_cfg["weight_decay"]),
                warmup_epochs=min(float(s2_cfg["warmup_epochs"]), max(0.0, epochs - 1.0)),
                close_mosaic=close_mosaic,
                mixup=0.0 if epochs <= close_mosaic else 0.1,
                seed=seed,
                project=str(self.runs_dir),
                name=run_name,
                exist_ok=True,
                verbose=True,
            )

        best_src = self.runs_dir / run_name / "weights" / "best.pt"
        if not best_src.exists():
            best_src = self.runs_dir / run_name / "weights" / "last.pt"
        shutil.copy2(best_src, final_ckpt)

        onnx_out = None
        if export_onnx:
            onnx_out = self._export_onnx_safe(final_ckpt, final_onnx, imgsz, is_wtconv=use_wtconv)

        return {"best_pt": final_ckpt, "best_onnx": onnx_out}

    def train_bucko_2fold_cv(
        self,
        stage1_ckpt: Path,
        seed: int = 42,
        epochs_override: Optional[int] = None,
        resume: bool = True,
    ) -> Dict[str, Dict[str, Path]]:
        """Train M0 vs M3 across both held-out Bučko video cross-validation folds."""
        b_cfg = self.cfg["bucko_cv"]
        epochs = int(epochs_override if epochs_override is not None else b_cfg["epochs"])
        freeze_epochs = int(b_cfg["freeze_epochs"])

        results: Dict[str, Dict[str, Path]] = {"M0": {}, "M3": {}}
        for fold in ("fold1", "fold2"):
            m0_yaml = BUCKO_FOLDS_DIR / fold / "dataset.yaml"
            m3_yaml = CACHE_M3_DIR / "bucko_folds" / fold / "dataset.yaml"

            if m0_yaml.exists():
                out_m0 = self.train_stage2_variant(
                    variant_name=f"M0_bucko_{fold}",
                    pipeline="m0",
                    use_wtconv=False,
                    init_weights=stage1_ckpt,
                    dataset_yaml=m0_yaml,
                    seed=seed,
                    epochs_override=epochs,
                    freeze_epochs_override=freeze_epochs,
                    resume=resume,
                    export_onnx=False,
                )
                results["M0"][fold] = out_m0["best_pt"]

            if m3_yaml.exists():
                out_m3 = self.train_stage2_variant(
                    variant_name=f"M3_bucko_{fold}",
                    pipeline="m3",
                    use_wtconv=True,
                    init_weights=stage1_ckpt,
                    dataset_yaml=m3_yaml,
                    seed=seed,
                    epochs_override=epochs,
                    freeze_epochs_override=freeze_epochs,
                    resume=resume,
                    export_onnx=False,
                )
                results["M3"][fold] = out_m3["best_pt"]

        return results
