"""Disk pre-caching for aligned M1 (CLAHE), M2 (Zero-DCE++), and M3 (Adaptive Router) datasets.

Pre-computing enhanced splits into data/cache/ prevents neural enhancers and YOLO from
competing for VRAM during training and accelerates Colab T4 & low-VRAM laptop runs.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import pandas as pd
from tqdm import tqdm

from configs.paths import (
    BUCKO_FOLDS_DIR,
    CACHE_M1_DIR,
    CACHE_M2_DIR,
    CACHE_M3_DIR,
    CHECKPOINTS_DIR,
    HARD_NEGATIVES_DIR,
    NIGHT_UNIFIED_DIR,
    write_yolo_dataset_yaml,
)
from src.preprocessing.adaptive_router import AdaptiveIlluminationRouter
from src.preprocessing.classical import ClassicalEnhancer
from src.preprocessing.zero_dce import ZeroDCEEnhancer

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _precache_split_tree(
    src_root: Path,
    dst_root: Path,
    pipeline: str,
    processor,
    splits: Sequence[str] = ("train", "val", "test"),
    record_router_telemetry: bool = False,
) -> Dict:
    """Process all images under src_root/images/{split} and copy labels to dst_root."""
    marker = dst_root / f".cached_{pipeline}_ok"
    yaml_path = dst_root / "dataset.yaml"
    telemetry_path = dst_root / "router_telemetry.csv"
    if marker.exists() and yaml_path.exists():
        logger.info("Cache already exists for %s at %s", pipeline, dst_root)
        return {"pipeline": pipeline, "cache_dir": str(dst_root), "cached": True}

    telemetry_rows = []
    processed_counts: Dict[str, int] = {}

    for split in splits:
        src_img_dir = src_root / "images" / split
        src_lbl_dir = src_root / "labels" / split
        if not src_img_dir.exists():
            continue

        dst_img_dir = dst_root / "images" / split
        dst_lbl_dir = dst_root / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_paths = sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        count = 0
        for img_path in tqdm(img_paths, desc=f"Pre-caching {pipeline} [{split}]", leave=False):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            if record_router_telemetry:
                out_img, decision = processor.process(img)
                telemetry_rows.append(
                    {
                        "split": split,
                        "filename": img_path.name,
                        "branch": decision.branch,
                        "luminance": decision.luminance,
                        "glare_ratio": decision.glare_ratio,
                        "gate_ms": decision.gate_ms,
                        "total_ms": decision.total_ms,
                    }
                )
            else:
                out_img = processor(img)

            cv2.imwrite(str(dst_img_dir / img_path.name), out_img)
            src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl_dir / f"{img_path.stem}.txt")
            count += 1
        processed_counts[split] = count

    # Preserve test_manifest.csv or fold_manifest.csv with rewritten cached image paths
    for manifest_name in ("test_manifest.csv", "fold_manifest.csv"):
        src_manifest = src_root / manifest_name
        if src_manifest.exists():
            df = pd.read_csv(src_manifest)
            if "image_path" in df.columns:
                df["image_path"] = df["image_path"].apply(
                    lambda p: str(dst_root / Path(p).relative_to(src_root))
                    if str(src_root.as_posix()) in str(p)
                    else str(dst_root / "images" / Path(p).parent.name / Path(p).name)
                )
            df.to_csv(dst_root / manifest_name, index=False)

    if record_router_telemetry and telemetry_rows:
        pd.DataFrame(telemetry_rows).to_csv(telemetry_path, index=False)

    has_test = (dst_root / "images" / "test").exists()
    write_yolo_dataset_yaml(
        output_path=yaml_path,
        root_dir=dst_root,
        train_rel="images/train",
        val_rel="images/val",
        test_rel="images/test" if has_test else None,
    )
    marker.write_text("ok\n", encoding="utf-8")
    return {
        "pipeline": pipeline,
        "cache_dir": str(dst_root),
        "counts": processed_counts,
        "dataset_yaml": str(yaml_path),
    }


def precache_all_pipelines(
    night_root: Path = NIGHT_UNIFIED_DIR,
    zero_dce_ckpt: Path = CHECKPOINTS_DIR / "zero_dce.pt",
    pipelines: Sequence[str] = ("m1", "m2", "m3"),
    calibrate_router: bool = True,
) -> Dict:
    """Pre-cache M1, M2, and M3 versions of night_unified (and Bučko folds for M3)."""
    results: Dict = {}

    if "m1" in pipelines:
        enhancer = ClassicalEnhancer()
        results["m1"] = _precache_split_tree(night_root, CACHE_M1_DIR, "m1", enhancer)

    zero_dce_enhancer: Optional[ZeroDCEEnhancer] = None
    if "m2" in pipelines or "m3" in pipelines:
        zero_dce_enhancer = ZeroDCEEnhancer(checkpoint_path=zero_dce_ckpt)

    if "m2" in pipelines:
        results["m2"] = _precache_split_tree(night_root, CACHE_M2_DIR, "m2", zero_dce_enhancer)

    if "m3" in pipelines:
        router = AdaptiveIlluminationRouter.from_config(
            zero_dce_ckpt=zero_dce_ckpt,
            zero_dce_enhancer=zero_dce_enhancer,
        )
        if calibrate_router and (night_root / "images" / "val").exists():
            val_imgs = sorted((night_root / "images" / "val").iterdir())
            cal = router.calibrate_thresholds(val_imgs)
            CACHE_M3_DIR.mkdir(parents=True, exist_ok=True)
            (CACHE_M3_DIR / "router_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
            results["router_calibration"] = cal

        results["m3"] = _precache_split_tree(
            night_root,
            CACHE_M3_DIR,
            "m3",
            router,
            record_router_telemetry=True,
        )

        # Pre-cache Bučko 2-fold video splits for M3 so Bučko CV stays strictly aligned
        for fold_name in ("fold1", "fold2"):
            fold_src = BUCKO_FOLDS_DIR / fold_name
            if fold_src.exists():
                fold_dst = CACHE_M3_DIR / "bucko_folds" / fold_name
                results[f"m3_bucko_{fold_name}"] = _precache_split_tree(
                    fold_src,
                    fold_dst,
                    f"m3_{fold_name}",
                    router,
                    splits=("train", "val"),
                    record_router_telemetry=True,
                )

    return results
