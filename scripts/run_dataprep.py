"""Step 1: Automated multi-source dataset download, split construction, Zero-DCE++ training & pre-caching.

Usage (Google Colab / Local):
    python scripts/run_dataprep.py
    python scripts/run_dataprep.py --skip-download   # Rebuild splits & cache from existing data/raw/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import CHECKPOINTS_DIR, NIGHT_UNIFIED_DIR, RAW_DIR, ensure_dirs
from src.data.build_splits import build_all_splits
from src.data.download_datasets import download_all_datasets
from src.preprocessing.precache_datasets import precache_all_pipelines
from src.preprocessing.zero_dce import train_zero_dce
from src.utils.reproducibility import get_hardware_profile, seed_everything

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("run_dataprep")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download datasets, build stratified splits, train Zero-DCE++, and pre-cache M1–M3.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42)")
    parser.add_argument("--skip-download", action="store_true", help="Skip raw dataset downloads")
    parser.add_argument("--skip-rdd", action="store_true", help="Skip RDD2022 download")
    parser.add_argument("--skip-bucko", action="store_true", help="Skip Bučko (2022) download")
    parser.add_argument("--skip-roboflow", action="store_true", help="Skip Pothole At Night (Roboflow) download")
    parser.add_argument("--skip-zerodce", action="store_true", help="Skip self-supervised Zero-DCE++ training")
    parser.add_argument("--skip-precache", action="store_true", help="Skip disk pre-caching for M1–M3")
    parser.add_argument("--zerodce-epochs", type=int, default=None, help="Override Zero-DCE++ training epochs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    ensure_dirs()
    hw = get_hardware_profile()
    logger.info("Hardware profile: %s", hw)

    if not args.skip_download:
        logger.info("=== Phase 1.1: Downloading Public Datasets ===")
        dl_paths = download_all_datasets(
            raw_dir=RAW_DIR,
            skip_rdd=args.skip_rdd,
            skip_bucko=args.skip_bucko,
            skip_roboflow=args.skip_roboflow,
        )
        logger.info("Downloaded sources: %s", {k: str(v) for k, v in dl_paths.items()})

    logger.info("=== Phase 1.2: Building Splits, 2-Fold Video CV, Hard Negatives & Rec. 601 Regimes ===")
    summary = build_all_splits(raw_dir=RAW_DIR, seed=args.seed)
    logger.info("Dataset summary:\n%s", json.dumps(summary, indent=2))

    zero_dce_ckpt = CHECKPOINTS_DIR / "zero_dce.pt"
    if not args.skip_zerodce:
        train_img_dir = NIGHT_UNIFIED_DIR / "images" / "train"
        if train_img_dir.exists() and any(train_img_dir.iterdir()):
            logger.info("=== Phase 1.3: Self-Supervised Zero-DCE++ Training ===")
            train_zero_dce(
                train_image_dir=train_img_dir,
                checkpoint_path=zero_dce_ckpt,
                epochs=args.zerodce_epochs,
                batch_size=hw.batch_size,
                seed=args.seed,
                resume=True,
            )
        else:
            logger.warning("Skipping Zero-DCE++ training: no images found in %s", train_img_dir)

    if not args.skip_precache:
        if (NIGHT_UNIFIED_DIR / "images" / "train").exists():
            logger.info("=== Phase 1.4: Pre-Caching Aligned M1, M2, and M3 Datasets ===")
            cache_summary = precache_all_pipelines(
                night_root=NIGHT_UNIFIED_DIR,
                zero_dce_ckpt=zero_dce_ckpt,
                pipelines=("m1", "m2", "m3"),
                calibrate_router=True,
            )
            logger.info("Pre-cache summary:\n%s", json.dumps(cache_summary, indent=2))
        else:
            logger.warning("Skipping pre-caching: %s not found.", NIGHT_UNIFIED_DIR)

    logger.info("Data preparation complete!")


if __name__ == "__main__":
    main()
