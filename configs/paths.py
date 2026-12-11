"""Cross-platform dynamic path resolver (local & Google Colab friendly)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

import yaml

# Resolve repository root dynamically — never hardcode absolute paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CACHE_DIR: Path = DATA_DIR / "cache"

# Processed dataset directories
DAY_RDD2022_DIR: Path = PROCESSED_DIR / "day_rdd2022"
NIGHT_UNIFIED_DIR: Path = PROCESSED_DIR / "night_unified"
BUCKO_DIR: Path = PROCESSED_DIR / "bucko_all"
BUCKO_FOLDS_DIR: Path = PROCESSED_DIR / "bucko_folds"
HARD_NEGATIVES_DIR: Path = PROCESSED_DIR / "hard_negatives"

# Cache directories for aligned M1 / M2 / M3 training
CACHE_M1_DIR: Path = CACHE_DIR / "m1_clahe"
CACHE_M2_DIR: Path = CACHE_DIR / "m2_zero_dce"
CACHE_M3_DIR: Path = CACHE_DIR / "m3_adaptive"

# Artifacts & outputs (symlinked to Google Drive on Colab)
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
RUNS_DIR: Path = PROJECT_ROOT / "runs"
REPORT_ARTIFACTS_DIR: Path = PROJECT_ROOT / "report_artifacts"

DATASET_CONFIG_PATH: Path = CONFIGS_DIR / "dataset.yaml"
EXPERIMENTS_CONFIG_PATH: Path = CONFIGS_DIR / "experiments.yaml"


def is_colab() -> bool:
    """Return True if running inside a Google Colab runtime."""
    return "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") is not None


def ensure_dirs() -> None:
    """Create all standard workspace directories if they do not exist."""
    for d in [
        RAW_DIR,
        PROCESSED_DIR,
        CACHE_DIR,
        DAY_RDD2022_DIR,
        NIGHT_UNIFIED_DIR,
        BUCKO_DIR,
        BUCKO_FOLDS_DIR,
        HARD_NEGATIVES_DIR,
        CHECKPOINTS_DIR,
        RUNS_DIR,
        REPORT_ARTIFACTS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> Dict:
    """Load a YAML configuration file safely."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def write_yolo_dataset_yaml(
    output_path: Path,
    root_dir: Path,
    train_rel: str = "images/train",
    val_rel: str = "images/val",
    test_rel: Optional[str] = "images/test",
    class_names: Optional[Dict[int, str]] = None,
) -> Path:
    """Write an Ultralytics-compatible dataset YAML with resolved paths."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict = {
        "path": str(root_dir.resolve().as_posix()),
        "train": train_rel,
        "val": val_rel,
        "nc": len(class_names) if class_names else 1,
        "names": class_names or {0: "pothole"},
    }
    if test_rel is not None:
        payload["test"] = test_rel

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return output_path


def get_pipeline_cache_dir(pipeline: str) -> Path:
    """Return the root directory for a given model pipeline's dataset cache."""
    key = pipeline.lower()
    mapping = {
        "m0": NIGHT_UNIFIED_DIR,
        "raw": NIGHT_UNIFIED_DIR,
        "m1": CACHE_M1_DIR,
        "clahe": CACHE_M1_DIR,
        "m2": CACHE_M2_DIR,
        "zero_dce": CACHE_M2_DIR,
        "m3": CACHE_M3_DIR,
        "adaptive": CACHE_M3_DIR,
    }
    if key not in mapping:
        raise ValueError(f"Unknown pipeline '{pipeline}'. Expected one of {list(mapping)}")
    return mapping[key]
