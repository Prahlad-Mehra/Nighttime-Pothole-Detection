"""Tests for dynamic paths, YAML configs, reproducibility, and VRAM-adaptive hardware profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from configs.paths import (
    DATASET_CONFIG_PATH,
    EXPERIMENTS_CONFIG_PATH,
    PROJECT_ROOT,
    get_pipeline_cache_dir,
    load_yaml,
    write_yolo_dataset_yaml,
)
from src.utils.reproducibility import get_hardware_profile, seed_everything


def test_project_root_and_configs_exist():
    assert PROJECT_ROOT.exists()
    assert DATASET_CONFIG_PATH.exists()
    assert EXPERIMENTS_CONFIG_PATH.exists()

    ds_cfg = load_yaml(DATASET_CONFIG_PATH)
    exp_cfg = load_yaml(EXPERIMENTS_CONFIG_PATH)
    assert ds_cfg["sources"]["rdd2022"]["target_class_xml"] == "D40"
    assert ds_cfg["sources"]["bucko_2022"]["figshare_article_id"] == 21214400
    assert set(exp_cfg["models"].keys()) == {"M0", "M1", "M2", "M3"}
    assert set(exp_cfg["ablations"].keys()) == {"A0", "A1", "A2", "A3", "A4", "A5", "A6"}


def test_write_yolo_dataset_yaml(tmp_path: Path):
    out_yaml = write_yolo_dataset_yaml(tmp_path / "dataset.yaml", tmp_path)
    loaded = load_yaml(out_yaml)
    assert loaded["nc"] == 1
    assert loaded["names"] == {0: "pothole"}
    assert loaded["train"] == "images/train"
    assert loaded["val"] == "images/val"
    assert loaded["test"] == "images/test"


def test_pipeline_cache_dir_mapping():
    assert get_pipeline_cache_dir("m0").name == "night_unified"
    assert get_pipeline_cache_dir("m1").name == "m1_clahe"
    assert get_pipeline_cache_dir("m2").name == "m2_zero_dce"
    assert get_pipeline_cache_dir("m3").name == "m3_adaptive"


def test_hardware_profile_adaptation():
    a100 = get_hardware_profile(override_vram_gb=40.0)
    assert a100.batch_size == 32
    assert a100.workers == 8
    assert a100.amp is True

    l4 = get_hardware_profile(override_vram_gb=24.0)
    assert l4.batch_size == 24
    assert l4.workers == 4

    t4 = get_hardware_profile(override_vram_gb=15.0)
    assert t4.batch_size == 16
    assert t4.workers == 4
    assert t4.amp is True

    laptop = get_hardware_profile(override_vram_gb=4.0)
    assert laptop.batch_size == 8
    assert laptop.nominal_batch_size == 32
    assert laptop.workers == 2
    assert laptop.amp is True
    assert laptop.use_disk_cache is True

    cpu = get_hardware_profile(force_cpu=True)
    assert cpu.device == "cpu"
    assert cpu.amp is False
    assert cpu.workers == 0


def test_seed_everything_determinism():
    seed_everything(123)
    a_np = np.random.rand(5)
    a_th = torch.rand(5)

    seed_everything(123)
    b_np = np.random.rand(5)
    b_th = torch.rand(5)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_th, b_th)
