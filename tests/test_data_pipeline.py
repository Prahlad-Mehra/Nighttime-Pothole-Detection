"""Tests for XML->YOLO D40 parsing, non-leaking Bučko 2-fold splits, regime tagging & NightAug."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.build_splits import (
    SampleRecord,
    _infer_bucko_condition,
    build_bucko_video_folds,
    build_hard_negatives,
    build_night_unified_dataset,
    build_rdd2022_day_dataset,
    classify_illumination_regime,
    compute_illumination_metrics,
    extract_bucko_video_id,
    parse_voc_xml_d40,
    parse_yolo_txt,
    write_yolo_txt,
)
from src.data.night_aug import NightAugmenter, create_stage1_night_augmented_dataset


def _write_dummy_img(path: Path, color_bgr=(60, 60, 60), size=(200, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), color_bgr, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


def test_parse_voc_xml_d40_filters_only_potholes(tmp_path: Path):
    xml = """<annotation>
      <size><width>400</width><height>200</height></size>
      <object><name>D00</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox></object>
      <object><name>D40</name><bndbox><xmin>100</xmin><ymin>50</ymin><xmax>200</xmax><ymax>150</ymax></bndbox></object>
      <object><name>D20</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>
    </annotation>"""
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(xml, encoding="utf-8")

    boxes = parse_voc_xml_d40(xml_path, target_class="D40")
    assert len(boxes) == 1
    cls_id, xc, yc, w, h = boxes[0]
    assert cls_id == 0
    assert abs(xc - 0.375) < 1e-5
    assert abs(yc - 0.500) < 1e-5
    assert abs(w - 0.250) < 1e-5
    assert abs(h - 0.500) < 1e-5


def test_build_rdd2022_day_dataset(tmp_path: Path):
    raw_rdd = tmp_path / "raw_rdd"
    for i in range(10):
        img_p = _write_dummy_img(raw_rdd / "India" / "train" / "images" / f"img_{i:03d}.jpg")
        xml_p = raw_rdd / "India" / "train" / "annotations" / "xmls" / f"img_{i:03d}.xml"
        xml_p.parent.mkdir(parents=True, exist_ok=True)
        cls_tag = "D40" if i < 6 else "D00"
        xml_p.write_text(
            f"<annotation><size><width>200</width><height>160</height></size>"
            f"<object><name>{cls_tag}</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>80</xmax><ymax>80</ymax></bndbox></object>"
            f"</annotation>",
            encoding="utf-8",
        )

    out_dir = tmp_path / "day_rdd2022"
    stats = build_rdd2022_day_dataset(raw_rdd, output_dir=out_dir, background_count=2, train_ratio=0.75, seed=42)
    assert stats["positive_images"] == 6
    assert stats["background_images"] == 2
    assert stats["total_images"] == 8
    assert (out_dir / "dataset.yaml").exists()


def test_bucko_video_id_and_zero_leakage_2fold(tmp_path: Path):
    assert extract_bucko_video_id("Vid_01_north_frame_0042.jpg", "Night") == "Night__Vid_01_north"
    assert extract_bucko_video_id("Vid_01_north_frame_0043.jpg", "Night") == "Night__Vid_01_north"
    assert extract_bucko_video_id("Vid_02_south_frame_0001.jpg", "Night") == "Night__Vid_02_south"

    samples = []
    raw_dir = tmp_path / "raw_bucko"
    for cond in ("Evening", "Night", "Rain"):
        for vid_idx in range(1, 5):  # 4 distinct videos per condition
            for f_idx in range(3):   # 3 sequential frames per video
                p = _write_dummy_img(raw_dir / cond / f"Vid_{vid_idx:02d}_dirA_frame_{f_idx:04d}.jpg")
                samples.append(
                    SampleRecord(
                        image_path=p,
                        boxes=[(0, 0.5, 0.5, 0.2, 0.2)],
                        source="bucko_2022",
                        condition=cond,
                        video_id=extract_bucko_video_id(p.name, cond),
                    )
                )

    folds_dir = tmp_path / "bucko_folds"
    stats = build_bucko_video_folds(samples, folds_dir=folds_dir, seed=42)
    assert "fold1" in stats and "fold2" in stats

    for fold in ("fold1", "fold2"):
        df = pd.read_csv(folds_dir / fold / "fold_manifest.csv")
        train_vids = set(df[df["split"] == "train"]["video_id"])
        val_vids = set(df[df["split"] == "val"]["video_id"])
        assert len(train_vids) > 0 and len(val_vids) > 0
        assert train_vids.isdisjoint(val_vids), "Sequential frames from same video leaked across train/val!"


def test_bucko_condition_not_hijacked_by_repo_name(tmp_path: Path):
    # Regression test: ancestor path containing "Nighttime-Pothole-Detection" must NOT hijack conditions!
    raw_bucko = tmp_path / "Nighttime-Pothole-Detection" / "data" / "raw" / "bucko_2022"
    for folder, expected in [
        ("Clear_weather", "Clear_weather"),
        ("Sunset", "Sunset"),
        ("Evening", "Evening"),
        ("Night", "Night"),
        ("Rain", "Rain"),
    ]:
        p = raw_bucko / folder / "Vid_01_0001.jpg"
        assert _infer_bucko_condition(p, raw_bucko_dir=raw_bucko) == expected


def test_illumination_metrics_and_four_regimes():
    # 1. Unlit rural: dark frame
    dark = np.full((100, 100, 3), 20, dtype=np.uint8)
    lum, glare = compute_illumination_metrics(dark)
    assert lum < 25.0 and glare < 0.001
    assert classify_illumination_regime(lum, glare) == "unlit_rural"

    # 2. Urban streetlight: medium luminance (+ bright sky lamp at top y<25 must NOT trigger road glare!)
    urban = np.full((100, 100, 3), 75, dtype=np.uint8)
    urban[0:20, 20:80] = (255, 255, 255)
    lum, glare = compute_illumination_metrics(urban)
    assert 45.0 <= lum < 110.0 and glare < 0.001
    assert classify_illumination_regime(lum, glare) == "urban_streetlight"

    # 3. Dusk / twilight: brighter frame
    dusk = np.full((100, 100, 3), 140, dtype=np.uint8)
    lum, glare = compute_illumination_metrics(dusk)
    assert lum >= 110.0 and glare < 0.001
    assert classify_illumination_regime(lum, glare) == "dusk_twilight"

    # 4. Wet-asphalt specular glare: dark road + white highlight in lower road ROI (>4%)
    glare_img = np.full((100, 100, 3), 25, dtype=np.uint8)
    glare_img[50:85, 20:60] = (255, 255, 255)
    lum, glare = compute_illumination_metrics(glare_img)
    assert glare > 0.04
    assert classify_illumination_regime(lum, glare) == "wet_glare"


def test_night_unified_and_hard_negatives(tmp_path: Path):
    rf_samples = []
    for i in range(20):
        # Mix dark, urban, dusk, and glare frames
        c = (20, 20, 20) if i % 4 == 0 else (75, 75, 75) if i % 4 == 1 else (140, 140, 140)
        p = _write_dummy_img(tmp_path / "raw_rf" / f"rf_{i:03d}.jpg", color_bgr=c, size=(320, 320))
        if i % 4 == 3:
            im = cv2.imread(str(p))
            im[10:120, 10:120] = (255, 255, 255)
            cv2.imwrite(str(p), im)
        boxes = [] if i < 4 else [(0, 0.85, 0.85, 0.10, 0.10)]
        rf_samples.append(SampleRecord(image_path=p, boxes=boxes, source="pothole_at_night", condition="Night"))

    nu_dir = tmp_path / "night_unified"
    nu_stats = build_night_unified_dataset(rf_samples, [], output_dir=nu_dir, seed=42)
    assert nu_stats["total_images"] == 20
    assert (nu_dir / "test_manifest.csv").exists()
    assert (nu_dir / "dataset.yaml").exists()

    hn_dir = tmp_path / "hard_negatives"
    hn_stats = build_hard_negatives(rf_samples, output_dir=hn_dir, target_count=10, seed=42)
    assert hn_stats["hard_negative_images"] == 10
    assert hn_stats["native_empty_count"] == 4
    assert hn_stats["crop_supplement_count"] == 6
    # Verify every hard negative label file is empty
    for lbl in (hn_dir / "labels").glob("*.txt"):
        assert parse_yolo_txt(lbl) == []


def test_night_augmenter_and_stage1_dataset(tmp_path: Path):
    day_img = np.full((240, 320, 3), 180, dtype=np.uint8)
    aug1 = NightAugmenter(apply_prob=1.0, seed=42)(day_img, force=True)
    aug2 = NightAugmenter(apply_prob=1.0, seed=42)(day_img, force=True)

    assert aug1.shape == day_img.shape
    assert aug1.dtype == np.uint8
    assert np.array_equal(aug1, aug2)  # Deterministic given seed
    assert aug1.mean() < day_img.mean() * 0.65  # Noticeably darkened

    # Test Stage 1 dataset builder preserves labels
    day_dir = tmp_path / "day"
    for split in ("train", "val"):
        p = _write_dummy_img(day_dir / "images" / split / "a.jpg", color_bgr=(170, 170, 170))
        write_yolo_txt(day_dir / "labels" / split / "a.txt", [(0, 0.5, 0.5, 0.2, 0.2)])

    out_yaml = create_stage1_night_augmented_dataset(day_dir, tmp_path / "day_aug", apply_prob=1.0, seed=42)
    assert out_yaml.exists()
    assert len(parse_yolo_txt(tmp_path / "day_aug" / "labels" / "train" / "a.txt")) == 1
