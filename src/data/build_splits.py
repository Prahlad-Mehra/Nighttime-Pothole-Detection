"""Dataset parsing, XML->YOLO conversion, 2-fold video splits, Hard-Negatives & Rec. 601 tagging."""

from __future__ import annotations

import json
import logging
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from configs.paths import (
    BUCKO_DIR,
    BUCKO_FOLDS_DIR,
    DATASET_CONFIG_PATH,
    DAY_RDD2022_DIR,
    HARD_NEGATIVES_DIR,
    NIGHT_UNIFIED_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    load_yaml,
    write_yolo_dataset_yaml,
)

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SampleRecord:
    """Represents one image + normalized YOLO bounding box list."""

    image_path: Path
    boxes: List[Tuple[int, float, float, float, float]]  # (cls=0, xc, yc, w, h)
    source: str
    condition: str = "Unknown"
    video_id: str = ""


# ---------------------------------------------------------------------------
# Rec. 601 Luminance & HSV Specular Glare Metrics (shared with Adaptive Router)
# ---------------------------------------------------------------------------

def compute_illumination_metrics(
    image_bgr: np.ndarray,
    glare_v_thresh: int = 235,
    glare_s_thresh: int = 40,
    road_roi_top_frac: float = 0.30,
) -> Tuple[float, float]:
    """Compute Rec. 601 mean luminance L (0-255) and road-ROI HSV specular glare ratio R_glare.

    L = 0.299*R + 0.587*G + 0.114*B
    R_glare = mean(V > glare_v_thresh & S < glare_s_thresh) evaluated on the lower road ROI
              (excluding top sky/overhead streetlamp region) so dry streetlit frames are not
              falsely flagged as wet-asphalt glare.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected BGR uint8 image with shape (H, W, 3)")

    # OpenCV channel order is B, G, R
    b = image_bgr[:, :, 0].astype(np.float32)
    g = image_bgr[:, :, 1].astype(np.float32)
    r = image_bgr[:, :, 2].astype(np.float32)
    luminance = float((0.299 * r + 0.587 * g + 0.114 * b).mean())

    h = image_bgr.shape[0]
    y0 = int(round(h * road_roi_top_frac)) if h >= 20 else 0
    roi = image_bgr[y0:, :, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]
    glare_mask = (v_chan > glare_v_thresh) & (s_chan < glare_s_thresh)
    glare_ratio = float(glare_mask.mean())
    return luminance, glare_ratio


def classify_illumination_regime(
    luminance: float,
    glare_ratio: float,
    condition_hint: Optional[str] = None,
    glare_ratio_thresh: float = 0.04,
    dark_luminance_thresh: float = 45.0,
    urban_luminance_thresh: float = 110.0,
) -> str:
    """Tag a frame into one of four benchmark illumination regimes.

    1. wet_glare:         R_glare > 0.04 (or Bučko Rain)
    2. unlit_rural:       R_glare <= 0.04 and L < 45 (or Bučko Night)
    3. urban_streetlight: R_glare <= 0.04 and 45 <= L < 110 (or Bučko Evening)
    4. dusk_twilight:     R_glare <= 0.04 and L >= 110 (or Bučko Sunset)
    """
    hint = (condition_hint or "").strip().lower()
    if glare_ratio > glare_ratio_thresh or hint == "rain":
        return "wet_glare"
    if hint == "night" or luminance < dark_luminance_thresh:
        return "unlit_rural"
    if hint == "evening" or luminance < urban_luminance_thresh:
        return "urban_streetlight"
    return "dusk_twilight"


# ---------------------------------------------------------------------------
# Annotation Parsers & Writers
# ---------------------------------------------------------------------------

def parse_voc_xml_d40(
    xml_path: Path,
    target_class: str = "D40",
    image_size: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, float, float, float, float]]:
    """Parse a Pascal VOC XML annotation and keep only target_class (D40 potholes) as YOLO class 0."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    width = height = 0.0
    if size_node is not None:
        w_node = size_node.find("width")
        h_node = size_node.find("height")
        if w_node is not None and h_node is not None and w_node.text and h_node.text:
            width = float(w_node.text)
            height = float(h_node.text)

    if (width <= 0 or height <= 0) and image_size is not None:
        width, height = float(image_size[0]), float(image_size[1])
    if width <= 0 or height <= 0:
        return []

    boxes: List[Tuple[int, float, float, float, float]] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        if name_node is None or not name_node.text:
            continue
        if name_node.text.strip() != target_class:
            continue

        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            xmin = max(0.0, min(width, float(bnd.findtext("xmin", "0"))))
            ymin = max(0.0, min(height, float(bnd.findtext("ymin", "0"))))
            xmax = max(0.0, min(width, float(bnd.findtext("xmax", "0"))))
            ymax = max(0.0, min(height, float(bnd.findtext("ymax", "0"))))
        except ValueError:
            continue

        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 1.0 or bh <= 1.0:
            continue

        xc = ((xmin + xmax) / 2.0) / width
        yc = ((ymin + ymax) / 2.0) / height
        wn = bw / width
        hn = bh / height
        boxes.append((0, float(np.clip(xc, 0, 1)), float(np.clip(yc, 0, 1)), float(np.clip(wn, 0, 1)), float(np.clip(hn, 0, 1))))
    return boxes


def parse_yolo_txt(label_path: Path, force_class_zero: bool = True) -> List[Tuple[int, float, float, float, float]]:
    """Parse a YOLO .txt annotation file and unify all pothole classes to class 0."""
    if not label_path.exists():
        return []
    boxes: List[Tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = 0 if force_class_zero else int(float(parts[0]))
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if w <= 0 or h <= 0:
            continue
        boxes.append((
            cls_id,
            float(np.clip(xc, 0.0, 1.0)),
            float(np.clip(yc, 0.0, 1.0)),
            float(np.clip(w, 0.0, 1.0)),
            float(np.clip(h, 0.0, 1.0)),
        ))
    return boxes


def write_yolo_txt(label_path: Path, boxes: Sequence[Tuple[int, float, float, float, float]]) -> None:
    """Write normalized YOLO boxes to disk (writes empty file if no boxes)."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in boxes]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _copy_sample_to_split(
    sample: SampleRecord,
    dest_root: Path,
    split_name: str,
    unique_stem: str,
) -> Tuple[Path, Path]:
    """Copy an image and write its YOLO .txt label into dest_root/{images,labels}/split_name."""
    img_dir = dest_root / "images" / split_name
    lbl_dir = dest_root / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    ext = sample.image_path.suffix.lower() or ".jpg"
    dst_img = img_dir / f"{unique_stem}{ext}"
    dst_lbl = lbl_dir / f"{unique_stem}.txt"

    if not dst_img.exists():
        shutil.copy2(sample.image_path, dst_img)
    write_yolo_txt(dst_lbl, sample.boxes)
    return dst_img, dst_lbl


# ---------------------------------------------------------------------------
# 1. RDD2022 Daytime Pretraining Split (D40 Potholes + 500 Background Frames)
# ---------------------------------------------------------------------------

def _find_matching_image(xml_path: Path, image_index: Dict[str, Path]) -> Optional[Path]:
    """Find image corresponding to a Pascal VOC XML annotation."""
    stem = xml_path.stem
    if stem in image_index:
        return image_index[stem]
    # Check sibling images directory
    for cand_dir in [xml_path.parent.parent / "images", xml_path.parent]:
        for ext in IMAGE_EXTS:
            cand = cand_dir / f"{stem}{ext}"
            if cand.exists():
                return cand
    return None


def build_rdd2022_day_dataset(
    raw_rdd_dir: Path,
    output_dir: Path = DAY_RDD2022_DIR,
    target_class: str = "D40",
    background_count: int = 500,
    train_ratio: float = 0.85,
    seed: int = 42,
) -> Dict:
    """Filter RDD2022 for D40 potholes + background road frames and create 85/15 YOLO split."""
    rng = np.random.default_rng(seed)

    # Index all image files once for O(1) XML->image matching
    image_index: Dict[str, Path] = {}
    for p in raw_rdd_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            image_index[p.stem] = p

    xml_files = sorted(raw_rdd_dir.rglob("*.xml"))
    positives: List[SampleRecord] = []
    backgrounds: List[SampleRecord] = []

    for xml_path in xml_files:
        img_path = _find_matching_image(xml_path, image_index)
        if img_path is None:
            continue
        boxes = parse_voc_xml_d40(xml_path, target_class=target_class)
        if boxes:
            positives.append(SampleRecord(image_path=img_path, boxes=boxes, source="rdd2022", condition="Day"))
        else:
            backgrounds.append(SampleRecord(image_path=img_path, boxes=[], source="rdd2022_bg", condition="Day"))

    # Sample up to background_count pothole-free road images deterministically
    if len(backgrounds) > background_count:
        idx = rng.choice(len(backgrounds), size=background_count, replace=False)
        sampled_bg = [backgrounds[i] for i in sorted(idx)]
    else:
        sampled_bg = backgrounds

    all_samples = positives + sampled_bg
    order = rng.permutation(len(all_samples))
    n_train = int(round(len(all_samples) * train_ratio))

    train_samples = [all_samples[i] for i in order[:n_train]]
    val_samples = [all_samples[i] for i in order[n_train:]]

    for i, s in enumerate(train_samples):
        _copy_sample_to_split(s, output_dir, "train", f"rdd_{i:06d}_{s.image_path.stem}")
    for i, s in enumerate(val_samples):
        _copy_sample_to_split(s, output_dir, "val", f"rdd_{i:06d}_{s.image_path.stem}")

    yaml_path = write_yolo_dataset_yaml(
        output_path=output_dir / "dataset.yaml",
        root_dir=output_dir,
        train_rel="images/train",
        val_rel="images/val",
        test_rel=None,
    )

    stats = {
        "positive_images": len(positives),
        "background_images": len(sampled_bg),
        "total_images": len(all_samples),
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "total_boxes": sum(len(s.boxes) for s in all_samples),
        "dataset_yaml": str(yaml_path),
    }
    logger.info("Built RDD2022 day dataset: %s", stats)
    return stats


# ---------------------------------------------------------------------------
# 2. Bučko et al. (2022) Multi-Weather Parser & 2-Fold Video Split (No Leakage)
# ---------------------------------------------------------------------------

def extract_bucko_video_id(filename: str, condition: str = "") -> str:
    """Extract video sequence ID prefix (e.g., Vid_day_direction) from a Bučko dashcam filename.

    Ensures sequential frames from the same recording stay together in the same CV fold.
    Examples:
        'Vid_01_north_frame_0042.jpg' -> 'Night__Vid_01_north'
        'Night_seq3_0125.png'         -> 'Night__Night_seq3'
        '2022_05_10_00012.jpg'        -> 'Night__2022_05_10'
    """
    stem = Path(filename).stem
    # Strip trailing frame/index token like _frame_0012, _0012, -123, (12)
    cleaned = re.sub(r"(?:[_\-\s]*(?:frame|frm|img|f)?[_\-\s]*\d+)$", "", stem, flags=re.IGNORECASE)
    if not cleaned:
        cleaned = stem
    prefix = f"{condition}__{cleaned}" if condition else cleaned
    return prefix


def _infer_bucko_condition(path: Path, raw_bucko_dir: Optional[Path] = None) -> str:
    """Infer one of the 5 Bučko weather/lighting conditions using ONLY the relative path inside Bučko.

    Avoids false matches against ancestor repository folder names such as 'Nighttime-Pothole-Detection'.
    """
    if raw_bucko_dir is not None:
        try:
            rel_str = path.relative_to(raw_bucko_dir).as_posix().lower()
        except ValueError:
            rel_str = "/".join(path.parts[-3:]).lower()
    else:
        rel_str = "/".join(path.parts[-3:]).lower()

    if "rain" in rel_str:
        return "Rain"
    if "clear" in rel_str:
        return "Clear_weather"
    if "sunset" in rel_str:
        return "Sunset"
    if "evening" in rel_str:
        return "Evening"
    if "night" in rel_str:
        return "Night"
    return "Night"


def collect_bucko_samples(raw_bucko_dir: Path) -> List[SampleRecord]:
    """Walk the extracted Bučko (2022) directory and load all images + YOLO labels."""
    samples: List[SampleRecord] = []
    seen: set[Path] = set()

    for img_path in sorted(raw_bucko_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        if img_path in seen:
            continue
        seen.add(img_path)

        # Look for matching .txt in same folder or sibling labels/ folder
        candidates = [
            img_path.with_suffix(".txt"),
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            img_path.parent / "labels" / f"{img_path.stem}.txt",
        ]
        lbl_path = next((c for c in candidates if c.exists()), None)
        boxes = parse_yolo_txt(lbl_path, force_class_zero=True) if lbl_path else []
        condition = _infer_bucko_condition(img_path, raw_bucko_dir=raw_bucko_dir)
        video_id = extract_bucko_video_id(img_path.name, condition=condition)

        samples.append(
            SampleRecord(
                image_path=img_path,
                boxes=boxes,
                source="bucko_2022",
                condition=condition,
                video_id=video_id,
            )
        )
    return samples


def build_bucko_video_folds(
    samples: Sequence[SampleRecord],
    folds_dir: Path = BUCKO_FOLDS_DIR,
    eval_conditions: Sequence[str] = ("Evening", "Night", "Rain"),
    seed: int = 42,
) -> Dict:
    """Build 2 held-out video cross-validation folds grouped strictly by video_id.

    Within each condition (Evening, Night, Rain), video sequences are greedily
    balanced into Group A and Group B by frame count so:
      - Fold 1: train = Group A, val = Group B
      - Fold 2: train = Group B, val = Group A
    No video_id ever appears in both train and val of the same fold.
    """
    rng = np.random.default_rng(seed)
    filtered = [s for s in samples if s.condition in eval_conditions]

    # Group by condition -> video_id
    group_a: List[SampleRecord] = []
    group_b: List[SampleRecord] = []

    for cond in eval_conditions:
        cond_samples = [s for s in filtered if s.condition == cond]
        by_vid: Dict[str, List[SampleRecord]] = {}
        for s in cond_samples:
            by_vid.setdefault(s.video_id, []).append(s)

        # Sort videos by descending size (with tiny random tie-breaker) for balanced 2-way partition
        vid_items = list(by_vid.items())
        rng.shuffle(vid_items)
        vid_items.sort(key=lambda kv: len(kv[1]), reverse=True)

        count_a = 0
        count_b = 0
        for _, vid_frames in vid_items:
            # Sort frames inside each video chronologically by filename
            vid_frames_sorted = sorted(vid_frames, key=lambda x: x.image_path.name)
            if count_a <= count_b:
                group_a.extend(vid_frames_sorted)
                count_a += len(vid_frames_sorted)
            else:
                group_b.extend(vid_frames_sorted)
                count_b += len(vid_frames_sorted)

    fold_defs = {
        "fold1": (group_a, group_b),
        "fold2": (group_b, group_a),
    }

    fold_stats: Dict = {}
    for fold_name, (train_list, val_list) in fold_defs.items():
        # Verify zero video leakage
        train_vids = {s.video_id for s in train_list}
        val_vids = {s.video_id for s in val_list}
        assert train_vids.isdisjoint(val_vids), f"Video leakage detected in {fold_name}!"

        fold_root = folds_dir / fold_name
        manifest_rows = []
        for split_name, split_list in [("train", train_list), ("val", val_list)]:
            for idx, s in enumerate(split_list):
                stem = f"{s.condition}_{idx:05d}_{s.image_path.stem}"
                dst_img, dst_lbl = _copy_sample_to_split(s, fold_root, split_name, stem)
                manifest_rows.append(
                    {
                        "split": split_name,
                        "image_path": str(dst_img.as_posix()),
                        "label_path": str(dst_lbl.as_posix()),
                        "condition": s.condition,
                        "video_id": s.video_id,
                        "frame_order": idx,
                        "num_potholes": len(s.boxes),
                    }
                )

        pd.DataFrame(manifest_rows).to_csv(fold_root / "fold_manifest.csv", index=False)
        yaml_path = write_yolo_dataset_yaml(
            output_path=fold_root / "dataset.yaml",
            root_dir=fold_root,
            train_rel="images/train",
            val_rel="images/val",
            test_rel=None,
        )
        fold_stats[fold_name] = {
            "train_images": len(train_list),
            "val_images": len(val_list),
            "train_videos": len(train_vids),
            "val_videos": len(val_vids),
            "dataset_yaml": str(yaml_path),
        }

    return fold_stats


# ---------------------------------------------------------------------------
# 3. Pothole At Night + Unified Night Splits + Hard Negatives + Regime Tagging
# ---------------------------------------------------------------------------

def collect_roboflow_samples(raw_rf_dir: Path) -> List[SampleRecord]:
    """Collect all images and unified YOLO labels from downloaded Roboflow Pothole At Night."""
    samples: List[SampleRecord] = []
    for img_path in sorted(raw_rf_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_candidates = [
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            img_path.with_suffix(".txt"),
        ]
        lbl_path = next((c for c in lbl_candidates if c.exists()), None)
        boxes = parse_yolo_txt(lbl_path, force_class_zero=True) if lbl_path else []
        samples.append(
            SampleRecord(
                image_path=img_path,
                boxes=boxes,
                source="pothole_at_night",
                condition="Night",
                video_id=img_path.stem,
            )
        )
    return samples


def _extract_pothole_free_crop(
    image_bgr: np.ndarray,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    min_size: int = 160,
) -> Optional[np.ndarray]:
    """Extract a clean pothole-free road patch strictly outside all ground-truth boxes.

    Used only if fewer than 300 natively empty nighttime frames exist in the raw corpus.
    """
    h, w = image_bgr.shape[:2]
    occupied = np.zeros((h, w), dtype=bool)
    for _, xc, yc, bw, bh in boxes:
        x1 = max(0, int((xc - bw / 2.0) * w) - 8)
        y1 = max(0, int((yc - bh / 2.0) * h) - 8)
        x2 = min(w, int((xc + bw / 2.0) * w) + 8)
        y2 = min(h, int((yc + bh / 2.0) * h) + 8)
        occupied[y1:y2, x1:x2] = True

    # Check candidate quadrants (left, right, top-road, bottom-road)
    candidates = [
        (0, int(h * 0.2), int(w * 0.5), h),
        (int(w * 0.5), int(h * 0.2), w, h),
        (0, 0, w, int(h * 0.55)),
        (0, int(h * 0.45), w, h),
    ]
    for x1, y1, x2, y2 in candidates:
        if (x2 - x1) >= min_size and (y2 - y1) >= min_size and not occupied[y1:y2, x1:x2].any():
            return image_bgr[y1:y2, x1:x2].copy()
    return None


def build_hard_negatives(
    night_samples: Sequence[SampleRecord],
    output_dir: Path = HARD_NEGATIVES_DIR,
    target_count: int = 300,
    seed: int = 42,
) -> Dict:
    """Curate pothole-free nighttime frames (manholes, specular glare, shadows) for FPR benchmark."""
    rng = np.random.default_rng(seed)
    img_dir = output_dir / "images"
    lbl_dir = output_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    empty_samples = [s for s in night_samples if len(s.boxes) == 0]
    rng.shuffle(empty_samples)

    selected_count = 0
    manifest_rows = []

    for s in empty_samples[:target_count]:
        stem = f"hn_{selected_count:04d}_{s.image_path.stem}"
        dst_img = img_dir / f"{stem}{s.image_path.suffix.lower() or '.jpg'}"
        dst_lbl = lbl_dir / f"{stem}.txt"
        shutil.copy2(s.image_path, dst_img)
        write_yolo_txt(dst_lbl, [])

        img = cv2.imread(str(dst_img))
        lum, glare = compute_illumination_metrics(img) if img is not None else (0.0, 0.0)
        manifest_rows.append(
            {
                "image_path": str(dst_img.as_posix()),
                "label_path": str(dst_lbl.as_posix()),
                "origin": "native_empty",
                "source": s.source,
                "luminance": round(lum, 3),
                "glare_ratio": round(glare, 5),
            }
        )
        selected_count += 1

    # Supplement with clean pothole-free road crops if native empty frames < target_count
    if selected_count < target_count:
        pos_samples = [s for s in night_samples if len(s.boxes) > 0]
        rng.shuffle(pos_samples)
        for s in pos_samples:
            if selected_count >= target_count:
                break
            img = cv2.imread(str(s.image_path))
            if img is None:
                continue
            crop = _extract_pothole_free_crop(img, s.boxes)
            if crop is None:
                continue
            stem = f"hn_{selected_count:04d}_crop_{s.image_path.stem}"
            dst_img = img_dir / f"{stem}.jpg"
            dst_lbl = lbl_dir / f"{stem}.txt"
            cv2.imwrite(str(dst_img), crop)
            write_yolo_txt(dst_lbl, [])
            lum, glare = compute_illumination_metrics(crop)
            manifest_rows.append(
                {
                    "image_path": str(dst_img.as_posix()),
                    "label_path": str(dst_lbl.as_posix()),
                    "origin": "pothole_free_crop",
                    "source": s.source,
                    "luminance": round(lum, 3),
                    "glare_ratio": round(glare, 5),
                }
            )
            selected_count += 1

    pd.DataFrame(manifest_rows).to_csv(output_dir / "hard_negatives_manifest.csv", index=False)
    return {
        "hard_negative_images": selected_count,
        "native_empty_count": sum(1 for r in manifest_rows if r["origin"] == "native_empty"),
        "crop_supplement_count": sum(1 for r in manifest_rows if r["origin"] == "pothole_free_crop"),
    }


def build_night_unified_dataset(
    roboflow_samples: Sequence[SampleRecord],
    bucko_samples: Sequence[SampleRecord],
    output_dir: Path = NIGHT_UNIFIED_DIR,
    low_light_conditions: Sequence[str] = ("Sunset", "Evening", "Night", "Rain"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict:
    """Merge Pothole At Night + Bučko low-light into 70/15/15 splits and tag test regimes."""
    rng = np.random.default_rng(seed)
    cfg = load_yaml(DATASET_CONFIG_PATH)
    reg_cfg = cfg["illumination_regimes"]

    bucko_low_light = [s for s in bucko_samples if s.condition in low_light_conditions]
    merged = list(roboflow_samples) + list(bucko_low_light)

    # Stratify by (source, condition) so every split gets balanced weather/source proportions
    by_stratum: Dict[str, List[SampleRecord]] = {}
    for s in merged:
        by_stratum.setdefault(f"{s.source}__{s.condition}", []).append(s)

    train_list: List[SampleRecord] = []
    val_list: List[SampleRecord] = []
    test_list: List[SampleRecord] = []

    for stratum_samples in by_stratum.values():
        idx = rng.permutation(len(stratum_samples))
        n = len(stratum_samples)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        train_list.extend(stratum_samples[i] for i in idx[:n_train])
        val_list.extend(stratum_samples[i] for i in idx[n_train : n_train + n_val])
        test_list.extend(stratum_samples[i] for i in idx[n_train + n_val :])

    for split_name, split_list in [("train", train_list), ("val", val_list)]:
        for i, s in enumerate(split_list):
            _copy_sample_to_split(s, output_dir, split_name, f"{s.source}_{i:05d}_{s.image_path.stem}")

    # Copy test split & compute Rec. 601 luminance + HSV glare regime manifest
    test_rows = []
    regime_counts: Dict[str, int] = {r: 0 for r in reg_cfg["names"]}
    for i, s in enumerate(test_list):
        dst_img, dst_lbl = _copy_sample_to_split(s, output_dir, "test", f"{s.source}_{i:05d}_{s.image_path.stem}")
        img = cv2.imread(str(dst_img))
        if img is not None:
            lum, glare = compute_illumination_metrics(
                img,
                glare_v_thresh=int(reg_cfg["glare_v_thresh"]),
                glare_s_thresh=int(reg_cfg["glare_s_thresh"]),
            )
        else:
            lum, glare = 0.0, 0.0

        hint = s.condition if s.source == "bucko_2022" else None
        regime = classify_illumination_regime(
            luminance=lum,
            glare_ratio=glare,
            condition_hint=hint,
            glare_ratio_thresh=float(reg_cfg["glare_ratio_thresh"]),
            dark_luminance_thresh=float(reg_cfg["dark_luminance_thresh"]),
            urban_luminance_thresh=float(reg_cfg["urban_luminance_thresh"]),
        )
        regime_counts[regime] = regime_counts.get(regime, 0) + 1
        test_rows.append(
            {
                "image_path": str(dst_img.as_posix()),
                "label_path": str(dst_lbl.as_posix()),
                "source": s.source,
                "condition": s.condition,
                "luminance": round(lum, 3),
                "glare_ratio": round(glare, 5),
                "regime": regime,
                "num_potholes": len(s.boxes),
            }
        )

    manifest_path = output_dir / "test_manifest.csv"
    pd.DataFrame(test_rows).to_csv(manifest_path, index=False)

    yaml_path = write_yolo_dataset_yaml(
        output_path=output_dir / "dataset.yaml",
        root_dir=output_dir,
        train_rel="images/train",
        val_rel="images/val",
        test_rel="images/test",
    )

    return {
        "train_images": len(train_list),
        "val_images": len(val_list),
        "test_images": len(test_list),
        "total_images": len(merged),
        "roboflow_images": len(roboflow_samples),
        "bucko_low_light_images": len(bucko_low_light),
        "test_regime_counts": regime_counts,
        "test_manifest": str(manifest_path),
        "dataset_yaml": str(yaml_path),
    }


def build_all_splits(raw_dir: Path = RAW_DIR, seed: int = 42) -> Dict:
    """Orchestrate full dataset construction across RDD2022, Bučko, Pothole At Night & Hard Negatives."""
    cfg = load_yaml(DATASET_CONFIG_PATH)
    summary: Dict = {}

    raw_rdd = raw_dir / "rdd2022"
    if raw_rdd.exists():
        rdd_cfg = cfg["sources"]["rdd2022"]
        summary["day_rdd2022"] = build_rdd2022_day_dataset(
            raw_rdd_dir=raw_rdd,
            output_dir=DAY_RDD2022_DIR,
            target_class=rdd_cfg["target_class_xml"],
            background_count=int(rdd_cfg["background_sample_count"]),
            train_ratio=float(rdd_cfg["train_ratio"]),
            seed=seed,
        )

    bucko_samples: List[SampleRecord] = []
    raw_bucko = raw_dir / "bucko_2022"
    if raw_bucko.exists():
        bucko_samples = collect_bucko_samples(raw_bucko)
        cond_counts: Dict[str, int] = {}
        for s in bucko_samples:
            cond_counts[s.condition] = cond_counts.get(s.condition, 0) + 1
        summary["bucko_conditions"] = cond_counts
        summary["bucko_folds"] = build_bucko_video_folds(
            samples=bucko_samples,
            folds_dir=BUCKO_FOLDS_DIR,
            seed=seed,
        )

    rf_samples: List[SampleRecord] = []
    raw_rf = raw_dir / "pothole_at_night"
    if raw_rf.exists():
        rf_samples = collect_roboflow_samples(raw_rf)

    if rf_samples or bucko_samples:
        nu_cfg = cfg["splits"]["night_unified"]
        summary["night_unified"] = build_night_unified_dataset(
            roboflow_samples=rf_samples,
            bucko_samples=bucko_samples,
            output_dir=NIGHT_UNIFIED_DIR,
            train_ratio=float(nu_cfg["train_ratio"]),
            val_ratio=float(nu_cfg["val_ratio"]),
            seed=seed,
        )
        hn_cfg = cfg["splits"]["hard_negatives"]
        summary["hard_negatives"] = build_hard_negatives(
            night_samples=rf_samples + [s for s in bucko_samples if s.condition in ("Evening", "Night", "Rain")],
            output_dir=HARD_NEGATIVES_DIR,
            target_count=int(hn_cfg["target_count"]),
            seed=seed,
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
