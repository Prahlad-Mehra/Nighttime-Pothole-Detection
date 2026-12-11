"""Comprehensive evaluation suite: Overall mAP, 4-Regime AP@50, Bučko 2-Fold, Hard-Neg FPR, ONNX FPS & Tracker."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from configs.paths import (
    BUCKO_FOLDS_DIR,
    CACHE_M3_DIR,
    EXPERIMENTS_CONFIG_PATH,
    HARD_NEGATIVES_DIR,
    REPORT_ARTIFACTS_DIR,
    get_pipeline_cache_dir,
    load_yaml,
)
from src.data.build_splits import parse_yolo_txt
from src.models.yolo11_wtconv import get_model_complexity, load_yolo_model
from src.tracking.temporal_tracker import (
    TemporalPotholeTracker,
    compute_iou_matrix,
    evaluate_tracking_sequence,
)
from src.utils.reproducibility import get_torch_device

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Single-Class AP@50 / Precision / Recall / PR-Curve Engine
# ---------------------------------------------------------------------------

def yolo_norm_to_xyxy(
    boxes_norm: Sequence[Tuple[int, float, float, float, float]],
    width: int,
    height: int,
) -> np.ndarray:
    """Convert normalized YOLO boxes [(cls, xc, yc, w, h)] to pixel xyxy array (N, 4)."""
    if not boxes_norm:
        return np.empty((0, 4), dtype=np.float32)
    out = []
    for _, xc, yc, bw, bh in boxes_norm:
        x1 = (xc - 0.5 * bw) * width
        y1 = (yc - 0.5 * bh) * height
        x2 = (xc + 0.5 * bw) * width
        y2 = (yc + 0.5 * bh) * height
        out.append([x1, y1, x2, y2])
    return np.asarray(out, dtype=np.float32)


def compute_ap_at_iou(
    gt_by_image: Dict[str, np.ndarray],
    preds_by_image: Dict[str, np.ndarray],
    iou_thresh: float = 0.50,
    conf_thresh_prf: float = 0.25,
) -> Dict[str, object]:
    """Compute VOC/COCO-style 101-point interpolated AP, Precision, Recall, F1, and PR curve.

    Args:
        gt_by_image:    {image_id: array(M, 4) xyxy}
        preds_by_image: {image_id: array(N, 5) [x1, y1, x2, y2, conf]}
    """
    total_gt = sum(len(v) for v in gt_by_image.values())
    all_preds: List[Tuple[str, float, np.ndarray]] = []
    for img_id, arr in preds_by_image.items():
        if arr is None or len(arr) == 0:
            continue
        for row in arr:
            all_preds.append((img_id, float(row[4]), row[:4].astype(np.float32)))

    if total_gt == 0:
        return {
            "ap": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "num_gt": 0,
            "num_preds": len(all_preds),
            "pr_recall": [0.0, 1.0],
            "pr_precision": [0.0, 0.0],
        }

    if not all_preds:
        return {
            "ap": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "num_gt": int(total_gt),
            "num_preds": 0,
            "pr_recall": [0.0, 1.0],
            "pr_precision": [0.0, 0.0],
        }

    all_preds.sort(key=lambda x: x[1], reverse=True)
    matched_gt = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_image.items()}

    tp = np.zeros(len(all_preds), dtype=np.float32)
    fp = np.zeros(len(all_preds), dtype=np.float32)
    confs = np.zeros(len(all_preds), dtype=np.float32)

    for idx, (img_id, conf, pbox) in enumerate(all_preds):
        confs[idx] = conf
        gboxes = gt_by_image.get(img_id)
        if gboxes is None or len(gboxes) == 0:
            fp[idx] = 1.0
            continue

        ious = compute_iou_matrix(pbox[None, :], gboxes)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thresh and not matched_gt[img_id][best_j]:
            tp[idx] = 1.0
            matched_gt[img_id][best_j] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # 101-point COCO AP interpolation (append recall sentinel slightly above max recall
    # so np.interp at r=1.0 does not pick the trailing 0.0 when recall reaches 1.0)
    mrec = np.concatenate(([0.0], recalls, [min(float(recalls[-1]) + 1e-6, 1.0 + 1e-6)]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_grid = np.linspace(0.0, 1.0, 101)
    interp_prec = np.interp(recall_grid, mrec, mpre, right=0.0)
    ap = float(np.mean(interp_prec))

    # Precision / Recall / F1 at operating threshold conf_thresh_prf
    op_mask = confs >= conf_thresh_prf
    op_tp = float(tp[op_mask].sum())
    op_fp = float(fp[op_mask].sum())
    op_prec = op_tp / max(1.0, op_tp + op_fp)
    op_rec = op_tp / float(total_gt)
    op_f1 = (2.0 * op_prec * op_rec) / max(1e-9, op_prec + op_rec)

    return {
        "ap": round(ap, 4),
        "precision": round(op_prec, 4),
        "recall": round(op_rec, 4),
        "f1": round(op_f1, 4),
        "num_gt": int(total_gt),
        "num_preds": len(all_preds),
        "pr_recall": [round(float(x), 4) for x in recall_grid],
        "pr_precision": [round(float(x), 4) for x in interp_prec],
    }


def compute_map50_95(
    gt_by_image: Dict[str, np.ndarray],
    preds_by_image: Dict[str, np.ndarray],
    conf_thresh_prf: float = 0.25,
) -> Dict[str, object]:
    """Compute mAP@50, mAP@50:95 (10 IoU thresholds 0.50..0.95), Precision, Recall, F1 & PR curve.

    Uses per-image vectorized IoU matrix evaluation across all 10 IoU thresholds in a single pass
    (>300x faster than calling compute_ap_at_iou 10 times on large datasets while matching exact
    COCO 101-point interpolated AP).
    """
    iou_thrs = np.linspace(0.50, 0.95, 10, dtype=np.float32)
    total_gt = sum(len(v) for v in gt_by_image.values())
    if total_gt == 0:
        return {
            "map50": 0.0,
            "map50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "num_gt": 0,
            "pr_recall": [0.0, 1.0],
            "pr_precision": [0.0, 0.0],
        }

    all_confs: List[np.ndarray] = []
    all_tp: List[np.ndarray] = []

    for img_id, preds in preds_by_image.items():
        if preds is None or len(preds) == 0:
            continue
        order = np.argsort(-preds[:, 4], kind="mergesort")
        p_sorted = preds[order]
        n_p = len(p_sorted)
        tp_img = np.zeros((n_p, 10), dtype=np.bool_)

        gboxes = gt_by_image.get(img_id)
        if gboxes is not None and len(gboxes) > 0:
            iou_mat = compute_iou_matrix(p_sorted[:, :4].astype(np.float32), gboxes.astype(np.float32))
            best_j = np.argmax(iou_mat, axis=1)
            best_iou = iou_mat[np.arange(n_p), best_j]
            matched = np.zeros((10, len(gboxes)), dtype=np.bool_)
            for i in range(n_p):
                bi = float(best_iou[i])
                if bi < 0.50:
                    continue
                j = int(best_j[i])
                for t in range(10):
                    if bi >= float(iou_thrs[t]) and not matched[t, j]:
                        tp_img[i, t] = True
                        matched[t, j] = True

        all_confs.append(p_sorted[:, 4].astype(np.float32))
        all_tp.append(tp_img)

    if not all_confs:
        return {
            "map50": 0.0,
            "map50_95": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "num_gt": int(total_gt),
            "pr_recall": [0.0, 1.0],
            "pr_precision": [0.0, 0.0],
        }

    confs = np.concatenate(all_confs)
    tp_mat = np.concatenate(all_tp, axis=0)
    global_order = np.argsort(-confs, kind="mergesort")
    confs = confs[global_order]
    tp_mat = tp_mat[global_order]

    recall_grid = np.linspace(0.0, 1.0, 101)
    aps: List[float] = []
    pr_prec_50 = np.zeros(101, dtype=np.float32)
    op_prec = op_rec = op_f1 = 0.0

    for t in range(10):
        tp_t = tp_mat[:, t].astype(np.float32)
        fp_t = 1.0 - tp_t
        tp_cum = np.cumsum(tp_t)
        fp_cum = np.cumsum(fp_t)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

        mrec = np.concatenate(([0.0], recalls, [min(float(recalls[-1]) + 1e-6, 1.0 + 1e-6)]))
        mpre = np.concatenate(([1.0], precisions, [0.0]))
        mpre = np.maximum.accumulate(mpre[::-1])[::-1]

        interp_prec = np.interp(recall_grid, mrec, mpre, right=0.0)
        aps.append(float(np.mean(interp_prec)))

        if t == 0:
            pr_prec_50 = interp_prec
            op_mask = confs >= conf_thresh_prf
            op_tp = float(tp_t[op_mask].sum())
            op_fp = float(fp_t[op_mask].sum())
            op_prec = op_tp / max(1.0, op_tp + op_fp)
            op_rec = op_tp / float(total_gt)
            op_f1 = (2.0 * op_prec * op_rec) / max(1e-9, op_prec + op_rec)

    return {
        "map50": round(float(aps[0]), 4),
        "map50_95": round(float(np.mean(aps)), 4),
        "precision": round(float(op_prec), 4),
        "recall": round(float(op_rec), 4),
        "f1": round(float(op_f1), 4),
        "num_gt": int(total_gt),
        "pr_recall": [round(float(x), 4) for x in recall_grid],
        "pr_precision": [round(float(x), 4) for x in pr_prec_50],
    }


# ---------------------------------------------------------------------------
# Model Inference, Hard-Negative FPR, Latency & Tracker Benchmarking
# ---------------------------------------------------------------------------

def predict_on_image_list(
    yolo_model,
    image_paths: Sequence[Path],
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.60,
    preprocessor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Run YOLO inference on a list of image paths and return {path_str: array(N, 5) xyxy+conf}."""
    preds: Dict[str, np.ndarray] = {}
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            preds[str(p)] = np.empty((0, 5), dtype=np.float32)
            continue
        if preprocessor is not None:
            res = preprocessor(img)
            img = res[0] if isinstance(res, tuple) else res

        results = yolo_model.predict(source=img, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            preds[str(p)] = np.empty((0, 5), dtype=np.float32)
        else:
            xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
            confs = boxes.conf.cpu().numpy().astype(np.float32)[:, None]
            preds[str(p)] = np.hstack([xyxy, confs])
    return preds


def evaluate_manifest_stratified(
    yolo_model,
    manifest_csv: Path,
    group_col: str = "regime",
    imgsz: int = 640,
    conf_eval: float = 0.001,
    conf_infer: float = 0.25,
    iou_nms: float = 0.60,
    split_filter: Optional[str] = None,
) -> Dict[str, object]:
    """Evaluate overall and per-group (illumination regime or Bučko weather condition) metrics."""
    df = pd.read_csv(manifest_csv)
    if split_filter is not None and "split" in df.columns:
        df = df[df["split"] == split_filter].reset_index(drop=True)

    gt_all: Dict[str, np.ndarray] = {}
    img_paths: List[Path] = []

    for _, row in df.iterrows():
        img_p = Path(row["image_path"])
        lbl_p = Path(row["label_path"])
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = yolo_norm_to_xyxy(parse_yolo_txt(lbl_p, force_class_zero=True), w, h)
        gt_all[str(img_p)] = gt_boxes
        img_paths.append(img_p)

    preds_all = predict_on_image_list(
        yolo_model,
        img_paths,
        imgsz=imgsz,
        conf=conf_eval,
        iou=iou_nms,
    )

    overall = compute_map50_95(gt_all, preds_all, conf_thresh_prf=conf_infer)

    per_group: Dict[str, Dict] = {}
    if group_col in df.columns:
        for grp, sub_df in df.groupby(group_col):
            keys = [str(Path(p)) for p in sub_df["image_path"] if str(Path(p)) in gt_all]
            sub_gt = {k: gt_all[k] for k in keys}
            sub_pr = {k: preds_all[k] for k in keys}
            grp_metrics = compute_map50_95(sub_gt, sub_pr, conf_thresh_prf=conf_infer)
            per_group[str(grp)] = {
                "num_images": len(keys),
                "map50": grp_metrics["map50"],
                "map50_95": grp_metrics["map50_95"],
                "precision": grp_metrics["precision"],
                "recall": grp_metrics["recall"],
                "f1": grp_metrics["f1"],
            }

    return {"overall": overall, "per_group": per_group}


def evaluate_hard_negatives_fpr(
    yolo_model,
    hard_neg_dir: Path = HARD_NEGATIVES_DIR,
    preprocessor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    iou_nms: float = 0.60,
) -> Dict[str, float]:
    """Compute Hard-Negative False Positive Rate per frame on pothole-free nighttime roads."""
    img_dir = hard_neg_dir / "images"
    if not img_dir.exists():
        return {"num_frames": 0, "total_fp": 0, "fpr_per_frame": 0.0, "fp_frame_rate": 0.0}

    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file())
    if not img_paths:
        return {"num_frames": 0, "total_fp": 0, "fpr_per_frame": 0.0, "fp_frame_rate": 0.0}

    preds = predict_on_image_list(
        yolo_model,
        img_paths,
        imgsz=imgsz,
        conf=conf_thresh,
        iou=iou_nms,
        preprocessor=preprocessor,
    )
    total_fp = sum(len(arr) for arr in preds.values())
    frames_with_fp = sum(1 for arr in preds.values() if len(arr) > 0)
    n = len(img_paths)
    return {
        "num_frames": int(n),
        "total_fp": int(total_fp),
        "fpr_per_frame": round(total_fp / float(n), 4),
        "fp_frame_rate": round(frames_with_fp / float(n), 4),
    }


def benchmark_latency_fps(
    yolo_model,
    sample_images: Sequence[np.ndarray],
    preprocessor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    onnx_path: Optional[Path] = None,
    imgsz: int = 640,
    warmup: int = 5,
    repeats: int = 30,
) -> Dict[str, float]:
    """Measure average Preprocess ms, PyTorch FP16 Detector ms/FPS, and ONNX Runtime ms/FPS.

    Sample frames are resized to detector input resolution (max side = imgsz) before
    timing preprocessing, matching real-time embedded/dashcam deployment pipelines.
    """
    if not sample_images:
        bench_images = [np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)]
    else:
        bench_images = []
        for im in sample_images:
            h, w = im.shape[:2]
            if max(h, w) > imgsz:
                scale = imgsz / float(max(h, w))
                im = cv2.resize(im, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            bench_images.append(im)

    device = get_torch_device()
    use_half = device.type == "cuda"

    # 1. Preprocessing timing at detector resolution
    pre_ms = 0.0
    if preprocessor is not None:
        for i in range(warmup):
            _ = preprocessor(bench_images[i % len(bench_images)])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(repeats):
            _ = preprocessor(bench_images[i % len(bench_images)])
        if device.type == "cuda":
            torch.cuda.synchronize()
        pre_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    # 2. PyTorch detector timing
    for i in range(warmup):
        yolo_model.predict(source=bench_images[i % len(bench_images)], imgsz=imgsz, half=use_half, verbose=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(repeats):
        yolo_model.predict(source=bench_images[i % len(bench_images)], imgsz=imgsz, half=use_half, verbose=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    pt_det_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    pt_total_fps = 1000.0 / max(1e-6, pre_ms + pt_det_ms)

    # 3. ONNX Runtime timing (try CUDA EP first, cleanly fallback to CPU EP)
    onnx_det_ms = 0.0
    onnx_total_fps = 0.0
    if onnx_path is not None and Path(onnx_path).exists():
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            provider_attempts = []
            if device.type == "cuda" and "CUDAExecutionProvider" in avail:
                provider_attempts.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
            provider_attempts.append(["CPUExecutionProvider"])

            sess = None
            for provs in provider_attempts:
                try:
                    sess = ort.InferenceSession(str(onnx_path), providers=provs)
                    break
                except Exception as inner_exc:
                    logger.warning("ONNX Runtime provider %s failed: %s", provs, inner_exc)

            if sess is not None:
                in_name = sess.get_inputs()[0].name
                dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
                for _ in range(warmup):
                    sess.run(None, {in_name: dummy})
                t0 = time.perf_counter()
                for _ in range(repeats):
                    sess.run(None, {in_name: dummy})
                onnx_det_ms = (time.perf_counter() - t0) * 1000.0 / repeats
                onnx_total_fps = 1000.0 / max(1e-6, pre_ms + onnx_det_ms)
        except Exception as exc:
            logger.warning("ONNX Runtime benchmark skipped for %s: %s", onnx_path, exc)

    return {
        "preprocess_ms": round(pre_ms, 3),
        "detector_pt_ms": round(pt_det_ms, 3),
        "total_fps_pt": round(pt_total_fps, 2),
        "detector_onnx_ms": round(onnx_det_ms, 3),
        "total_fps_onnx": round(onnx_total_fps, 2),
    }


def benchmark_temporal_tracker_on_bucko(
    m3_model,
    fold_manifest_csv: Path,
    imgsz: int = 640,
    conf_single: float = 0.25,
) -> Dict[str, Dict[str, float]]:
    """Compare M3 (Single-Frame) vs M3 + ByteTrack K=5 Hysteresis on sequential Bučko val videos."""
    cfg = load_yaml(EXPERIMENTS_CONFIG_PATH).get("tracking", {})
    df = pd.read_csv(fold_manifest_csv)
    if "split" in df.columns:
        df = df[df["split"] == "val"].copy()
    if df.empty:
        return {"single_frame": {}, "temporal_tracker": {}}

    gt_frames_all = []
    single_frames_all = []
    tracked_frames_all = []

    next_gt_id = 1
    next_single_id = 1

    for _, vid_df in df.groupby("video_id"):
        vid_df = vid_df.sort_values("frame_order" if "frame_order" in vid_df.columns else "image_path")
        tracker = TemporalPotholeTracker(
            track_high_thresh=float(cfg.get("track_high_thresh", 0.45)),
            track_low_thresh=float(cfg.get("track_low_thresh", 0.10)),
            new_track_thresh=float(cfg.get("new_track_thresh", 0.50)),
            match_thresh=float(cfg.get("match_thresh", 0.80)),
            track_buffer=int(cfg.get("track_buffer", 30)),
            hysteresis_window=int(cfg.get("hysteresis_window", 5)),
            hysteresis_min_hits=int(cfg.get("hysteresis_min_hits", 3)),
        )
        # Assign persistent pseudo-GT track IDs across sequential frames by IoU linking
        prev_gt_objs: List[Tuple[int, np.ndarray]] = []

        for _, row in vid_df.iterrows():
            img = cv2.imread(str(row["image_path"]))
            if img is None:
                continue
            h, w = img.shape[:2]
            gt_xyxy = yolo_norm_to_xyxy(parse_yolo_txt(Path(row["label_path"]), True), w, h)

            cur_gt_objs: List[Tuple[int, Tuple[float, float, float, float]]] = []
            cur_gt_arr: List[Tuple[int, np.ndarray]] = []
            for gb in gt_xyxy:
                assigned = None
                if prev_gt_objs:
                    prev_boxes = np.stack([b for _, b in prev_gt_objs], axis=0)
                    ious = compute_iou_matrix(gb[None, :], prev_boxes)[0]
                    best_k = int(np.argmax(ious))
                    if ious[best_k] >= 0.30:
                        assigned = prev_gt_objs[best_k][0]
                if assigned is None:
                    assigned = next_gt_id
                    next_gt_id += 1
                cur_gt_objs.append((assigned, tuple(float(v) for v in gb)))
                cur_gt_arr.append((assigned, gb))
            prev_gt_objs = cur_gt_arr
            gt_frames_all.append(cur_gt_objs)

            # Run M3 detection with low threshold so ByteTrack can use Stage 2 low-conf pool
            results = m3_model.predict(source=img, imgsz=imgsz, conf=0.10, iou=0.60, verbose=False)
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                dets = np.empty((0, 5), dtype=np.float32)
            else:
                dets = np.hstack([
                    boxes.xyxy.cpu().numpy().astype(np.float32),
                    boxes.conf.cpu().numpy().astype(np.float32)[:, None],
                ])

            # Single-frame baseline at operating confidence threshold
            sf_objs = []
            for d in dets:
                if d[4] >= conf_single:
                    sf_objs.append((next_single_id, (float(d[0]), float(d[1]), float(d[2]), float(d[3]))))
                    next_single_id += 1
            single_frames_all.append(sf_objs)

            # Temporal tracker output (ByteTrack + K=5 >= 3/5 hysteresis)
            tracked = tracker.update(dets)
            tracked_frames_all.append([(t.track_id, t.bbox_xyxy) for t in tracked])

    return {
        "single_frame": evaluate_tracking_sequence(gt_frames_all, single_frames_all),
        "temporal_tracker": evaluate_tracking_sequence(gt_frames_all, tracked_frames_all),
    }


def evaluate_model_complete(
    model_key: str,
    weights_path: Path,
    pipeline: str,
    is_wtconv: bool = False,
    onnx_path: Optional[Path] = None,
    preprocessor: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    seed: int = 42,
    save_json: bool = True,
) -> Dict:
    """Run full evaluation for a model variant (overall, 4-regime, Hard-Neg FPR, complexity, FPS)."""
    out_json = REPORT_ARTIFACTS_DIR / f"eval_{model_key}_seed{seed}.json"
    cfg = load_yaml(EXPERIMENTS_CONFIG_PATH)["project"]
    imgsz = int(cfg["imgsz"])

    model = load_yolo_model(weights_path, is_wtconv=is_wtconv)
    data_dir = get_pipeline_cache_dir(pipeline)
    manifest_csv = data_dir / "test_manifest.csv"

    stratified = evaluate_manifest_stratified(
        yolo_model=model,
        manifest_csv=manifest_csv,
        group_col="regime",
        imgsz=imgsz,
        conf_eval=float(cfg["conf_eval"]),
        conf_infer=float(cfg["conf_infer"]),
        iou_nms=float(cfg["iou_nms"]),
    )
    hard_neg = evaluate_hard_negatives_fpr(
        yolo_model=model,
        hard_neg_dir=HARD_NEGATIVES_DIR,
        preprocessor=preprocessor,
        imgsz=imgsz,
        conf_thresh=float(cfg["conf_infer"]),
        iou_nms=float(cfg["iou_nms"]),
    )
    complexity = get_model_complexity(model, imgsz=imgsz)

    # Sample up to 16 test images for realistic latency/FPS timing
    sample_imgs = []
    if manifest_csv.exists():
        df = pd.read_csv(manifest_csv).head(16)
        for p in df["image_path"]:
            im = cv2.imread(str(p))
            if im is not None:
                sample_imgs.append(im)

    latency = benchmark_latency_fps(
        yolo_model=model,
        sample_images=sample_imgs,
        preprocessor=preprocessor,
        onnx_path=onnx_path,
        imgsz=imgsz,
    )

    report = {
        "model_key": model_key,
        "seed": seed,
        "pipeline": pipeline,
        "is_wtconv": is_wtconv,
        "weights_path": str(weights_path),
        "overall": stratified["overall"],
        "per_regime": stratified["per_group"],
        "hard_negatives": hard_neg,
        "complexity": complexity,
        "latency": latency,
    }

    if save_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info("Saved evaluation JSON -> %s", out_json)

    return report
