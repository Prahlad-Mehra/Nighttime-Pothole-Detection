"""Novelty 3: ByteTrack + K=5 Headlight-Sweep Confidence Hysteresis Tracker.

Couples two-stage ByteTrack IoU association (high-confidence + low-confidence recovery)
with a K=5 frame sliding-window confidence hysteresis filter requiring consistent
detections in >= 3/5 frames as a pothole sweeps through the moving headlight beam.
This eliminates transient single-frame flickers from manhole covers, oil stains,
wet-asphalt glare, and moving shadows.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between boxes_a (N, 4) and boxes_b (M, 4) in xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 1e-6, inter / union, 0.0).astype(np.float32)


@dataclass
class TrackedPothole:
    """Output record for a confirmed tracked pothole in the current frame."""

    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    hits_in_window: int
    window_size: int
    age_frames: int


@dataclass
class _TrackState:
    """Internal state for an active or tentative ByteTrack trajectory."""

    track_id: int
    bbox: np.ndarray               # [x1, y1, x2, y2]
    velocity: np.ndarray           # [vx, vy, vw, vh] simple constant-velocity predictor
    confidence: float
    window_size: int
    min_hits: int
    hit_history: Deque[int] = field(default_factory=deque)
    conf_history: Deque[float] = field(default_factory=deque)
    age: int = 1
    time_since_update: int = 0
    is_confirmed: bool = False

    def __post_init__(self) -> None:
        self.hit_history = deque([1], maxlen=self.window_size)
        self.conf_history = deque([self.confidence], maxlen=self.window_size)
        self._refresh_confirmation()

    def predict(self) -> np.ndarray:
        """Predict next-frame bounding box using damped constant velocity."""
        cx = 0.5 * (self.bbox[0] + self.bbox[2]) + self.velocity[0]
        cy = 0.5 * (self.bbox[1] + self.bbox[3]) + self.velocity[1]
        w = max(2.0, (self.bbox[2] - self.bbox[0]) + self.velocity[2])
        h = max(2.0, (self.bbox[3] - self.bbox[1]) + self.velocity[3])
        self.bbox = np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, det_bbox: np.ndarray, det_conf: float, alpha: float = 0.65) -> None:
        """Update track position, velocity, and K-frame hysteresis window with a matched detection."""
        old_cx = 0.5 * (self.bbox[0] + self.bbox[2])
        old_cy = 0.5 * (self.bbox[1] + self.bbox[3])
        old_w = self.bbox[2] - self.bbox[0]
        old_h = self.bbox[3] - self.bbox[1]

        new_cx = 0.5 * (det_bbox[0] + det_bbox[2])
        new_cy = 0.5 * (det_bbox[1] + det_bbox[3])
        new_w = det_bbox[2] - det_bbox[0]
        new_h = det_bbox[3] - det_bbox[1]

        meas_vel = np.array([new_cx - old_cx, new_cy - old_cy, new_w - old_w, new_h - old_h], dtype=np.float32)
        self.velocity = (1.0 - alpha) * self.velocity + alpha * meas_vel
        self.bbox = det_bbox.astype(np.float32)
        self.confidence = float(det_conf)
        self.time_since_update = 0
        self.hit_history.append(1)
        self.conf_history.append(float(det_conf))
        self._refresh_confirmation()

    def mark_missed(self) -> None:
        """Record a missed detection in the K-frame hysteresis window."""
        self.velocity *= 0.5  # damp velocity when coasting
        self.hit_history.append(0)
        self.conf_history.append(0.0)
        self._refresh_confirmation()

    def _refresh_confirmation(self) -> None:
        hits = sum(self.hit_history)
        if not self.is_confirmed and hits >= self.min_hits:
            self.is_confirmed = True
        elif self.is_confirmed and len(self.hit_history) == self.window_size and hits == 0:
            self.is_confirmed = False


class TemporalPotholeTracker:
    """ByteTrack two-stage association + K=5 Headlight-Sweep confidence hysteresis filter."""

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        hysteresis_window: int = 5,
        hysteresis_min_hits: int = 3,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        # ByteTrack convention: match_thresh is max (1 - IoU) cost -> min_iou = 1 - match_thresh
        self.min_iou_stage1 = max(0.05, 1.0 - float(match_thresh))
        self.min_iou_stage2 = 0.15
        self.track_buffer = int(track_buffer)
        self.hysteresis_window = int(hysteresis_window)
        self.hysteresis_min_hits = int(hysteresis_min_hits)

        self._next_id = 1
        self._tracks: List[_TrackState] = []

    def reset(self) -> None:
        """Reset tracker state for a new video sequence."""
        self._next_id = 1
        self._tracks = []

    @staticmethod
    def _associate(
        tracks: List[_TrackState],
        det_boxes: np.ndarray,
        min_iou: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Solve linear assignment on (1 - IoU) cost matrix."""
        if not tracks or len(det_boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(det_boxes)))

        trk_boxes = np.stack([t.bbox for t in tracks], axis=0)
        iou_mat = compute_iou_matrix(trk_boxes, det_boxes)
        cost_mat = 1.0 - iou_mat
        row_ind, col_ind = linear_sum_assignment(cost_mat)

        matched: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= min_iou:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(det_boxes)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update(self, detections: np.ndarray) -> List[TrackedPothole]:
        """Update tracker with detections of shape (N, 5) -> [x1, y1, x2, y2, conf].

        Returns only temporally confirmed tracks passing the >=3/5 hysteresis filter.
        """
        if detections is None or len(detections) == 0:
            dets = np.empty((0, 5), dtype=np.float32)
        else:
            dets = np.asarray(detections, dtype=np.float32).reshape(-1, 5)

        # 1. Predict all existing tracks forward by 1 frame
        for trk in self._tracks:
            trk.predict()

        # Split detections into high-confidence and low-confidence ByteTrack pools
        high_mask = dets[:, 4] >= self.track_high_thresh
        low_mask = (dets[:, 4] >= self.track_low_thresh) & (~high_mask)
        high_dets = dets[high_mask]
        low_dets = dets[low_mask]

        # 2. Stage 1 association: all tracks vs. high-confidence detections
        matched1, unmatched_t1, unmatched_d1 = self._associate(
            self._tracks,
            high_dets[:, :4] if len(high_dets) else np.empty((0, 4), dtype=np.float32),
            min_iou=self.min_iou_stage1,
        )
        for ti, di in matched1:
            self._tracks[ti].update(high_dets[di, :4], float(high_dets[di, 4]))

        # 3. Stage 2 association (ByteTrack signature): remaining tracks vs. low-conf detections
        rem_tracks = [self._tracks[i] for i in unmatched_t1]
        matched2, unmatched_t2_local, _ = self._associate(
            rem_tracks,
            low_dets[:, :4] if len(low_dets) else np.empty((0, 4), dtype=np.float32),
            min_iou=self.min_iou_stage2,
        )
        for local_ti, di in matched2:
            rem_tracks[local_ti].update(low_dets[di, :4], float(low_dets[di, 4]))

        for local_ti in unmatched_t2_local:
            rem_tracks[local_ti].mark_missed()

        # 4. Initialize new tentative tracks from unmatched high-confidence detections
        for di in unmatched_d1:
            conf = float(high_dets[di, 4])
            if conf >= self.new_track_thresh:
                self._tracks.append(
                    _TrackState(
                        track_id=self._next_id,
                        bbox=high_dets[di, :4].copy(),
                        velocity=np.zeros(4, dtype=np.float32),
                        confidence=conf,
                        window_size=self.hysteresis_window,
                        min_hits=self.hysteresis_min_hits,
                    )
                )
                self._next_id += 1

        # 5. Prune stale tracks
        self._tracks = [
            t for t in self._tracks
            if t.time_since_update <= (self.track_buffer if t.is_confirmed else self.hysteresis_window)
        ]

        # 6. Emit only tracks confirmed by the K=5 (>=3/5) confidence hysteresis filter
        outputs: List[TrackedPothole] = []
        for t in self._tracks:
            if t.is_confirmed and t.time_since_update == 0:
                outputs.append(
                    TrackedPothole(
                        track_id=t.track_id,
                        bbox_xyxy=(
                            float(t.bbox[0]),
                            float(t.bbox[1]),
                            float(t.bbox[2]),
                            float(t.bbox[3]),
                        ),
                        confidence=round(t.confidence, 4),
                        hits_in_window=int(sum(t.hit_history)),
                        window_size=t.window_size,
                        age_frames=t.age,
                    )
                )
        return outputs


# ---------------------------------------------------------------------------
# Tracking Benchmark Evaluator (MOTA, IDF1, FP per 1,000 Frames)
# ---------------------------------------------------------------------------

def evaluate_tracking_sequence(
    gt_frames: Sequence[Sequence[Tuple[int, Tuple[float, float, float, float]]]],
    pred_frames: Sequence[Sequence[Tuple[int, Tuple[float, float, float, float]]]],
    iou_thresh: float = 0.50,
) -> Dict[str, float]:
    """Compute MOTA, IDF1, Precision, Recall, ID Switches, and FP per 1,000 frames.

    Args:
        gt_frames:   Per-frame list of (gt_id, (x1, y1, x2, y2))
        pred_frames: Per-frame list of (pred_id, (x1, y1, x2, y2))
    """
    assert len(gt_frames) == len(pred_frames), "gt_frames and pred_frames must have equal length"
    num_frames = max(1, len(gt_frames))

    total_gt = 0
    total_pred = 0
    tp = 0
    fp = 0
    fn = 0
    id_switches = 0
    last_gt_to_pred: Dict[int, int] = {}
    id_pair_matches: Dict[Tuple[int, int], int] = {}

    for gt_objs, pred_objs in zip(gt_frames, pred_frames):
        total_gt += len(gt_objs)
        total_pred += len(pred_objs)

        if not gt_objs:
            fp += len(pred_objs)
            continue
        if not pred_objs:
            fn += len(gt_objs)
            continue

        gt_boxes = np.array([b for _, b in gt_objs], dtype=np.float32)
        pr_boxes = np.array([b for _, b in pred_objs], dtype=np.float32)
        iou_mat = compute_iou_matrix(gt_boxes, pr_boxes)
        rows, cols = linear_sum_assignment(1.0 - iou_mat)

        matched_gt = set()
        matched_pr = set()
        for r, c in zip(rows, cols):
            if iou_mat[r, c] >= iou_thresh:
                matched_gt.add(int(r))
                matched_pr.add(int(c))
                tp += 1
                gid = gt_objs[r][0]
                pid = pred_objs[c][0]
                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    id_switches += 1
                last_gt_to_pred[gid] = pid
                id_pair_matches[(gid, pid)] = id_pair_matches.get((gid, pid), 0) + 1

        fn += len(gt_objs) - len(matched_gt)
        fp += len(pred_objs) - len(matched_pr)

    mota = 1.0 - (fn + fp + id_switches) / max(1, total_gt)

    # Optimal global ID matching for IDF1
    gt_ids = sorted({gid for gid, _ in id_pair_matches})
    pr_ids = sorted({pid for _, pid in id_pair_matches})
    if gt_ids and pr_ids:
        score_mat = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.float32)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pr_ids):
                score_mat[i, j] = id_pair_matches.get((gid, pid), 0)
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        idtp = float(sum(score_mat[r, c] for r, c in zip(r_ind, c_ind)))
    else:
        idtp = 0.0

    idf1 = (2.0 * idtp) / max(1.0, float(total_gt + total_pred))
    fp_per_1000 = 1000.0 * fp / num_frames

    return {
        "mota": round(float(mota), 4),
        "idf1": round(float(idf1), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "id_switches": int(id_switches),
        "fp_per_1000_frames": round(float(fp_per_1000), 2),
        "num_frames": int(len(gt_frames)),
    }
