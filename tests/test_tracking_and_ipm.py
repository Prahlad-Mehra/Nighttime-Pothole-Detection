"""Tests for Novelty 3: ByteTrack + K=5 (>=3/5) Confidence Hysteresis & 4-Point IPM Estimator."""

from __future__ import annotations

import numpy as np

from src.tracking.ipm_estimator import IPMAreaEstimator
from src.tracking.temporal_tracker import (
    TemporalPotholeTracker,
    evaluate_tracking_sequence,
)


def test_hysteresis_suppresses_flickers_and_confirms_persistent_pothole():
    tracker = TemporalPotholeTracker(
        track_high_thresh=0.45,
        track_low_thresh=0.10,
        new_track_thresh=0.50,
        hysteresis_window=5,
        hysteresis_min_hits=3,
    )

    # Frame 1: Persistent pothole (box A) + 1-frame manhole flicker (box F1)
    box_a = [100.0, 200.0, 180.0, 250.0, 0.80]
    box_f1 = [400.0, 300.0, 460.0, 340.0, 0.72]
    out1 = tracker.update(np.array([box_a, box_f1], dtype=np.float32))
    assert out1 == [], "Should not emit on frame 1 (needs >= 3/5 hits)"

    # Frame 2: Box A moves slightly downward (headlight sweep); flicker F1 disappears, F2 appears
    box_a2 = [102.0, 210.0, 184.0, 262.0, 0.78]
    box_f2 = [250.0, 180.0, 290.0, 210.0, 0.68]
    out2 = tracker.update(np.array([box_a2, box_f2], dtype=np.float32))
    assert out2 == [], "Should not emit on frame 2 (only 2/5 hits)"

    # Frame 3: Box A hits 3/5 -> MUST be confirmed! Both flickers suppressed.
    box_a3 = [104.0, 222.0, 188.0, 276.0, 0.82]
    out3 = tracker.update(np.array([box_a3], dtype=np.float32))
    assert len(out3) == 1
    tid = out3[0].track_id
    assert out3[0].hits_in_window == 3

    # Frame 4: ByteTrack Stage-2 low-confidence recovery (conf=0.22 between low=0.10 and high=0.45)
    box_a4 = [106.0, 234.0, 192.0, 290.0, 0.22]
    out4 = tracker.update(np.array([box_a4], dtype=np.float32))
    assert len(out4) == 1
    assert out4[0].track_id == tid, "ByteTrack Stage 2 must retain track ID through low-confidence dip"


def test_tracking_metrics_show_fp_reduction():
    # 10-frame sequence with 1 persistent GT pothole + 1 transient false positive on every odd frame
    gt_frames = []
    single_frames = []
    tracker = TemporalPotholeTracker()
    tracked_frames = []

    for f in range(10):
        y = 150.0 + f * 8.0
        gt_box = (120.0, y, 200.0, y + 40.0)
        gt_frames.append([(1, gt_box)])

        dets = [[120.0, y, 200.0, y + 40.0, 0.85]]
        sf = [(f * 10 + 1, gt_box)]
        if f % 2 == 1:
            # Transient single-frame manhole/glare flickers at distinct road locations
            fx = 320.0 + (f * 70.0) % 280.0
            fy = 120.0 + (f * 55.0) % 240.0
            flicker = (fx, fy, fx + 45.0, fy + 35.0)
            dets.append([*flicker, 0.65])
            sf.append((f * 10 + 2, flicker))

        single_frames.append(sf)
        trks = tracker.update(np.array(dets, dtype=np.float32))
        tracked_frames.append([(t.track_id, t.bbox_xyxy) for t in trks])

    sf_metrics = evaluate_tracking_sequence(gt_frames, single_frames)
    tr_metrics = evaluate_tracking_sequence(gt_frames, tracked_frames)

    assert sf_metrics["fp"] == 5
    assert tr_metrics["fp"] == 0
    assert tr_metrics["fp_per_1000_frames"] < sf_metrics["fp_per_1000_frames"]
    assert tr_metrics["idf1"] > sf_metrics["idf1"]


def test_ipm_homography_exact_corners_and_area_scaling():
    ipm = IPMAreaEstimator(
        src_norm_points=[[0.30, 0.60], [0.70, 0.60], [0.95, 0.95], [0.05, 0.95]],
        ground_width_m=4.0,
        ground_depth_m=10.0,
    )
    w, h = 1000, 1000
    corners_px = np.array([[300, 600], [700, 600], [950, 950], [50, 950]], dtype=np.float32)
    ground_m = ipm.pixel_to_ground(corners_px, w, h)
    expected = np.array([[0.0, 10.0], [4.0, 10.0], [4.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    assert np.allclose(ground_m, expected, atol=1e-3)

    # Larger pothole box near road bottom must yield larger physical width & area
    small_est = ipm.estimate_bbox((450, 880, 520, 920), w, h)
    large_est = ipm.estimate_bbox((300, 820, 650, 940), w, h)
    assert 1.0 <= small_est.width_cm < large_est.width_cm
    assert small_est.area_m2 < large_est.area_m2
    assert small_est.severity in {"Minor", "Moderate", "Severe"}
    assert large_est.severity in {"Moderate", "Severe"}
