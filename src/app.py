"""Standalone Gradio Live Demo for Illumination-Adaptive Nighttime Pothole Detection.

Features:
- Image & Video inference tabs
- M0 (Raw), M1 (CLAHE), M2 (Zero-DCE++), and M3 (Adaptive Router + YOLO11n-WTConv) selector
- Live Adaptive Router telemetry badge (Branch A/B/C, Rec. 601 Luminance, HSV Glare Ratio, Gate ms)
- Physical pothole width (cm), surface area (m^2), and hazard severity via 4-point IPM
- Optional ByteTrack + K=5 Headlight-Sweep hysteresis tracker on video streams
- Automatic share=True when running inside Google Colab
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
import pandas as pd

# Allow running directly via `python src/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import CHECKPOINTS_DIR, is_colab
from src.models.yolo11_wtconv import load_yolo_model
from src.preprocessing.adaptive_router import AdaptiveIlluminationRouter
from src.preprocessing.classical import ClassicalEnhancer
from src.preprocessing.zero_dce import ZeroDCEEnhancer
from src.tracking.ipm_estimator import IPMAreaEstimator
from src.tracking.temporal_tracker import TemporalPotholeTracker

logger = logging.getLogger(__name__)


class PotholeDemoEngine:
    """Lazy-loading inference engine powering the Gradio UI."""

    def __init__(self, checkpoints_dir: Path = CHECKPOINTS_DIR, seed: int = 42) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.seed = seed
        self._models: Dict[str, object] = {}
        self._m1 = ClassicalEnhancer()
        self._m2: Optional[ZeroDCEEnhancer] = None
        self._m3_router: Optional[AdaptiveIlluminationRouter] = None
        self._ipm = IPMAreaEstimator()

    def _get_zero_dce(self) -> ZeroDCEEnhancer:
        if self._m2 is None:
            ckpt = self.checkpoints_dir / "zero_dce.pt"
            self._m2 = ZeroDCEEnhancer(checkpoint_path=ckpt if ckpt.exists() else None)
        return self._m2

    def _get_router(self) -> AdaptiveIlluminationRouter:
        if self._m3_router is None:
            ckpt = self.checkpoints_dir / "zero_dce.pt"
            self._m3_router = AdaptiveIlluminationRouter.from_config(
                zero_dce_ckpt=ckpt if ckpt.exists() else None,
                zero_dce_enhancer=self._get_zero_dce(),
            )
        return self._m3_router

    def _find_checkpoint(self, model_key: str) -> Optional[Path]:
        candidates = [
            self.checkpoints_dir / f"{model_key}_seed{self.seed}_best.pt",
            self.checkpoints_dir / f"{model_key}_best.pt",
            self.checkpoints_dir / f"{model_key}.pt",
        ]
        for c in candidates:
            if c.exists():
                return c
        return None

    def _get_model(self, model_key: str):
        if model_key not in self._models:
            ckpt = self._find_checkpoint(model_key)
            if ckpt is None:
                return None
            self._models[model_key] = load_yolo_model(ckpt, is_wtconv=(model_key == "M3"))
        return self._models[model_key]

    def preprocess_frame(self, image_bgr: np.ndarray, model_key: str) -> Tuple[np.ndarray, str]:
        """Apply the aligned preprocessing pipeline and return (processed_bgr, telemetry_md)."""
        if model_key == "M0":
            return image_bgr.copy(), "**Pipeline:** M0 Raw RGB (No Preprocessing)"
        if model_key == "M1":
            return self._m1.enhance(image_bgr), "**Pipeline:** M1 Unconditional 3x3 Median + LAB CLAHE"
        if model_key == "M2":
            return self._get_zero_dce().enhance(image_bgr), "**Pipeline:** M2 Unconditional Zero-DCE++"

        out, dec = self._get_router().process(image_bgr)
        telemetry = (
            f"**Router Decision:** `{dec.branch_label}`  \n"
            f"**Rec. 601 Luminance (L):** `{dec.luminance:.1f} / 255` | "
            f"**HSV Glare Ratio:** `{dec.glare_ratio * 100:.2f}%`  \n"
            f"**Gate Latency:** `{dec.gate_ms:.2f} ms` | **Total Preprocess:** `{dec.total_ms:.2f} ms`"
        )
        return out, telemetry

    def run_image(
        self,
        image_rgb: Optional[np.ndarray],
        model_key: str = "M3",
        conf_thresh: float = 0.25,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str, pd.DataFrame]:
        """Run end-to-end image preprocessing, detection, and IPM physical area estimation."""
        empty_df = pd.DataFrame(columns=["ID", "Confidence", "Width (cm)", "Length (cm)", "Area (m^2)", "Severity"])
        if image_rgb is None:
            return None, None, "Upload a nighttime road image to begin.", empty_df

        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        proc_bgr, telemetry = self.preprocess_frame(bgr, model_key)
        annotated = proc_bgr.copy()
        h, w = annotated.shape[:2]

        model = self._get_model(model_key)
        rows: List[Dict] = []

        if model is None:
            telemetry += (
                f"\n\n> **Note:** Trained checkpoint for `{model_key}` not found in "
                f"`checkpoints/`. Showing preprocessing output only."
            )
        else:
            results = model.predict(source=proc_bgr, imgsz=640, conf=conf_thresh, iou=0.60, verbose=False)
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for idx, (box, conf) in enumerate(zip(xyxy_list, confs), start=1):
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    est = self._ipm.estimate_bbox(tuple(float(v) for v in box), image_width=w, image_height=h)
                    color = (0, 0, 255) if est.severity == "Severe" else (0, 165, 255) if est.severity == "Moderate" else (0, 220, 0)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"#{idx} {conf:.2f} | {est.area_m2:.2f}m2 ({est.severity})"
                    cv2.putText(annotated, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
                    rows.append(
                        {
                            "ID": idx,
                            "Confidence": round(float(conf), 3),
                            "Width (cm)": est.width_cm,
                            "Length (cm)": est.length_cm,
                            "Area (m^2)": est.area_m2,
                            "Severity": est.severity,
                        }
                    )

        df = pd.DataFrame(rows) if rows else empty_df
        return (
            cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            telemetry,
            df,
        )

    def run_video(
        self,
        video_path: Optional[str],
        model_key: str = "M3",
        conf_thresh: float = 0.25,
        use_tracker: bool = True,
        max_frames: int = 300,
    ) -> Tuple[Optional[str], str]:
        """Run frame-by-frame detection + optional ByteTrack K=5 hysteresis tracking on video."""
        if not video_path:
            return None, "Upload a dashcam video clip to begin."

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "Could not open uploaded video."

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        out_path = tmp_out.name
        tmp_out.close()

        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        model = self._get_model(model_key)
        tracker = TemporalPotholeTracker() if use_tracker else None

        frame_idx = 0
        total_confirmed = 0
        branch_counts: Dict[str, int] = {}

        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if model_key == "M3":
                proc, dec = self._get_router().process(frame)
                branch_counts[dec.branch] = branch_counts.get(dec.branch, 0) + 1
                badge = f"{dec.branch_label} | L={dec.luminance:.0f} | G={dec.glare_ratio*100:.1f}%"
            else:
                proc, _ = self.preprocess_frame(frame, model_key)
                badge = f"Pipeline: {model_key}"

            vis = proc.copy()
            cv2.putText(vis, badge, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

            if model is not None:
                pred_conf = 0.10 if use_tracker else conf_thresh
                res = model.predict(source=proc, imgsz=640, conf=pred_conf, iou=0.60, verbose=False)
                boxes = res[0].boxes
                if boxes is not None and len(boxes) > 0:
                    dets = np.hstack([
                        boxes.xyxy.cpu().numpy().astype(np.float32),
                        boxes.conf.cpu().numpy().astype(np.float32)[:, None],
                    ])
                else:
                    dets = np.empty((0, 5), dtype=np.float32)

                if tracker is not None:
                    tracks = tracker.update(dets)
                    total_confirmed += len(tracks)
                    for t in tracks:
                        x1, y1, x2, y2 = [int(round(v)) for v in t.bbox_xyxy]
                        est = self._ipm.estimate_bbox(t.bbox_xyxy, w, h)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        lbl = f"ID:{t.track_id} ({t.hits_in_window}/{t.window_size}) {est.area_m2:.2f}m2"
                        cv2.putText(vis, lbl, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
                else:
                    total_confirmed += len(dets)
                    for d in dets:
                        x1, y1, x2, y2 = [int(round(v)) for v in d[:4]]
                        est = self._ipm.estimate_bbox((float(d[0]), float(d[1]), float(d[2]), float(d[3])), w, h)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 255), 2)
                        cv2.putText(vis, f"{d[4]:.2f} | {est.area_m2:.2f}m2", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 2)

            writer.write(vis)
            frame_idx += 1

        cap.release()
        writer.release()

        summary = (
            f"Processed **{frame_idx}** frames with `{model_key}` "
            f"(Tracker: `{'ByteTrack + K=5 Hysteresis' if use_tracker else 'Single-Frame'}`).  \n"
            f"Total emitted pothole boxes: **{total_confirmed}**"
        )
        if branch_counts:
            summary += f"  \nAdaptive Router branches: `{branch_counts}`"
        return out_path, summary


def build_gradio_app(checkpoints_dir: Path = CHECKPOINTS_DIR) -> gr.Blocks:
    """Construct the standalone Gradio Blocks UI."""
    engine = PotholeDemoEngine(checkpoints_dir=checkpoints_dir)

    with gr.Blocks(title="Illumination-Adaptive Nighttime Pothole Detection") as demo:
        gr.Markdown(
            "# Illumination-Adaptive Nighttime Pothole Detection (`M0`–`M3`)\n"
            "Compare raw RGB (`M0`), classical CLAHE (`M1`), unconditional Zero-DCE++ (`M2`), "
            "and our proposed **Adaptive Illumination Router + YOLO11n-WTConv + ByteTrack K=5 Hysteresis + 4-Point IPM (`M3`)**."
        )

        with gr.Tab("Image Inspection"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(type="numpy", label="Upload Nighttime Road Image")
                    model_sel = gr.Radio(choices=["M0", "M1", "M2", "M3"], value="M3", label="Model Pipeline")
                    conf_slider = gr.Slider(0.10, 0.85, value=0.25, step=0.05, label="Confidence Threshold")
                    run_btn = gr.Button("Analyze Frame", variant="primary")
                with gr.Column(scale=2):
                    telemetry_md = gr.Markdown("Router telemetry will appear here.")
                    with gr.Row():
                        proc_out = gr.Image(type="numpy", label="Preprocessed Frame")
                        det_out = gr.Image(type="numpy", label="Detections + IPM Physical Area")
                    ipm_table = gr.Dataframe(label="Detected Potholes — 4-Point IPM Physical Estimates")

            run_btn.click(
                fn=engine.run_image,
                inputs=[img_in, model_sel, conf_slider],
                outputs=[proc_out, det_out, telemetry_md, ipm_table],
            )

        with gr.Tab("Dashcam Video + Headlight-Sweep Tracker"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload Night Dashcam Video")
                    vid_model = gr.Radio(choices=["M0", "M1", "M2", "M3"], value="M3", label="Model Pipeline")
                    vid_conf = gr.Slider(0.10, 0.85, value=0.25, step=0.05, label="Confidence Threshold")
                    vid_track = gr.Checkbox(value=True, label="Enable ByteTrack + K=5 (>=3/5) Hysteresis")
                    vid_btn = gr.Button("Process Video", variant="primary")
                with gr.Column(scale=2):
                    vid_out = gr.Video(label="Annotated Output Video")
                    vid_summary = gr.Markdown()

            vid_btn.click(
                fn=engine.run_video,
                inputs=[vid_in, vid_model, vid_conf, vid_track],
                outputs=[vid_out, vid_summary],
            )

    return demo


if __name__ == "__main__":
    app = build_gradio_app()
    app.launch(share=is_colab(), server_name="0.0.0.0")
