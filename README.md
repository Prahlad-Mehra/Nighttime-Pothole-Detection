# Illumination-Adaptive Nighttime Pothole Detection (`M0`–`M3`)

Standalone, end-to-end research codebase for real-time nighttime pothole detection, designed for zero-manual-upload execution on **Google Colab (T4 GPU)** as well as local testing on CPU/low-VRAM laptops.

## Core System Design

### Controlled Baselines (`M0`–`M2`)
- **M0 (Raw RGB):** Two-stage `YOLO11n` on raw nighttime RGB frames.
- **M1 (Classical CLAHE):** Unconditional $3 \times 3$ Median Filter + LAB-space CLAHE (`clipLimit=2.0`).
- **M2 (Unconditional Zero-DCE++):** Self-contained 7-layer symmetric **DCE-Net** (~79k params) trained self-supervised with Spatial Consistency, Exposure Control ($E=0.6$), Color Constancy, and Illumination Smoothness TV losses.

### Proposed System (`M3`) — Three Novelties
1. **Novelty 1 — Rec. 601 Luminance & HSV Glare Adaptive Router (`<1.5 ms/frame`):** Dynamically dispatches each frame to **Branch A (Bypass)**, **Branch B (Specular Glare Suppression via HSV mask + Telea inpainting + mild CLAHE)**, or **Branch C (Zero-DCE++ Shadow Lift + bilateral denoising)**.
2. **Novelty 2 — `YOLO11n-WTConv`:** Differentiable 2D Haar Discrete Wavelet Transform (`DWT2D` / `IDWT2D`) convolution blocks injected before PANet neck fusion to separate low-frequency headlight gradients (`LL`) from high-frequency pavement crack edges (`LH, HL, HH`).
3. **Novelty 3 — Spatio-Temporal Headlight-Sweep Tracker & 4-Point IPM:** Couples **ByteTrack** with a $K=5$ frame ($\ge 3/5$ hits) confidence hysteresis filter to suppress single-frame flickers, plus **4-point Inverse Perspective Mapping (IPM)** to estimate physical pothole width (cm) and surface area ($\text{m}^2$).

## Quickstart on Google Colab (T4 GPU)

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab (with `ROBOFLOW_API_KEY` stored in Colab Secrets), or run:

```bash
pip install -r requirements.txt
python scripts/run_dataprep.py
python scripts/run_smoketest.py
python scripts/run_experiments.py --seeds 42 --resume
python src/app.py
```

## Fast Local CPU Verification (No GPU Required)

```bash
pytest
```
