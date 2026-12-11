"""Auto-generates all B.Tech report CSV/LaTeX tables and 300-DPI Matplotlib figures.

Outputs into report_artifacts/:
  Tables (.csv & .tex):
    - table1_dataset_summary
    - table2_main_comparison
    - table3_illumination_and_bucko
    - table4_ablation_study
  Figures (300-DPI .png):
    - fig1_router_breakdown.png
    - fig2_regime_comparison.png
    - fig3_qualitative_grid.png
    - fig4_gradcam_attention.png
    - fig5_pr_and_fps_pareto.png
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")  # Headless / Colab-safe backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configs.paths import (
    CACHE_M3_DIR,
    PROCESSED_DIR,
    REPORT_ARTIFACTS_DIR,
)

logger = logging.getLogger(__name__)

# Clean publication-ready styling
plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.28,
    }
)


def _save_table_csv_and_tex(
    df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> Dict[str, str]:
    """Write both .csv and booktabs-formatted .tex tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    tex_path = out_dir / f"{stem}.tex"
    df.to_csv(csv_path, index=False)

    # Render clean LaTeX table without requiring optional jinja2 dependency
    cols = list(df.columns)
    col_fmt = "l" + "c" * (len(cols) - 1)
    header = " & ".join(str(c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\"
    body_lines = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append(f"{val:.4f}" if abs(val) < 1.0 and val != 0 else f"{val:.2f}")
            else:
                cells.append(str(val).replace("_", "\\_").replace("%", "\\%"))
        body_lines.append(" & ".join(cells) + " \\\\")

    tex_content = "\n".join(
        [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            f"\\begin{{tabular}}{{{col_fmt}}}",
            "\\toprule",
            header,
            "\\midrule",
            *body_lines,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    tex_path.write_text(tex_content, encoding="utf-8")
    return {"csv": str(csv_path), "tex": str(tex_path)}


# ---------------------------------------------------------------------------
# Tables 1 – 4
# ---------------------------------------------------------------------------

def export_table1_dataset_summary(
    dataset_summary: Dict,
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Dict[str, str]:
    """Export Table 1: Dataset & Illumination Regime Breakdown."""
    rows = []

    if "day_rdd2022" in dataset_summary:
        d = dataset_summary["day_rdd2022"]
        rows.append(
            {
                "Dataset / Subset": "RDD2022 (Daytime D40 + 500 BG)",
                "Role": "Stage 1 Pretrain",
                "Train": d.get("train_images", 0),
                "Val": d.get("val_images", 0),
                "Test": 0,
                "Total": d.get("total_images", 0),
            }
        )

    if "night_unified" in dataset_summary:
        n = dataset_summary["night_unified"]
        rows.append(
            {
                "Dataset / Subset": "Night Unified (Pothole-At-Night + Bučko Low-Light)",
                "Role": "Stage 2 Main Split",
                "Train": n.get("train_images", 0),
                "Val": n.get("val_images", 0),
                "Test": n.get("test_images", 0),
                "Total": n.get("total_images", 0),
            }
        )
        for regime, cnt in n.get("test_regime_counts", {}).items():
            rows.append(
                {
                    "Dataset / Subset": f"  Test Regime: {regime}",
                    "Role": "Stratified Test",
                    "Train": 0,
                    "Val": 0,
                    "Test": cnt,
                    "Total": cnt,
                }
            )

    if "bucko_conditions" in dataset_summary:
        for cond, cnt in dataset_summary["bucko_conditions"].items():
            rows.append(
                {
                    "Dataset / Subset": f"Bučko (2022) — {cond}",
                    "Role": "Multi-Weather Video",
                    "Train": 0,
                    "Val": 0,
                    "Test": 0,
                    "Total": cnt,
                }
            )

    if "hard_negatives" in dataset_summary:
        hn = dataset_summary["hard_negatives"]
        rows.append(
            {
                "Dataset / Subset": "Curated Hard-Negative Night Frames",
                "Role": "FPR Benchmark",
                "Train": 0,
                "Val": 0,
                "Test": hn.get("hard_negative_images", 0),
                "Total": hn.get("hard_negative_images", 0),
            }
        )

    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Dataset / Subset", "Role", "Train", "Val", "Test", "Total"])
    return _save_table_csv_and_tex(
        df,
        out_dir=out_dir,
        stem="table1_dataset_summary",
        caption="Summary of multi-source datasets, splits, and Rec. 601 illumination regimes.",
        label="tab:dataset_summary",
    )


def export_table2_main_comparison(
    eval_reports: Dict[str, Dict],
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Dict[str, str]:
    """Export Table 2: M0 vs M1 vs M2 vs M3 Main Benchmark Comparison."""
    rows = []
    for key in ["M0", "M1", "M2", "M3"]:
        if key not in eval_reports:
            continue
        r = eval_reports[key]
        ov = r.get("overall", {})
        hn = r.get("hard_negatives", {})
        cx = r.get("complexity", {})
        lt = r.get("latency", {})
        rows.append(
            {
                "Model": key,
                "mAP@50": ov.get("map50", 0.0),
                "mAP@50:95": ov.get("map50_95", 0.0),
                "Precision": ov.get("precision", 0.0),
                "Recall": ov.get("recall", 0.0),
                "F1": ov.get("f1", 0.0),
                "Hard-Neg FPR": hn.get("fpr_per_frame", 0.0),
                "Params (M)": cx.get("params_m", 0.0),
                "GFLOPs": cx.get("gflops", 0.0),
                "Preprocess (ms)": lt.get("preprocess_ms", 0.0),
                "Detector (ms)": lt.get("detector_pt_ms", 0.0),
                "FPS (PyTorch)": lt.get("total_fps_pt", 0.0),
                "FPS (ONNX)": lt.get("total_fps_onnx", 0.0),
            }
        )

    df = pd.DataFrame(rows)
    return _save_table_csv_and_tex(
        df,
        out_dir=out_dir,
        stem="table2_main_comparison",
        caption="Main comparison of controlled baselines (M0--M2) vs. proposed Illumination-Adaptive YOLO11n-WTConv (M3).",
        label="tab:main_comparison",
    )


def export_table3_illumination_and_bucko(
    eval_reports: Dict[str, Dict],
    bucko_cv_results: Optional[Dict[str, Dict]] = None,
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Dict[str, str]:
    """Export Table 3: Illumination Regime Stratified mAP@50 + Bučko 2-Fold Evening/Night/Rain."""
    rows = []
    regimes = ["wet_glare", "unlit_rural", "urban_streetlight", "dusk_twilight"]
    for key in ["M0", "M1", "M2", "M3"]:
        if key not in eval_reports:
            continue
        pr = eval_reports[key].get("per_regime", {})
        row = {"Model": key}
        for reg in regimes:
            row[reg] = pr.get(reg, {}).get("map50", 0.0)
        if bucko_cv_results and key in bucko_cv_results:
            for cond in ("Evening", "Night", "Rain"):
                row[f"Bucko_{cond}"] = bucko_cv_results[key].get(cond, 0.0)
        rows.append(row)

    df = pd.DataFrame(rows)
    return _save_table_csv_and_tex(
        df,
        out_dir=out_dir,
        stem="table3_illumination_and_bucko",
        caption="Stratified mAP@50 across the four Rec. 601 illumination regimes and Bučko 2-fold video cross-validation.",
        label="tab:regime_bucko",
    )


def export_table4_ablation_study(
    ablation_rows: Sequence[Dict],
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Dict[str, str]:
    """Export Table 4: Stepwise Ablation Study (A0 -> A6)."""
    df = pd.DataFrame(ablation_rows)
    return _save_table_csv_and_tex(
        df,
        out_dir=out_dir,
        stem="table4_ablation_study",
        caption="Stepwise ablation study quantifying each architectural and pipeline contribution (A0--A6).",
        label="tab:ablation",
    )


# ---------------------------------------------------------------------------
# Figures 1 – 5 (300 DPI)
# ---------------------------------------------------------------------------

def plot_fig1_router_breakdown(
    router_telemetry_csv: Optional[Path] = None,
    test_manifest_csv: Optional[Path] = None,
    fallback_counts: Optional[Dict[str, Dict[str, int]]] = None,
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Path:
    """Fig 1: Adaptive Router branch dispatch distribution across illumination regimes."""
    out_path = out_dir / "fig1_router_breakdown.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = ["wet_glare", "unlit_rural", "urban_streetlight", "dusk_twilight"]
    branches = ["bypass", "glare_suppress", "deep_shadow_lift"]
    branch_labels = {
        "bypass": "Branch A: Bypass",
        "glare_suppress": "Branch B: Glare Suppress",
        "deep_shadow_lift": "Branch C: Zero-DCE++",
    }
    colors = {"bypass": "#2b8cbe", "glare_suppress": "#e66101", "deep_shadow_lift": "#5e3c99"}

    counts = {r: {b: 0 for b in branches} for r in regimes}

    if fallback_counts is not None:
        for r in regimes:
            for b in branches:
                counts[r][b] = int(fallback_counts.get(r, {}).get(b, 0))
    elif router_telemetry_csv and router_telemetry_csv.exists() and test_manifest_csv and test_manifest_csv.exists():
        tel = pd.read_csv(router_telemetry_csv)
        tel = tel[tel["split"] == "test"].copy()
        man = pd.read_csv(test_manifest_csv)
        man["filename"] = man["image_path"].apply(lambda p: Path(p).name)
        merged = tel.merge(man[["filename", "regime"]], on="filename", how="inner")
        for _, row in merged.iterrows():
            r = row["regime"]
            b = row["branch"]
            if r in counts and b in counts[r]:
                counts[r][b] += 1

    # Convert to percentage per regime
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(regimes))
    bottom = np.zeros(len(regimes))

    for b in branches:
        vals = []
        for r in regimes:
            total = max(1, sum(counts[r].values()))
            vals.append(100.0 * counts[r][b] / total)
        vals_arr = np.array(vals)
        ax.bar(x, vals_arr, bottom=bottom, label=branch_labels[b], color=colors[b], edgecolor="white")
        bottom += vals_arr

    ax.set_xticks(x)
    ax.set_xticklabels(["Wet Glare", "Unlit Rural", "Urban Streetlight", "Dusk / Twilight"])
    ax.set_ylabel("Frames Dispatched (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Novelty 1: Adaptive Illumination Router Dispatch Breakdown")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_regime_comparison(
    eval_reports: Dict[str, Dict],
    bucko_cv_results: Optional[Dict[str, Dict]] = None,
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Path:
    """Fig 2: Grouped bar chart of M0–M3 mAP@50 across 4 lighting regimes + Bučko Night/Rain."""
    out_path = out_dir / "fig2_regime_comparison.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [m for m in ["M0", "M1", "M2", "M3"] if m in eval_reports]
    categories = ["wet_glare", "unlit_rural", "urban_streetlight", "dusk_twilight"]
    labels = ["Wet Glare", "Unlit Rural", "Urban Street", "Dusk"]

    if bucko_cv_results:
        categories += ["Bucko_Night", "Bucko_Rain"]
        labels += ["Bučko Night", "Bučko Rain"]

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(categories))
    width = 0.78 / max(1, len(models))
    palette = {"M0": "#7f7f7f", "M1": "#1f77b4", "M2": "#ff7f0e", "M3": "#2ca02c"}

    for idx, m in enumerate(models):
        vals = []
        pr = eval_reports[m].get("per_regime", {})
        for cat in categories:
            if cat.startswith("Bucko_"):
                cond = cat.replace("Bucko_", "")
                vals.append(float((bucko_cv_results or {}).get(m, {}).get(cond, 0.0)))
            else:
                vals.append(float(pr.get(cat, {}).get("map50", 0.0)))
        offset = (idx - (len(models) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=m, color=palette.get(m, "#333333"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mAP@50")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Model Performance Across Illumination Regimes & Adverse Weather")
    ax.legend(ncol=len(models), frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_qualitative_grid(
    rows_bgr: Sequence[Tuple[str, Sequence[np.ndarray]]],
    col_titles: Sequence[str] = ("Input", "M0 (Raw)", "M1 (CLAHE)", "M2 (Zero-DCE++)", "M3 (Adaptive+WTConv)"),
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Path:
    """Fig 3: 4x5 qualitative comparison grid across lighting regimes."""
    out_path = out_dir / "fig3_qualitative_grid.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_rows = max(1, len(rows_bgr))
    n_cols = len(col_titles)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.4 * n_rows))
    axes = np.atleast_2d(axes)

    for r_idx, (row_label, imgs) in enumerate(rows_bgr):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx < len(imgs) and imgs[c_idx] is not None:
                ax.imshow(cv2.cvtColor(imgs[c_idx], cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_gradcam_attention(
    panels: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Path:
    """Fig 4: EigenCAM visual attention heatmaps comparing M0 vs M3.

    panels: list of (scene_title, input_bgr, m0_overlay_bgr, m3_overlay_bgr)
    """
    out_path = out_dir / "fig4_gradcam_attention.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_rows = max(1, len(panels))
    fig, axes = plt.subplots(n_rows, 3, figsize=(9.6, 3.0 * n_rows))
    axes = np.atleast_2d(axes)
    titles = ["Raw Input", "M0 (YOLO11n) EigenCAM", "M3 (YOLO11n-WTConv) EigenCAM"]

    for r_idx, (scene_title, raw_img, m0_cam, m3_cam) in enumerate(panels):
        for c_idx, img in enumerate((raw_img, m0_cam, m3_cam)):
            ax = axes[r_idx, c_idx]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(titles[c_idx], fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(scene_title, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_pr_and_fps_pareto(
    eval_reports: Dict[str, Dict],
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Path:
    """Fig 5: Dual panel — Precision-Recall curves (left) and Accuracy-vs-FPS Pareto plot (right)."""
    out_path = out_dir / "fig5_pr_and_fps_pareto.png"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [m for m in ["M0", "M1", "M2", "M3"] if m in eval_reports]
    palette = {"M0": "#7f7f7f", "M1": "#1f77b4", "M2": "#ff7f0e", "M3": "#2ca02c"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    # Left panel: Precision-Recall Curves
    for m in models:
        ov = eval_reports[m].get("overall", {})
        rec = ov.get("pr_recall", [0.0, 1.0])
        prec = ov.get("pr_precision", [0.0, 0.0])
        ap50 = ov.get("map50", 0.0)
        ax1.plot(rec, prec, label=f"{m} (mAP@50={ap50:.3f})", color=palette.get(m, "#333"), linewidth=2.0)

    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Precision-Recall Curves (Night Unified Test)")
    ax1.legend(loc="lower left", frameon=True)

    # Right panel: mAP@50 vs End-to-End FPS Pareto Plot
    for m in models:
        ov = eval_reports[m].get("overall", {})
        lt = eval_reports[m].get("latency", {})
        fps = float(lt.get("total_fps_onnx") or lt.get("total_fps_pt") or 0.0)
        map50 = float(ov.get("map50", 0.0))
        ax2.scatter([fps], [map50], s=110, color=palette.get(m, "#333"), zorder=4, edgecolors="black")
        ax2.annotate(f" {m}", (fps, map50), fontsize=10, fontweight="bold", va="center")

    ax2.axvline(30.0, color="#d62728", linestyle="--", linewidth=1.2, label="30 FPS Real-Time Target")
    ax2.set_xlabel("End-to-End Throughput (FPS)")
    ax2.set_ylabel("mAP@50")
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Accuracy vs. Real-Time Speed Pareto Frontier")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_all_report_artifacts(
    eval_reports: Dict[str, Dict],
    dataset_summary: Optional[Dict] = None,
    bucko_cv_results: Optional[Dict[str, Dict]] = None,
    ablation_rows: Optional[Sequence[Dict]] = None,
    qualitative_rows: Optional[Sequence[Tuple[str, Sequence[np.ndarray]]]] = None,
    gradcam_panels: Optional[Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = None,
    out_dir: Path = REPORT_ARTIFACTS_DIR,
) -> Dict[str, object]:
    """Export all tables and figures to report_artifacts/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, object] = {}

    if dataset_summary is None:
        summary_path = PROCESSED_DIR / "dataset_summary.json"
        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    exported["table1"] = export_table1_dataset_summary(dataset_summary, out_dir=out_dir)
    exported["table2"] = export_table2_main_comparison(eval_reports, out_dir=out_dir)
    exported["table3"] = export_table3_illumination_and_bucko(eval_reports, bucko_cv_results, out_dir=out_dir)

    if ablation_rows:
        exported["table4"] = export_table4_ablation_study(ablation_rows, out_dir=out_dir)

    exported["fig1"] = str(
        plot_fig1_router_breakdown(
            router_telemetry_csv=CACHE_M3_DIR / "router_telemetry.csv",
            test_manifest_csv=CACHE_M3_DIR / "test_manifest.csv",
            out_dir=out_dir,
        )
    )
    exported["fig2"] = str(plot_fig2_regime_comparison(eval_reports, bucko_cv_results, out_dir=out_dir))
    exported["fig5"] = str(plot_fig5_pr_and_fps_pareto(eval_reports, out_dir=out_dir))

    if qualitative_rows:
        exported["fig3"] = str(plot_fig3_qualitative_grid(qualitative_rows, out_dir=out_dir))
    if gradcam_panels:
        exported["fig4"] = str(plot_fig4_gradcam_attention(gradcam_panels, out_dir=out_dir))

    return exported
