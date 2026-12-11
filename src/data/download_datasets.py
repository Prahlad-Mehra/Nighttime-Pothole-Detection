"""Automated multi-source dataset downloader (RDD2022, Bučko 2022, Pothole At Night).

Zero manual uploads required:
- RDD2022:          Zero-auth Figshare API (DOI 10.6084/m9.figshare.21431547)
- Bučko (2022):     Zero-auth Figshare API (DOI 10.6084/m9.figshare.21214400)
- Pothole At Night: Roboflow Universe CC BY 4.0 (requires ROBOFLOW_API_KEY env var)
"""

from __future__ import annotations

import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

from configs.paths import DATASET_CONFIG_PATH, RAW_DIR, ensure_dirs, load_yaml

logger = logging.getLogger(__name__)

FIGSHARE_API_TEMPLATE = "https://api.figshare.com/v2/articles/{article_id}"


def _stream_download(
    url: str,
    dest_path: Path,
    chunk_size: int = 1024 * 1024,
    max_retries: int = 3,
    timeout: int = 60,
) -> Path:
    """Download a file with streaming progress bar, resume check, and retries."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                total_size = int(resp.headers.get("content-length", 0))

                if dest_path.exists() and total_size > 0 and dest_path.stat().st_size == total_size:
                    logger.info("Archive already downloaded: %s", dest_path)
                    return dest_path

                tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
                with (
                    open(tmp_path, "wb") as f,
                    tqdm(
                        total=total_size if total_size > 0 else None,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"Downloading {dest_path.name}",
                    ) as pbar,
                ):
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

                tmp_path.replace(dest_path)
                return dest_path
        except Exception as exc:
            logger.warning("Download attempt %d/%d failed for %s: %s", attempt, max_retries, url, exc)
            if attempt == max_retries:
                raise
            time.sleep(2 ** attempt)
    return dest_path


def _extract_zip_recursive(zip_path: Path, extract_dir: Path, max_depth: int = 2) -> Path:
    """Extract a zip archive and any nested zip archives (common in RDD2022)."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".extracted_ok"
    if marker.exists():
        logger.info("Already extracted: %s", extract_dir)
        return extract_dir

    logger.info("Extracting %s -> %s", zip_path.name, extract_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    if max_depth > 1:
        nested_zips = list(extract_dir.rglob("*.zip"))
        for nz in nested_zips:
            sub_dir = nz.parent / nz.stem
            if not sub_dir.exists():
                try:
                    with zipfile.ZipFile(nz, "r") as zf:
                        zf.extractall(sub_dir)
                except zipfile.BadZipFile:
                    logger.warning("Skipping corrupt nested archive: %s", nz)

    marker.write_text("ok\n", encoding="utf-8")
    return extract_dir


def fetch_figshare_files(article_id: int) -> List[Dict]:
    """Query the public Figshare v2 API (no auth required) for article files."""
    url = FIGSHARE_API_TEMPLATE.format(article_id=article_id)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    files = data.get("files", [])
    if not files:
        raise RuntimeError(f"No files found for Figshare article {article_id}")
    return files


def download_rdd2022(raw_dir: Path = RAW_DIR, article_id: int = 21431547) -> Path:
    """Download and extract RDD2022 from Figshare."""
    out_dir = raw_dir / "rdd2022"
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        logger.info("RDD2022 already present at %s", out_dir)
        return out_dir

    files = fetch_figshare_files(article_id)
    # Prefer the main CRDDC2022 zip archive, otherwise select largest zip
    zip_files = [f for f in files if f["name"].lower().endswith(".zip")]
    if not zip_files:
        raise RuntimeError(f"No .zip files found in Figshare article {article_id}")

    target = next(
        (f for f in zip_files if "RDD2022" in f["name"] or "CRDDC2022" in f["name"]),
        max(zip_files, key=lambda x: x.get("size", 0)),
    )
    archive_path = raw_dir / target["name"]
    _stream_download(target["download_url"], archive_path)
    _extract_zip_recursive(archive_path, out_dir, max_depth=2)
    return out_dir


def download_bucko_2022(raw_dir: Path = RAW_DIR, article_id: int = 21214400) -> Path:
    """Download and extract Bučko et al. (2022) multi-weather dashcam dataset from Figshare."""
    out_dir = raw_dir / "bucko_2022"
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        logger.info("Bučko (2022) dataset already present at %s", out_dir)
        return out_dir

    files = fetch_figshare_files(article_id)
    zip_files = [f for f in files if f["name"].lower().endswith(".zip")]
    if not zip_files:
        raise RuntimeError(f"No .zip files found in Figshare article {article_id}")

    target = next(
        (f for f in zip_files if "pothole" in f["name"].lower()),
        max(zip_files, key=lambda x: x.get("size", 0)),
    )
    archive_path = raw_dir / target["name"]
    _stream_download(target["download_url"], archive_path)
    _extract_zip_recursive(archive_path, out_dir, max_depth=2)
    return out_dir


def download_pothole_at_night(
    raw_dir: Path = RAW_DIR,
    workspace: str = "laura-hjwf7",
    project_name: str = "pothole-at-night",
    version: int = 1,
    export_format: str = "yolov8",
    api_key: Optional[str] = None,
) -> Path:
    """Download Pothole At Night (Roboflow Universe CC BY 4.0) in YOLOv8 format."""
    out_dir = raw_dir / "pothole_at_night"
    marker = out_dir / ".downloaded_ok"
    if marker.exists():
        logger.info("Pothole At Night already present at %s", out_dir)
        return out_dir

    key = api_key or os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise EnvironmentError(
            "ROBOFLOW_API_KEY environment variable is not set.\n"
            "On Google Colab, add ROBOFLOW_API_KEY in the Secrets sidebar and run:\n"
            "  from google.colab import userdata\n"
            "  os.environ['ROBOFLOW_API_KEY'] = userdata.get('ROBOFLOW_API_KEY')"
        )

    from roboflow import Roboflow
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=key)
    project = rf.workspace(workspace).project(project_name)
    dataset = project.version(version).download(export_format, location=str(out_dir))
    actual_loc = Path(getattr(dataset, "location", out_dir)).resolve()

    if actual_loc != out_dir.resolve() and actual_loc.exists():
        logger.info("Moving Roboflow download from %s -> %s", actual_loc, out_dir)
        for item in actual_loc.iterdir():
            dst = out_dir / item.name
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            shutil.move(str(item), str(dst))

    img_count = sum(1 for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    logger.info("Downloaded Roboflow dataset to %s (%d images)", out_dir, img_count)
    if img_count > 0:
        marker.write_text("ok\n", encoding="utf-8")
    else:
        logger.warning("Roboflow download completed with 0 images in %s — check API key / project access.", out_dir)
    return out_dir


def download_all_datasets(
    raw_dir: Path = RAW_DIR,
    skip_rdd: bool = False,
    skip_bucko: bool = False,
    skip_roboflow: bool = False,
) -> Dict[str, Path]:
    """Download all three public datasets specified in configs/dataset.yaml."""
    ensure_dirs()
    cfg = load_yaml(DATASET_CONFIG_PATH)
    sources = cfg["sources"]
    paths: Dict[str, Path] = {}

    if not skip_rdd:
        rdd_cfg = sources["rdd2022"]
        paths["rdd2022"] = download_rdd2022(
            raw_dir=raw_dir,
            article_id=int(rdd_cfg["figshare_article_id"]),
        )
    if not skip_bucko:
        bucko_cfg = sources["bucko_2022"]
        paths["bucko_2022"] = download_bucko_2022(
            raw_dir=raw_dir,
            article_id=int(bucko_cfg["figshare_article_id"]),
        )
    if not skip_roboflow:
        rf_cfg = sources["pothole_at_night"]
        paths["pothole_at_night"] = download_pothole_at_night(
            raw_dir=raw_dir,
            workspace=rf_cfg["roboflow_workspace"],
            project_name=rf_cfg["roboflow_project"],
            version=int(rf_cfg["roboflow_version"]),
            export_format=rf_cfg["export_format"],
        )
    return paths
