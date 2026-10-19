"""All project paths in one place. Works locally and on Google Colab.

Import this module instead of hard-coding paths:

    from common.paths import SPLITS_DIR, TILED_DIR
"""
import os
import sys
from pathlib import Path

# `!python script.py` in Colab runs in a subprocess where google.colab is not
# imported, so the environment variable set by Colab is checked as well.
IN_COLAB = "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVE_ROOT = Path("/content/drive/MyDrive/BeeTrackingProject")

# Data
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"  # committed to git
PROCESSED_DIR = Path("/content/data") if IN_COLAB else DATA_DIR / "processed"

TILED_DIR = RAW_DIR / "bee_dataset_tiled"  # detection dataset (images/ + labels/)
CONTINUOUS_DIR = RAW_DIR / "continuous_bee_dataset"  # 305 consecutive frames for tracking
VIDEOS_DIR = RAW_DIR / "videos"

# Outputs (on Drive when running on Colab, so they survive disconnects)
RUNS_DIR = DRIVE_ROOT / "runs" if IN_COLAB else REPO_ROOT / "runs"
WEIGHTS_DIR = DRIVE_ROOT / "weights" if IN_COLAB else REPO_ROOT / "weights"

REPORT_FIGURES_DIR = REPO_ROOT / "report" / "figures"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
