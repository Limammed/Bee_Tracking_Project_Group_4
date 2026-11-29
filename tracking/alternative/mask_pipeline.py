"""Pre-tracker bee mask: CLAHE -> LMSF (local mean suppression filter) + Otsu -> morphological refinement.

The mask is computed on the raw frame, in parallel to YOLO (YOLO keeps the raw frame it was trained on).
It is meant to correct YOLO's boxes before ByteTrack, not to replace YOLO's input.

    from mask_pipeline import MaskConfig, compute_mask
    out = compute_mask(frame_bgr, MaskConfig())
    out["mask"]    bool H x W, bee pixels
    out["blobs"]   (N, 4) xyxy box of each bee blob;  out["labels"] = component image (0 = background)

Steps (bees are DARKER than the comb in the IR video: about 77 vs 100 grey levels, measured on the labels):
    1. CLAHE       common/preprocessing.py, clip 2.0, grid 8 (same as the CLAHE dataset variant)
    2. LMSF        lmsf = max(local_mean(img, k x k) - img, 0): suppresses the slowly varying background
                   (bright frame, dark corners, flicker) and keeps what is darker than its neighbourhood
    3. Otsu        global threshold on the LMSF image, recomputed on every frame
    4. Morphology  opening (removes thin comb walls / noise), closing (fills the bee body), then
                   connected components smaller than min_area are dropped
"""
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "OC-SORT_tracker"))   # tracking_common (also adds the repo root)
import tracking_common  # noqa: E402,F401
from common.preprocessing import DEFAULT_PARAMS, clahe, to_gray  # noqa: E402

RESULTS_DIR = HERE / "results"


@dataclass(frozen=True)
class MaskConfig:
    use_clahe: bool = True
    lmsf_kernel: int = 101     # local-mean window (px); a bee is ~52 px in the video
    open_radius: int = 3       # px, elliptical kernel
    close_radius: int = 5      # px, elliptical kernel
    min_area: int = 300        # px; a labelled bee box is ~52 x 52 = 2,700 px

    def name(self) -> str:
        return (f"{'clahe' if self.use_clahe else 'raw'}_k{self.lmsf_kernel}_o{self.open_radius}"
                f"_c{self.close_radius}_a{self.min_area}")

    def as_dict(self) -> dict:
        return asdict(self)


def ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def compute_mask(img: np.ndarray, cfg: MaskConfig, keep_steps: bool = False) -> dict:
    gray = to_gray(img)
    base = clahe(gray, **DEFAULT_PARAMS["clahe"]) if cfg.use_clahe else gray
    local_mean = cv2.blur(base.astype(np.float32), (cfg.lmsf_kernel, cfg.lmsf_kernel),
                          borderType=cv2.BORDER_REFLECT)
    lmsf = np.clip(local_mean - base, 0, 255).astype(np.uint8)
    threshold, otsu = cv2.threshold(lmsf, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    refined = otsu
    if cfg.open_radius:
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, ellipse(cfg.open_radius))
    if cfg.close_radius:
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, ellipse(cfg.close_radius))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= cfg.min_area
    keep[0] = False                                   # component 0 = background
    ids = np.flatnonzero(keep)
    remap = np.zeros(n, np.int32)
    remap[ids] = np.arange(1, len(ids) + 1)
    labels = remap[labels]                            # kept blobs renumbered 1..N, the rest -> 0
    x, y, w, h, area = (stats[ids, i] for i in range(5))
    out = {"mask": labels > 0, "labels": labels, "threshold": float(threshold),
           "blobs": np.stack([x, y, x + w, y + h], 1).astype(float) if len(ids) else np.zeros((0, 4)),
           "blob_area": area}
    if keep_steps:
        out.update(gray=gray, base=base, lmsf=lmsf, otsu=otsu > 0)
    return out
