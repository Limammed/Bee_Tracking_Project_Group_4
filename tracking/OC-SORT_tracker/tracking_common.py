"""Shared paths, settings and helpers of the tracking pipeline (tracking/OC-SORT_tracker/).

Pipeline (run from the repository root, with the .venv):
    python tracking/OC-SORT_tracker/check_setup.py     # once: timing + label -> frame mapping
    python tracking/OC-SORT_tracker/run_detection.py   # YOLOv8n once on every frame -> detection cache
    python tracking/OC-SORT_tracker/run_trackers.py    # OC-SORT, ByteTrack, BoT-SORT on the same detections
    python tracking/OC-SORT_tracker/evaluate.py        # HOTA, DetA, AssA, IDF1, MOTA, IDSW + FPS
    python tracking/OC-SORT_tracker/render_video.py    # videos: tracks + IDs + trails + labels
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
from common.paths import PROCESSED_DIR, WEIGHTS_DIR  # noqa: E402

# --- inputs
VIDEO_PATH = PROCESSED_DIR / "Video" / "cropped_video.mp4"        # 930 frames, 30 fps, 1920x1200
LABELS_DIR = PROCESSED_DIR / "continuous" / "labels"              # 305 frames, YOLO boxes, duplicates removed
FRAMES_CSV = PROCESSED_DIR / "continuous" / "frames.csv"          # label file <-> Roboflow number k
MODEL_PATH = WEIGHTS_DIR / "best.pt"                              # YOLOv8n, original images (selected detector)

# --- outputs
# Results of OC-SORT alone        -> tracking/OC-SORT_tracker/results/
# Common / comparison results     -> tracking/results/  (setup checks, detections shared by all trackers,
#                                    ground truth, comparison table, ByteTrack / BoT-SORT reruns)
OCSORT_RESULTS_DIR = HERE / "results"
RESULTS_DIR = REPO_ROOT / "tracking" / "results"
MAPPING_PATH = RESULTS_DIR / "setup_check" / "frame_mapping.json"  # written by check_setup.py
DETECTIONS_PATH = RESULTS_DIR / "detections" / "yolov8n_imgsz1920_conf025.npz"
GT_MOT_PATH = RESULTS_DIR / "ground_truth" / "gt_mot.txt"

# --- settings (same as the earlier ByteTrack / BoT-SORT runs)
IMGSZ = 1920          # full frame at its own size (bees ~54 px)
CONF = 0.25           # YOLO confidence threshold = trackers' track_high_thresh / new_track_thresh
IOU_MATCH = 0.5       # IoU for a tracked box to count as a correct detection (evaluation)
LINK_IOU = 0.3        # IoU to link labelled boxes of consecutive labelled frames into pseudo-IDs
TRACKERS = {          # name -> tracker config (Ultralytics). bytetrack / botsort: Ultralytics defaults
    "ocsort": str(HERE / "ocsort.yaml"),
    "bytetrack": "bytetrack.yaml",
    "botsort": "botsort.yaml",
}
TRACKER_NAMES = {"ocsort": "OC-SORT", "bytetrack": "ByteTrack", "botsort": "BoT-SORT"}


def tracker_dir(name: str) -> Path:
    """OC-SORT -> tracking/OC-SORT_tracker/results/; the baselines rerun for the comparison -> tracking/results/<name>/."""
    return OCSORT_RESULTS_DIR if name == "ocsort" else RESULTS_DIR / name


def load_mapping() -> tuple[int, int]:
    """(frame_step, frame_offset): label k is on 0-based video frame step * k + offset."""
    if not MAPPING_PATH.exists():
        sys.exit(f"{MAPPING_PATH} not found: run tracking/OC-SORT_tracker/check_setup.py first")
    m = json.loads(MAPPING_PATH.read_text())
    return m["frame_step"], m["frame_offset"]


def load_gt(width: int, height: int) -> dict[int, np.ndarray]:
    """{0-based video frame: (N, 4) x1 y1 x2 y2 pixels} for the 305 labelled frames."""
    step, offset = load_mapping()
    gt = {}
    with FRAMES_CSV.open() as f:
        for row in csv.DictReader(f):
            k = int(row["video_frame"])  # Roboflow number in the source file name ("...mp4-<k>...")
            lines = [l.split() for l in (LABELS_DIR / f"{int(row['frame']):06d}.txt").read_text().splitlines() if l.strip()]
            v = np.array([l[1:5] for l in lines], float).reshape(-1, 4)
            xc, yc, w, h = v.T
            gt[step * k + offset] = np.stack([(xc - w / 2) * width, (yc - h / 2) * height,
                                              (xc + w / 2) * width, (yc + h / 2) * height], axis=1)
    return dict(sorted(gt.items()))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, 4) x (M, 4) boxes x1 y1 x2 y2 -> (N, M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def pseudo_ids(gt: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """The labels have no identities: each labelled box gets the ID of the box it overlaps most
    (IoU >= LINK_IOU, one-to-one) in the previous labelled frame, else a new ID. IDs start at 1.
    Same method as Botsort_Bytetrack_trackers/track_crop.py (approximate identities)."""
    ids, next_id, prev = {}, 1, None
    for f, boxes in gt.items():
        cur = np.zeros(len(boxes), int)
        if prev is not None and len(prev[0]) and len(boxes):
            iou = iou_matrix(prev[0], boxes)
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                if iou[i, j] >= LINK_IOU:
                    cur[j] = prev[1][i]
        for j in np.where(cur == 0)[0]:
            cur[j], next_id = next_id, next_id + 1
        ids[f] = cur
        prev = (boxes, cur)
    return ids


def read_mot(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """MOT file (frame 1-based, id, x, y, w, h, ...) -> {0-based frame: (ids, (N, 4) x1 y1 x2 y2)}."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2) if path.stat().st_size else np.zeros((0, 10))
    out = {}
    for f in np.unique(rows[:, 0]).astype(int):
        r = rows[rows[:, 0] == f]
        out[f - 1] = (r[:, 1].astype(int), np.column_stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]]))
    return out


def write_mot(path: Path, rows: list[tuple]) -> None:
    """rows: (0-based frame, id, x1, y1, x2, y2, score) -> MOTChallenge text: frame,id,x,y,w,h,conf,-1,-1,-1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for fr, tid, x1, y1, x2, y2, s in rows:
            f.write(f"{fr + 1},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{s:.4f},-1,-1,-1\n")
