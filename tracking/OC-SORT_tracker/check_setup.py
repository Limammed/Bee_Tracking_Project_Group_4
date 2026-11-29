"""Step 3: check the local tracking setup before running any tracker.

    python tracking/OC-SORT_tracker/check_setup.py

1. Timing: YOLOv8n on 20 frames (imgsz 1920, conf 0.25, same settings as ByteTrack / BoT-SORT)
   -> seconds per frame and the estimated time for the whole clip.
2. Frame alignment: which video frame does label k (Roboflow file "...mp4-<k>...") belong to?
   Each labelled IMAGE is a frame of this video, so it is compared with video frames 3k-5 .. 3k+25.
   The video flickers in brightness (IR lighting: frame-to-frame changes of 5-8 grey levels), so a
   plain pixel difference matches the brightness phase, not the bees. Images are therefore
   high-pass filtered (illumination removed) and normalised, and compared by correlation.
   Result: label k = video frame 3k + 10 for all 305 labels (correlation ~0.995).
3. Detector check: share of labelled bees found by YOLO (IoU >= 0.5) at frame 3k and at the
   frame found in 2, on a few labels; overlays with labels (green) and YOLO boxes (red).

Outputs (common to all trackers): tracking/results/setup_check/
    timing.txt, alignment.csv (per label: best frame, correlation per offset),
    frame_mapping.json ({"frame_step": 3, "frame_offset": 10} -> read by the tracking scripts),
    alignment_k<k>_off<offset>.jpg
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from common.paths import CONTINUOUS_DIR, PROCESSED_DIR, WEIGHTS_DIR  # noqa: E402

VIDEO_PATH = PROCESSED_DIR / "Video" / "cropped_video.mp4"
LABELS_DIR = CONTINUOUS_DIR / "labels"
IMAGES_DIR = CONTINUOUS_DIR / "images"
MODEL_PATH = WEIGHTS_DIR / "best.pt"
OUT_DIR = REPO_ROOT / "tracking" / "results" / "setup_check"  # common to all trackers

IMGSZ, CONF = 1920, 0.25      # same as the ByteTrack / BoT-SORT runs
FRAME_STEP = 3                # one labelled image every 3 video frames
IOU_MATCH = 0.5
N_TIMING = 20
OFFSETS = range(-5, 26)       # video frames 3k + offset compared with label k
SMALL = (960, 600)            # half size: less memory, less JPEG noise
HIGHPASS_SIGMA = 8            # Gaussian blur subtracted to remove brightness / illumination
OVERLAY_LABELS = (0, 76, 152, 228, 304)  # start, quarters, end of the clip


def label_number(name: str) -> int | None:
    m = re.search(r"mp4-(\d+)", name)
    return int(m.group(1)) if m else None


def load_labels(width: int, height: int) -> dict[int, np.ndarray]:
    """{label number k: (N, 4) x1 y1 x2 y2 pixels}. Labels are normalised polygons (class x1 y1 ... x4 y4)."""
    labels = {}
    for path in LABELS_DIR.glob("*.txt"):
        k = label_number(path.name)
        if k is None:
            continue
        boxes = []
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) < 9:
                continue
            xs = [float(v) * width for v in p[1::2]]
            ys = [float(v) * height for v in p[2::2]]
            boxes.append([min(xs), min(ys), max(xs), max(ys)])
        labels[k] = np.array(boxes, float).reshape(-1, 4)
    return labels


def structure(img: np.ndarray) -> np.ndarray:
    """Brightness-invariant version of a frame: grayscale, half size, high-pass, zero mean / unit std.
    The mean of the product of two such images is their correlation (1 = same picture)."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), HIGHPASS_SIGMA)
    return (g - g.mean()) / (g.std() + 1e-6)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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


def match_rate(gt: np.ndarray, pred: np.ndarray) -> float:
    """Share of labelled bees matched one-to-one by a prediction at IoU >= IOU_MATCH."""
    if len(gt) == 0 or len(pred) == 0:
        return 0.0
    iou = iou_matrix(gt, pred)
    r, c = linear_sum_assignment(-iou)
    return float((iou[r, c] >= IOU_MATCH).sum() / len(gt))


def check_timing(model, cap: cv2.VideoCapture, n_frames: int) -> str:
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames = [cap.read()[1] for _ in range(N_TIMING + 2)]
    for img in frames[:2]:  # warm-up, not timed
        model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)
    times, counts = [], []
    for img in frames[2:]:
        t = time.perf_counter()
        r = model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        times.append(time.perf_counter() - t)
        counts.append(len(r.boxes))
    times = np.array(times)
    return (f"YOLOv8n, imgsz {IMGSZ}, conf {CONF}, CPU, {N_TIMING} frames\n"
            f"  {times.mean():.3f} s/frame (std {times.std():.3f}, min {times.min():.3f}, max {times.max():.3f})"
            f" -> {1 / times.mean():.2f} FPS\n"
            f"  bees detected per frame: mean {np.mean(counts):.1f} (min {min(counts)}, max {max(counts)})\n"
            f"  estimated detection time for the {n_frames} frames: {times.mean() * n_frames / 60:.1f} min\n")


def check_alignment(cap: cv2.VideoCapture, n_frames: int) -> list[dict]:
    """One pass over the video; each labelled image is correlated with video frames 3k + OFFSETS."""
    images = {label_number(p.name): p for p in IMAGES_DIR.iterdir() if label_number(p.name) is not None}
    wanted = {}  # video frame -> [(k, offset)]
    for k in images:
        for off in OFFSETS:
            f = k * FRAME_STEP + off
            if 0 <= f < n_frames:
                wanted.setdefault(f, []).append((k, off))
    label_imgs = {k: structure(cv2.imread(str(p))) for k, p in images.items()}
    corr = {k: {} for k in images}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for f in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            sys.exit(f"Video ended early at frame {f}")
        if f in wanted:
            s = structure(frame)
            for k, off in wanted[f]:
                corr[k][off] = float((s * label_imgs[k]).mean())
    rows = []
    for k in sorted(corr):
        c = corr[k]
        best = max(c, key=c.get)
        rows.append({"label_k": k, "best_offset": best, "best_frame": k * FRAME_STEP + best,
                     "corr_best": round(c[best], 4),
                     "corr_second": round(max(v for o, v in c.items() if o != best), 4),
                     "corr_at_3k": round(c.get(0, float("nan")), 4),
                     **{f"corr_{o:+d}": round(c[o], 4) if o in c else "" for o in OFFSETS}})
    return rows


def main() -> None:
    argparse.ArgumentParser(description=__doc__,  # --help prints the description; no options
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from ultralytics import YOLO

    for path in (VIDEO_PATH, LABELS_DIR, IMAGES_DIR, MODEL_PATH):
        if not path.exists():
            sys.exit(f"{path} not found")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    labels = load_labels(width, height)
    print(f"Video: {n_frames} frames, {fps:.2f} fps, {width}x{height} | labels: {len(labels)} (k = {min(labels)}..{max(labels)})")
    model = YOLO(str(MODEL_PATH))

    # 1. timing
    timing = check_timing(model, cap, n_frames)
    print("\n" + timing)
    (OUT_DIR / "timing.txt").write_text(timing)

    # 2. frame alignment
    rows = check_alignment(cap, n_frames)
    with (OUT_DIR / "alignment.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    offsets = np.array([r["best_offset"] for r in rows])
    values, counts = np.unique(offsets, return_counts=True)
    offset = int(values[counts.argmax()])
    spacing = np.diff([r["best_frame"] for r in rows])
    print(f"Frame alignment: {len(rows)} labelled images vs video frames 3k{min(OFFSETS):+d}..3k{max(OFFSETS):+d} (correlation)")
    print("  best offset: " + ", ".join(f"{v:+d} -> {c} labels" for v, c in zip(values, counts)))
    print(f"  median correlation: best frame {np.median([r['corr_best'] for r in rows]):.3f}, "
          f"second best {np.median([r['corr_second'] for r in rows]):.3f}, frame 3k {np.median([r['corr_at_3k'] for r in rows]):.3f}")
    print(f"  spacing between consecutive labels: " + ", ".join(
        f"{v} frames -> {c}" for v, c in zip(*np.unique(spacing, return_counts=True))))
    if counts.max() == len(rows):
        print(f"  => label k = video frame {FRAME_STEP}k{offset:+d} for every label")
    else:
        print(f"  WARNING: not one constant offset ({len(rows) - counts.max()} labels differ from {offset:+d})")
    last = max(labels) * FRAME_STEP + offset
    if last >= n_frames:
        print(f"  WARNING: the last label maps to frame {last}, past the end of the video ({n_frames} frames)")
    mapping = {"frame_step": FRAME_STEP, "frame_offset": offset,
               "rule": f"label k (Roboflow 'mp4-<k>') = 0-based video frame {FRAME_STEP}*k + {offset}",
               "video": str(VIDEO_PATH.relative_to(REPO_ROOT)),
               "labels_with_this_offset": int(counts.max()), "labels": len(rows)}
    (OUT_DIR / "frame_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")

    # 3. detector check: YOLO at frame 3k vs at the frame found in 2
    print(f"\nYOLO, share of labelled bees found (IoU >= {IOU_MATCH}): frame 3k vs frame 3k{offset:+d}")
    for k in OVERLAY_LABELS:
        rates = {}
        for off in sorted({0, offset}):
            f = k * FRAME_STEP + off
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            boxes = model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)[0].boxes.xyxy.cpu().numpy()
            rates[off] = match_rate(labels[k], boxes)
            for x1, y1, x2, y2 in labels[k].astype(int):
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for x1, y1, x2, y2 in boxes.astype(int):
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.putText(img, f"label {k} -> frame {f} (3k{off:+d}) | green = labels, red = YOLO | found {rates[off]:.0%}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imwrite(str(OUT_DIR / f"alignment_k{k:03d}_off{off:+d}.jpg"), img)
        print(f"  label {k:>3}: {len(labels[k])} labelled | "
              + " | ".join(f"3k{o:+d}: found {r:.1%}" for o, r in rates.items()))
    cap.release()
    print(f"\nSaved in {OUT_DIR}: timing.txt, alignment.csv, frame_mapping.json, alignment_k*.jpg")


if __name__ == "__main__":
    main()
