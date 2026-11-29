"""Which YOLO input size for the 1920x1200 video frames?

    python tracking/OC-SORT_tracker/check_imgsz.py

YOLOv8n was trained at imgsz 640 on tiles (312 px tiles upscaled x2, 640 px tiles as they are), so it
saw bees of ~45-155 px (median ~90-100). In the video frames the bees are ~54 px. At inference,
Ultralytics resizes the whole frame so its long side = imgsz, which scales the bees by imgsz / 1920:
    imgsz 640  -> x0.33 -> bees ~18 px  (much smaller than in training)
    imgsz 1920 -> x1.0  -> bees ~54 px  (small end of training)
    imgsz 3840 -> x2.0  -> bees ~108 px (training median)
This script measures precision / recall / F1 (IoU >= 0.5, conf 0.25) against the labels on N labelled
frames for several imgsz, plus the time per frame on this machine.

Uses the label -> frame mapping of check_setup.py (tracking/results/setup_check/frame_mapping.json).
Output: tracking/results/setup_check/imgsz_check.csv
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_setup import IOU_MATCH, MODEL_PATH, OUT_DIR, VIDEO_PATH, iou_matrix, load_labels  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

IMGSZ_VALUES = (640, 1280, 1920, 2560, 3200, 3840)
CONF = 0.25
N_FRAMES = 20


def counts(gt: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, list[float]]:
    """tp, fp, fn and the IoU of each match (one-to-one, IoU >= IOU_MATCH)."""
    if len(gt) == 0 or len(pred) == 0:
        return 0, len(pred), len(gt), []
    iou = iou_matrix(gt, pred)
    r, c = linear_sum_assignment(-iou)
    good = iou[r, c] >= IOU_MATCH
    tp = int(good.sum())
    return tp, len(pred) - tp, len(gt) - tp, iou[r, c][good].tolist()


def main() -> None:
    argparse.ArgumentParser(description=__doc__,  # --help prints the description; no options
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from ultralytics import YOLO

    mapping = json.loads((OUT_DIR / "frame_mapping.json").read_text())
    step, offset = mapping["frame_step"], mapping["frame_offset"]
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    labels = load_labels(width, height)
    ks = sorted(labels)[:: max(1, len(labels) // N_FRAMES)][:N_FRAMES]
    frames = {}
    for k in ks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, step * k + offset)
        frames[k] = cap.read()[1]
    cap.release()
    gt_size = np.median([np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).mean() for b in (labels[k] for k in ks)])
    print(f"{len(ks)} labelled frames (label k -> frame {step}k{offset:+d}), {sum(len(labels[k]) for k in ks)} bees, "
          f"median bee size {gt_size:.0f} px | conf {CONF}, IoU >= {IOU_MATCH}\n")

    model = YOLO(str(MODEL_PATH))
    rows = []
    print(f"{'imgsz':>6} {'bee px':>7} | {'P':>6} {'R':>6} {'F1':>6} {'mean IoU':>9} | {'s/frame':>8}")
    for imgsz in IMGSZ_VALUES:
        model.predict(frames[ks[0]], imgsz=imgsz, conf=CONF, verbose=False)  # warm-up
        tp = fp = fn = 0
        ious, times = [], []
        for k in ks:
            t = time.perf_counter()
            boxes = model.predict(frames[k], imgsz=imgsz, conf=CONF, verbose=False)[0].boxes.xyxy.cpu().numpy()
            times.append(time.perf_counter() - t)
            a, b, c, i = counts(labels[k], boxes)
            tp, fp, fn = tp + a, fp + b, fn + c
            ious += i
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        row = {"imgsz": imgsz, "bee_px_at_input": round(gt_size * imgsz / max(width, height)),
               "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
               "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
               "tp": tp, "fp": fp, "fn": fn, "s_per_frame": round(float(np.mean(times)), 3)}
        rows.append(row)
        print(f"{imgsz:>6} {row['bee_px_at_input']:>7} | {p:>6.3f} {r:>6.3f} {f1:>6.3f} {row['mean_iou']:>9.3f} | "
              f"{row['s_per_frame']:>8.3f}")

    with (OUT_DIR / "imgsz_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {OUT_DIR / 'imgsz_check.csv'}")


if __name__ == "__main__":
    main()
