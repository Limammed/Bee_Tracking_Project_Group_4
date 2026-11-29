# import os, re, glob
# import cv2
# import numpy as np
# from ultralytics import YOLO

# # ---------- SETTINGS ----------
# MODEL_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\results\original\yolov8n_bee\weights\best.pt"
# VIDEO_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\Videos\M01C02_final.mp4"
# LABELS_DIR = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\continuous_bee_dataset\labels"
# FRAME_STEP = 1            # N if labelled frames were taken every N video frames
# TRACKERS   = ["bytetrack.yaml", "botsort.yaml"]
# CONF       = 0.25
# IOU_MATCH  = 0.5
# OUT_DIR    = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\tracking_results"
# # ------------------------------

# os.makedirs(OUT_DIR, exist_ok=True)

# cap = cv2.VideoCapture(VIDEO_PATH)
# W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# FPS = cap.get(cv2.CAP_PROP_FPS)
# cap.release()


# def load_gt(labels_dir):
#     """Labels are YOLO polygons: class, then 4 corners (x1 y1 ... x4 y4), normalised."""
#     gt = {}
#     for path in glob.glob(os.path.join(labels_dir, "*.txt")):
#         m = re.search(r"mp4-(\d+)", os.path.basename(path))
#         if not m:
#             continue
#         frame = int(m.group(1)) * FRAME_STEP
#         boxes = []
#         with open(path) as f:
#             for line in f:
#                 p = line.split()
#                 if len(p) < 9:
#                     continue
#                 xs = [float(v) * W for v in p[1::2]]
#                 ys = [float(v) * H for v in p[2::2]]
#                 boxes.append([min(xs), min(ys), max(xs), max(ys)])
#         gt[frame] = np.array(boxes, dtype=float).reshape(-1, 4)
#     return gt


# def iou_matrix(a, b):
#     x1 = np.maximum(a[:, None, 0], b[None, :, 0])
#     y1 = np.maximum(a[:, None, 1], b[None, :, 1])
#     x2 = np.minimum(a[:, None, 2], b[None, :, 2])
#     y2 = np.minimum(a[:, None, 3], b[None, :, 3])
#     inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
#     area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
#     area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
#     return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


# def count_matches(pred, gt_boxes):
#     if len(pred) == 0 or len(gt_boxes) == 0:
#         return 0
#     iou = iou_matrix(pred, gt_boxes)
#     tp, used_p, used_g = 0, set(), set()
#     for k in np.argsort(-iou, axis=None):
#         i, j = (int(v) for v in np.unravel_index(k, iou.shape))
#         if iou[i, j] < IOU_MATCH:
#             break
#         if i in used_p or j in used_g:
#             continue
#         used_p.add(i); used_g.add(j); tp += 1
#     return tp


# def run_tracker(tracker, gt):
#     name = tracker.split(".")[0]
#     model = YOLO(MODEL_PATH)
#     results = model.track(source=VIDEO_PATH, tracker=tracker, conf=CONF,
#                           stream=True, persist=True, verbose=False)

#     writer = cv2.VideoWriter(os.path.join(OUT_DIR, f"{name}_comparison.mp4"),
#                              cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
#     tp = fp = fn = count_err = n_eval = 0
#     ids_seen, mot_rows = set(), []

#     for i, r in enumerate(results):          # i = 0-based video frame index
#         frame = r.orig_img.copy()
#         if r.boxes is not None and len(r.boxes):
#             preds = r.boxes.xyxy.cpu().numpy()
#             tids = (r.boxes.id.int().tolist() if r.boxes.id is not None
#                     else [None] * len(preds))
#         else:
#             preds, tids = np.zeros((0, 4)), []

#         for (x1, y1, x2, y2), tid in zip(preds, tids):
#             if tid is not None:
#                 ids_seen.add(tid)
#                 mot_rows.append(f"{i+1},{tid},{x1:.1f},{y1:.1f},"
#                                 f"{x2-x1:.1f},{y2-y1:.1f},1,-1,-1,-1")

#         g = gt.get(i)
#         if g is not None:
#             m = count_matches(preds, g)
#             tp += m; fp += len(preds) - m; fn += len(g) - m
#             count_err += abs(len(preds) - len(g)); n_eval += 1
#             for x1, y1, x2, y2 in g:
#                 cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

#         for (x1, y1, x2, y2), tid in zip(preds, tids):
#             cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
#             if tid is not None:
#                 cv2.putText(frame, str(tid), (int(x1), int(y1) - 4),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
#         writer.write(frame)

#     writer.release()
#     with open(os.path.join(OUT_DIR, f"{name}_mot.txt"), "w") as f:
#         f.write("\n".join(mot_rows))

#     precision = tp / (tp + fp) if tp + fp else 0
#     recall = tp / (tp + fn) if tp + fn else 0
#     f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     return {
#         "tracker": name, "frames_compared": n_eval,
#         "TP": tp, "FP": fp, "FN": fn,
#         "precision": precision, "recall": recall, "F1": f1,
#         "count_err": count_err / max(n_eval, 1),
#         "unique_ids": len(ids_seen),
#     }


# if __name__ == "__main__":
#     gt = load_gt(LABELS_DIR)
#     print(f"Loaded labels for {len(gt)} frames")
#     if not gt:
#         raise SystemExit("No labels found. Check LABELS_DIR and file naming.")
#     max_bees = max(len(v) for v in gt.values())

#     rows = [run_tracker(t, gt) for t in TRACKERS]

#     lines = [f"Max bees in a labelled frame: {max_bees}", ""]
#     lines.append(f"{'tracker':<12}{'F1':>7}{'prec':>7}{'recall':>8}{'TP':>7}{'FP':>7}{'FN':>7}{'|cnt err|':>11}{'unique IDs':>12}")
#     for r in rows:
#         lines.append(f"{r['tracker']:<12}{r['F1']:>7.3f}{r['precision']:>7.3f}{r['recall']:>8.3f}"
#                      f"{r['TP']:>7}{r['FP']:>7}{r['FN']:>7}{r['count_err']:>11.2f}{r['unique_ids']:>12}")
#     lines += ["", "Lower unique IDs (close to max bees per frame) = fewer ID switches.",
#               f"Videos and MOT files: {os.path.abspath(OUT_DIR)}"]
#     summary = "\n".join(lines)
#     print(summary)
#     with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
#         f.write(summary)









import os
import sys
import cv2
from ultralytics import YOLO

# ---------- SETTINGS ----------
MODEL_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\results\original\yolov8n_bee\weights\best.pt"
VIDEO_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\Videos\M01C02_final.mp4"
TRACKERS   = ["bytetrack.yaml", "botsort.yaml"]
CONF       = 0.25
IMGSZ      = 1920          # 1920 found the most bees in the test; use 1280 if too slow
OUT_DIR    = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\tracking_results_1"
# ------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

cap = cv2.VideoCapture(VIDEO_PATH)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS)
TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()


def progress_bar(done, total, tracker, width=40):
    frac = done / total if total else 0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r{tracker:<14} [{bar}] {frac*100:5.1f}%  {done}/{total} frames")
    sys.stdout.flush()


def run_tracker(tracker):
    name = tracker.split(".")[0]
    model = YOLO(MODEL_PATH)
    results = model.track(source=VIDEO_PATH, tracker=tracker, conf=CONF, imgsz=IMGSZ,
                          stream=True, persist=True, verbose=False)

    writer = cv2.VideoWriter(os.path.join(OUT_DIR, f"{name}_tracked.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    ids_seen, mot_rows = set(), []
    n_frames, n_dets = 0, 0

    for i, r in enumerate(results):          # i = 0-based frame index
        n_frames += 1
        frame = r.orig_img.copy()

        if r.boxes is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            tids = (r.boxes.id.int().tolist() if r.boxes.id is not None
                    else [None] * len(boxes))
        else:
            boxes, tids = [], []

        n_dets += len(boxes)
        for (x1, y1, x2, y2), tid in zip(boxes, tids):
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            if tid is not None:
                ids_seen.add(tid)
                cv2.putText(frame, str(tid), (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                mot_rows.append(f"{i+1},{tid},{x1:.1f},{y1:.1f},"
                                f"{x2-x1:.1f},{y2-y1:.1f},1,-1,-1,-1")
        writer.write(frame)

        progress_bar(n_frames, TOTAL, name)

    writer.release()
    sys.stdout.write("\n")
    with open(os.path.join(OUT_DIR, f"{name}_mot.txt"), "w") as f:
        f.write("\n".join(mot_rows))

    return {
        "tracker": name,
        "frames": n_frames,
        "avg_bees_per_frame": n_dets / max(n_frames, 1),
        "unique_ids": len(ids_seen),
    }


if __name__ == "__main__":
    rows = [run_tracker(t) for t in TRACKERS]

    lines = [f"imgsz={IMGSZ}  conf={CONF}", ""]
    lines.append(f"{'tracker':<12}{'frames':>8}{'avg bees/frame':>16}{'unique IDs':>12}")
    for r in rows:
        lines.append(f"{r['tracker']:<12}{r['frames']:>8}{r['avg_bees_per_frame']:>16.1f}{r['unique_ids']:>12}")
    lines += ["", f"Videos and MOT files: {os.path.abspath(OUT_DIR)}"]
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(summary)