import os, re, glob, time, sys
from collections import deque, defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import motmetrics as mm
from ultralytics import YOLO

# ---------- SETTINGS ----------
MODEL_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\results\original\yolov8n_bee\weights\best.pt"
VIDEO_PATH = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\cropped_video\cropped_video.mp4"
LABELS_DIR = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\detection\yolo_model\data\continuous_bee_dataset\labels"
OUT_DIR    = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\tracking_eval"
TRACKERS   = ["bytetrack.yaml", "botsort.yaml"]
FRAME_STEP = 3        # labelled image k is at cropped-video frame round(k * FRAME_STEP)
CONF       = 0.25
IMGSZ      = 1920
IOU_MATCH  = 0.5      # overlap needed to count a box as correct
LINK_IOU   = 0.3      # overlap needed to link labelled boxes into pseudo-IDs
TRAIL_LEN  = 30       # past positions drawn as a trail
N_FAILURES = 3        # failure frames saved per tracker and type
# ------------------------------


def iou_matrix(a, b):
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


def match(gt, pred):
    """Best one-to-one matching. Returns (gt_index, pred_index) pairs above IOU_MATCH."""
    if len(gt) == 0 or len(pred) == 0:
        return []
    iou = iou_matrix(gt, pred)
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= IOU_MATCH]


def load_labels(W, H):
    """Returns sorted list of (label number k, boxes in pixels). Labels are normalised polygons."""
    items = []
    for path in glob.glob(os.path.join(LABELS_DIR, "*.txt")):
        m = re.search(r"mp4-(\d+)", os.path.basename(path))
        if not m:
            continue
        boxes = []
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) < 9:
                    continue
                xs = [float(v) * W for v in p[1::2]]
                ys = [float(v) * H for v in p[2::2]]
                boxes.append([min(xs), min(ys), max(xs), max(ys)])
        items.append((int(m.group(1)), np.array(boxes, float).reshape(-1, 4)))
    items.sort(key=lambda t: t[0])
    return items


def make_pseudo_ids(items):
    """Give each labelled bee an ID by linking it to the best-overlapping box in the previous labelled image."""
    ids_per, next_id = {}, 0
    prev_boxes, prev_ids = None, None
    for k, boxes in items:
        ids = np.full(len(boxes), -1, int)
        if prev_boxes is not None and len(prev_boxes) and len(boxes):
            iou = iou_matrix(prev_boxes, boxes)
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                if iou[i, j] >= LINK_IOU:
                    ids[j] = prev_ids[i]
        for j in range(len(boxes)):
            if ids[j] < 0:
                ids[j] = next_id
                next_id += 1
        ids_per[k] = ids
        prev_boxes, prev_ids = boxes, ids
    return ids_per


def color_for(tid):
    return (int((tid * 37) % 255), int((tid * 91 + 80) % 255), int((tid * 153 + 160) % 255))


def progress(done, total, label, width=40):
    frac = done / total if total else 0
    filled = int(width * frac)
    sys.stdout.write(f"\r{label:<12} [{'#' * filled}{'-' * (width - filled)}] {frac*100:5.1f}%  {done}/{total} frames")
    sys.stdout.flush()


def run_tracker(tracker, gt_by_frame, W, H, FPS, N_FRAMES):
    name = tracker.split(".")[0]
    model = YOLO(MODEL_PATH)
    results = model.track(source=VIDEO_PATH, tracker=tracker, conf=CONF, imgsz=IMGSZ,
                          stream=True, persist=True, verbose=False)

    writer = cv2.VideoWriter(os.path.join(OUT_DIR, f"{name}_tracked.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    preds_by_frame, mot_rows, all_ids = {}, [], set()
    trails = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    n, t0 = 0, time.perf_counter()

    for i, r in enumerate(results):
        n += 1
        frame = r.orig_img.copy()
        if r.boxes is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            tids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(boxes)
        else:
            boxes, tids = np.zeros((0, 4)), []
        preds_by_frame[i] = (boxes, tids)

        # Green = labels (only on labelled frames), used to check alignment
        if i in gt_by_frame:
            for x1, y1, x2, y2 in gt_by_frame[i][0]:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)

        for (x1, y1, x2, y2), tid in zip(boxes, tids):
            if tid >= 0:
                all_ids.add(tid)
                trails[tid].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
                color = color_for(tid)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(frame, str(tid), (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                mot_rows.append(f"{i+1},{tid},{x1:.1f},{y1:.1f},"
                                f"{x2-x1:.1f},{y2-y1:.1f},1,-1,-1,-1")
            else:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

        for tid, pts in trails.items():
            if len(pts) > 1:
                cv2.polylines(frame, [np.array(pts, np.int32)], False, color_for(tid), 2)

        writer.write(frame)
        progress(i + 1, N_FRAMES, name)

    elapsed = time.perf_counter() - t0
    writer.release()
    sys.stdout.write("\n")
    with open(os.path.join(OUT_DIR, f"{name}_mot.txt"), "w") as f:
        f.write("\n".join(mot_rows))
    return preds_by_frame, n / elapsed, len(all_ids)


def evaluate(name, preds_by_frame, gt_by_frame):
    acc = mm.MOTAccumulator(auto_id=True)
    tp = fp = fn = 0
    last_match, switches, misses = {}, [], []

    for f in sorted(gt_by_frame):
        gb, gids = gt_by_frame[f]
        pb, ptids = preds_by_frame.get(f, (np.zeros((0, 4)), []))
        pb = np.asarray(pb, float).reshape(-1, 4)
        hids = [t if t >= 0 else 10**6 + j for j, t in enumerate(ptids)]

        iou = iou_matrix(gb, pb)
        dist = 1 - iou
        dist[iou < IOU_MATCH] = np.nan
        acc.update([int(g) for g in gids], hids, dist)

        pairs = match(gb, pb)
        tp_f = len(pairs)
        tp += tp_f
        fp += len(pb) - tp_f
        fn += len(gb) - tp_f
        if len(gb) and (len(gb) - tp_f) >= 0.25 * len(gb):
            misses.append((f, len(gb) - tp_f))

        for gi, pi in pairs:
            g, h = int(gids[gi]), hids[pi]
            if g in last_match and last_match[g] != h:
                switches.append((f, g, last_match[g], h))
            last_match[g] = h

    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["idf1", "mota", "num_switches", "num_misses",
                                 "num_false_positives", "num_objects"], name=name).loc[name]
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {"tracker": name, "IDF1": s["idf1"], "MOTA": s["mota"],
            "IDSW": int(s["num_switches"]), "misses": int(s["num_misses"]),
            "FP": int(s["num_false_positives"]), "GT": int(s["num_objects"]),
            "precision": precision, "recall": recall, "F1": f1,
            "switches": switches, "miss_frames": misses}


def save_failures(name, m, preds_by_frame, gt_by_frame):
    cap = cv2.VideoCapture(VIDEO_PATH)
    chosen = []
    sw_frames = sorted({s[0] for s in m["switches"]})
    if sw_frames:
        idx = sorted(set(np.linspace(0, len(sw_frames) - 1, min(N_FAILURES, len(sw_frames))).astype(int)))
        chosen += [("switch", sw_frames[i]) for i in idx]
    for f, _ in sorted(m["miss_frames"], key=lambda t: -t[1])[:N_FAILURES]:
        chosen.append(("miss", f))

    for kind, f in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        if f in gt_by_frame:
            for x1, y1, x2, y2 in gt_by_frame[f][0]:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
        pb, ptids = preds_by_frame.get(f, ([], []))
        for (x1, y1, x2, y2), tid in zip(pb, ptids):
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(frame, str(tid), (int(x1), int(y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(frame, f"{name} {kind} frame {f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(OUT_DIR, "failure_frames", f"{name}_{kind}_{f}.jpg"), frame)
    cap.release()


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT_DIR, "failure_frames"), exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS)
    N_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    items = load_labels(W, H)
    pseudo = make_pseudo_ids(items)
    gt_by_frame, gt_mot = {}, []
    for k, boxes in items:
        f = round(k * FRAME_STEP)
        if f >= N_FRAMES:
            print(f"Skipping label {k}: frame {f} is past the end of the video")
            continue
        gt_by_frame[f] = (boxes, pseudo[k])
        for (x1, y1, x2, y2), gid in zip(boxes, pseudo[k]):
            gt_mot.append(f"{f+1},{gid},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},1,-1,-1,-1")
    with open(os.path.join(OUT_DIR, "ground_truth_mot.txt"), "w") as f:
        f.write("\n".join(gt_mot))
    print(f"Video: {N_FRAMES} frames at {FPS} fps | labelled frames used: {len(gt_by_frame)}")

    results = []
    for t in TRACKERS:
        preds, fps, unique_ids = run_tracker(t, gt_by_frame, W, H, FPS, N_FRAMES)
        m = evaluate(t.split(".")[0], preds, gt_by_frame)
        m["FPS"], m["unique_IDs"] = fps, unique_ids
        results.append(m)
        save_failures(m["tracker"], m, preds, gt_by_frame)

    lines = [f"{'tracker':<12}{'IDF1':>7}{'MOTA':>7}{'IDSW':>6}{'prec':>7}{'recall':>8}{'F1':>7}"
             f"{'misses':>8}{'FP':>6}{'FPS':>7}{'uniqueIDs':>11}"]
    for r in results:
        lines.append(f"{r['tracker']:<12}{r['IDF1']:>7.3f}{r['MOTA']:>7.3f}{r['IDSW']:>6}"
                     f"{r['precision']:>7.3f}{r['recall']:>8.3f}{r['F1']:>7.3f}"
                     f"{r['misses']:>8}{r['FP']:>6}{r['FPS']:>7.2f}{r['unique_IDs']:>11}")
    lines += ["", f"Labelled bees evaluated: {results[0]['GT']} (pseudo-IDs from linking labels)",
              f"Output: {os.path.abspath(OUT_DIR)}"]
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
        f.write(summary)