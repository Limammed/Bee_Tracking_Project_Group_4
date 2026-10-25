import os
from collections import defaultdict
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# ---------- SETTINGS ----------
VIDEO_PATH    = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\cropped_video\cropped_video.mp4"
OUT_DIR       = r"G:\ECAM LASALLE\Semester 8\Mines ALes\Mines Lessons\Vision\Project\Bee_Tracking_Project_Group_4\tracking\yolo\tracking_eval"
TRACKERS      = ["bytetrack", "botsort"]
IOU_MATCH     = 0.3
MISS_FRACTION = 0.25   # a frame is a "miss" if at least this share of labelled bees is missed
N_FAILURES    = 3      # frames to draw per tracker and type
# ------------------------------

GT_PATH  = os.path.join(OUT_DIR, "ground_truth_mot.txt")
SAVE_DIR = os.path.join(OUT_DIR, "failure_frames_labelled")
os.makedirs(SAVE_DIR, exist_ok=True)


def read_mot(path):
    """Returns {0-based frame: [(id, x1, y1, x2, y2), ...]}"""
    data = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            frame, tid = int(float(p[0])) - 1, int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
            data[frame].append((tid, x, y, x + w, y + h))
    return data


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


def match(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    iou = iou_matrix(gt_boxes, pred_boxes)
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= IOU_MATCH]


def analyse(gt, pred):
    last, switches, misses = {}, [], []
    for f in sorted(gt):
        g, p = gt[f], pred.get(f, [])
        gb = np.array([e[1:] for e in g], float).reshape(-1, 4)
        pb = np.array([e[1:] for e in p], float).reshape(-1, 4)
        gids = [e[0] for e in g]
        hids = [e[0] for e in p]
        pairs = match(gb, pb)
        matched_gt = {gi for gi, _ in pairs}
        n_missed = len(g) - len(pairs)
        if g and n_missed >= MISS_FRACTION * len(g):
            missed_ids = [gids[i] for i in range(len(g)) if i not in matched_gt]
            misses.append((f, n_missed, missed_ids))
        for gi, pi in pairs:
            gid, hid = gids[gi], hids[pi]
            if gid in last and last[gid] != hid:
                switches.append((f, gid, last[gid], hid))
            last[gid] = hid
    return switches, misses


def draw_frame(cap, f, gt_entries, pred_entries, missed_ids, switch_list, title, out_path):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = cap.read()
    if not ok:
        return
    switched = {s[0]: s for s in switch_list}

    for gid, x1, y1, x2, y2 in gt_entries:
        if gid in switched:
            color, thick, label = (255, 0, 255), 3, None   # magenta = switched bee
        elif gid in missed_ids:
            color, thick, label = (0, 255, 255), 3, f"MISSED {gid}"   # yellow = missed
        else:
            color, thick, label = (0, 255, 0), 1, None   # green = labelled, found
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        if label:
            cv2.putText(frame, label, (int(x1), int(y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if gid in switched:
            _, old, new = switched[gid]
            cv2.putText(frame, f"bee {gid}: ID {old} -> {new}", (int(x1), int(y2) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    for tid, x1, y1, x2, y2 in pred_entries:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(frame, str(tid), (int(x1), int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    cv2.putText(frame, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    cv2.imwrite(out_path, frame)


if __name__ == "__main__":
    gt = read_mot(GT_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    report = []

    for name in TRACKERS:
        pred = read_mot(os.path.join(OUT_DIR, f"{name}_mot.txt"))
        switches, misses = analyse(gt, pred)

        report.append(f"== {name} ==")
        report.append(f"ID switches: {len(switches)}   miss frames: {len(misses)}")
        for f, gid, old, new in switches:
            report.append(f"  switch at frame {f}: bee {gid} went from ID {old} to ID {new}")
        for f, n, ids in misses:
            report.append(f"  miss at frame {f}: {n} bees not found (bee numbers: {ids})")
        report.append("")

        # Pick frames to draw: switches spread across the clip, and the worst misses
        sw_by_frame = defaultdict(list)
        for f, gid, old, new in switches:
            sw_by_frame[f].append((gid, old, new))
        sw_frames = sorted(sw_by_frame)
        if sw_frames:
            idx = sorted(set(np.linspace(0, len(sw_frames) - 1,
                                         min(N_FAILURES, len(sw_frames))).astype(int)))
            for i in idx:
                f = sw_frames[i]
                draw_frame(cap, f, gt.get(f, []), pred.get(f, []), set(),
                           sw_by_frame[f], f"{name} SWITCH frame {f}",
                           os.path.join(SAVE_DIR, f"{name}_switch_{f}.jpg"))

        for f, n, ids in sorted(misses, key=lambda t: -t[1])[:N_FAILURES]:
            draw_frame(cap, f, gt.get(f, []), pred.get(f, []), set(ids), [],
                       f"{name} MISS frame {f}: {n} bees missed",
                       os.path.join(SAVE_DIR, f"{name}_miss_{f}.jpg"))

    cap.release()
    with open(os.path.join(SAVE_DIR, "failure_report.txt"), "w") as fh:
        fh.write("\n".join(report))
    print("\n".join(report))
    print(f"Images and report saved to: {SAVE_DIR}")