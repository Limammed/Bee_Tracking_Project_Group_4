"""Evaluate the trackers against the labelled frames: HOTA, DetA, AssA, IDF1, MOTA, IDSW + speed.

    python tracking/OC-SORT_tracker/evaluate.py                    # every tracker that has tracks_mot.txt
    python tracking/OC-SORT_tracker/evaluate.py --trackers ocsort

Ground truth: the 305 labelled frames (label k = video frame 3k+10, see check_setup.py). The labels have
no identities, so pseudo-IDs are made by linking each labelled box to the most overlapping box of the
previous labelled frame (IoU >= 0.3) -> tracking/results/ground_truth/gt_mot.txt (MOTChallenge format).

The trackers run on all 930 frames; they are scored on the 305 labelled frames only (the frames where
the truth is known), as a 305-frame sequence. Metrics from TrackEval 1.3.0 (official implementation):
    HOTA, DetA, AssA   averaged over IoU thresholds 0.05..0.95 (HOTA = sqrt(DetA x AssA))
    MOTA, IDSW         CLEAR metrics at IoU 0.5
    IDF1               identity metrics at IoU 0.5
Limits: pseudo-IDs are approximate, and an ID switch that is undone between two labelled frames
(3 frames apart) is not seen.

Output (comparison of the trackers): tracking/results/summary.csv, tracking/results/summary.md
"""
import argparse
import csv
import json

import cv2
import numpy as np

from tracking_common import (DETECTIONS_PATH, GT_MOT_PATH, RESULTS_DIR, TRACKER_NAMES, TRACKERS, VIDEO_PATH,
                             iou_matrix, load_gt, load_mapping, pseudo_ids, read_mot, tracker_dir, write_mot)

METRIC_CFG = {"THRESHOLD": 0.5, "PRINT_CONFIG": False}


def trackeval_data(gt, gt_ids, tracks) -> dict:
    """TrackEval input for one sequence = the labelled frames, IDs renumbered 0..n-1."""
    frames = list(gt)
    gt_map = {g: i for i, g in enumerate(np.unique(np.concatenate([gt_ids[f] for f in frames])))}
    tr_all = np.concatenate([tracks[f][0] for f in frames if f in tracks] or [np.zeros(0, int)])
    tr_map = {t: i for i, t in enumerate(np.unique(tr_all))}
    data = {"num_timesteps": len(frames), "num_gt_ids": len(gt_map), "num_tracker_ids": len(tr_map),
            "gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for f in frames:
        t_ids, t_boxes = tracks.get(f, (np.zeros(0, int), np.zeros((0, 4))))
        data["gt_ids"].append(np.array([gt_map[g] for g in gt_ids[f]], int))
        data["tracker_ids"].append(np.array([tr_map[t] for t in t_ids], int))
        data["similarity_scores"].append(iou_matrix(gt[f], t_boxes))
    data["num_gt_dets"] = sum(len(x) for x in data["gt_ids"])
    data["num_tracker_dets"] = sum(len(x) for x in data["tracker_ids"])
    return data


def evaluate(data: dict) -> dict:
    import trackeval

    h = trackeval.metrics.HOTA().eval_sequence(data)
    c = trackeval.metrics.CLEAR(METRIC_CFG).eval_sequence(data)
    i = trackeval.metrics.Identity(METRIC_CFG).eval_sequence(data)
    return {"HOTA": h["HOTA"].mean(), "DetA": h["DetA"].mean(), "AssA": h["AssA"].mean(),
            "IDF1": i["IDF1"], "MOTA": c["MOTA"], "IDSW": int(c["IDSW"]),
            "DetRe": h["DetRe"].mean(), "DetPr": h["DetPr"].mean(), "LocA": h["LocA"].mean(),
            "IDP": i["IDP"], "IDR": i["IDR"], "Recall": c["CLR_Re"], "Precision": c["CLR_Pr"],
            "TP": int(c["CLR_TP"]), "FP": int(c["CLR_FP"]), "FN": int(c["CLR_FN"]), "Frag": int(c["Frag"]),
            "MT": int(c["MT"]), "ML": int(c["ML"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trackers", nargs="+", default=[t for t in TRACKERS if (tracker_dir(t) / "tracks_mot.txt").exists()])
    args = parser.parse_args()
    if not args.trackers:
        raise SystemExit("No tracks_mot.txt found: run run_trackers.py first")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    gt = load_gt(width, height)
    gt_ids = pseudo_ids(gt)
    write_mot(GT_MOT_PATH, [(f, int(i), *b, 1.0) for f in gt for i, b in zip(gt_ids[f], gt[f])])
    n_gt_ids = len(np.unique(np.concatenate(list(gt_ids.values()))))
    step, offset = load_mapping()
    print(f"Ground truth: {len(gt)} labelled frames (video frame {step}k{offset:+d}), "
          f"{sum(len(b) for b in gt.values())} bees, {n_gt_ids} pseudo-IDs -> {GT_MOT_PATH}")

    det_info = json.loads((DETECTIONS_PATH.parent / "detection_info.json").read_text())
    rows = []
    for name in args.trackers:
        run_info = json.loads((tracker_dir(name) / "run_info.json").read_text())
        m = evaluate(trackeval_data(gt, gt_ids, read_mot(tracker_dir(name) / "tracks_mot.txt")))
        det_s, trk_s = det_info["s_per_frame_mean"], run_info["tracker_s_per_frame"]
        rows.append({"tracker": TRACKER_NAMES[name], **{k: round(float(v), 4) if isinstance(v, float) else v for k, v in m.items()},
                     "unique_ids": run_info["unique_ids"], "gt_pseudo_ids": n_gt_ids,
                     "detector_fps": det_info["detector_fps"], "tracker_fps": run_info["tracker_fps"],
                     "pipeline_fps": round(1 / (det_s + trk_s), 2)})

    with (RESULTS_DIR / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    main_cols = ["HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW"]
    extra_cols = ["Recall", "Precision", "IDP", "IDR", "FP", "FN", "Frag", "unique_ids"]
    speed_cols = ["detector_fps", "tracker_fps", "pipeline_fps"]
    best = {c: (min if c == "IDSW" else max)(r[c] for r in rows) for c in main_cols}
    fmt = lambda c, v: (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"# Tracking results: {', '.join(r['tracker'] for r in rows)}", "",
             f"Detector: YOLOv8n (original images), imgsz {det_info['imgsz']}, conf {det_info['conf']}, "
             f"same cached detections for every tracker. Video: {det_info['frames']} frames, 30 fps, 1920x1200.",
             f"Ground truth: {len(gt)} labelled frames (video frame {step}k{offset:+d}), "
             f"{sum(len(b) for b in gt.values())} bees, {n_gt_ids} pseudo-IDs. Metrics: TrackEval 1.3.0.", "",
             "| Tracker | " + " | ".join(main_cols) + " |", "|---|" + "---|" * len(main_cols)]
    for r in rows:
        lines.append(f"| {r['tracker']} | " + " | ".join(
            (f"**{fmt(c, r[c])}**" if r[c] == best[c] and len(rows) > 1 else fmt(c, r[c])) for c in main_cols) + " |")
    lines += ["", "| Tracker | " + " | ".join(extra_cols) + " |", "|---|" + "---|" * len(extra_cols)]
    lines += [f"| {r['tracker']} | " + " | ".join(fmt(c, r[c]) for c in extra_cols) + " |" for r in rows]
    lines += ["", "| Tracker | Detector FPS | Tracker FPS | Detector + tracker FPS |", "|---|---|---|---|"]
    lines += [f"| {r['tracker']} | " + " | ".join(fmt(c, r[c]) for c in speed_cols) + " |" for r in rows]
    lines += ["", f"Speed on {det_info['device']} (CPU, {det_info['torch_threads']} threads). "
              "Detector FPS = YOLO pre-process + inference + NMS per frame; tracker FPS = tracker.update() only.",
              "", "Notes:",
              "- HOTA, DetA, AssA: mean over IoU thresholds 0.05-0.95. MOTA, IDSW, IDF1: IoU 0.5.",
              "- Scored on the 305 labelled frames only; an ID switch undone within 3 frames is not counted.",
              "- Pseudo-IDs come from linking labels between labelled frames (IoU >= 0.3): identities are approximate.",
              "- unique_ids = track IDs created over all 930 frames."]
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[5:]))


if __name__ == "__main__":
    main()
