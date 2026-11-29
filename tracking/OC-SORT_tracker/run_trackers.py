"""Run the trackers on the cached YOLOv8n detections (run_detection.py) of the tracking clip.

    python tracking/OC-SORT_tracker/run_trackers.py                       # ocsort, bytetrack, botsort
    python tracking/OC-SORT_tracker/run_trackers.py --trackers ocsort

All three are the Ultralytics 8.4.182 implementations, called exactly as model.track() calls them
(tracker.update(boxes, frame)), but fed with the SAME cached detections:
    OC-SORT    tracking/OC-SORT_tracker/ocsort.yaml (Ultralytics defaults)
    ByteTrack  Ultralytics bytetrack.yaml (unchanged, as in Botsort_Bytetrack_trackers/)
    BoT-SORT   Ultralytics botsort.yaml   (unchanged; camera-motion compensation uses the frame)
Only tracker.update() is timed -> tracker FPS, separate from the detector FPS.

Output per tracker, in tracking/OC-SORT_tracker/results/ (OC-SORT) or tracking/results/<tracker>/ (baselines):
    tracks_mot.txt   frame,id,x,y,w,h,conf,-1,-1,-1 (frame 1-based)
    run_info.json    settings, tracker FPS, number of IDs
"""
import argparse
import json
import time

import cv2
import numpy as np

from tracking_common import DETECTIONS_PATH, TRACKERS, VIDEO_PATH, tracker_dir, write_mot


def build_tracker(config: str):
    """Same construction as ultralytics.trackers.track.on_predict_start."""
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(config)))
    cfg.device = "cpu"
    if getattr(cfg, "with_reid", False):
        raise SystemExit(f"{config}: with_reid is on; this comparison uses motion / IoU trackers only")
    return TRACKER_MAP[cfg.tracker_type](args=cfg), dict(cfg)


def run(name: str, det: dict) -> dict:
    from ultralytics.engine.results import Boxes

    tracker, cfg = build_tracker(TRACKERS[name])
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    starts = np.searchsorted(det["frame"], np.arange(n_frames + 1))  # detections are sorted by frame

    rows, times, ids = [], [], set()
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"Could not read frame {f}")
        a, b = starts[f], starts[f + 1]
        data = np.column_stack([det["boxes"][a:b], det["scores"][a:b], det["classes"][a:b]]).astype(np.float32)
        boxes = Boxes(data.reshape(-1, 6), shape)  # same object model.track() passes (numpy-backed Boxes)
        t = time.perf_counter()
        tracks = tracker.update(boxes, img)  # (M, 8): x1 y1 x2 y2 id score cls det_index
        times.append(time.perf_counter() - t)
        for x1, y1, x2, y2, tid, score, *_ in tracks:
            rows.append((f, int(tid), x1, y1, x2, y2, score))
            ids.add(int(tid))
    cap.release()

    out = tracker_dir(name)
    write_mot(out / "tracks_mot.txt", rows)
    times = np.array(times)
    per_frame = np.bincount([r[0] for r in rows], minlength=n_frames)
    info = {"tracker": name, "config": TRACKERS[name], "settings": {k: v for k, v in cfg.items() if k != "device"},
            "frames": n_frames, "tracked_boxes": len(rows), "tracks_per_frame_mean": round(float(per_frame.mean()), 2),
            "unique_ids": len(ids), "tracker_s_per_frame": round(float(times.mean()), 5),
            "tracker_fps": round(float(1 / times.mean()), 1),
            "timing": "tracker.update() only, detections from the cache (detector time not included)"}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trackers", nargs="+", default=list(TRACKERS), choices=list(TRACKERS))
    args = parser.parse_args()
    if not DETECTIONS_PATH.exists():
        raise SystemExit(f"{DETECTIONS_PATH} not found: run run_detection.py first")
    det = dict(np.load(DETECTIONS_PATH))
    print(f"Detections: {len(det['frame'])} boxes on {len(det['frame_time_s'])} frames ({DETECTIONS_PATH.name})")
    for name in args.trackers:
        info = run(name, det)
        print(f"{name:<10} {info['tracks_per_frame_mean']:>6.1f} tracks/frame | {info['unique_ids']:>4} IDs | "
              f"tracker {info['tracker_fps']:>7.1f} FPS -> {tracker_dir(name) / 'tracks_mot.txt'}")


if __name__ == "__main__":
    main()
