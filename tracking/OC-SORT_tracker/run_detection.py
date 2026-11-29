"""Run YOLOv8n ONCE on every frame of the tracking clip and cache the detections.

    python tracking/OC-SORT_tracker/run_detection.py

All trackers then read this cache, so they get exactly the same detections (fair comparison), and the
detector time is measured once, separately from the tracker time.

Output (shared by all trackers): tracking/results/detections/yolov8n_imgsz1920_conf025.npz
            frame (N,), boxes (N, 4) x1 y1 x2 y2 pixels, scores (N,), classes (N,), frame_time_s (n_frames,)
        tracking/results/detections/detection_info.json   settings, speed, versions
"""
import argparse
import json
import platform
import time

import cv2
import numpy as np

from tracking_common import CONF, DETECTIONS_PATH, IMGSZ, MODEL_PATH, REPO_ROOT, VIDEO_PATH


def cpu_name() -> str:
    """CPU model (platform.processor() is empty on Linux)."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    argparse.ArgumentParser(description=__doc__,  # --help prints the description; no options
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    import torch
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH))
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    for _ in range(2):  # warm-up, not timed
        model.predict(first, imgsz=IMGSZ, conf=CONF, verbose=False)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frames, boxes, scores, classes, times = [], [], [], [], []
    for i in range(n_frames):
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"Could not read frame {i}")
        t = time.perf_counter()
        r = model.predict(img, imgsz=IMGSZ, conf=CONF, verbose=False)[0]  # pre-process + inference + NMS
        times.append(time.perf_counter() - t)
        b = r.boxes
        frames.append(np.full(len(b), i))
        boxes.append(b.xyxy.cpu().numpy())
        scores.append(b.conf.cpu().numpy())
        classes.append(b.cls.cpu().numpy())
        if (i + 1) % 100 == 0 or i + 1 == n_frames:
            print(f"  {i + 1}/{n_frames} frames | {np.mean(times):.3f} s/frame | {len(b)} bees in this frame", flush=True)
    cap.release()

    DETECTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DETECTIONS_PATH, frame=np.concatenate(frames), boxes=np.concatenate(boxes).astype(np.float32),
                        scores=np.concatenate(scores).astype(np.float32), classes=np.concatenate(classes).astype(np.int16),
                        frame_time_s=np.array(times, np.float32))
    times = np.array(times)
    per_frame = np.array([len(f) for f in frames])
    info = {
        "model": str(MODEL_PATH.relative_to(REPO_ROOT)), "video": str(VIDEO_PATH.relative_to(REPO_ROOT)),
        "imgsz": IMGSZ, "conf": CONF, "frames": n_frames, "detections": int(per_frame.sum()),
        "detections_per_frame_mean": round(float(per_frame.mean()), 2),
        "s_per_frame_mean": round(float(times.mean()), 4), "detector_fps": round(float(1 / times.mean()), 2),
        "timing": "model.predict per frame: pre-process + inference + NMS, frame already decoded, 2 warm-up calls",
        "device": cpu_name(), "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    }
    (DETECTIONS_PATH.parent / "detection_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
