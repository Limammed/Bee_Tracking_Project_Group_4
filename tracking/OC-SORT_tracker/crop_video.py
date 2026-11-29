"""Cut the tracking clip out of the full hive video (input of every tracker).

    python tracking/OC-SORT_tracker/crop_video.py                 # -> data/processed/Video/cropped_video.mp4
    python tracking/OC-SORT_tracker/crop_video.py --out other.mp4

The 305 labelled frames of continuous_bee_dataset come from M01C02_final.mp4 between 15:15 and 15:46.
This script copies that interval, unchanged in size (1920 x 1200, 30.016 fps): frames
round(915 s x fps) to round(946 s x fps) - 1 = 930 frames. Label k is then frame 3k + 10 of the clip
(see check_setup.py). Same interval and same rounding as tracking/Botsort_Bytetrack_trackers/cropped_video.py,
with repository paths instead of absolute ones.

Frames are read sequentially (no seeking), so the first frame is exact whatever the codec.
An existing output is never overwritten unless --force is given.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.paths import PROCESSED_DIR, VIDEOS_DIR  # noqa: E402

SOURCE = VIDEOS_DIR / "M01C02_final.mp4"
START_S, END_S = 15 * 60 + 15, 15 * 60 + 46      # 15:15 -> 15:46


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "Video" / "cropped_video.mp4")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} already exists (use --force to overwrite)")

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start, end = round(START_S * fps), round(END_S * fps)
    print(f"{args.source.name}: {fps:.3f} fps, {w}x{h} -> frames {start} to {end - 1} ({end - start} frames)")

    for _ in range(start):
        if not cap.grab():
            raise SystemExit("Video shorter than expected")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    written = 0
    for _ in range(end - start):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    writer.release()
    cap.release()
    print(f"Saved {args.out} ({written} frames)")


if __name__ == "__main__":
    main()
