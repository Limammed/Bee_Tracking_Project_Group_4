"""Render the tracking videos: tracked boxes + IDs + trails, and the labelled (ground-truth) boxes.

    python tracking/OC-SORT_tracker/render_video.py                        # every tracker with results
    python tracking/OC-SORT_tracker/render_video.py --trackers ocsort --frames 90 --preview 40

Drawing:
    tracked bee   box in the colour of its ID (no green in the palette), ID number on a filled tag
    trail         path of the box centre over the last 30 frames (1 s)
    label         dashed green box = labelled bee (ground truth). Labels exist on 1 frame in 3 (video
                  frames 3k+10): each one is shown on its frame and the 2 following ones (held, no flicker)
    info band     bottom edge (wooden frame, no bees): tracker, detector, frame / time, number of tracks
                  and of labelled bees, legend
Output, in tracking/OC-SORT_tracker/results/ (OC-SORT) or tracking/results/<tracker>/ (baselines):
    <tracker>_tracked.mp4   (H.264, 1920x1200, 30 fps: plays in PowerPoint / browsers)
    preview_frame<N>.jpg    (with --preview N)
"""
import argparse
from collections import defaultdict, deque

import cv2
import numpy as np

from tracking_common import (IMGSZ, TRACKER_NAMES, TRACKERS, VIDEO_PATH, load_gt, load_mapping, read_mot,
                             tracker_dir)

TRAIL_LEN = 30                 # frames (1 s)
GT_COLOR = (60, 255, 60)       # BGR green: reserved for the labels (excluded from the ID palette)
FONT = cv2.FONT_HERSHEY_SIMPLEX
CRF = 20                       # H.264 quality (lower = better / bigger); 20 keeps the bees sharp
BAND_H = 84                    # info band at the bottom of the frame (wooden frame, no bees)


def id_color(tid: int) -> tuple[int, int, int]:
    """Distinct, bright colour per ID; hues of green (reserved for labels) are skipped."""
    u = (tid * 0.618033988749895) % 1.0 * 0.72      # golden ratio: consecutive IDs get far-apart hues
    hue = u if u < 0.19 else u + 0.28                # hue in [0, 0.19) or [0.47, 1): green (0.19-0.47) skipped
    h = int(hue * 180)                               # OpenCV hue scale 0-179
    s, v = 200 + (tid * 37) % 56, 255 - (tid * 53) % 40
    b, g, r = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def dashed_rect(img, p1, p2, color, thickness=2, dash=8, gap=6):
    (x1, y1), (x2, y2) = p1, p2
    for (a, b) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, max(length, 1), dash + gap):
            e = min(s + dash, length)
            pa = (int(a[0] + (b[0] - a[0]) * s / max(length, 1)), int(a[1] + (b[1] - a[1]) * s / max(length, 1)))
            pb = (int(a[0] + (b[0] - a[0]) * e / max(length, 1)), int(a[1] + (b[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, pa, pb, color, thickness, cv2.LINE_AA)


def id_tag(img, x, y, tid, color):
    """ID number on a filled tag above the box, black or white text depending on the tag colour."""
    text = str(tid)
    (w, h), base = cv2.getTextSize(text, FONT, 0.6, 2)
    y = max(y, h + 6)
    cv2.rectangle(img, (x, y - h - 6), (x + w + 6, y), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 3, y - 4), FONT, 0.6, (0, 0, 0) if lum > 140 else (255, 255, 255), 2, cv2.LINE_AA)


def header(img, line, legend):
    """Info band along the bottom edge (the wooden frame: no bees there): one text line + legend
    (track box, label box, trail)."""
    h_img, w_img = img.shape[:2]
    y0 = h_img - BAND_H
    img[y0:] = (img[y0:] * 0.25).astype(np.uint8)
    cv2.putText(img, line, (20, y0 + 32), FONT, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    y, x = y0 + 68, 20
    color = id_color(7)
    cv2.rectangle(img, (x, y - 18), (x + 30, y + 6), color, 2)
    cv2.putText(img, "track + ID", (x + 40, y), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    x += 180
    dashed_rect(img, (x, y - 18), (x + 30, y + 6), GT_COLOR, 2, 6, 4)
    cv2.putText(img, legend, (x + 40, y), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    x += 290
    cv2.line(img, (x, y - 4), (x + 30, y - 12), color, 2, cv2.LINE_AA)
    cv2.putText(img, "trail 1 s", (x + 40, y), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def render(name: str, n_frames: int | None, preview: int | None) -> None:
    import imageio_ffmpeg

    tracks = read_mot(tracker_dir(name) / "tracks_mot.txt")
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = min(n_frames or total, total)
    step, offset = load_mapping()
    gt = load_gt(width, height)
    shown_gt = {}  # video frame -> (label frame, boxes): each label held on its frame and the next step-1 frames
    for g, boxes in gt.items():
        for d in range(step):
            shown_gt.setdefault(g + d, (g, boxes))

    out = tracker_dir(name) / f"{name}_tracked.mp4"
    writer = imageio_ffmpeg.write_frames(str(out), (width, height), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                         quality=None, macro_block_size=16,
                                         output_params=["-crf", str(CRF), "-preset", "medium"])
    writer.send(None)
    trails = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    for f in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        ids, boxes = tracks.get(f, (np.zeros(0, int), np.zeros((0, 4))))
        alive = set(ids.tolist())
        for tid in list(trails):              # a track not seen for TRAIL_LEN frames loses its trail
            if tid not in alive:
                trails[tid].append(None)
                if all(p is None for p in trails[tid]):
                    del trails[tid]
        for tid, (x1, y1, x2, y2) in zip(ids, boxes):
            trails[tid].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        n_gt, label_frame = 0, None
        if f in shown_gt:                     # labels first, under the tracked boxes
            label_frame, gboxes = shown_gt[f]
            n_gt = len(gboxes)
            for x1, y1, x2, y2 in gboxes.astype(int):
                dashed_rect(img, (x1, y1), (x2, y2), GT_COLOR, 2)
        for tid, pts in trails.items():
            pts = [p for p in pts if p is not None]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, id_color(tid), 2, cv2.LINE_AA)
        for tid, (x1, y1, x2, y2) in zip(ids, boxes.astype(int)):
            color = id_color(int(tid))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            id_tag(img, x1, y1, int(tid), color)

        label_txt = (f"labelled bees {n_gt} (labels of frame {label_frame})" if label_frame is not None
                     else "labelled bees: - (no label on this frame)")
        header(img, f"{TRACKER_NAMES[name]}   |   YOLOv8n imgsz {IMGSZ}   |   frame {f}/{total - 1}  "
                    f"(t = {f / fps:5.2f} s)   |   tracks {len(ids)}   |   {label_txt}",
               f"label (held {step} frames)")
        writer.send(np.ascontiguousarray(img))
        if preview is not None and f == preview:
            cv2.imwrite(str(tracker_dir(name) / f"preview_frame{f}.jpg"), img)
        if (f + 1) % 150 == 0 or f + 1 == n_frames:
            print(f"  {name}: {f + 1}/{n_frames} frames", flush=True)
    writer.close()
    cap.release()
    print(f"{name}: {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trackers", nargs="+", default=[t for t in TRACKERS if (tracker_dir(t) / "tracks_mot.txt").exists()])
    parser.add_argument("--frames", type=int, default=None, help="render only the first N frames (test)")
    parser.add_argument("--preview", type=int, default=None, help="also save this frame as a .jpg")
    args = parser.parse_args()
    for name in args.trackers:
        render(name, args.frames, args.preview)


if __name__ == "__main__":
    main()
