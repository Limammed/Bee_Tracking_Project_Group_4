"""Build the datasets in data/processed/ from data/raw/ and the committed split.

Run it locally, then zip and upload the result to the shared Google Drive.

    python -m common.prepare_dataset                    # original + filtered + continuous
    python -m common.prepare_dataset --only filtered    # rebuild one part
    python -m common.prepare_dataset --filter clahe --param clip_limit=3.0
    python -m common.prepare_dataset --zip              # also create the zips for Drive

Output (each part is deleted and rebuilt when it is generated again):

    data/processed/
    ├── original/      images/{train,val,test}/   raw tiles, byte-for-byte copies
    │                  labels/{train,val,test}/   YOLO labels: class xc yc w h
    │                  dataset.yaml, meta.json
    ├── filtered/      same image names, same labels; pixels passed through
    │                  common.preprocessing.apply_filter, saved as grayscale PNG (lossless)
    └── continuous/    images/000001.jpg ...      the 305 consecutive frames, MOT-style names
                       labels/000001.txt ...      polygons -> bboxes, duplicate boxes removed
                       frames.csv, meta.json      frame number <-> original Roboflow file name

Model-specific formats (e.g. COCO json for a non-YOLO model) are built from
original/ or filtered/ by that model's own code in detection/<model>/data/.
"""
import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

from common import preprocessing
from common.paths import CONTINUOUS_DIR, PROCESSED_DIR, SPLITS_DIR, TILED_DIR
from common.split_dataset import SPLITS, sha256

CLASS_NAMES = {0: "bee"}
# Two boxes of the same frame overlapping more than this are the same bee annotated twice.
DUPLICATE_IOU = 0.9

DATASET_YAML = """\
# Ultralytics dataset config. There is no `path:` key on purpose: paths are then
# relative to this file, so it works unchanged locally and on Colab.
train: images/train
val: images/val
test: images/test
names:
{names}
"""


# --------------------------------------------------------------------------- split
def load_split() -> dict[str, list[str]]:
    """Read data/splits/*.txt and make sure they are the committed, untouched lists."""
    info_file = SPLITS_DIR / "split_info.json"
    if not info_file.exists():
        sys.exit(f"{info_file} not found. Get data/splits/ from git first.")
    info = json.loads(info_file.read_text())
    split = {}
    for s in SPLITS:
        path = SPLITS_DIR / f"{s}.txt"
        if sha256(path) != info["sha256"][s]:
            sys.exit(f"{path} does not match split_info.json. Restore it from git.")
        split[s] = path.read_text().split()
    return split


# --------------------------------------------------------------------------- labels
def read_yolo_label(path: Path) -> list[str]:
    """Return the label lines, normalised (stripped, no blank lines)."""
    lines = [" ".join(l.split()) for l in path.read_text().splitlines() if l.strip()]
    for l in lines:
        if len(l.split()) != 5:
            sys.exit(f"{path}: not a YOLO bbox line: '{l}'")
    return lines


def polygon_to_bbox(values: list[float]) -> tuple[float, float, float, float]:
    """Polygon x1 y1 x2 y2 ... (normalised) -> (xc, yc, w, h), clipped to the image."""
    xs = [min(max(v, 0.0), 1.0) for v in values[0::2]]
    ys = [min(max(v, 0.0), 1.0) for v in values[1::2]]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def iou(a: tuple, b: tuple) -> float:
    """IoU of two (xc, yc, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def remove_duplicates(boxes: list[tuple]) -> list[tuple]:
    kept = []
    for box in boxes:
        if all(iou(box, k) < DUPLICATE_IOU for k in kept):
            kept.append(box)
    return kept


# --------------------------------------------------------------------------- outputs
def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def write_dataset_yaml(out: Path) -> None:
    names = "\n".join(f"  {i}: {n}" for i, n in CLASS_NAMES.items())
    (out / "dataset.yaml").write_text(DATASET_YAML.format(names=names))


def write_meta(out: Path, meta: dict) -> None:
    meta = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "opencv": cv2.__version__, **meta}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def split_hashes() -> dict[str, str]:
    return {s: sha256(SPLITS_DIR / f"{s}.txt") for s in SPLITS}


# --------------------------------------------------------------------------- builders
def build_tiled(variant: str, split: dict[str, list[str]], filter_name: str | None, params: dict) -> None:
    """original/ (filter_name=None) or filtered/: same images, same labels, same split."""
    out = PROCESSED_DIR / variant
    reset_dir(out)
    counts = {}
    for s in SPLITS:
        img_dir, lbl_dir = out / "images" / s, out / "labels" / s
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        n_boxes = 0
        for name in split[s]:
            src = TILED_DIR / "images" / name
            stem = Path(name).stem
            if filter_name is None:
                shutil.copy2(src, img_dir / name)
            else:
                image = cv2.imread(str(src), cv2.IMREAD_COLOR)
                if image is None:
                    sys.exit(f"Cannot read {src}")
                filtered = preprocessing.apply_filter(image, filter_name, **params)
                # Grayscale PNG: lossless and 3x smaller; loaders read it back as 3 identical channels.
                cv2.imwrite(str(img_dir / f"{stem}.png"), preprocessing.to_gray(filtered))
            lines = read_yolo_label(TILED_DIR / "labels" / f"{stem}.txt")
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            n_boxes += len(lines)
        counts[s] = {"images": len(split[s]), "boxes": n_boxes}
        print(f"  {variant:<9} {s:<5} {len(split[s]):>4} images {n_boxes:>6} boxes")

    write_dataset_yaml(out)
    write_meta(out, {
        "variant": variant,
        "source": "data/raw/bee_dataset_tiled",
        "filter": filter_name,
        "filter_params": params if filter_name else None,
        "split_sha256": split_hashes(),
        "counts": counts,
    })


def frame_number(name: str) -> int:
    match = re.search(r"mp4-(\d+)_", name)
    if not match:
        sys.exit(f"Cannot read the frame number in '{name}'")
    return int(match.group(1))


def build_continuous() -> None:
    """The 305 consecutive frames for tracking and full-frame evaluation (no filter:
    the detector applies it itself at inference)."""
    out = PROCESSED_DIR / "continuous"
    reset_dir(out)
    (out / "images").mkdir()
    (out / "labels").mkdir()

    images = sorted((CONTINUOUS_DIR / "images").glob("*.jpg"), key=lambda p: frame_number(p.name))
    numbers = [frame_number(p.name) for p in images]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        print("  WARNING: frame numbers are not consecutive")

    rows, n_boxes, n_removed = [], 0, 0
    for i, src in enumerate(images, start=1):
        boxes = []
        for line in (CONTINUOUS_DIR / "labels" / f"{src.stem}.txt").read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            values = [float(v) for v in parts[1:]]
            box = tuple(values) if len(values) == 4 else polygon_to_bbox(values)
            if box[2] > 0 and box[3] > 0:
                boxes.append(box)
        kept = remove_duplicates(boxes)
        n_removed += len(boxes) - len(kept)
        n_boxes += len(kept)

        name = f"{i:06d}"
        shutil.copy2(src, out / "images" / f"{name}.jpg")
        (out / "labels" / f"{name}.txt").write_text(
            "\n".join(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for xc, yc, w, h in kept) + "\n")
        rows.append({"frame": i, "video_frame": frame_number(src.name), "source": src.name,
                     "boxes": len(kept), "duplicates_removed": len(boxes) - len(kept)})

    with open(out / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_meta(out, {
        "source": "data/raw/continuous_bee_dataset",
        "frames": len(rows),
        "boxes": n_boxes,
        "duplicate_boxes_removed": n_removed,
        "duplicate_iou_threshold": DUPLICATE_IOU,
    })
    print(f"  continuous {len(rows)} frames {n_boxes} boxes ({n_removed} duplicate boxes removed)")


def make_zip(part: str) -> None:
    name = {"original": "bee_original", "filtered": "bee_filtered", "continuous": "continuous_frames"}[part]
    archive = shutil.make_archive(str(PROCESSED_DIR / name), "zip", root_dir=PROCESSED_DIR, base_dir=part)
    size_mb = Path(archive).stat().st_size / 1e6
    print(f"  {Path(archive).name}: {size_mb:.0f} MB -> upload to MyDrive/BeeTrackingProject/data/")


# --------------------------------------------------------------------------- main
def parse_param(text: str) -> tuple[str, float | int]:
    key, _, value = text.partition("=")
    if not value:
        raise argparse.ArgumentTypeError(f"expected key=value, got '{text}'")
    number = float(value)
    return key, int(number) if number.is_integer() and "." not in value else number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=["original", "filtered", "continuous"],
                        default=["original", "filtered", "continuous"])
    parser.add_argument("--filter", default=preprocessing.SELECTED_FILTER, choices=list(preprocessing.FILTERS),
                        help=f"filter for the 'filtered' variant (default: {preprocessing.SELECTED_FILTER})")
    parser.add_argument("--param", type=parse_param, action="append", default=[], metavar="KEY=VALUE",
                        help="override a filter parameter, e.g. --param clip_limit=3.0")
    parser.add_argument("--zip", action="store_true", help="also create the zips to upload to Google Drive")
    args = parser.parse_args()

    params = preprocessing.get_params(args.filter, **dict(args.param))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output: {PROCESSED_DIR}")

    if {"original", "filtered"} & set(args.only):
        split = load_split()
        if "original" in args.only:
            build_tiled("original", split, None, {})
        if "filtered" in args.only:
            print(f"  filter: {args.filter} {params}")
            build_tiled("filtered", split, args.filter, params)
    if "continuous" in args.only:
        build_continuous()

    if args.zip:
        for part in args.only:
            make_zip(part)


if __name__ == "__main__":
    main()
