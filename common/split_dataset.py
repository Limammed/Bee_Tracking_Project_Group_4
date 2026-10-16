"""Create the fixed train / val / test split (70 / 15 / 15) of the tiled bee dataset.

Run it ONCE, locally, then commit data/splits/. Both detectors (and both
variants, original / filtered) read these lists. Nobody re-splits.

    python -m common.split_dataset           # create data/splits/
    python -m common.split_dataset --check   # verify the committed split, write nothing

The split is stratified by image resolution (312 px / 640 px tiles) and by the
number of bees per image (low / mid / high), so every split contains the same
mix of easy and crowded images.

Outputs:
    data/splits/train.txt   one image file name per line (e.g. bee_001.jpg)
    data/splits/val.txt
    data/splits/test.txt
    data/splits/split_info.json   seed, counts, statistics and sha256 of each list
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from common.paths import IMAGE_EXTENSIONS, SPLITS_DIR, TILED_DIR

SPLITS = ("train", "val", "test")
DENSITY_NAMES = ("low", "mid", "high")


def load_dataset(images_dir: Path, labels_dir: Path) -> list[dict]:
    """Return one record per image; stop if an image has no valid label file."""
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        sys.exit(f"No images found in {images_dir}")

    records, errors = [], []
    for img in images:
        label = labels_dir / f"{img.stem}.txt"
        if not label.exists():
            errors.append(f"missing label: {label.name}")
            continue
        lines = [l.split() for l in label.read_text().splitlines() if l.strip()]
        bad = [l for l in lines if len(l) != 5]
        if bad:
            errors.append(f"{label.name}: {len(bad)} line(s) not in YOLO bbox format")
            continue
        with Image.open(img) as im:
            size = im.size
        records.append({"name": img.name, "n_boxes": len(lines), "size": size})

    stems = Counter(Path(r["name"]).stem for r in records)
    errors += [f"same name with two extensions: {s}" for s, c in stems.items() if c > 1]
    if errors:
        sys.exit("Dataset errors:\n  " + "\n  ".join(errors))
    return records


def add_strata(records: list[dict]) -> None:
    """Stratum = (resolution, density tercile of the number of bees)."""
    counts = sorted(r["n_boxes"] for r in records)
    t1, t2 = counts[len(counts) // 3], counts[2 * len(counts) // 3]
    for r in records:
        density = 0 if r["n_boxes"] < t1 else 1 if r["n_boxes"] < t2 else 2
        r["stratum"] = f"{r['size'][0]}x{r['size'][1]}_{DENSITY_NAMES[density]}"


def allocate(stratum_sizes: dict[str, int], targets: dict[str, int]) -> dict[str, dict[str, int]]:
    """Share the val/test targets between strata proportionally (largest remainder),
    so the global totals are exact."""
    total = sum(stratum_sizes.values())
    used = defaultdict(int)  # images already given to val/test, per stratum
    quotas = {}
    for split, target in targets.items():
        ideal = {k: m * target / total for k, m in stratum_sizes.items()}
        quota = {k: int(v) for k, v in ideal.items()}
        by_remainder = sorted(ideal, key=lambda k: (ideal[k] - quota[k], k), reverse=True)
        missing = target - sum(quota.values())
        for k in by_remainder:
            if missing == 0:
                break
            if used[k] + quota[k] < stratum_sizes[k]:
                quota[k] += 1
                missing -= 1
        for k in quota:
            used[k] += quota[k]
        quotas[split] = quota
    return quotas


def make_split(records: list[dict], ratios: tuple[float, float, float], seed: int) -> dict[str, list[str]]:
    n = len(records)
    targets = {"test": round(n * ratios[2]), "val": round(n * ratios[1])}

    strata = defaultdict(list)
    for r in records:
        strata[r["stratum"]].append(r["name"])
    quotas = allocate({k: len(v) for k, v in strata.items()}, targets)

    rng = random.Random(seed)
    split = {s: [] for s in SPLITS}
    for key in sorted(strata):
        names = sorted(strata[key])
        rng.shuffle(names)
        n_test, n_val = quotas["test"][key], quotas["val"][key]
        split["test"] += names[:n_test]
        split["val"] += names[n_test:n_test + n_val]
        split["train"] += names[n_test + n_val:]
    return {s: sorted(v) for s, v in split.items()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(records: list[dict], split: dict[str, list[str]]) -> dict:
    by_name = {r["name"]: r for r in records}
    stats = {}
    for s in SPLITS:
        recs = [by_name[n] for n in split[s]]
        boxes = [r["n_boxes"] for r in recs]
        stats[s] = {
            "images": len(recs),
            "boxes": sum(boxes),
            "mean_boxes_per_image": round(sum(boxes) / len(boxes), 2),
            "max_boxes_per_image": max(boxes),
            "strata": dict(sorted(Counter(r["stratum"] for r in recs).items())),
        }
    return stats


def print_stats(stats: dict) -> None:
    print(f"{'split':<6} {'images':>7} {'boxes':>7} {'mean/img':>9} {'max/img':>8}")
    for s in SPLITS:
        st = stats[s]
        print(f"{s:<6} {st['images']:>7} {st['boxes']:>7} "
              f"{st['mean_boxes_per_image']:>9} {st['max_boxes_per_image']:>8}")
    strata = sorted({k for s in SPLITS for k in stats[s]["strata"]})
    print(f"\n{'stratum':<16}" + "".join(f"{s:>7}" for s in SPLITS))
    for k in strata:
        print(f"{k:<16}" + "".join(f"{stats[s]['strata'].get(k, 0):>7}" for s in SPLITS))


def check(records: list[dict], out_dir: Path) -> None:
    """Verify an existing split against the dataset and split_info.json."""
    info = json.loads((out_dir / "split_info.json").read_text())
    split = {s: (out_dir / f"{s}.txt").read_text().split() for s in SPLITS}
    errors = []

    for s in SPLITS:
        if sha256(out_dir / f"{s}.txt") != info["sha256"][s]:
            errors.append(f"{s}.txt was modified after the split was created")
        if len(split[s]) != len(set(split[s])):
            errors.append(f"{s}.txt contains duplicates")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(split[a]) & set(split[b])
        if overlap:
            errors.append(f"{len(overlap)} image(s) in both {a} and {b} (leakage)")
    listed = set().union(*split.values())
    on_disk = {r["name"] for r in records}
    if listed - on_disk:
        errors.append(f"{len(listed - on_disk)} listed image(s) not found on disk")
    if on_disk - listed:
        errors.append(f"{len(on_disk - listed)} image(s) on disk not in any split")

    if errors:
        sys.exit("Split check FAILED:\n  " + "\n  ".join(errors))
    add_strata(records)
    print_stats(statistics(records, split))
    print("\nSplit check OK.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=TILED_DIR / "images")
    parser.add_argument("--labels", type=Path, default=TILED_DIR / "labels")
    parser.add_argument("--out", type=Path, default=SPLITS_DIR)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                        metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="verify the existing split, write nothing")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split (avoid!)")
    args = parser.parse_args()

    if abs(sum(args.ratios) - 1) > 1e-6:
        sys.exit("--ratios must sum to 1")

    records = load_dataset(args.images, args.labels)
    if args.check:
        check(records, args.out)
        return

    if (args.out / "train.txt").exists() and not args.force:
        sys.exit(f"A split already exists in {args.out}. It is shared by the whole team: "
                 "do not regenerate it. Use --check to verify it (or --force if the team agreed).")

    add_strata(records)
    split = make_split(records, tuple(args.ratios), args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        (args.out / f"{s}.txt").write_text("\n".join(split[s]) + "\n")

    stats = statistics(records, split)
    info = {
        "dataset": "bee_dataset_tiled",
        "seed": args.seed,
        "ratios": dict(zip(SPLITS, args.ratios)),
        "stratified_by": ["image resolution", "bees per image (terciles)"],
        "total_images": len(records),
        "splits": stats,
        "sha256": {s: sha256(args.out / f"{s}.txt") for s in SPLITS},
    }
    (args.out / "split_info.json").write_text(json.dumps(info, indent=2) + "\n")

    print_stats(stats)
    print(f"\nSplit written to {args.out}. Commit data/splits/ now.")


if __name__ == "__main__":
    main()
