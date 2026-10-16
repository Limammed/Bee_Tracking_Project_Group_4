import hashlib
import json
import shutil
from pathlib import Path

# ---------- Settings ----------
ROOT = Path(__file__).resolve().parents[3]

SOURCE_DIR = ROOT / "detection" / "yolo_model" / "data" / "bee_dataset_tiled"  # contains images/ and labels/
SPLITS_DIR = ROOT / "data" / "splits"   # contains train.txt, val.txt, test.txt, split_info.json
OUT_DIR = SPLITS_DIR                    # output: data/splits/{train,val,test}/{images,labels}
INFO_FILE = SPLITS_DIR / "split_info.json"

SPLITS = ["train", "val", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
# -------------------------------------------------------------------


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def label_path_for(image: Path) -> Path | None:
    """Map .../images/x.jpg to .../labels/x.txt, falling back to a label next to the image."""
    parts = list(image.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        candidate = Path(*parts).with_suffix(".txt")
        if candidate.exists():
            return candidate
    sibling = image.with_suffix(".txt")
    return sibling if sibling.exists() else None


def main():
    info = json.loads(INFO_FILE.read_text())

    # 1. Index every image in the source folder by filename
    index: dict[str, Path] = {}
    duplicates = 0
    for p in SOURCE_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            if p.name in index:
                duplicates += 1
            else:
                index[p.name] = p
    print(f"Indexed {len(index)} images in {SOURCE_DIR}")
    if duplicates:
        print(f"Warning: {duplicates} duplicate filenames found; the first match was used.")

    # 2. Read the split lists and check for overlap
    lists = {s: read_list(SPLITS_DIR / f"{s}.txt") for s in SPLITS}
    all_names = [n for s in SPLITS for n in lists[s]]
    if len(all_names) != len(set(all_names)):
        print("Warning: some images appear in more than one split list.")

    # 3. Compare list-file hashes with split_info.json
    for s in SPLITS:
        if sha256(SPLITS_DIR / f"{s}.txt") != info["sha256"][s]:
            print(f"Note: {s}.txt hash differs from split_info.json.")

    # 4. Copy images and labels
    missing = []
    for split in SPLITS:
        names = lists[split]
        expected = info["splits"][split]["images"]
        if len(names) != expected:
            print(f"Warning: {split}.txt has {len(names)} entries, split_info.json says {expected}.")

        img_dir = OUT_DIR / split / "images"
        lbl_dir = OUT_DIR / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        copied = labels_copied = 0
        for name in names:
            src = index.get(name)
            if src is None:
                missing.append(name)
                continue
            shutil.copy2(src, img_dir / name)
            copied += 1

            lbl = label_path_for(src)
            if lbl is not None:
                shutil.copy2(lbl, lbl_dir / (Path(name).stem + ".txt"))
                labels_copied += 1

        print(f"{split:>5}: {copied} images, {labels_copied} labels -> {OUT_DIR / split}")

    if missing:
        print(f"\n{len(missing)} listed images were not found in {SOURCE_DIR}:")
        for name in missing[:20]:
            print("  ", name)
        if len(missing) > 20:
            print("   ...")
    else:
        print("\nAll listed images were found and copied.")


if __name__ == "__main__":
    main()