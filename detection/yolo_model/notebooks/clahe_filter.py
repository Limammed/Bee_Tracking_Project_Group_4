from pathlib import Path
import shutil
import cv2

# Script is in detection/yolo_model/notebooks/, so the project root is 3 levels up
ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data" / "splits"
DST = ROOT / "detection" / "yolo_model" / "data" / "splits_clahe"
PREVIEW_DIR = ROOT / "detection" / "yolo_model" / "results" / "clahe_preview"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLIP_LIMIT = 2.0
TILE_SIZE = (8, 8)


def apply_clahe(img):
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_SIZE)
    if img.ndim == 2:  # grayscale (infrared images)
        return clahe.apply(img)
    # colour image: apply CLAHE to lightness only, keep the colours
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def to_bgr(img):
    return img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def main():
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    preview_done = 0

    for split in ["train", "val", "test"]:
        src_img_dir = SRC / split / "images"
        src_lbl_dir = SRC / split / "labels"
        dst_img_dir = DST / split / "images"
        dst_lbl_dir = DST / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        n_img = 0
        for img_path in sorted(src_img_dir.iterdir()):
            if img_path.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"could not read {img_path.name}, skipped")
                continue

            out = apply_clahe(img)
            cv2.imwrite(str(dst_img_dir / img_path.name), out)
            n_img += 1

            # save a few before/after examples from the training set for the report
            if split == "train" and preview_done < 3:
                pair = cv2.hconcat([to_bgr(img), to_bgr(out)])
                cv2.imwrite(str(PREVIEW_DIR / f"before_after_{preview_done + 1}.jpg"), pair)
                preview_done += 1

        # labels are unchanged, so copy them as they are
        n_lbl = 0
        for lbl_path in src_lbl_dir.glob("*.txt"):
            shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)
            n_lbl += 1

        print(f"{split:5s}: {n_img} images filtered, {n_lbl} labels copied")

    # config file for the filtered dataset
    yaml_text = (
        f"path: {DST.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "nc: 1\n"
        "names:\n"
        "- bee\n"
    )
    config_path = ROOT / "bee_data_clahe.yaml"
    config_path.write_text(yaml_text)

    print("Config written to", config_path)
    print("Before/after examples in", PREVIEW_DIR)


if __name__ == "__main__":
    main()