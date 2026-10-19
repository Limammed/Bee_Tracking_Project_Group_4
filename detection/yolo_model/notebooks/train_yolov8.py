from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

# --- Paths -----------------------------------------------------------
NOTEBOOK_DIR = Path.cwd()

def find_project_root(start):
    for p in [start, *start.parents]:
        if (p / "data" / "splits").exists():
            return p
    raise FileNotFoundError("data/splits not found above the notebook folder")

ROOT = find_project_root(NOTEBOOK_DIR)
SPLITS = ROOT / "data" / "splits"
RESULTS = NOTEBOOK_DIR.parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# --- Check the splits -------------------------------------------------
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
for split in ["train", "val", "test"]:
    imgs = [p for p in (SPLITS / split / "images").glob("*") if p.suffix.lower() in IMG_EXT]
    labs = list((SPLITS / split / "labels").glob("*.txt"))
    print(f"{split:5s}: {len(imgs)} images, {len(labs)} label files")

# --- Dataset config ---------------------------------------------------
data_cfg = {
    "path": str(SPLITS),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "nc": 1,
    "names": ["bee"],
}
DATA_YAML = NOTEBOOK_DIR / "bee_data.yaml"
with open(DATA_YAML, "w") as f:
    yaml.safe_dump(data_cfg, f, sort_keys=False)

# --- Train ------------------------------------------------------------
device = 0 if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = YOLO("yolov8n.pt")   # COCO-pretrained weights, downloaded on first run

model.train(
    data=str(DATA_YAML),
    epochs=1,
    imgsz=640,
    batch=16,               # lower to 8 if you run out of GPU memory
    optimizer="AdamW",
    lr0=0.01,
    patience=20,            # stop early if val mAP stops improving
    device=device,
    workers=0,              # avoids multiprocessing problems in notebooks on Windows
    project=str(RESULTS),
    name="yolov8n_bee",
    exist_ok=True,
    seed=42,
)