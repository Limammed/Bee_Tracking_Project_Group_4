"""Faster R-CNN dataset: reads data/processed/<variant>/ and returns what torchvision
detection models expect.

Shared storage format (data/processed/<variant>/):
    images/<split>/bee_001.jpg              (original: jpg/png, filtered: grayscale png)
    labels/<split>/bee_001.txt              class xc yc w h, normalised to [0, 1], class 0 = bee

torchvision format, per image:
    image   float32 tensor [3, H, W] in [0, 1]       (gray IR -> 3 identical channels)
    target  {"boxes":  float32 [N, 4] x1 y1 x2 y2 in pixels,
             "labels": int64 [N], 1 = bee            (0 is reserved for background!),
             "image_id": int}

    from detection.faster_rcnn.data.dataset import BeeDataset, make_loader
    ds = BeeDataset.from_variant("original", "train")
    image, target = ds[0]

Visual check (draws the boxes on a few images):
    python -m detection.faster_rcnn.data.dataset --variant original --split train --n 5
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from common.paths import IMAGE_EXTENSIONS, PROCESSED_DIR, RUNS_DIR

BEE_LABEL = 1  # torchvision: 0 = background, so the YOLO class 0 (bee) becomes 1
SPLITS = ("train", "val", "test")
VARIANTS = ("original", "filtered")


def yolo_to_xyxy(lines: list[str], width: int, height: int) -> np.ndarray:
    """YOLO lines 'class xc yc w h' (normalised) -> (N, 4) float32 x1 y1 x2 y2 in pixels,
    clipped to the image. Boxes with zero width or height are dropped (torchvision rejects them)."""
    if not lines:
        return np.zeros((0, 4), dtype=np.float32)
    values = np.array([l.split()[1:5] for l in lines], dtype=np.float32)
    xc, yc, w, h = values.T
    boxes = np.stack([(xc - w / 2) * width, (yc - h / 2) * height,
                      (xc + w / 2) * width, (yc + h / 2) * height], axis=1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[keep]


class BeeDataset(Dataset):
    def __init__(self, root: Path, split: str, transforms=None, limit: int | None = None):
        """root: a data/processed/<variant>/ folder. transforms: torchvision.transforms.v2
        transform applied to (image, target) together, e.g. flips (training only).
        limit: use only the first `limit` images (quick tests)."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got '{split}'")
        self.root = Path(root)
        self.split = split
        self.transforms = transforms

        image_dir = self.root / "images" / split
        self.label_dir = self.root / "labels" / split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{image_dir} not found. Run `python -m common.prepare_dataset` "
                                    "(locally) or `python -m common.colab_setup` (Colab) first.")
        self.images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        missing = [p.name for p in self.images if not (self.label_dir / f"{p.stem}.txt").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image(s) without a label in {self.label_dir}, "
                                    f"e.g. {missing[0]}")
        if limit is not None:
            self.images = self.images[:limit]

    @classmethod
    def from_variant(cls, variant: str, split: str, **kwargs) -> "BeeDataset":
        """Dataset of data/processed/<variant>/ (local) or /content/data/<variant>/ (Colab)."""
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got '{variant}'")
        return cls(PROCESSED_DIR / variant, split, **kwargs)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        path = self.images[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # grayscale png -> 3 identical channels
        if image is None:
            raise OSError(f"Cannot read {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]

        lines = [l for l in (self.label_dir / f"{path.stem}.txt").read_text().splitlines() if l.strip()]
        boxes = yolo_to_xyxy(lines, width, height)

        image = tv_tensors.Image(torch.from_numpy(image).permute(2, 0, 1))  # uint8 [3, H, W]
        target = {
            "boxes": tv_tensors.BoundingBoxes(torch.from_numpy(boxes), format="XYXY",
                                              canvas_size=(height, width)),
            "labels": torch.full((len(boxes),), BEE_LABEL, dtype=torch.int64),
            "image_id": index,
        }
        if self.transforms is not None:
            image, target = self.transforms(image, target)

        image = F.to_dtype(image, torch.float32, scale=True)  # [0, 255] -> [0, 1]
        target["boxes"] = target["boxes"].as_subclass(torch.Tensor)
        return image.as_subclass(torch.Tensor), target

    def image_name(self, index: int) -> str:
        return self.images[index].name


def collate_fn(batch):
    """Images have different sizes (312 / 640 px), so keep them as lists instead of stacking."""
    return tuple(zip(*batch))


def make_loader(dataset: BeeDataset, batch_size: int, shuffle: bool, num_workers: int = 2,
                seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collate_fn, generator=generator, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------- visual check
def draw(image: torch.Tensor, boxes: torch.Tensor) -> np.ndarray:
    canvas = cv2.cvtColor((image.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for x1, y1, x2, y2 in boxes.round().int().tolist():
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the dataset boxes on a few images to check them.")
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--n", type=int, default=5, help="number of images to draw")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "faster_rcnn" / "dataset_check")
    args = parser.parse_args()

    dataset = BeeDataset.from_variant(args.variant, args.split)
    n_boxes = sum(len(dataset[i][1]["boxes"]) for i in range(len(dataset)))
    print(f"{args.variant}/{args.split}: {len(dataset)} images, {n_boxes} boxes")

    args.out.mkdir(parents=True, exist_ok=True)
    for i in np.linspace(0, len(dataset) - 1, args.n).astype(int):
        image, target = dataset[i]
        name = f"{args.variant}_{args.split}_{dataset.image_name(i).rsplit('.', 1)[0]}.jpg"
        cv2.imwrite(str(args.out / name), draw(image, target["boxes"]))
    print(f"{args.n} images with boxes saved to {args.out}")


if __name__ == "__main__":
    main()
