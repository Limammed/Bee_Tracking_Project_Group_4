"""Training augmentations for Faster R-CNN.

Applied by BeeDataset to (image, target) together: when the image is flipped, the
boxes are flipped too (torchvision.transforms.v2 handles tv_tensors.BoundingBoxes).

    from detection.faster_rcnn.data.transforms import train_transforms
    train_ds = BeeDataset.from_variant("original", "train", transforms=train_transforms())
    val_ds   = BeeDataset.from_variant("original", "val")          # NO augmentation on val / test

Visual check (same image augmented several times, boxes drawn):
    python -m detection.faster_rcnn.data.transforms --n 6
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from torchvision.transforms import v2

from common.paths import RUNS_DIR


def train_transforms(hflip: float = 0.5, vflip: float = 0.5, brightness: float = 0.2,
                     contrast: float = 0.2, jitter_p: float = 0.5) -> v2.Compose:
    """Random flips (geometric) + brightness / contrast changes (photometric).

    - Flips: the camera looks down on the comb, so a bee mirrored left-right or
      upside-down is still a realistic bee.
    - Brightness / contrast: the IR lighting varies between frames and areas of the hive.
      No hue / saturation: the images are grayscale.
    - SanitizeBoundingBoxes: removes boxes that a transform made invalid (safety net).
    """
    return v2.Compose([
        v2.RandomHorizontalFlip(p=hflip),
        v2.RandomVerticalFlip(p=vflip),
        v2.RandomApply([v2.ColorJitter(brightness=brightness, contrast=contrast)], p=jitter_p),
        v2.SanitizeBoundingBoxes(),
    ])


def main() -> None:
    from detection.faster_rcnn.data.dataset import BeeDataset, draw

    parser = argparse.ArgumentParser(description="Draw one training image augmented several times.")
    parser.add_argument("--variant", default="original")
    parser.add_argument("--index", type=int, default=0, help="image index in the train split")
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "faster_rcnn" / "transforms_check")
    args = parser.parse_args()

    plain = BeeDataset.from_variant(args.variant, "train")
    augmented = BeeDataset.from_variant(args.variant, "train", transforms=train_transforms())
    image, target = plain[args.index]
    tiles = [draw(image, target["boxes"])]
    for _ in range(args.n - 1):
        image, target = augmented[args.index]
        tiles.append(draw(image, target["boxes"]))

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{plain.image_name(args.index).rsplit('.', 1)[0]}_augmented.jpg"
    cv2.imwrite(str(path), np.hstack(tiles))
    print(f"original + {args.n - 1} augmented versions saved to {path}")


if __name__ == "__main__":
    main()
