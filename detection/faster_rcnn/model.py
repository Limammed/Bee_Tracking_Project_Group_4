"""Faster R-CNN ResNet-50 FPN v2 for bee detection.

    from detection.faster_rcnn.model import build_model, load_model
    model = build_model()                         # COCO-pretrained, head replaced for 1 class (bee)
    model = load_model("best.pt", device="cuda")  # trained weights, for predict / detector / tracking

Architecture (torchvision.models.detection.fasterrcnn_resnet50_fpn_v2):
    image ─► transform (resize min side 800, normalise)
          ─► backbone ResNet-50 + FPN  (feature maps at 5 scales)
          ─► RPN: proposes regions that may contain an object (anchors + objectness)
          ─► RoI head: crops each proposal from the features, classifies it (bee / background)
                       and refines its box
          ─► NMS + score threshold ─► boxes, scores, labels (in original image pixels)

Quick check (CPU, a few images, prints losses and predictions):
    python -m detection.faster_rcnn.model
"""
from pathlib import Path

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

NUM_CLASSES = 2  # background + bee
DEFAULT_ANCHOR_SIZES = (32, 64, 128, 256, 512)  # one size per FPN level (torchvision default)
ASPECT_RATIOS = (0.5, 1.0, 2.0)


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True,
                box_detections_per_img: int = 300, min_size: int = 800, max_size: int = 1333,
                box_score_thresh: float = 0.05,
                anchor_sizes: tuple[int, ...] = DEFAULT_ANCHOR_SIZES) -> torch.nn.Module:
    """Build Faster R-CNN v2.

    pretrained:             start from COCO weights (transfer learning) — keep True with 689 images
    box_detections_per_img: max boxes returned per image (default torchvision 100 is too low
                            for crowded frames, ~87 bees each)
    min_size, max_size:     images are resized so the short side = min_size (long side <= max_size);
                            640 px tiles are upscaled to 800, which makes bees bigger
    box_score_thresh:       boxes below this score are dropped; use 0.001 for evaluation (mAP)
    anchor_sizes:           anchor size per FPN level, e.g. (16, 32, 64, 128, 256) if small bees
                            are missed. Keeps 3 anchors per location, so the pretrained RPN still fits.
    """
    if len(anchor_sizes) != 5:
        raise ValueError("anchor_sizes needs exactly one size per FPN level (5 values)")
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights,
        box_detections_per_img=box_detections_per_img,
        min_size=min_size,
        max_size=max_size,
        box_score_thresh=box_score_thresh,
    )
    if tuple(anchor_sizes) != DEFAULT_ANCHOR_SIZES:
        model.rpn.anchor_generator = AnchorGenerator(
            sizes=tuple((s,) for s in anchor_sizes),
            aspect_ratios=(ASPECT_RATIOS,) * len(anchor_sizes),
        )

    # Replace the COCO classifier (91 classes) by a new one for background + bee.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_model(weights: str | Path, device: str = "cpu", **overrides) -> torch.nn.Module:
    """Rebuild the model and load trained weights, ready for inference (eval mode).

    `weights` is a checkpoint saved by train.py ({"model": state_dict, "model_args": {...}, ...})
    or a bare state_dict. `overrides` change inference settings, e.g. box_score_thresh=0.001.
    """
    checkpoint = torch.load(weights, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model", checkpoint)
    model_args = {**checkpoint.get("model_args", {}), **overrides, "pretrained": False}
    model = build_model(**model_args)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main() -> None:
    import time

    from detection.faster_rcnn.data.dataset import BeeDataset

    torch.manual_seed(0)
    model = build_model()
    total, trainable = count_parameters(model)
    print(f"Faster R-CNN ResNet-50 FPN v2: {total / 1e6:.1f} M parameters, {trainable / 1e6:.1f} M trainable")

    dataset = BeeDataset.from_variant("original", "train", limit=2)
    images, targets = zip(*(dataset[i] for i in range(len(dataset))))
    targets = [{k: v for k, v in t.items() if k in ("boxes", "labels")} for t in targets]

    model.train()
    start = time.perf_counter()
    losses = model(list(images), list(targets))
    print(f"train mode ({time.perf_counter() - start:.1f} s for 2 images on CPU) -> losses:")
    for name, value in losses.items():
        print(f"  {name:<18} {value.item():.4f}")

    model.eval()
    with torch.no_grad():
        outputs = model(list(images))
    for i, out in enumerate(outputs):
        print(f"eval mode, image {i}: {len(out['boxes'])} boxes (head not trained yet, "
              f"{len(targets[i]['boxes'])} bees in ground truth)")


if __name__ == "__main__":
    main()
