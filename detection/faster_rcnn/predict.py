"""Run a trained Faster R-CNN on a split and write predictions.json (common format, original pixels).

    python -m detection.faster_rcnn.predict --weights runs/faster_rcnn/original/best.pt --split val

The variant (original / filtered) is read from the checkpoint: a model trained on filtered
images is run on the filtered images of the same split.

Output (default: next to the weights, <weights folder>/<split>/):
    predictions.json    [{"image": "bee_001", "bbox": [x1, y1, x2, y2], "score": 0.91}, ...]
    predict_info.json   model, variant, weights, checkpoint epoch, score threshold,
                        inference time, + the training facts of run_info.json (for metrics_<split>.json)

Then: python -m common.eval_detection --pred <folder>/predictions.json
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torchvision

from common.paths import PROCESSED_DIR
from detection.faster_rcnn.data.dataset import SPLITS, VARIANTS, BeeDataset
from detection.faster_rcnn.model import build_model

MODEL_NAME = "fasterrcnn_resnet50_fpn_v2"
WARMUP_IMAGES = 3  # not timed: the first CUDA calls are slow (kernel loading, memory allocation)
# Facts of the training run copied into predict_info.json (then into metrics_<split>.json).
RUN_INFO_KEYS = ("epochs", "best_epoch", "train_time_min", "seed", "amp")


def load_checkpoint(weights: Path, device: torch.device, score_thresh: float):
    """Rebuild the model from a train.py checkpoint; returns (model in eval mode, checkpoint metadata)."""
    checkpoint = torch.load(weights, map_location=device, weights_only=False)
    model_args = {**checkpoint.get("model_args", {}), "pretrained": False, "box_score_thresh": score_thresh}
    model = build_model(**model_args)
    model.load_state_dict(checkpoint["model"])
    meta = {k: v for k, v in checkpoint.items() if k not in ("model", "optimizer", "scheduler", "scaler", "rng")}
    return model.to(device).eval(), meta, model_args


@torch.inference_mode()
def predict(model, dataset: BeeDataset, device: torch.device, amp: bool) -> tuple[list[dict], float]:
    """Run the model image by image. Returns (predictions, mean inference time in ms per image)."""
    predictions, times = [], []
    for i in range(len(dataset)):
        image, _ = dataset[i]
        image = image.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=amp):
            output = model([image])[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= WARMUP_IMAGES:
            times.append(time.perf_counter() - start)

        stem = Path(dataset.image_name(i)).stem
        # boxes are already in original image pixels: torchvision undoes its own resize
        for box, score in zip(output["boxes"].float().cpu().tolist(), output["scores"].float().cpu().tolist()):
            predictions.append({"image": stem, "bbox": [round(v, 2) for v in box], "score": round(score, 5)})
        if (i + 1) % 25 == 0 or i + 1 == len(dataset):
            print(f"  {i + 1}/{len(dataset)} images", flush=True)
    return predictions, 1000 * sum(times) / max(len(times), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True, help="best.pt saved by train.py")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--variant", choices=VARIANTS, help="images to use (default: the one of the checkpoint)")
    parser.add_argument("--score-thresh", type=float, default=0.001,
                        help="keep boxes above this score (low on purpose: mAP needs the whole PR curve)")
    parser.add_argument("--out", type=Path, help="output folder (default: <weights folder>/<split>)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true", help="run in float32 (default: float16 on GPU, as in training)")
    parser.add_argument("--limit", type=int, help="only the first N images (quick test)")
    args = parser.parse_args()

    if args.split == "test":
        print("WARNING: test split. Use it ONCE, for the model selected on val, with nothing changed afterwards.")
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    model, meta, model_args = load_checkpoint(args.weights, device, args.score_thresh)
    variant = args.variant or meta.get("variant", "original")
    if args.variant and meta.get("variant") and args.variant != meta["variant"]:
        print(f"WARNING: model trained on '{meta['variant']}' images, run on '{args.variant}' images.")

    dataset = BeeDataset.from_variant(variant, args.split, limit=args.limit)
    out = args.out or args.weights.parent / args.split
    out.mkdir(parents=True, exist_ok=True)
    print(f"{MODEL_NAME} | {args.weights} (epoch {meta.get('epoch')}) | {variant}/{args.split}: "
          f"{len(dataset)} images | device {args.device} | AMP {amp}")

    predictions, ms_per_image = predict(model, dataset, device, amp)
    (out / "predictions.json").write_text(json.dumps(predictions, separators=(",", ":")) + "\n")

    run_info_file = args.weights.parent / "run_info.json"
    run_info = json.loads(run_info_file.read_text()) if run_info_file.exists() else {}
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"
    info = {
        "model": MODEL_NAME,
        "variant": variant,
        "split": args.split,
        "weights": str(args.weights),
        "checkpoint_epoch": meta.get("epoch"),
        "checkpoint_val_map50_95": meta.get("val_map50_95"),
        "data": str(PROCESSED_DIR / variant / "images" / args.split),
        "images": len(dataset),
        "predictions": len(predictions),
        "score_thresh": args.score_thresh,
        "min_size": model_args.get("min_size"),
        "max_size": model_args.get("max_size"),
        "pretrained": "COCO",
        "optimizer": "SGD",
        "inference_ms": round(ms_per_image, 1),
        "inference_amp": amp,
        "gpu": gpu,
        **{k: run_info[k] for k in RUN_INFO_KEYS if k in run_info},
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    (out / "predict_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{len(predictions)} boxes ({len(predictions) / max(len(dataset), 1):.0f} per image, score >= "
          f"{args.score_thresh}) | {ms_per_image:.1f} ms per image\n-> {out / 'predictions.json'}")


if __name__ == "__main__":
    main()
