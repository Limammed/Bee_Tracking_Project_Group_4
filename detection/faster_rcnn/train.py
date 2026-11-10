"""Train Faster R-CNN ResNet-50 FPN v2 on the bee dataset.

    python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_original.yaml
    python -m detection.faster_rcnn.train --config ... --resume          # continue after a Colab disconnect
    python -m detection.faster_rcnn.train --config ... --epochs 1 --limit 8 --name smoke_test   # quick CPU test

Each epoch:
    1. train on the train split (augmented)
    2. validation loss  (same 4 losses, on val, no augmentation)
    3. validation mAP50 and mAP50-95 (torchmetrics, score threshold `eval_score_thresh`)
    4. one row in train_log.csv: epoch,train_loss,val_loss,val_map50,val_map50_95,lr
    5. last.pt every epoch (everything needed to resume), best.pt when val mAP50-95 improves

Outputs in RUNS_DIR/faster_rcnn/<name>/ (name = variant by default; on Colab RUNS_DIR is on Drive):
    config.yaml       the exact configuration used
    config_resume.yaml  (after --resume) the configuration used from the resumed epoch on
    train_log.csv     metrics per epoch (same columns as the YOLO run -> comparable curves)
    last.pt / best.pt checkpoints (load with model.load_model)
    run_info.json     GPU, peak GPU memory, library versions, best epoch, training time
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import yaml
from torchmetrics.detection import MeanAveragePrecision

from common.paths import RUNS_DIR
from detection.faster_rcnn.data.dataset import BeeDataset, make_loader
from detection.faster_rcnn.data.transforms import train_transforms
from detection.faster_rcnn.model import build_model, count_parameters

LOG_COLUMNS = ["epoch", "train_loss", "val_loss", "val_map50", "val_map50_95", "lr", "epoch_time_s", "gpu_mem_gb"]
TABLE_HEADER = "  epoch | train loss | val loss |  mAP50 | mAP50-95 |      lr |   time |  GPU mem |"
WARMUP_FACTOR = 0.001


# --------------------------------------------------------------------------- setup
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: Path, args: argparse.Namespace) -> dict:
    config = yaml.safe_load(path.read_text())
    for key in ("epochs", "batch_size", "num_workers"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.device == "cpu":
        config["amp"] = False
    return config


def lr_schedule(config: dict, iters_per_epoch: int):
    """Per-iteration factor applied to the base lr: linear warmup, then x gamma at each lr step.

    Optional `scheduler.restart` (second cycle, used to continue a finished run): once
    `after_epoch` epochs are done, the factor becomes `factor`, then x gamma at each of its own
    `lr_steps`. Without it the schedule is unchanged.
    """
    warmup = config["scheduler"]["warmup_iters"]
    steps, gamma = config["scheduler"]["lr_steps"], config["scheduler"]["gamma"]
    restart = config["scheduler"].get("restart")

    def factor(iteration: int) -> float:
        epoch = iteration // iters_per_epoch  # number of finished epochs
        if restart and epoch >= restart["after_epoch"]:
            return restart["factor"] * gamma ** sum(epoch >= s for s in restart["lr_steps"])
        decay = gamma ** sum(epoch >= s for s in steps)
        if iteration < warmup:
            alpha = iteration / warmup
            return decay * (WARMUP_FACTOR * (1 - alpha) + alpha)
        return decay

    return factor


def to_device(images, targets, device):
    images = [img.to(device, non_blocking=True) for img in images]
    targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]
    return images, targets


def save_atomic(obj, path: Path) -> None:
    """Write to a temporary file then rename: a disconnect never leaves a half-written checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- one epoch
def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, amp, epoch, epochs) -> float:
    model.train()
    total, n = 0.0, 0
    start = time.perf_counter()
    progress_marks = {len(loader) * q // 4 for q in (1, 2, 3)}
    for i, (images, targets) in enumerate(loader, start=1):
        images, targets = to_device(images, targets, device)
        with torch.autocast(device_type=device.type, enabled=amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
        if not math.isfinite(loss.item()):
            sys.exit(f"Loss is {loss.item()} at epoch {epoch}, iteration {i}: training diverged "
                     f"({ {k: round(v.item(), 4) for k, v in loss_dict.items()} }). Lower the lr.")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total += loss.item()
        n += 1
        if i in progress_marks:  # 25 %, 50 %, 75 % of the epoch (100 % is the epoch row)
            print(f"   ...  {epoch:>3}/{epochs}  {100 * i // len(loader):>3}%  train loss {total / n:.4f}  "
                  f"{time.perf_counter() - start:.0f}s", flush=True)
    return total / max(n, 1)


@torch.no_grad()
def validation_loss(model, loader, device, amp) -> float:
    """torchvision only returns losses in train mode. Safe here: the backbone uses frozen
    BatchNorm and there is no dropout, so train mode does not change the weights or statistics."""
    model.train()
    total, n = 0.0, 0
    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        with torch.autocast(device_type=device.type, enabled=amp):
            total += sum(model(images, targets).values()).item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def validation_map(model, loader, device, amp, score_thresh: float, max_dets: int) -> dict:
    model.eval()
    train_thresh = model.roi_heads.score_thresh
    model.roi_heads.score_thresh = score_thresh  # low threshold -> full precision-recall curve
    metric = MeanAveragePrecision(iou_type="bbox", max_detection_thresholds=[1, 100, max_dets])
    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(images)
        metric.update([{k: o[k].float().cpu() if k != "labels" else o[k].cpu() for k in ("boxes", "scores", "labels")}
                       for o in outputs],
                      [{k: t[k].cpu() for k in ("boxes", "labels")} for t in targets])
    model.roi_heads.score_thresh = train_thresh
    result = metric.compute()
    return {"map50": result["map_50"].item(), "map50_95": result["map"].item()}


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--name", help="output folder name (default: the variant)")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt of this run")
    parser.add_argument("--epochs", type=int, help="override the config")
    parser.add_argument("--batch-size", dest="batch_size", type=int, help="override the config")
    parser.add_argument("--num-workers", dest="num_workers", type=int, help="override the config")
    parser.add_argument("--limit", type=int, help="use only N train and N val images (quick tests)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "faster_rcnn", help="parent output folder")
    args = parser.parse_args()

    config = load_config(args.config, args)
    out_dir = args.out / (args.name or config["variant"])
    device = torch.device(args.device)
    amp = bool(config["amp"]) and device.type == "cuda"

    last_path, best_path, log_path = out_dir / "last.pt", out_dir / "best.pt", out_dir / "train_log.csv"
    if args.resume and not last_path.exists():
        sys.exit(f"--resume: {last_path} not found")
    if not args.resume and last_path.exists():
        sys.exit(f"{out_dir} already contains a run. Use --resume to continue it, "
                 "or --name to start a new run in another folder.")
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config["seed"])

    # Data: augmentation on train only
    train_ds = BeeDataset.from_variant(config["variant"], "train",
                                       transforms=train_transforms(**config["augment"]), limit=args.limit)
    val_ds = BeeDataset.from_variant(config["variant"], "val", limit=args.limit)
    train_loader = make_loader(train_ds, config["batch_size"], shuffle=True,
                               num_workers=config["num_workers"], seed=config["seed"])
    val_loader = make_loader(val_ds, config["batch_size"], shuffle=False, num_workers=config["num_workers"])

    # Model, optimizer, lr schedule, mixed precision
    model_args = dict(config["model"])
    model = build_model(**model_args).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, **config["optimizer"])
    lr_factor = lr_schedule(config, len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, best_map, best_epoch, train_time = 1, -1.0, 0, 0.0
    if args.resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        # the saved lr comes from the schedule of the previous session: recompute it with this config
        # (identical unless the schedule changed, e.g. a `restart` added to continue a finished run)
        for group, base_lr in zip(optimizer.param_groups, scheduler.base_lrs):
            group["lr"] = base_lr * lr_factor(scheduler.last_epoch)
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_map, best_epoch, train_time = ckpt["best_map50_95"], ckpt["best_epoch"], ckpt["train_time_s"]
        # map_location=cuda also moved the RNG state to the GPU; set_rng_state needs it on the CPU
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        # keep only the log rows of finished epochs (a crash may have happened mid-epoch)
        rows = [r for r in csv.DictReader(log_path.open()) if int(r["epoch"]) <= ckpt["epoch"]]
        with log_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        # config.yaml keeps the configuration of the first session; this one is used from start_epoch
        (out_dir / "config_resume.yaml").write_text(
            f"# used from epoch {start_epoch} (resumed from last.pt of epoch {ckpt['epoch']})\n"
            + yaml.safe_dump(config, sort_keys=False))
        print(f"Resuming from epoch {start_epoch} (best mAP50-95 {best_map:.4f} at epoch {best_epoch})")
    else:
        (out_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        with log_path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_COLUMNS).writeheader()

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"
    total_params, trainable = count_parameters(model)
    rule = "=" * len(TABLE_HEADER)
    sched = config["scheduler"]
    lr_plan = f"/10 after epochs {', '.join(map(str, sched['lr_steps']))}"
    if sched.get("restart"):
        r = sched["restart"]
        lr_plan += (f"; restart at x{r['factor']:g} after epoch {r['after_epoch']}, "
                    f"/10 after epochs {', '.join(map(str, r['lr_steps']))}")
    print(f"{rule}\n Faster R-CNN ResNet-50 FPN v2 | variant: {config['variant']}\n"
          f" data   {len(train_ds)} train / {len(val_ds)} val images | batch {config['batch_size']} | "
          f"{len(train_loader)} iterations per epoch\n"
          f" model  {trainable / 1e6:.1f}M trainable parameters | device {gpu} | AMP {amp}\n"
          f" run    epochs {start_epoch}-{config['epochs']} | lr {config['optimizer']['lr']} "
          f"({lr_plan})\n"
          f" output {out_dir}\n{rule}\n{TABLE_HEADER}\n{'-' * len(TABLE_HEADER)}", flush=True)

    for epoch in range(start_epoch, config["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, amp,
                                     epoch, config["epochs"])
        val_loss = validation_loss(model, val_loader, device, amp)
        maps = validation_map(model, val_loader, device, amp, config["eval_score_thresh"],
                              config["model"]["box_detections_per_img"])
        epoch_time = time.perf_counter() - epoch_start
        train_time += epoch_time
        gpu_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0

        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
               "val_map50": round(maps["map50"], 5), "val_map50_95": round(maps["map50_95"], 5),
               "lr": float(f"{optimizer.param_groups[0]['lr']:.6g}"), "epoch_time_s": round(epoch_time, 1),
               "gpu_mem_gb": round(gpu_mem, 2)}
        with log_path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_COLUMNS).writerow(row)

        improved = maps["map50_95"] > best_map
        if improved:
            best_map, best_epoch = maps["map50_95"], epoch
            save_atomic({"model": model.state_dict(), "model_args": model_args, "epoch": epoch,
                         "val_map50": maps["map50"], "val_map50_95": maps["map50_95"],
                         "variant": config["variant"]}, best_path)
        save_atomic({"model": model.state_dict(), "model_args": model_args,
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch, "best_map50_95": best_map,
                     "best_epoch": best_epoch, "train_time_s": train_time,
                     "rng": {"torch": torch.get_rng_state()}, "variant": config["variant"]}, last_path)

        print(f"{epoch:>3}/{config['epochs']:<3} | {train_loss:>10.4f} | {val_loss:>8.4f} | {maps['map50']:>6.4f} "
              f"| {maps['map50_95']:>8.4f} | {row['lr']:>7.0e} | {epoch_time:>5.0f}s | {gpu_mem:>5.1f} GB "
              f"| {'* best' if improved else ''}", flush=True)

    info = {
        "model": "fasterrcnn_resnet50_fpn_v2", "variant": config["variant"], "device": gpu, "amp": amp,
        "epochs": config["epochs"], "best_epoch": best_epoch, "best_val_map50_95": round(best_map, 5),
        "train_time_min": round(train_time / 60, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else None,
        "train_images": len(train_ds), "val_images": len(val_ds),
        "params_total": total_params, "params_trainable": trainable, "seed": config["seed"],
        "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version(),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{'=' * len(TABLE_HEADER)}\n Done in {train_time / 60:.1f} min. "
          f"Best val mAP50-95 {best_map:.4f} at epoch {best_epoch} -> best.pt\n"
          f" {out_dir}: best.pt, last.pt, train_log.csv, config.yaml, run_info.json\n"
          f" Curves: python -m common.plot_training {out_dir}\n{'=' * len(TABLE_HEADER)}")


if __name__ == "__main__":
    main()
