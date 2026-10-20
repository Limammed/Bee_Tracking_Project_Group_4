"""Single evaluator for both detectors: predictions.json + ground truth -> all detection metrics.

The SAME code scores YOLOv8 and Faster R-CNN, so their numbers can be compared
(Ultralytics and torchmetrics compute their built-in metrics slightly differently).

    python -m common.eval_detection --pred runs/faster_rcnn/original/val/predictions.json
    python -m common.eval_detection --pred .../test/predictions.json --split test --conf 0.62   # test: threshold from val

Input  predictions.json   [{"image": "bee_001", "bbox": [x1, y1, x2, y2], "score": 0.91}, ...]
                          boxes in original image pixels, ideally every box with score >= 0.001
       ground truth       data/processed/<variant>/labels/<split>/*.txt (YOLO format)
       predict_info.json  optional, next to predictions.json: model facts copied into the metrics

Metrics (COCO definitions, single class "bee"):
    map50, map75, map50_95   area under the precision-recall curve (101 recall points), all
                             confidence thresholds at once; map50_95 = mean over IoU 0.50:0.05:0.95
    precision, recall, f1    at ONE confidence threshold and IoU 0.5. The threshold maximises F1
                             (on val), or is given with --conf (on test: use the one chosen on val)
    tp, fp, fn               counts at that threshold; fp split into duplicate / localization / background

Output (default: the predictions folder):
    metrics_<split>.json   all numbers (+ PR and F1 curves for the comparison plots)
    pr_curve.png           precision-recall at IoU 0.5 and 0.75, chosen operating point
    f1_curve.png           precision, recall and F1 vs confidence threshold
    confusion_matrix.png   TP / FN / FP (TN does not exist in detection)
    examples/              the images with the most errors: TP green, FP red, FN (missed) blue
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.paths import IMAGE_EXTENSIONS, PROCESSED_DIR  # noqa: E402

SPLITS = ("train", "val", "test")
IOU_THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)  # COCO: 0.50, 0.55, ..., 0.95
RECALL_POINTS = np.linspace(0.0, 1.0, 101)  # COCO interpolation
MATCH_IOU = 0.5  # IoU used for precision / recall / F1 / TP / FP / FN
CURVE_POINTS = 101  # samples stored in the json for the comparison plots
COLORS_BGR = {"tp": (0, 200, 0), "fp": (0, 0, 255), "fn": (255, 128, 0)}


# --------------------------------------------------------------------------- loading
def load_ground_truth(variant: str, split: str) -> dict[str, dict]:
    """{image stem: {"path": Path, "boxes": (M, 4) x1 y1 x2 y2 pixels}} from the YOLO labels."""
    image_dir = PROCESSED_DIR / variant / "images" / split
    label_dir = PROCESSED_DIR / variant / "labels" / split
    if not image_dir.is_dir():
        sys.exit(f"{image_dir} not found. Run `python -m common.prepare_dataset` (locally) "
                 "or `python -m common.colab_setup` (Colab) first.")
    gt = {}
    for path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        height, width = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape[:2]
        lines = [l.split() for l in (label_dir / f"{path.stem}.txt").read_text().splitlines() if l.strip()]
        values = np.array([l[1:5] for l in lines], dtype=np.float64).reshape(-1, 4)
        xc, yc, w, h = values.T
        boxes = np.stack([(xc - w / 2) * width, (yc - h / 2) * height,
                          (xc + w / 2) * width, (yc + h / 2) * height], axis=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
        boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
        gt[path.stem] = {"path": path, "boxes": boxes}
    return gt


def load_predictions(path: Path, gt: dict, max_dets: int) -> dict[str, dict]:
    """{image stem: {"boxes": (N, 4), "scores": (N,)}} sorted by score, at most max_dets per image."""
    raw = json.loads(path.read_text())
    unknown = {p["image"] for p in raw} - gt.keys()
    if unknown:
        sys.exit(f"{len(unknown)} predicted image(s) not in this split, e.g. '{sorted(unknown)[0]}'. "
                 "Wrong --split or --variant?")
    preds = {stem: {"boxes": [], "scores": []} for stem in gt}
    for p in raw:
        preds[p["image"]]["boxes"].append(p["bbox"])
        preds[p["image"]]["scores"].append(p["score"])
    for stem, p in preds.items():
        boxes = np.array(p["boxes"], dtype=np.float64).reshape(-1, 4)
        scores = np.array(p["scores"], dtype=np.float64)
        order = np.argsort(-scores, kind="mergesort")[:max_dets]
        preds[stem] = {"boxes": boxes[order], "scores": scores[order]}
    return preds


# --------------------------------------------------------------------------- matching
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, 4) x (M, 4) -> (N, M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match(ious: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy COCO matching. Predictions (rows) are sorted by score; each one takes the
    unmatched ground-truth box it overlaps most, if IoU >= threshold.
    Returns (tp flag per prediction, matched flag per ground-truth box)."""
    n_pred, n_gt = ious.shape
    tp, gt_matched = np.zeros(n_pred, bool), np.zeros(n_gt, bool)
    for i in range(n_pred):
        if gt_matched.all():
            break
        candidates = np.where(gt_matched, -1.0, ious[i])
        j = int(candidates.argmax())
        if candidates[j] >= threshold:
            tp[i], gt_matched[j] = True, True
    return tp, gt_matched


def pr_arrays(scores: np.ndarray, tp: np.ndarray, n_gt: int):
    """Sort all predictions of the split by score -> cumulative precision and recall."""
    order = np.argsort(-scores, kind="mergesort")
    scores, tp = scores[order], tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    return scores, precision, recall


def average_precision(precision: np.ndarray, recall: np.ndarray) -> tuple[float, np.ndarray]:
    """COCO AP: precision made monotone (envelope), sampled at 101 recall points, averaged."""
    if len(precision) == 0:
        return 0.0, np.zeros_like(RECALL_POINTS)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0.0)
    return float(sampled.mean()), sampled


# --------------------------------------------------------------------------- evaluation
def evaluate(gt: dict, preds: dict, conf: float | None) -> dict:
    stems = list(gt)
    n_gt = sum(len(gt[s]["boxes"]) for s in stems)
    ious = {s: box_iou(preds[s]["boxes"], gt[s]["boxes"]) for s in stems}
    all_scores = np.concatenate([preds[s]["scores"] for s in stems]) if stems else np.zeros(0)

    ap, sampled = {}, {}
    for t in IOU_THRESHOLDS:
        tp = np.concatenate([match(ious[s], t)[0] for s in stems])
        _, precision, recall = pr_arrays(all_scores, tp, n_gt)
        ap[float(t)], sampled[float(t)] = average_precision(precision, recall)

    # operating point at IoU 0.5. Greedy matching in score order: keeping only the boxes above
    # a threshold gives exactly a prefix of this sorted list, so one pass covers all thresholds.
    tp50 = np.concatenate([match(ious[s], MATCH_IOU)[0] for s in stems])
    scores, precision, recall = pr_arrays(all_scores, tp50, n_gt)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    if len(scores) == 0:
        k, conf = 0, conf if conf is not None else 0.0
    elif conf is None:
        k = int(f1.argmax()) + 1  # keep the k best boxes
        conf = float(scores[k - 1])
    else:
        k = int((scores >= conf).sum())
    tp = int(round(recall[k - 1] * n_gt)) if k else 0
    fp = k - tp

    # what are the false positives? (at the operating point)
    errors = {"duplicate": 0, "localization": 0, "background": 0}
    per_image = {}
    for s in stems:
        keep = preds[s]["scores"] >= conf
        is_tp, gt_hit = match(ious[s][keep], MATCH_IOU)
        best_iou = ious[s][keep].max(axis=1) if ious[s].shape[1] else np.zeros(int(keep.sum()))
        for flag, iou in zip(is_tp, best_iou):
            if not flag:
                errors["duplicate" if iou >= MATCH_IOU else "localization" if iou >= 0.1 else "background"] += 1
        per_image[s] = {"tp": is_tp, "gt_hit": gt_hit}

    p, r = (precision[k - 1], recall[k - 1]) if k else (0.0, 0.0)
    curve_idx = np.linspace(0, len(scores) - 1, min(CURVE_POINTS, len(scores))).astype(int) if len(scores) else []
    return {
        "metrics": {
            "precision": round(float(p), 4), "recall": round(float(r), 4),
            "f1": round(float(2 * p * r / max(p + r, 1e-12)), 4),
            "map50": round(ap[0.5], 4), "map75": round(ap[0.75], 4),
            "map50_95": round(float(np.mean(list(ap.values()))), 4),
            "tp": tp, "fp": fp, "fn": n_gt - tp, "conf_threshold": round(conf, 4), "match_iou": MATCH_IOU,
            "fp_types": errors,
            "images": len(stems), "gt_boxes": n_gt, "pred_boxes": int(len(all_scores)),
            "ap_per_iou": {f"{t:.2f}": round(v, 4) for t, v in ap.items()},
        },
        "curves": {
            "recall_points": RECALL_POINTS.round(2).tolist(),
            "precision_iou50": sampled[0.5].round(4).tolist(),
            "precision_iou75": sampled[0.75].round(4).tolist(),
            "conf": [round(float(scores[i]), 4) for i in curve_idx],
            "precision_at_conf": [round(float(precision[i]), 4) for i in curve_idx],
            "recall_at_conf": [round(float(recall[i]), 4) for i in curve_idx],
            "f1_at_conf": [round(float(f1[i]), 4) for i in curve_idx],
        },
        "per_image": per_image,
    }


# --------------------------------------------------------------------------- figures
def plot_pr(result: dict, title: str, out: Path) -> None:
    m, c = result["metrics"], result["curves"]
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.plot(c["recall_points"], c["precision_iou50"], label=f"IoU 0.50 (AP {m['map50']:.3f})")
    ax.plot(c["recall_points"], c["precision_iou75"], label=f"IoU 0.75 (AP {m['map75']:.3f})")
    ax.plot(m["recall"], m["precision"], "o", ms=9, color="red",
            label=f"operating point, conf {m['conf_threshold']:.2f}\nP {m['precision']:.3f}  R {m['recall']:.3f}")
    ax.set(title=f"{title}\nPrecision-recall (mAP50-95 {m['map50_95']:.3f})", xlabel="recall", ylabel="precision",
           xlim=(0, 1.01), ylim=(0, 1.01))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_f1(result: dict, title: str, out: Path) -> None:
    m, c = result["metrics"], result["curves"]
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    ax.plot(c["conf"], c["precision_at_conf"], label="precision")
    ax.plot(c["conf"], c["recall_at_conf"], label="recall")
    ax.plot(c["conf"], c["f1_at_conf"], linewidth=2.5, label="F1")
    ax.axvline(m["conf_threshold"], color="red", linestyle="--",
               label=f"chosen conf {m['conf_threshold']:.2f} (F1 {m['f1']:.3f})")
    ax.set(title=f"{title}\nMetrics vs confidence threshold (IoU {MATCH_IOU})", xlabel="confidence threshold",
           ylabel="value", xlim=(0, 1), ylim=(0, 1.01))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(result: dict, title: str, out: Path) -> None:
    m = result["metrics"]
    cells = np.array([[m["tp"], m["fn"]], [m["fp"], np.nan]], dtype=float)
    labels = [[f"TP\n{m['tp']}", f"FN (missed)\n{m['fn']}"], [f"FP\n{m['fp']}", "TN\n(not defined)"]]
    fig, ax = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    ax.imshow(np.nan_to_num(cells, nan=0), cmap="Blues")
    for i in range(2):
        for j in range(2):
            dark = not np.isnan(cells[i, j]) and cells[i, j] > np.nanmax(cells) / 2
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=12, color="white" if dark else "black")
    fp = m["fp_types"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["bee", "background"], yticklabels=["bee", "background"],
           xlabel="predicted", ylabel="ground truth",
           title=f"{title}\nconf {m['conf_threshold']:.2f}, IoU {MATCH_IOU}\nFP = {fp['background']} background "
                 f"+ {fp['localization']} badly placed + {fp['duplicate']} duplicates")
    ax.title.set_fontsize(10)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw_examples(gt: dict, preds: dict, result: dict, out_dir: Path, n: int) -> None:
    """The n images with the most errors (FP + FN): TP green, FP red, missed bees blue."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    conf = result["metrics"]["conf_threshold"]
    errors = {s: int((~r["tp"]).sum() + (~r["gt_hit"]).sum()) for s, r in result["per_image"].items()}
    for rank, stem in enumerate(sorted(errors, key=errors.get, reverse=True)[:n], start=1):
        image = cv2.imread(str(gt[stem]["path"]), cv2.IMREAD_COLOR)
        scale = 2 if image.shape[1] < 500 else 1  # small tiles are enlarged to stay readable
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        keep = preds[stem]["scores"] >= conf
        r = result["per_image"][stem]
        for box, ok in zip(preds[stem]["boxes"][keep], r["tp"]):
            x1, y1, x2, y2 = (int(v * scale) for v in box)
            cv2.rectangle(image, (x1, y1), (x2, y2), COLORS_BGR["tp" if ok else "fp"], 2)
        for box, hit in zip(gt[stem]["boxes"], r["gt_hit"]):
            if not hit:
                x1, y1, x2, y2 = (int(v * scale) for v in box)
                cv2.rectangle(image, (x1, y1), (x2, y2), COLORS_BGR["fn"], 2)
        # caption in a strip above the image: name, counts and the colour code
        strip = np.full((52, image.shape[1], 3), 255, np.uint8)
        cv2.putText(strip, f"{stem}  conf >= {conf:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        x = 6
        for key, n_err in (("tp", int(r["tp"].sum())), ("fp", int((~r["tp"]).sum())),
                           ("fn", int((~r["gt_hit"]).sum()))):
            label = f"{key.upper()} {n_err}"
            cv2.putText(strip, label, (x, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS_BGR[key], 2)
            x += cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0] + 18
        image = np.vstack([strip, image])
        cv2.imwrite(str(out_dir / f"{rank:02d}_{stem}.jpg"), image)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, required=True, help="predictions.json")
    parser.add_argument("--split", choices=SPLITS, help="default: from predict_info.json, else val")
    parser.add_argument("--variant", choices=("original", "filtered"),
                        help="ground-truth folder (default: from predict_info.json, else original)")
    parser.add_argument("--conf", type=float, help="fixed confidence threshold (default: the one maximising F1). "
                                                    "REQUIRED on test: use the threshold chosen on val")
    parser.add_argument("--max-dets", type=int, default=300, help="max boxes per image (COCO style)")
    parser.add_argument("--examples", type=int, default=6, help="number of example images to draw")
    parser.add_argument("--out", type=Path, help="output folder (default: the predictions folder)")
    args = parser.parse_args()

    info_file = args.pred.parent / "predict_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    split = args.split or info.get("split", "val")
    variant = args.variant or info.get("variant", "original")
    if split == "test" and args.conf is None:
        sys.exit("On the test split the confidence threshold must come from val: add --conf <conf_threshold "
                 "of metrics_val.json>. Nothing may be tuned on test.")
    out = args.out or args.pred.parent
    out.mkdir(parents=True, exist_ok=True)

    gt = load_ground_truth(variant, split)
    preds = load_predictions(args.pred, gt, args.max_dets)
    result = evaluate(gt, preds, args.conf)

    m = result["metrics"]
    title = f"{info.get('model', 'model')} | {variant} | {split}"
    metrics = {"model": info.get("model"), "variant": variant, "split": split, **m,
               "conf_selection": "fixed (--conf)" if args.conf is not None else "max F1 on this split",
               **{k: v for k, v in info.items() if k not in ("model", "variant", "split")},
               "curves": result["curves"]}
    (out / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_pr(result, title, out / "pr_curve.png")
    plot_f1(result, title, out / "f1_curve.png")
    plot_confusion(result, title, out / "confusion_matrix.png")
    if args.examples:
        draw_examples(gt, preds, result, out / "examples", args.examples)

    fp = m["fp_types"]
    print(f"{title}: {m['images']} images, {m['gt_boxes']} bees, {m['pred_boxes']} predicted boxes\n"
          f"  mAP50-95 {m['map50_95']:.4f}   mAP50 {m['map50']:.4f}   mAP75 {m['map75']:.4f}\n"
          f"  at conf {m['conf_threshold']:.3f} ({metrics['conf_selection']}): precision {m['precision']:.4f}  "
          f"recall {m['recall']:.4f}  F1 {m['f1']:.4f}\n"
          f"  TP {m['tp']}  FP {m['fp']} (background {fp['background']}, badly placed {fp['localization']}, "
          f"duplicates {fp['duplicate']})  FN {m['fn']}\n"
          f"-> {out}: metrics_{split}.json, pr_curve.png, f1_curve.png, confusion_matrix.png"
          f"{', examples/' if args.examples else ''}")


if __name__ == "__main__":
    main()
