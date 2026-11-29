"""Feasibility check of the pre-tracker mask (CLAHE -> LMSF + Otsu -> morphology), before building the pipeline.

    python tracking/alternative/feasibility_check.py

Question: can the mask correct YOLO's boxes well enough to help ByteTrack (fewer missed bees, fewer
false boxes -> fewer ID switches)? Measured against the labels on 20 labelled frames taken from the
FIRST half of the video (labels 0-149 = the tuning half; labels 150-304 stay untouched for the final test).

For each mask setting (small grid):
    coverage          share of labelled bees whose box is >= 30 % bee pixels in the mask
    blob boxes        mask blobs used as boxes, matched 1-to-1 to the labels: recall / precision at IoU 0.5
    merged blobs      share of blobs that hold 2+ labelled bees (touching bees -> one blob)
    false blobs       blobs with no labelled bee, per frame
    missed bees       labelled bees YOLO misses (no box at IoU 0.5, conf 0.25 = the tracking setting):
                      share the mask covers / turns into a usable box (IoU 0.5)
    add step          blobs with no YOLO box nearby (IoU < 0.3) = boxes the pipeline would ADD:
                      how many are real missed bees vs false
    remove step       YOLO boxes with < 10 % bee pixels = boxes the pipeline would REMOVE:
                      how many are false boxes vs real bees
Reference without any filter: YOLO's own low-score boxes (conf 0.05-0.25) on the same missed bees.

Output: tracking/alternative/results/feasibility/
    configs.csv            every setting
    summary.md             the numbers + verdict
    pipeline_steps.png     the 5 steps on a crop of one frame (best setting)
    missed_bees.png        crops of bees YOLO misses, with the mask
"""
import argparse
import csv
import itertools
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from mask_pipeline import RESULTS_DIR, MaskConfig, compute_mask
from tracking_common import CONF, IMGSZ, MODEL_PATH, VIDEO_PATH, iou_matrix, load_gt, load_mapping

OUT = RESULTS_DIR / "feasibility"
N_FRAMES = 20
TUNE_LABELS = 150          # labels 0-149 = tuning half
LOW_CONF = 0.05
COVER_FILL = 0.30          # a bee is "covered" when >= 30 % of its box is mask
REMOVE_FILL = 0.10         # a YOLO box with < 10 % mask would be removed
GRID = {"use_clahe": [True, False], "lmsf_kernel": [51, 101, 151, 201], "morph": [(3, 5), (5, 9)]}


def match(a: np.ndarray, b: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """1-to-1 Hungarian matching at IoU >= thr. Returns matched flags for a and for b."""
    ma, mb = np.zeros(len(a), bool), np.zeros(len(b), bool)
    if len(a) and len(b):
        iou = iou_matrix(a, b)
        r, c = linear_sum_assignment(-iou)
        ok = iou[r, c] >= thr
        ma[r[ok]], mb[c[ok]] = True, True
    return ma, mb


def box_fill(mask: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = []
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
        out.append(mask[y1:y2, x1:x2].mean() if x2 > x1 and y2 > y1 else 0.0)
    return np.array(out)


def blob_of_bee(labels: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Blob id holding each labelled bee (most frequent blob in the central half of its box), 0 = none."""
    out = []
    for x1, y1, x2, y2 in boxes:
        cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
        patch = labels[max(int(cy - hh), 0):int(cy + hh) + 1, max(int(cx - hw), 0):int(cx + hw) + 1]
        ids = patch[patch > 0]
        out.append(np.bincount(ids).argmax() if len(ids) else 0)
    return np.array(out, int)


def load_frames() -> tuple[list[int], dict, dict]:
    """Sample frames, their images, labels and YOLO boxes (conf >= LOW_CONF, with scores)."""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gt = load_gt(width, height)
    step, offset = load_mapping()
    labels_k = np.linspace(0, TUNE_LABELS - 1, N_FRAMES).round().astype(int)
    frames = [int(step * k + offset) for k in labels_k]
    model = YOLO(str(MODEL_PATH))
    data = {}
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        assert ok, f
        r = model.predict(img, imgsz=IMGSZ, conf=LOW_CONF, verbose=False)[0].boxes
        data[f] = {"img": img, "gt": gt[f], "yolo": r.xyxy.numpy(), "score": r.conf.numpy()}
    cap.release()
    return frames, data


def measure(cfg: MaskConfig, frames: list[int], data: dict) -> dict:
    s = dict.fromkeys(["gt", "covered", "blobs", "blob_tp", "blobs_with_bee", "merged", "bees_in_merged",
                       "false_blobs", "missed", "missed_covered", "missed_blob_box", "missed_low_yolo",
                       "added", "added_true", "added_false", "yolo", "yolo_fp", "removed", "removed_fp",
                       "removed_tp"], 0)
    thresholds = []
    for f in frames:
        d = data[f]
        g = d["gt"]
        yolo = d["yolo"][d["score"] >= CONF]
        low = d["yolo"][d["score"] < CONF]
        m = compute_mask(d["img"], cfg)
        thresholds.append(m["threshold"])
        blobs = m["blobs"]

        s["gt"] += len(g)
        s["covered"] += int((box_fill(m["mask"], g) >= COVER_FILL).sum())
        gt_hit, blob_hit = match(g, blobs, 0.5)
        s["blobs"] += len(blobs)
        s["blob_tp"] += int(blob_hit.sum())

        owner = blob_of_bee(m["labels"], g)               # blob holding each bee
        per_blob = np.bincount(owner[owner > 0], minlength=len(blobs) + 1)[1:]
        s["blobs_with_bee"] += int((per_blob >= 1).sum())
        s["merged"] += int((per_blob >= 2).sum())
        s["bees_in_merged"] += int(per_blob[per_blob >= 2].sum())
        near_bee = iou_matrix(blobs, g).max(1) >= 0.1 if len(g) and len(blobs) else np.zeros(len(blobs), bool)
        s["false_blobs"] += int(((per_blob == 0) & ~near_bee).sum())

        # bees YOLO misses at the tracking setting (conf 0.25)
        yolo_hit, yolo_tp = match(g, yolo, 0.5)
        missed = g[~yolo_hit]
        s["missed"] += len(missed)
        s["missed_covered"] += int((box_fill(m["mask"], missed) >= COVER_FILL).sum())
        s["missed_blob_box"] += int(match(missed, blobs, 0.5)[0].sum())
        s["missed_low_yolo"] += int(match(missed, low, 0.5)[0].sum())

        # add step: blobs far from every YOLO box
        far = iou_matrix(blobs, yolo).max(1) < 0.3 if len(yolo) and len(blobs) else np.ones(len(blobs), bool)
        added = blobs[far]
        s["added"] += len(added)
        add_true = match(added, missed, 0.5)[0]
        s["added_true"] += int(add_true.sum())
        s["added_false"] += int((iou_matrix(added, g).max(1) < 0.3).sum() if len(g) and len(added) else len(added))

        # remove step: YOLO boxes with almost no mask
        s["yolo"] += len(yolo)
        s["yolo_fp"] += int((~yolo_tp).sum())
        removed = box_fill(m["mask"], yolo) < REMOVE_FILL
        s["removed"] += int(removed.sum())
        s["removed_fp"] += int((removed & ~yolo_tp).sum())
        s["removed_tp"] += int((removed & yolo_tp).sum())

    r = lambda a, b: round(a / b, 3) if b else 0.0  # noqa: E731
    n = len(frames)
    return {"setting": cfg.name(), **{k: v for k, v in cfg.as_dict().items()},
            "coverage": r(s["covered"], s["gt"]),
            "blob_recall": r(s["blob_tp"], s["gt"]), "blob_precision": r(s["blob_tp"], s["blobs"]),
            "blob_f1": r(2 * s["blob_tp"], s["gt"] + s["blobs"]),
            "merged_blob_share": r(s["merged"], s["blobs_with_bee"]),
            "bees_in_merged_share": r(s["bees_in_merged"], s["gt"]),
            "false_blobs_per_frame": round(s["false_blobs"] / n, 1),
            "missed_per_frame": round(s["missed"] / n, 1),
            "missed_covered": r(s["missed_covered"], s["missed"]),
            "missed_blob_box": r(s["missed_blob_box"], s["missed"]),
            "missed_low_yolo": r(s["missed_low_yolo"], s["missed"]),
            "added_per_frame": round(s["added"] / n, 1),
            "added_true_share": r(s["added_true"], s["added"]),
            "added_false_share": r(s["added_false"], s["added"]),
            "yolo_fp_per_frame": round(s["yolo_fp"] / n, 1),
            "removed_per_frame": round(s["removed"] / n, 1),
            "removed_fp": s["removed_fp"], "removed_tp": s["removed_tp"], "yolo_fp": s["yolo_fp"],
            "otsu_mean": round(float(np.mean(thresholds)), 1), "otsu_std": round(float(np.std(thresholds)), 2),
            "otsu_min": min(thresholds), "otsu_max": max(thresholds), "_counts": s}


def crop_box(frame_data: dict, size=(720, 450)) -> tuple[int, int, int, int]:
    """Crop with many bees YOLO misses (for the figures)."""
    g, yolo = frame_data["gt"], frame_data["yolo"][frame_data["score"] >= CONF]
    missed = g[~match(g, yolo, 0.5)[0]]
    h, w = frame_data["img"].shape[:2]
    pts = missed if len(missed) else g
    best, best_n = (0, 0), -1
    for x0 in range(0, w - size[0] + 1, 60):
        for y0 in range(0, h - size[1] - 84 + 1, 60):            # avoid the bottom band
            cx, cy = (pts[:, 0] + pts[:, 2]) / 2, (pts[:, 1] + pts[:, 3]) / 2
            n = int(((cx > x0 + 40) & (cx < x0 + size[0] - 40) & (cy > y0 + 40) & (cy < y0 + size[1] - 40)).sum())
            if n > best_n:
                best, best_n = (x0, y0), n
    return best[0], best[1], best[0] + size[0], best[1] + size[1]


def draw_boxes(ax, boxes, x0, y0, color, ls="-", lw=1.4):
    import matplotlib.patches as patches

    for x1, y1, x2, y2 in boxes:
        ax.add_patch(patches.Rectangle((x1 - x0, y1 - y0), x2 - x1, y2 - y1, fill=False, ec=color, lw=lw, ls=ls))


def figures(cfg: MaskConfig, frames: list[int], data: dict) -> tuple[int, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    GREEN, BLUE, RED, ORANGE = "#1baf7a", "#2a78d6", "#d6402a", "#eb6834"
    counts = []
    for f in frames:
        d = data[f]
        counts.append((~match(d["gt"], d["yolo"][d["score"] >= CONF], 0.5)[0]).sum())
    f = frames[int(np.argmax(counts))]
    d = data[f]
    m = compute_mask(d["img"], cfg, keep_steps=True)
    x0, y0, x1, y1 = crop_box(d)
    sl = (slice(y0, y1), slice(x0, x1))
    yolo = d["yolo"][d["score"] >= CONF]
    missed = d["gt"][~match(d["gt"], yolo, 0.5)[0]]

    lm = m["lmsf"][sl].astype(float)
    panels = [("1. Raw frame", m["gray"][sl], "gray", None),
              ("2. CLAHE", m["base"][sl], "gray", None),
              (f"3. LMSF (local mean {cfg.lmsf_kernel} px − image)", lm, "magma", (0, max(np.percentile(lm, 99.5), 1))),
              (f"4. Otsu threshold (t = {m['threshold']:.0f})", m["otsu"][sl], "gray", None),
              (f"5. Morphology (open {cfg.open_radius}, close {cfg.close_radius}, ≥ {cfg.min_area} px)",
               m["mask"][sl], "gray", None),
              ("6. Mask vs labels and YOLO", m["gray"][sl], "gray", None)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.9), facecolor="white", layout="constrained")
    for ax, (title, im, cmap, lim) in zip(axes.flat, panels):
        ax.imshow(im, cmap=cmap, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None, interpolation="nearest")
        ax.set_title(title, fontsize=10, loc="left", color="#0b0b0b")
        ax.set_xticks([]), ax.set_yticks([])
    ax = axes.flat[5]
    overlay = np.zeros((*m["mask"][sl].shape, 4))
    overlay[m["mask"][sl]] = (0.92, 0.41, 0.2, 0.45)
    ax.imshow(overlay)
    draw_boxes(ax, d["gt"], x0, y0, GREEN, "--")
    draw_boxes(ax, yolo, x0, y0, BLUE)
    draw_boxes(ax, missed, x0, y0, RED, "-", 2.4)
    ax.set_xlim(0, x1 - x0), ax.set_ylim(y1 - y0, 0)
    handles = [Line2D([], [], color=GREEN, ls="--", label="label"), Line2D([], [], color=BLUE, label="YOLO box (conf ≥ 0.25)"),
               Line2D([], [], color=RED, lw=2.4, label="bee missed by YOLO"),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.45, label="mask")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=10)
    fig.suptitle(f"Pre-tracker mask, step by step (video frame {f}, crop {x1 - x0}×{y1 - y0} px)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(OUT / "pipeline_steps.png", dpi=150, facecolor="white")
    plt.close(fig)

    # crops of missed bees (all sample frames), with the mask outline
    crops = []
    for f2 in frames:
        d2 = data[f2]
        y2 = d2["yolo"][d2["score"] >= CONF]
        mm = compute_mask(d2["img"], cfg)
        for b in d2["gt"][~match(d2["gt"], y2, 0.5)[0]]:
            crops.append((f2, b, mm["mask"], d2["img"], box_fill(mm["mask"], b[None])[0],
                          match(b[None], mm["blobs"], 0.5)[0][0], match(b[None], d2["yolo"][d2["score"] < CONF], 0.5)[0][0]))
    rng = np.random.default_rng(0)
    pick = [crops[i] for i in sorted(rng.choice(len(crops), min(24, len(crops)), replace=False))]
    fig, axes = plt.subplots(3, 8, figsize=(16, 6.6), facecolor="white")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (f2, b, mask, img, fill, blob_ok, low_ok) in zip(axes.flat, pick):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        X0, Y0 = int(max(cx - 60, 0)), int(max(cy - 60, 0))
        X1, Y1 = int(min(X0 + 120, img.shape[1])), int(min(Y0 + 120, img.shape[0]))
        ax.imshow(cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY), cmap="gray")
        ax.contour(mask[Y0:Y1, X0:X1], levels=[0.5], colors=[ORANGE], linewidths=1.2)
        draw_boxes(ax, b[None], X0, Y0, GREEN, "--")
        ax.set_title(f"fill {fill:.0%}  blob {'✓' if blob_ok else '✗'}  low-YOLO {'✓' if low_ok else '✗'}",
                     fontsize=7.5, color="#52514e")
    fig.suptitle("Bees YOLO misses (conf 0.25): label (green), mask outline (orange); "
                 "✓ = recovered as a box at IoU 0.5 by the mask blob / by a YOLO box with conf 0.05-0.25",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "missed_bees.png", dpi=150, facecolor="white")
    plt.close(fig)
    return f, f"crop x {x0}-{x1}, y {y0}-{y1}"


def main() -> None:
    argparse.ArgumentParser(description=__doc__,  # --help prints the description; no options
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frames, data = load_frames()
    print(f"{len(frames)} labelled frames (labels 0-{TUNE_LABELS - 1}, tuning half): video frames {frames}")
    rows = []
    for clahe_on, k, (o, c) in itertools.product(GRID["use_clahe"], GRID["lmsf_kernel"], GRID["morph"]):
        rows.append(measure(MaskConfig(use_clahe=clahe_on, lmsf_kernel=k, open_radius=o, close_radius=c), frames, data))
        print(f"  {rows[-1]['setting']:<24} coverage {rows[-1]['coverage']:.3f}  blob F1 {rows[-1]['blob_f1']:.3f}  "
              f"missed->blob box {rows[-1]['missed_blob_box']:.3f}  added true {rows[-1]['added_true_share']:.3f}")

    cols = [k for k in rows[0] if not k.startswith("_")]
    with (OUT / "configs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    best = max(rows, key=lambda r: r["blob_f1"])
    cfg = MaskConfig(**{k: best[k] for k in MaskConfig.__dataclass_fields__})
    fig_frame, crop = figures(cfg, frames, data)
    (OUT / "best_setting.json").write_text(json.dumps({**cfg.as_dict(), "selected_by": "blob_f1",
                                                       "frames": frames, "counts": best["_counts"]}, indent=2))
    print(json.dumps({k: best[k] for k in cols}, indent=2))
    print(f"figures: frame {fig_frame}, {crop}")


if __name__ == "__main__":
    main()
