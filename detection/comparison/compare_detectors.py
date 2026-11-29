"""Compare detectors on the validation split -> table (.md, .csv) + figure.

Inputs, one per model (the FIRST one is the reference for the Δ columns):
    metrics_val.json     written by common/eval_detection.py (shared evaluator), or
    final_metrics.csv    Ultralytics export (row split=val); args.yaml and results.csv next to it
                         give the training facts. Marked "Ultralytics" in the table: its numbers are
                         computed with the same principles (COCO 101-point AP, F1-optimal threshold)
                         but not by the same code.

Only use val metrics here: the test set is for the selected model only.

    python -m detection.comparison.compare_detectors \\
        detection/faster_rcnn/results/val_80ep/original_80ep/metrics_val.json \\
        detection/yolo_model/results/original/yolov8n_bee/final_metrics.csv \\
        --labels "Faster R-CNN R50-FPN v2" "YOLOv8n" \\
        --speed - "13.2@Tesla T4" \\
        --train-logs detection/faster_rcnn/results/train_result/original/80ep_full/train_log.csv \\
                     detection/yolo_model/results/original/yolov8n_bee/results.csv \\
        --name detectors_original_val --title "Faster R-CNN vs YOLOv8n on val (original images)"

--speed     per model, "-" = keep the value of the file, or "MS@DEVICE" (e.g. "13.2@Tesla T4")
--train-logs  per model, train_log.csv / results.csv -> val mAP50-95 per epoch in the figure

Outputs:
    <out>/<name>.md, <out>/<name>.csv     (default out: detection/comparison/results)
    <out>/<name>.png and report/figures/<name>.png
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.paths import REPO_ROOT, REPORT_FIGURES_DIR  # noqa: E402
from common.plot_training import Run  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "detection" / "comparison" / "results"
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")
# (key, column title, digits); digits None = text
COLUMNS = (("map50_95", "mAP50-95", 3), ("map50", "mAP50", 3), ("map75", "mAP75", 3),
           ("precision", "Precision", 3), ("recall", "Recall", 3), ("f1", "F1", 3),
           ("conf_threshold", "Conf.", 2), ("tp", "TP", 0), ("fp", "FP", 0), ("fn", "FN", 0),
           ("inference_ms", "Inference ms/img", 1), ("device", "Inference device", None),
           ("evaluator", "Evaluator", None))
BAR_METRICS = ("map50_95", "map50", "precision", "recall", "f1")
BAR_NAMES = ("mAP50-95", "mAP50", "Precision", "Recall", "F1")


# --------------------------------------------------------------------------- loading
def load_shared(path: Path) -> dict:
    m = json.loads(path.read_text())
    m["evaluator"] = "shared (eval_detection.py)"
    gpu = m.get("gpu") or ""
    m["device"] = gpu if gpu and "x86" not in gpu and "arm" not in gpu.lower() else "CPU"
    return m


def load_ultralytics(path: Path) -> dict:
    """final_metrics.csv (split,precision,recall,F1,mAP50,mAP50-95) + args.yaml + results.csv."""
    rows = {r["split"]: r for r in csv.DictReader(path.open())}
    if "val" not in rows:
        raise ValueError(f"{path}: no 'val' row")
    v = rows["val"]
    m = {"split": "val", "evaluator": "Ultralytics val()", "device": None, "inference_ms": None,
         "precision": float(v["precision"]), "recall": float(v["recall"]), "f1": float(v["F1"]),
         "map50": float(v["mAP50"]), "map50_95": float(v["mAP50-95"])}
    args_file = path.parent / "args.yaml"
    if args_file.exists():
        import yaml
        args = yaml.safe_load(args_file.read_text())
        m.update(model=Path(str(args.get("model", "yolo"))).stem, epochs=args.get("epochs"),
                 batch=args.get("batch"), imgsz=args.get("imgsz"), optimizer=args.get("optimizer"),
                 seed=args.get("seed"))
    log = path.parent / "results.csv"
    if log.exists():
        rows = [{k.strip(): x for k, x in r.items()} for r in csv.DictReader(log.open())]
        m["train_time_min"] = round(float(rows[-1]["time"]) / 60, 1)
        best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        m["best_epoch"] = int(float(best["epoch"]))
    return m


def load(path: Path, label: str | None, speed: str | None) -> dict:
    m = load_ultralytics(path) if path.suffix == ".csv" else load_shared(path)
    if m.get("split") == "test":
        print(f"WARNING: {path} is a TEST result. Models must be compared and selected on val.")
    if speed and speed != "-":
        ms, _, device = speed.partition("@")
        m["inference_ms"], m["device"] = float(ms), device or m.get("device")
    m["label"] = label or f"{m.get('model', '?')} {m.get('variant', '')}".strip()
    m["source"] = str(path.relative_to(REPO_ROOT) if path.is_absolute() and REPO_ROOT in path.parents else path)
    return m


# --------------------------------------------------------------------------- table
def fmt(value, digits) -> str:
    if value is None:
        return "-"
    if digits is None:
        return str(value)
    return f"{value:.{digits}f}" if digits else str(int(value))


def table(runs: list[dict], title: str) -> tuple[str, list[dict]]:
    ref = runs[0]
    best = max(runs, key=lambda r: r["map50_95"])
    lines = [f"# {title}", "",
             "Validation split: the same 148 images for both models (shared split). Precision / recall / F1 "
             "at IoU 0.5 and the confidence threshold that maximises F1. Δ = difference with the first row.", "",
             "| Model | " + " | ".join(t for _, t, _ in COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    rows = []
    for r in runs:
        cells = []
        for key, _, digits in COLUMNS:
            cell = fmt(r.get(key), digits)
            if r is not ref and key in BAR_METRICS and r.get(key) is not None:
                cell += f" ({r[key] - ref[key]:+.3f})"
            cells.append(f"**{cell}**" if key == "map50_95" and r is best else cell)
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        rows.append({"model": r["label"], **{k: r.get(k) for k, _, _ in COLUMNS},
                     "epochs": r.get("epochs"), "best_epoch": r.get("best_epoch"),
                     "train_time_min": r.get("train_time_min"), "source": r["source"]})

    lines += ["", "## Training", "", "| Model | Epochs (best) | Training time (min) | Source |", "|---|---|---|---|"]
    for r in runs:
        lines.append(f"| {r['label']} | {fmt(r.get('epochs'), 0)} ({fmt(r.get('best_epoch'), 0)}) "
                     f"| {fmt(r.get('train_time_min'), 1)} | `{r['source']}` |")
    fp_lines = [f"- **{r['label']}**: FP = {r['fp_types']['background']} background + "
                f"{r['fp_types']['localization']} badly placed + {r['fp_types']['duplicate']} duplicates"
                for r in runs if "fp_types" in r]
    if fp_lines:
        lines += ["", "## False positives (shared evaluator only)", "", *fp_lines]
    if len({r["evaluator"] for r in runs}) > 1:
        lines += ["", "> Evaluators differ between rows: differences below ~0.01 are not meaningful."]
    lines += ["", f"Highest val mAP50-95: **{best['label']}** ({best['map50_95']:.4f})."]
    return "\n".join(lines) + "\n", rows


# --------------------------------------------------------------------------- figure
def figure(runs: list[dict], logs: list[Run] | None, title: str, out: Path) -> None:
    n = 2 if logs else 1
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 5.2), constrained_layout=True, squeeze=False)
    fig.suptitle(title, fontsize=13)
    ax_bar = axes[0, 0]
    width = 0.8 / len(runs)
    for i, (r, color) in enumerate(zip(runs, COLORS)):
        xs = [k + (i - (len(runs) - 1) / 2) * width for k in range(len(BAR_METRICS))]
        values = [r[m] for m in BAR_METRICS]
        bars = ax_bar.bar(xs, values, width=width, color=color, label=f"{r['label']} ({r['evaluator'].split()[0]})")
        ax_bar.bar_label(bars, labels=[f"{v:.3f}" for v in values], fontsize=8, padding=2)
    ax_bar.set_xticks(range(len(BAR_METRICS)), BAR_NAMES)
    ax_bar.set(title="Validation metrics (P / R / F1 at the F1-optimal threshold)", ylim=(0, 1.12))
    ax_bar.legend(fontsize=9, loc="upper center", ncol=len(runs))
    ax_bar.grid(alpha=0.3, axis="y")

    if logs:
        ax = axes[0, 1]
        for r, log, color in zip(runs, logs, COLORS):
            d, b = log.data, log.best_index
            ax.plot(log.epochs, d["val_map50_95"], "-", color=color, label=f"{r['label']} (best {d['val_map50_95'][b]:.3f}, epoch {log.epochs[b]})")
            ax.plot(log.epochs[b], d["val_map50_95"][b], "*", ms=14, color=color, markeredgecolor="black")
        ax.set(title="Val mAP50-95 during training (each framework's own metric)", xlabel="epoch",
               ylabel="mAP50-95", ylim=(0, 0.7))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("metrics", nargs="+", type=Path, help="metrics_val.json or Ultralytics final_metrics.csv")
    parser.add_argument("--labels", nargs="+", help="one display name per model")
    parser.add_argument("--speed", nargs="+", help='per model: "-" or "MS@DEVICE"')
    parser.add_argument("--train-logs", nargs="+", type=Path, help="per model: train_log.csv or results.csv")
    parser.add_argument("--name", default="comparison_val")
    parser.add_argument("--title", default="Detector comparison on val")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    for opt in ("labels", "speed", "train_logs"):
        if getattr(args, opt) and len(getattr(args, opt)) != len(args.metrics):
            parser.error(f"--{opt.replace('_', '-')} needs one value per model")

    n = len(args.metrics)
    runs = [load(p, label, speed) for p, label, speed in
            zip(args.metrics, args.labels or [None] * n, args.speed or [None] * n)]
    logs = [Run(p) for p in args.train_logs] if args.train_logs else None

    markdown, rows = table(runs, args.title)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.md").write_text(markdown)
    with open(args.out / f"{args.name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure(runs, logs, args.title, args.out / f"{args.name}.png")
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.out / f"{args.name}.png", REPORT_FIGURES_DIR / f"{args.name}.png")
    print(markdown)
    print(f"-> {args.out / args.name}.md / .csv / .png (+ report/figures/{args.name}.png)")


if __name__ == "__main__":
    main()
