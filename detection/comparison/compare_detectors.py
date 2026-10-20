"""Compare models from their metrics_val.json (written by common/eval_detection.py).

Works for any set of runs evaluated by the shared evaluator: original vs filtered of one
detector (filter experiment), or YOLOv8 vs Faster R-CNN (model selection). The FIRST file is
the reference for the differences. Only use val metrics here: the test set is for the
selected model only (evaluate_test.py).

    python -m detection.comparison.compare_detectors \\
        detection/faster_rcnn/results/val/original/metrics_val.json \\
        detection/faster_rcnn/results/val/filtered/metrics_val.json \\
        --labels "No filter" "CLAHE" --name frcnn_filter_val --title "Faster R-CNN on val: CLAHE vs no filter" \\
        --out detection/faster_rcnn/results/val

Outputs:
    <out>/<name>.md, <out>/<name>.csv     table (all metrics, Δ vs the reference, selected model)
    report/figures/<name>.png             PR curves, F1 vs confidence, metric bars
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.paths import REPO_ROOT, REPORT_FIGURES_DIR  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "detection" / "comparison" / "results"
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red")
# (key in metrics json, column title, digits); the first one is the selection criterion
COLUMNS = (("map50_95", "mAP50-95", 3), ("map50", "mAP50", 3), ("map75", "mAP75", 3),
           ("precision", "Precision", 3), ("recall", "Recall", 3), ("f1", "F1", 3),
           ("conf_threshold", "Conf. threshold", 2), ("tp", "TP", 0), ("fp", "FP", 0), ("fn", "FN", 0),
           ("inference_ms", "Inference (ms/img)", 1))
BAR_METRICS = ("map50_95", "map50", "precision", "recall", "f1")


def load(path: Path, label: str | None) -> dict:
    metrics = json.loads(path.read_text())
    if metrics.get("split") == "test":
        print(f"WARNING: {path} is a TEST result. Models must be compared and selected on val.")
    metrics["label"] = label or f"{metrics.get('model', '?')} {metrics.get('variant', '')}".strip()
    return metrics


def fmt(value, digits: int) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if digits else str(int(value))


def table(runs: list[dict], title: str) -> tuple[str, list[dict]]:
    ref = runs[0]
    best = max(runs, key=lambda r: r["map50_95"])
    header = "| Model | " + " | ".join(t for _, t, _ in COLUMNS) + " |"
    lines = [f"# {title}", "",
             f"Validation set ({ref.get('images', '?')} images, {ref.get('gt_boxes', '?')} bees). "
             f"Precision / recall / F1 at IoU {ref.get('match_iou', 0.5)} and the confidence threshold that "
             "maximises F1 on val. Δ = difference with the first row.", "",
             header, "|---" * (len(COLUMNS) + 1) + "|"]
    rows = []
    for r in runs:
        cells = []
        for key, _, digits in COLUMNS:
            cell = fmt(r.get(key), digits)
            if r is not ref and key in BAR_METRICS and r.get(key) is not None:
                cell += f" ({r[key] - ref[key]:+.3f})"
            cells.append(f"**{cell}**" if key == "map50_95" and r is best else cell)
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        rows.append({"model": r["label"], **{key: r.get(key) for key, _, _ in COLUMNS},
                     "split": r.get("split"), "variant": r.get("variant")})

    fp_lines = [f"- **{r['label']}**: FP = {r['fp_types']['background']} background + "
                f"{r['fp_types']['localization']} badly placed + {r['fp_types']['duplicate']} duplicates"
                for r in runs if "fp_types" in r]
    gap = best["map50_95"] - min(r["map50_95"] for r in runs)
    lines += ["", "## False positives", "", *fp_lines, "", "## Selection", "",
              f"- Highest val mAP50-95: **{best['label']}** ({best['map50_95']:.4f}); "
              f"largest gap between models {gap:.4f} ({100 * gap / best['map50_95']:.1f} %).",
              "- A gap below about 0.01 is within training noise (one run per setting): then prefer the "
              "simpler / faster model.",
              "- The selected model is then evaluated ONCE on test, with the confidence threshold above."]
    return "\n".join(lines) + "\n", rows


def figure(runs: list[dict], title: str, out: Path) -> None:
    fig, (ax_pr, ax_f1, ax_bar) = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    fig.suptitle(title, fontsize=13)
    for r, color in zip(runs, COLORS):
        c = r["curves"]
        ax_pr.plot(c["recall_points"], c["precision_iou50"], color=color, label=f"{r['label']} IoU 0.50 (AP {r['map50']:.3f})")
        ax_pr.plot(c["recall_points"], c["precision_iou75"], "--", color=color, label=f"{r['label']} IoU 0.75 (AP {r['map75']:.3f})")
        ax_pr.plot(r["recall"], r["precision"], "o", ms=8, color=color, markeredgecolor="black")
        ax_f1.plot(c["conf"], c["f1_at_conf"], color=color, label=f"{r['label']} (max F1 {r['f1']:.3f})")
        ax_f1.axvline(r["conf_threshold"], color=color, linestyle=":", linewidth=1.5)
    ax_pr.set(title="Precision-recall (● = operating point)", xlabel="recall", ylabel="precision",
              xlim=(0, 1.01), ylim=(0, 1.01))
    ax_f1.set(title="F1 vs confidence threshold (dotted = chosen)", xlabel="confidence threshold", ylabel="F1",
              xlim=(0, 1), ylim=(0, 1.01))

    width = 0.8 / len(runs)
    for i, (r, color) in enumerate(zip(runs, COLORS)):
        xs = [k + (i - (len(runs) - 1) / 2) * width for k in range(len(BAR_METRICS))]
        values = [r[m] for m in BAR_METRICS]
        bars = ax_bar.bar(xs, values, width=width, color=color, label=r["label"])
        ax_bar.bar_label(bars, labels=[f"{v:.3f}" for v in values], fontsize=8, padding=2)
    ax_bar.set_xticks(range(len(BAR_METRICS)), ["mAP50-95", "mAP50", "Precision", "Recall", "F1"])
    ax_bar.set(title="Validation metrics", ylim=(0, 1.15))
    ax_bar.legend(fontsize=8, loc="upper center", ncol=len(runs))
    for ax in (ax_pr, ax_f1, ax_bar):
        ax.grid(alpha=0.3)
    for ax in (ax_pr, ax_f1):
        ax.legend(fontsize=8, loc="lower left")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("metrics", nargs="+", type=Path, help="metrics_val.json files (first = reference)")
    parser.add_argument("--labels", nargs="+", help="one display name per file")
    parser.add_argument("--name", default="comparison_val", help="file name of the outputs")
    parser.add_argument("--title", default="Detector comparison on val")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder of the table (.md, .csv)")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.metrics):
        parser.error("--labels needs one name per file")

    runs = [load(p, label) for p, label in zip(args.metrics, args.labels or [None] * len(args.metrics))]
    markdown, rows = table(runs, args.title)
    args.out.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.md").write_text(markdown)
    with open(args.out / f"{args.name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure(runs, args.title, REPORT_FIGURES_DIR / f"{args.name}.png")
    print(markdown)
    print(f"-> {args.out / args.name}.md / .csv, {REPORT_FIGURES_DIR / args.name}.png")


if __name__ == "__main__":
    main()
