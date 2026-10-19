"""Training curves and summary tables from training logs, for any of the two detectors.

Reads a run folder (or its log file directly):
    Faster R-CNN  train_log.csv   epoch,train_loss,val_loss,val_map50,val_map50_95,lr,...
    YOLOv8        results.csv     Ultralytics columns, converted to the names above

One run -> a 2x2 figure (loss, mAP, gap val-train loss, learning rate) + a summary table:
    python -m common.plot_training detection/faster_rcnn/results/original

Several runs -> the same files for each run + comparison curves (val mAP and val loss overlaid):
    python -m common.plot_training detection/faster_rcnn/results/original \\
        detection/faster_rcnn/results/filtered --labels "FRCNN original" "FRCNN CLAHE" \\
        --name frcnn_filter_comparison

Outputs:
    <run>/training_curves.png, <run>/summary.md          (next to each log)
    report/figures/<name>.png, report/tables/<name>.md   (comparison, when 2+ runs)

Losses of different models are NOT comparable (different loss definitions): the comparison
figure overlays the losses only when every run comes from the same model.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (Colab subprocess, server)
import matplotlib.pyplot as plt  # noqa: E402

from common.paths import REPORT_FIGURES_DIR, REPO_ROOT  # noqa: E402

REPORT_TABLES_DIR = REPO_ROOT / "report" / "tables"
LOG_NAMES = ("train_log.csv", "results.csv")
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")


# --------------------------------------------------------------------------- reading
class Run:
    """One training run: its per-epoch columns (lists of floats) and optional run_info.json."""

    def __init__(self, path: Path, label: str | None = None):
        path = Path(path)
        if path.is_dir():
            found = [path / n for n in LOG_NAMES if (path / n).exists()]
            if not found:
                raise FileNotFoundError(f"No {' or '.join(LOG_NAMES)} in {path}")
            path = found[0]
        self.log_path = path
        self.dir = path.parent
        self.label = label or self.dir.name
        rows = list(csv.DictReader(path.open()))
        if not rows:
            raise ValueError(f"{path} is empty (no finished epoch yet)")
        rows = [{k.strip(): v for k, v in r.items()} for r in rows]  # Ultralytics pads column names
        self.model = "yolo" if "metrics/mAP50-95(B)" in rows[0] else "faster_rcnn"
        self.data = self._from_yolo(rows) if self.model == "yolo" else self._from_frcnn(rows)
        info_file = self.dir / "run_info.json"
        self.info = json.loads(info_file.read_text()) if info_file.exists() else {}

    @staticmethod
    def _from_frcnn(rows: list[dict]) -> dict[str, list[float]]:
        return {k: [float(r[k]) for r in rows] for k in rows[0] if r_ok(rows, k)}

    @staticmethod
    def _from_yolo(rows: list[dict]) -> dict[str, list[float]]:
        def total(prefix: str) -> list[float]:
            keys = [k for k in rows[0] if k.startswith(prefix) and k.endswith("_loss")]
            return [sum(float(r[k]) for k in keys) for r in rows]
        return {
            "epoch": [float(r["epoch"]) for r in rows],
            "train_loss": total("train/"),
            "val_loss": total("val/"),
            "val_map50": [float(r["metrics/mAP50(B)"]) for r in rows],
            "val_map50_95": [float(r["metrics/mAP50-95(B)"]) for r in rows],
            "lr": [float(r["lr/pg0"]) for r in rows],
        }

    @property
    def epochs(self) -> list[int]:
        return [int(e) for e in self.data["epoch"]]

    @property
    def best_index(self) -> int:
        """Index of the best epoch = highest val mAP50-95 (the epoch saved as best.pt)."""
        values = self.data["val_map50_95"]
        return max(range(len(values)), key=values.__getitem__)

    def lr_drops(self) -> list[int]:
        """Epochs AFTER which the learning rate was divided (the log stores the lr at the end of
        the epoch, so the row of epoch 20 already shows the lower lr used from epoch 21)."""
        lr = self.data.get("lr", [])
        return [self.epochs[i] for i in range(1, len(lr)) if lr[i] < lr[i - 1] * 0.5]


def r_ok(rows: list[dict], key: str) -> bool:
    try:
        float(rows[0][key])
        return True
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- summary
def summary(run: Run) -> dict:
    d, b = run.data, run.best_index
    last = len(d["epoch"]) - 1
    out = {
        "run": run.label,
        "epochs": len(d["epoch"]),
        "best_epoch": run.epochs[b],
        "best_map50_95": d["val_map50_95"][b],
        "best_map50": d["val_map50"][b],
        "last_map50_95": d["val_map50_95"][last],
        "min_val_loss": min(d["val_loss"]),
        "min_val_loss_epoch": run.epochs[d["val_loss"].index(min(d["val_loss"]))],
        "final_train_loss": d["train_loss"][last],
        "final_val_loss": d["val_loss"][last],
    }
    if "epoch_time_s" in d:
        out["train_time_min"] = sum(d["epoch_time_s"]) / 60
    out["train_time_min"] = run.info.get("train_time_min", out.get("train_time_min"))
    out["peak_gpu_mem_gb"] = run.info.get("peak_gpu_mem_gb", max(d["gpu_mem_gb"]) if "gpu_mem_gb" in d else None)
    out["device"] = run.info.get("device")
    return out


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def summary_table(runs: list[Run]) -> str:
    rows = [summary(r) for r in runs]
    lines = [
        "| Run | Best epoch | val mAP50-95 | val mAP50 | Last-epoch mAP50-95 | Min val loss (epoch) "
        "| Train time (min) | Peak GPU mem (GB) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in rows:
        lines.append(
            f"| {s['run']} | {s['best_epoch']}/{s['epochs']} | **{fmt(s['best_map50_95'])}** | {fmt(s['best_map50'])} "
            f"| {fmt(s['last_map50_95'])} | {fmt(s['min_val_loss'])} ({s['min_val_loss_epoch']}) "
            f"| {fmt(s['train_time_min'], 1)} | {fmt(s['peak_gpu_mem_gb'], 2)} |")
    return "\n".join(lines) + "\n"


def run_markdown(run: Run) -> str:
    s = summary(run)
    d = run.data
    milestones = sorted({1, 5, 10, *run.lr_drops(), run.epochs[run.best_index], run.epochs[-1]})
    lines = [f"# Training summary: {run.label}", "",
             f"Source: `{run.log_path.name}`" + (f" · device {s['device']}" if s["device"] else ""), "",
             summary_table([run]), "## Selected epochs", "",
             "| Epoch | train loss | val loss | val mAP50 | val mAP50-95 | lr |", "|---|---|---|---|---|---|"]
    for e in milestones:
        if e not in run.epochs:
            continue
        i = run.epochs.index(e)
        mark = " ★ best" if i == run.best_index else ""
        lr = f"{d['lr'][i]:.0e}" if "lr" in d else "-"
        lines.append(f"| {e}{mark} | {d['train_loss'][i]:.3f} | {d['val_loss'][i]:.3f} "
                     f"| {d['val_map50'][i]:.3f} | {d['val_map50_95'][i]:.3f} | {lr} |")
    gain = s["best_map50_95"] - d["val_map50_95"][0]
    lines += ["", f"- mAP50-95 went from {d['val_map50_95'][0]:.3f} (epoch 1) to {s['best_map50_95']:.3f} "
                  f"(epoch {s['best_epoch']}), +{gain:.3f}."]
    if run.lr_drops():
        lines.append(f"- Learning rate divided by 10 after epoch(s) {', '.join(map(str, run.lr_drops()))}.")
    gap = s["final_val_loss"] - s["final_train_loss"]
    lines.append(f"- Final val loss - train loss = {gap:.3f} (a growing gap means overfitting).")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- figures
def mark_lr_drops(ax, run: Run, color: str = "gray") -> None:
    for e in run.lr_drops():
        ax.axvline(e + 0.5, color=color, linestyle=":", linewidth=1, alpha=0.7)


def plot_run(run: Run, out: Path) -> None:
    d, ep, b = run.data, run.epochs, run.best_index
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    fig.suptitle(f"{run.label}: best val mAP50-95 {d['val_map50_95'][b]:.3f} at epoch {ep[b]}", fontsize=13)

    ax = axes[0, 0]
    ax.plot(ep, d["train_loss"], "o-", ms=3, label="train loss")
    ax.plot(ep, d["val_loss"], "s-", ms=3, label="val loss")
    ax.set(title="Loss (sum of the detector's loss terms)", xlabel="epoch", ylabel="loss")

    ax = axes[0, 1]
    ax.plot(ep, d["val_map50"], "o-", ms=3, color="tab:green", label="val mAP50")
    ax.plot(ep, d["val_map50_95"], "s-", ms=3, color="tab:purple", label="val mAP50-95")
    ax.plot(ep[b], d["val_map50_95"][b], "*", ms=16, color="gold", markeredgecolor="black",
            label=f"best epoch {ep[b]} ({d['val_map50_95'][b]:.3f})", zorder=5)
    ax.annotate(f"{d['val_map50'][b]:.3f}", (ep[b], d["val_map50"][b]), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=9)
    ax.set(title="Validation mAP", xlabel="epoch", ylabel="mAP", ylim=(0, 1))

    ax = axes[1, 0]
    gap = [v - t for t, v in zip(d["train_loss"], d["val_loss"])]
    ax.bar(ep, gap, color=["tab:red" if g > 0 else "tab:blue" for g in gap], alpha=0.7)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Generalisation gap: val loss - train loss", xlabel="epoch", ylabel="gap")

    ax = axes[1, 1]
    if "lr" in d:
        ax.plot(ep, d["lr"], "o-", ms=3, color="tab:gray")
        ax.set_yscale("log")
    ax.set(title="Learning rate (end of epoch)", xlabel="epoch", ylabel="lr")

    for ax in axes.flat:
        ax.grid(alpha=0.3)
        mark_lr_drops(ax, run)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_comparison(runs: list[Run], out: Path) -> None:
    same_model = len({r.model for r in runs}) == 1
    n = 3 if same_model else 2
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.5), constrained_layout=True)
    for run, color in zip(runs, COLORS):
        d, ep, b = run.data, run.epochs, run.best_index
        axes[0].plot(ep, d["val_map50_95"], "-", color=color, label=f"{run.label} ({d['val_map50_95'][b]:.3f})")
        axes[0].plot(ep[b], d["val_map50_95"][b], "*", ms=14, color=color, markeredgecolor="black")
        axes[1].plot(ep, d["val_map50"], "-", color=color, label=f"{run.label} ({d['val_map50'][b]:.3f})")
        if same_model:
            axes[2].plot(ep, d["train_loss"], "--", color=color, alpha=0.7, label=f"{run.label} train")
            axes[2].plot(ep, d["val_loss"], "-", color=color, label=f"{run.label} val")
    axes[0].set(title="Validation mAP50-95 (★ = best epoch)", ylabel="mAP50-95")
    axes[1].set(title="Validation mAP50 (value at best epoch)", ylabel="mAP50")
    if same_model:
        axes[2].set(title="Loss", ylabel="loss")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders or train_log.csv / results.csv files")
    parser.add_argument("--labels", nargs="+", help="one display name per run (default: folder name)")
    parser.add_argument("--name", default="training_comparison", help="file name of the comparison outputs")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("--labels needs one name per run")

    runs = [Run(p, label) for p, label in zip(args.runs, args.labels or [None] * len(args.runs))]
    for run in runs:
        plot_run(run, run.dir / "training_curves.png")
        (run.dir / "summary.md").write_text(run_markdown(run))
        s = summary(run)
        print(f"{run.label:<20} best mAP50-95 {s['best_map50_95']:.4f} (epoch {s['best_epoch']}/{s['epochs']})"
              f"  mAP50 {s['best_map50']:.4f}  -> {run.dir / 'training_curves.png'}, summary.md")

    if len(runs) > 1:
        REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_TABLES_DIR.mkdir(parents=True, exist_ok=True)
        figure, table = REPORT_FIGURES_DIR / f"{args.name}.png", REPORT_TABLES_DIR / f"{args.name}.md"
        plot_comparison(runs, figure)
        table.write_text(summary_table(runs))
        print(f"comparison -> {figure}, {table}")


if __name__ == "__main__":
    main()
