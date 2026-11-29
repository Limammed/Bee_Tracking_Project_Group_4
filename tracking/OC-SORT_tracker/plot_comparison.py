"""Figure comparing the trackers (reads tracking/results/summary.csv written by evaluate.py).

    python tracking/OC-SORT_tracker/plot_comparison.py

Three panels, one figure (white background, for the report and the slides):
    1. scores 0-1 (higher is better): HOTA, DetA, AssA, IDF1, MOTA
    2. ID switches (lower is better)
    3. tracker speed in FPS, with the detector speed as reference (the real bottleneck)
Output: tracking/results/tracker_comparison.png (+ .pdf)
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tracking_common import RESULTS_DIR  # noqa: E402

# Reference categorical palette, slots 1-3 (validated as a set, colour-blind safe). Colour follows the tracker.
COLORS = {"OC-SORT": "#2a78d6", "ByteTrack": "#eb6834", "BoT-SORT": "#1baf7a"}
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SCORES = ["HOTA", "DetA", "AssA", "IDF1", "MOTA"]
SCORE_HELP = {"HOTA": "overall", "DetA": "detection", "AssA": "association", "IDF1": "identity", "MOTA": "errors"}


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def unique_best(values: list[float], decimals: int, lower: bool = False) -> float | None:
    """Best value at the displayed precision, or None when several trackers share it (no highlight)."""
    rounded = [round(v, decimals) for v in values]
    best = min(rounded) if lower else max(rounded)
    return best if rounded.count(best) == 1 else None


def bar_label(ax, bar, text, best):
    ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {text}", va="center", ha="left",
            fontsize=8.5, color=INK if best else INK_2, fontweight="bold" if best else "normal")


def main() -> None:
    argparse.ArgumentParser(description=__doc__,  # --help prints the description; no options
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = list(csv.DictReader((RESULTS_DIR / "summary.csv").open()))
    names = [r["tracker"] for r in rows]
    val = {r["tracker"]: {k: float(v) for k, v in r.items() if k != "tracker"} for r in rows}

    fig = plt.figure(figsize=(13, 5.2), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.45, left=0.08, right=0.97, top=0.78, bottom=0.2)

    # 1. scores: metrics as groups, one bar per tracker, same order everywhere
    ax = fig.add_subplot(gs[0])
    h = 0.26
    for g, metric in enumerate(SCORES):
        best = unique_best([val[n][metric] for n in names], 3)
        for i, n in enumerate(names):
            y = g + (i - (len(names) - 1) / 2) * h
            bar = ax.barh(y, val[n][metric], height=h, color=COLORS[n], edgecolor="white", linewidth=1.5)[0]
            bar_label(ax, bar, f"{val[n][metric]:.3f}", round(val[n][metric], 3) == best)
    ax.set_yticks(range(len(SCORES)), [f"{m}\n({SCORE_HELP[m]})" for m in SCORES])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    style(ax, "Scores (higher is better)")

    # 2. ID switches
    ax = fig.add_subplot(gs[1])
    best = unique_best([val[n]["IDSW"] for n in names], 0, lower=True)
    for i, n in enumerate(names):
        bar = ax.barh(i, val[n]["IDSW"], height=0.6, color=COLORS[n], edgecolor="white", linewidth=1.5)[0]
        bar_label(ax, bar, f"{val[n]['IDSW']:.0f}", round(val[n]["IDSW"]) == best)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(val[n]["IDSW"] for n in names) * 1.25)
    style(ax, "ID switches (lower is better)")

    # 3. speed: tracker alone vs the detector
    ax = fig.add_subplot(gs[2])
    best = unique_best([val[n]["tracker_fps"] for n in names], 0)
    for i, n in enumerate(names):
        bar = ax.barh(i, val[n]["tracker_fps"], height=0.6, color=COLORS[n], edgecolor="white", linewidth=1.5)[0]
        bar_label(ax, bar, f"{val[n]['tracker_fps']:.0f}", round(val[n]["tracker_fps"]) == best)
    det = val[names[0]]["detector_fps"]
    pipe = [val[n]["pipeline_fps"] for n in names]
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(val[n]["tracker_fps"] for n in names) * 1.25)
    style(ax, "Tracker speed (FPS)")
    ax.text(0, -0.13, f"Detector (YOLOv8n): {det:.1f} FPS, the bottleneck\n"
            f"Detector + tracker: {min(pipe):.1f}-{max(pipe):.1f} FPS (laptop CPU)",
            transform=ax.transAxes, fontsize=9, color=INK_2, va="top")

    # title + legend (>= 2 series: legend always present; panels 2-3 also name each bar)
    fig.text(0.08, 0.95, "Three trackers on the same YOLOv8n detections", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.08, 0.905, "305 labelled frames (26,817 bees) · TrackEval · HOTA / DetA / AssA averaged over IoU 0.05-0.95, "
             "IDF1 / MOTA / ID switches at IoU 0.5", fontsize=9, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[n]) for n in names]
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(0.97, 0.975), ncol=len(names), frameon=False,
               fontsize=10, labelcolor=INK, handlelength=1.2, handleheight=1.0)

    out = RESULTS_DIR / "tracker_comparison.png"
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"Saved {out} and {out.with_suffix('.pdf').name}")


if __name__ == "__main__":
    main()
