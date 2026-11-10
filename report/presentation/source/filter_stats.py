"""Filter statistics shown on slide 2 -> filter_stats.json (mean over the 148 val tiles).

    d    = |mean(background) - mean(inside bee boxes)| / pooled std   (bee / background separation)
    rms  = std of the pixel values                                   (global RMS contrast)
    lap  = variance of the Laplacian                                 (edge detail / sharpness)

Measured AFTER training, to explain the CLAHE result; it was not used to choose the filter.

    python -m report.presentation.source.filter_stats      (from the repo root)
"""
import json
from pathlib import Path

import cv2
import numpy as np

from common import preprocessing as P

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "data/processed/original"
FILTERS = ["none", "clahe", "unsharp", "bilateral", "gamma", "clahe_unsharp"]


def main():
    names = [l.strip() for l in open(REPO / "data/splits/val.txt") if l.strip()]
    res = {f: {"d": [], "rms": [], "lap": []} for f in FILTERS}
    for n in names:
        img = cv2.imread(str(ROOT / "images/val" / n))
        H, W = img.shape[:2]
        mask = np.zeros((H, W), bool)
        for line in open(ROOT / "labels/val" / (Path(n).stem + ".txt")):
            p = line.split()
            if len(p) < 5:
                continue
            xc, yc, w, h = (float(v) for v in p[1:5])
            x1, y1, x2, y2 = int((xc - w / 2) * W), int((yc - h / 2) * H), int((xc + w / 2) * W), int((yc + h / 2) * H)
            mask[max(y1, 0):y2, max(x1, 0):x2] = True
        if mask.sum() < 50 or (~mask).sum() < 50:
            continue
        for f in FILTERS:
            out = P.apply_filter(img, None if f == "none" else f)
            g = (cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out).astype(np.float32)
            a, b = g[mask], g[~mask]
            pooled = np.sqrt((a.var() + b.var()) / 2) + 1e-6
            res[f]["d"].append(abs(b.mean() - a.mean()) / pooled)
            res[f]["rms"].append(g.std())
            res[f]["lap"].append(cv2.Laplacian(g, cv2.CV_32F).var())
    summary = {f: {k: float(np.mean(v)) for k, v in d.items()} for f, d in res.items()}
    summary["n_images"] = len(res["none"]["d"])
    (Path(__file__).parent / "filter_stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
