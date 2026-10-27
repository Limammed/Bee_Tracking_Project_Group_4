# Faster R-CNN on val: CLAHE vs no filter

Validation set (148 images, 1958 bees). Precision / recall / F1 at IoU 0.5 and the confidence threshold that maximises F1 on val. Δ = difference with the first row.

| Model | mAP50-95 | mAP50 | mAP75 | Precision | Recall | F1 | Conf. threshold | TP | FP | FN | Inference (ms/img) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No filter | **0.582** | 0.892 | 0.668 | 0.884 | 0.851 | 0.867 | 0.64 | 1666 | 219 | 292 | 13196.6 |
| CLAHE | 0.577 (-0.004) | 0.886 (-0.006) | 0.651 | 0.911 (+0.027) | 0.824 (-0.027) | 0.865 (-0.002) | 0.85 | 1613 | 157 | 345 | 13158.8 |

## False positives

- **No filter**: FP = 80 background + 138 badly placed + 1 duplicates
- **CLAHE**: FP = 56 background + 101 badly placed + 0 duplicates

## Selection

- Highest val mAP50-95: **No filter** (0.5817); largest gap between models 0.0044 (0.8 %).
- A gap below about 0.01 is within training noise (one run per setting): then prefer the simpler / faster model.
- The selected model is then evaluated ONCE on test, with the confidence threshold above.
