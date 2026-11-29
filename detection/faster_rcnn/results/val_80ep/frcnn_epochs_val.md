# Faster R-CNN on val: 30 vs 80 epochs

Validation split: the same 148 images for both models (shared split). Precision / recall / F1 at IoU 0.5 and the confidence threshold that maximises F1. Δ = difference with the first row.

| Model | mAP50-95 | mAP50 | mAP75 | Precision | Recall | F1 | Conf. | TP | FP | FN | Inference ms/img | Inference device | Evaluator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30 epochs | 0.582 | 0.892 | 0.668 | 0.884 | 0.851 | 0.867 | 0.64 | 1666 | 219 | 292 | 13196.6 | CPU | shared (eval_detection.py) |
| 80 epochs | **0.583 (+0.001)** | 0.884 (-0.008) | 0.661 | 0.891 (+0.007) | 0.838 (-0.013) | 0.864 (-0.003) | 0.73 | 1641 | 201 | 317 | 52.2 | Tesla T4 | shared (eval_detection.py) |

## Training

| Model | Epochs (best) | Training time (min) | Source |
|---|---|---|---|
| 30 epochs | 30 (28) | 57.9 | `/content/drive/MyDrive/BeeTrackingProject/runs/faster_rcnn/original/val/metrics_val.json` |
| 80 epochs | 80 (39) | 150.5 | `/content/drive/MyDrive/BeeTrackingProject/runs/faster_rcnn/original_80ep/val/metrics_val.json` |

## False positives (shared evaluator only)

- **30 epochs**: FP = 80 background + 138 badly placed + 1 duplicates
- **80 epochs**: FP = 66 background + 132 badly placed + 3 duplicates

Highest val mAP50-95: **80 epochs** (0.5826).
