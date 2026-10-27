# Faster R-CNN vs YOLOv8n on val (original images)

Validation split: the same 148 images for both models (shared split). Precision / recall / F1 at IoU 0.5 and the confidence threshold that maximises F1. Δ = difference with the first row.

| Model | mAP50-95 | mAP50 | mAP75 | Precision | Recall | F1 | Conf. | TP | FP | FN | Inference ms/img | Inference device | Evaluator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 0.582 | 0.892 | 0.668 | 0.884 | 0.851 | 0.867 | 0.64 | 1666 | 219 | 292 | 13196.6 | CPU | shared (eval_detection.py) |
| YOLOv8n | **0.617 (+0.035)** | 0.900 (+0.008) | - | 0.873 (-0.011) | 0.831 (-0.020) | 0.851 (-0.016) | - | - | - | - | 13.2 | Tesla T4 | Ultralytics val() |

## Training

| Model | Epochs (best) | Training time (min) | Source |
|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 30 (28) | 57.9 | `detection/faster_rcnn/results/val_results/original/metrics_val.json` |
| YOLOv8n | 100 (100) | 22.2 | `detection/yolo_model/results/original/yolov8n_bee/final_metrics.csv` |

## False positives (shared evaluator only)

- **Faster R-CNN R50-FPN v2**: FP = 80 background + 138 badly placed + 1 duplicates

> Evaluators differ between rows: differences below ~0.01 are not meaningful.

Highest val mAP50-95: **YOLOv8n** (0.6171).
