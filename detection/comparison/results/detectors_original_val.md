# Faster R-CNN vs YOLOv8n on val (original images)

Validation split: the same 148 images for both models (shared split). Precision / recall / F1 at IoU 0.5 and the confidence threshold that maximises F1. Δ = difference with the first row.

| Model | mAP50-95 | mAP50 | mAP75 | Precision | Recall | F1 | Conf. | TP | FP | FN | Inference ms/img | Inference device | Evaluator |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 0.583 | 0.884 | 0.661 | 0.891 | 0.838 | 0.864 | 0.73 | 1641 | 201 | 317 | 52.2 | Tesla T4 | shared (eval_detection.py) |
| YOLOv8n | **0.617 (+0.034)** | 0.900 (+0.016) | - | 0.873 (-0.018) | 0.831 (-0.007) | 0.851 (-0.012) | - | - | - | - | 13.2 | Tesla T4 | Ultralytics val() |

## Training

| Model | Epochs (best) | Training time (min) | Source |
|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 80 (39) | 150.5 | `detection/faster_rcnn/results/val_80ep/original_80ep/metrics_val.json` |
| YOLOv8n | 100 (100) | 22.2 | `detection/yolo_model/results/original/yolov8n_bee/final_metrics.csv` |

## False positives (shared evaluator only)

- **Faster R-CNN R50-FPN v2**: FP = 66 background + 132 badly placed + 3 duplicates

> Evaluators differ between rows: differences below ~0.01 are not meaningful.

Highest val mAP50-95: **YOLOv8n** (0.6171).
