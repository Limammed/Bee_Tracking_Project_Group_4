# Detector selection for tracking

**Selected detector: YOLOv8n trained on the original (unfiltered) images.**

Table and figure: `detectors_original_val.md`, `detectors_original_val.png` (same folder).

## 1. Why both detectors are compared without the filter

Each detector was trained twice, without and with the CLAHE filter, and the variants were compared on val:

| Detector | No filter (val mAP50-95) | CLAHE (val mAP50-95) | Difference |
|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 0.581 | 0.577 | −0.004 |

The filter brings no gain (difference within training noise), and an unfiltered model is simpler
to use on the videos (no preprocessing to reproduce at inference time). Both detectors are
therefore compared in their **original** variant.

## 2. Validation results (same 148 val images, shared split)

| | Faster R-CNN R50-FPN v2 | YOLOv8n | Δ (YOLO − FRCNN) |
|---|---|---|---|
| **mAP50-95** | 0.582 | **0.617** | **+0.035** |
| mAP50 | 0.892 | 0.900 | +0.008 |
| Precision | 0.884 | 0.873 | −0.011 |
| Recall | 0.851 | 0.831 | −0.020 |
| F1 | 0.867 | 0.851 | −0.016 |
| Parameters | 43.3 M | 3.0 M | ×14 smaller |
| Training (T4) | 30 epochs, 58 min | 100 epochs, 22 min | |
| Inference | not measured on T4 (13.2 s/img on CPU) | 13.2 ms/img on T4 (pre + inference + post) | |

## 3. Decision

1. **Main criterion, mAP50-95: YOLOv8n is better by 0.035** (+6 %), well above the training noise
   (~0.01). mAP50 is almost equal (0.900 vs 0.892): both find the bees, but **YOLO places the boxes
   more precisely** (the gap appears at the strict IoU thresholds). For Faster R-CNN, 138 of its 219
   false positives are badly placed boxes, not background.
2. **Box precision matters for tracking**: trackers such as ByteTrack / OC-SORT associate detections
   between frames by IoU; tighter boxes give more reliable associations and fewer ID switches.
3. **Speed**: tracking runs the detector on every frame, and each 1920×1200 frame is cut into several
   tiles. YOLOv8n (~13 ms per image on T4) is much lighter than Faster R-CNN (14× more parameters,
   two-stage, images resized to 800 px), which makes processing the videos practical on a free Colab GPU.
4. **Precision / recall / F1 are slightly higher for Faster R-CNN** (F1 +0.016). The gap is small and
   comes from different evaluators (see limits), so it does not outweigh the mAP50-95 and speed advantages.

## 4. Limits 

- **Different evaluators**: Faster R-CNN was scored by the shared evaluator (`common/eval_detection.py`,
  identical to pycocotools for mAP), YOLOv8n by Ultralytics `val()`. Both use COCO 101-point AP and an
  F1-optimal threshold, so the numbers are comparable to about ±0.01, which is enough for a 0.035 gap.
  (Ultralytics counts 1957 val boxes instead of 1958: it drops one exact duplicate label.)
- **Faster R-CNN speed** was only measured on CPU; on a T4 it is expected to be several times slower
  than YOLOv8n but this was not measured.
- **Model size is not equal**: YOLOv8n is the smallest YOLOv8. A larger YOLO (s / m) would likely
  widen the accuracy gap further; Faster R-CNN could improve with more tuning.
- **YOLOv8n was still improving at epoch 100** (best epoch = last), so its score is not even saturated.
- One training run per setting (no repeated seeds).

