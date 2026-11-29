# Detector selection for tracking

**Selected detector: YOLOv8n trained on the original (unfiltered) images.**

Table and figure: `detectors_original_val.md`, `detectors_original_val.png` (same folder).

## 1. Why both detectors are compared without the filter

Each detector was trained twice, without and with the CLAHE filter, and the variants were compared on val:

| Detector | No filter (val mAP50-95) | CLAHE (val mAP50-95) | Difference |
|---|---|---|---|
| Faster R-CNN R50-FPN v2 | 0.581 | 0.577 | −0.004 |

Both runs of this filter comparison were trained for 30 epochs with identical settings.
The filter brings no gain (difference within training noise), and an unfiltered model is simpler
to use on the videos (no preprocessing to reproduce at inference time). Both detectors are
therefore compared in their **original** variant.

## 2. Validation results (same 148 val images, shared split)

Faster R-CNN = the 80-epoch run (`detection/faster_rcnn/results/val_80ep/`), YOLOv8n = the 100-epoch run.

| | Faster R-CNN R50-FPN v2 | YOLOv8n | Δ (YOLO − FRCNN) |
|---|---|---|---|
| **mAP50-95** | 0.583 | **0.617** | **+0.034** |
| mAP50 | 0.884 | 0.900 | +0.016 |
| Precision | 0.891 | 0.873 | −0.018 |
| Recall | 0.838 | 0.831 | −0.007 |
| F1 | 0.864 | 0.851 | −0.012 |
| Parameters | 43.3 M | 3.0 M | ×14 smaller |
| Training (T4) | 80 epochs (best: epoch 39), 150.5 min | 100 epochs (best: epoch 100), 22 min | |
| Inference (T4) | 52.2 ms/img | 13.2 ms/img (pre + inference + post) | ≈ 4× faster |

### Faster R-CNN: 30 vs 80 epochs

The 30-epoch run was continued to 80 epochs (epochs 31–65 at lr 0.001, 66–80 at lr 0.0001;
table: `detection/faster_rcnn/results/val_80ep/frcnn_epochs_val.md`).

| Faster R-CNN on val | 30 epochs | 80 epochs |
|---|---|---|
| mAP50-95 | 0.582 | 0.583 (+0.001) |
| mAP50 | 0.892 | 0.884 |
| F1 | 0.867 | 0.864 |
| Best epoch | 28 | 39 |

The gain (+0.001) is within training noise: Faster R-CNN had already levelled off at about 0.58.
After epoch 30 the train loss kept falling (0.217 → 0.127) while the val loss rose (0.480 → 0.536):
the extra epochs mostly fit the training images.

## 3. Decision

1. **Main criterion, mAP50-95: YOLOv8n is better by 0.034** (+6 %), well above the training noise
   (~0.01). mAP50 is closer (0.900 vs 0.884): both find the bees, but **YOLO places the boxes
   more precisely** (the gap appears at the strict IoU thresholds). For Faster R-CNN, 132 of its 201
   false positives are badly placed boxes, not background.
2. **Longer training does not close the gap**: Faster R-CNN with 80 epochs (0.583) is at the same
   level as with 30 epochs (0.582), while YOLOv8n was still improving at epoch 100.
3. **Box precision matters for tracking**: trackers such as ByteTrack / OC-SORT associate detections
   between frames by IoU; tighter boxes give more reliable associations and fewer ID switches.
4. **Speed**: tracking runs the detector on every frame, and each 1920×1200 frame is cut into several
   tiles. On the same T4 GPU, YOLOv8n takes 13.2 ms per image and Faster R-CNN 52.2 ms (≈ 4× slower,
   with 14× more parameters), which makes YOLOv8n more practical for the videos on a free Colab GPU.
5. **Precision / F1 are slightly higher for Faster R-CNN** (F1 +0.012). The gap is small and
   comes from different evaluators (see limits), so it does not outweigh the mAP50-95 and speed advantages.

## 4. Limits 

- **Different evaluators**: Faster R-CNN was scored by the shared evaluator (`common/eval_detection.py`,
  identical to pycocotools for mAP), YOLOv8n by Ultralytics `val()`. Both use COCO 101-point AP and an
  F1-optimal threshold, so the numbers are comparable to about ±0.01, which is enough for a 0.034 gap.
  (Ultralytics counts 1957 val boxes instead of 1958: it drops one exact duplicate label.)
- **Speed is not measured the same way**: Faster R-CNN = one model call per image already loaded on the
  GPU (resize and post-processing included, mixed precision); YOLOv8n = Ultralytics pre-processing +
  inference + post-processing. Both on a Tesla T4, so the ≈ 4× ratio is indicative.
- **Different training lengths**: 80 epochs for Faster R-CNN, 100 for YOLOv8n. Faster R-CNN reached its
  best at epoch 39 and did not improve afterwards, so this difference does not explain the gap.
- **Model size is not equal**: YOLOv8n is the smallest YOLOv8. A larger YOLO (s / m) would likely
  widen the accuracy gap further. For Faster R-CNN, more epochs did not help; other settings
  (anchor sizes, input size) were not tuned.
- **YOLOv8n was still improving at epoch 100** (best epoch = last), so its score is not even saturated.
- The filter comparison (section 1) uses the 30-epoch Faster R-CNN runs; only the original variant was
  trained to 80 epochs.
- One training run per setting (no repeated seeds).
