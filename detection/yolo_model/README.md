# Detector: YOLOv8n

Owner: Member 1

## Model choice and justification
YOLOv8n (Ultralytics), the smallest YOLOv8: a one-stage detector that predicts all boxes in a single pass,
fast enough for video, COCO-pretrained so it can be fine-tuned on 689 training images. It is the detector
selected for tracking (val mAP50-95 0.617 against 0.583 for Faster R-CNN, see `detection/comparison/results/`).

## Training settings
| Setting | Value |
|---------|-------|
| Pretrained weights | `yolov8n.pt` (COCO), Ultralytics 8.4.182 |
| Input size | 640 |
| Epochs | 100 (early-stopping patience 20) |
| Batch size | 16 |
| Optimizer / lr0 | AdamW, lr0 0.01 (final lr factor 0.01), momentum 0.937, weight decay 0.0005, 3 warm-up epochs |
| Augmentation | Ultralytics defaults: mosaic 1.0 (off for the last 10 epochs), scale 0.5, horizontal flip 0.5, HSV |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 |

Exact arguments: `results/<variant>/yolov8n_bee/args.yaml`.

## How to run
1. Data (local, from the repository root):
   ```bash
   mkdir -p detection/yolo_model/data && cp -r data/raw/bee_dataset_tiled detection/yolo_model/data/
   python detection/yolo_model/configs/datasplit.py        # committed split -> data/splits/{train,val,test}/
   python detection/yolo_model/notebooks/clahe_filter.py   # CLAHE copy -> detection/yolo_model/data/splits_clahe/
   ```
   Zip `data/splits/` as `splits.zip` and `splits_clahe/` as `splits_clahe.zip` at the root of `MyDrive`.
2. Training and evaluation on Colab (run all cells):
   `notebooks/YOLOV8_Training_No_Filter.ipynb` (original tiles) and
   `notebooks/YOLOV8_Training_With_Filter_CLAHE.ipynb` (CLAHE tiles). Each one trains, evaluates on val and
   test (`final_metrics.csv`), plots the curves and copies the run to the Drive.
3. Copy `yolov8n_bee/weights/best.pt` of the original run to `weights/best.pt` (used by `tracking/`).

`notebooks/train_yolov8.py` is the same training as a local script (set to 1 epoch, for a quick test).

## Results
| Variant | Split | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Original | val | 0.873 | 0.831 | 0.851 | 0.900 | **0.617** |
| Original | test | 0.910 | 0.813 | 0.859 | 0.901 | 0.595 |
| CLAHE | val | 0.880 | 0.831 | 0.855 | 0.896 | 0.613 |
| CLAHE | test | 0.879 | 0.842 | 0.860 | 0.902 | 0.589 |

`results/original/` and `results/filtered/`: `yolov8n_bee/` (args, `results.csv`, curves, `final_metrics.csv`),
`eval_val/` and `eval_test/` (PR / F1 curves, confusion matrices, example predictions).
