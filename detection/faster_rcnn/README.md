# Detector: Faster R-CNN (ResNet-50 FPN v2)

Owner: Member 2

## Model choice and justification
Faster R-CNN with a ResNet-50 FPN backbone, torchvision v2 weights (`fasterrcnn_resnet50_fpn_v2`,
COCO-pretrained). A two-stage detector (region proposals, then classification and box refinement),
compared with the one-stage YOLOv8. The FPN detects objects at several scales (small bees);
COCO pretraining makes fine-tuning on 689 training images possible.

## Training settings
| Setting | Value |
|---------|-------|
| Pretrained weights | COCO (`FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`) |
| Input size | resized so the short side = 800 px (long side <= 1333) |
| Epochs | 30 |
| Batch size | 4 |
| Optimizer / lr | SGD, lr 0.01, momentum 0.9, weight decay 1e-4, warmup 300 iterations, x0.1 after epochs 20 and 26 |
| Augmentation | horizontal + vertical flips (p=0.5), brightness/contrast ±20% (p=0.5) |
| Max detections / image | 300 |
| Mixed precision | yes (GPU) |
| Seed | 0 |

All values are in `configs/train_original.yaml` and `configs/train_filtered.yaml`, which differ only by `variant`.

## How to run
Local checks (CPU):
```bash
python -m detection.faster_rcnn.data.dataset --variant original --n 5     # boxes drawn on images
python -m detection.faster_rcnn.data.transforms --n 6                     # augmentations
python -m detection.faster_rcnn.model                                     # forward pass, 4 losses
python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_original.yaml \
       --epochs 1 --limit 8 --name smoke_test                             # training smoke test
```
Training on Colab: open `colab_train.ipynb` (File → Open notebook → GitHub), set `BRANCH` and
`VARIANT`, run the cells. Outputs: `MyDrive/BeeTracking/runs/faster_rcnn/<variant>/`
(`best.pt`, `last.pt`, `train_log.csv`, `config.yaml`, `run_info.json`). Resume after a
disconnect with `--resume`.

Validation on Colab: open `colab_evaluate.ipynb`, run the cells. For each model it runs
```bash
python -m detection.faster_rcnn.predict --weights <run>/best.pt --split val    # -> <run>/val/predictions.json
python -m common.eval_detection --pred <run>/val/predictions.json               # -> metrics_val.json + figures
```
then `detection.comparison.compare_detectors` on the two `metrics_val.json`.

## Results
```
results/
├── train_result/{original,filtered}/  train_log.csv, config.yaml, run_info.json, training_curves.png, summary.md
└── val_results/
    ├── {original,filtered}/      metrics_val.json, predict_info.json, pr_curve.png, f1_curve.png,
    │                             confusion_matrix.png, examples/  (no predictions.json: stays on Drive)
    └── frcnn_filter_val.{md,csv,png}   no filter vs CLAHE on val
```
Curves of the training runs: `python -m common.plot_training detection/faster_rcnn/results/train_result/original detection/faster_rcnn/results/train_result/filtered`.
