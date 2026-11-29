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

**Extension to 80 epochs (original images only).** The finished 30-epoch `original` run is continued to
80 epochs with a second learning-rate cycle: epochs 31–65 at lr 0.001, epochs 66–80 at lr 0.0001
(`configs/train_original_80ep.yaml`, `scheduler.restart`). Epochs 1–30 are those of the 30-epoch run.
It runs on a copy of that run (`original_80ep`), so the 30-epoch run, used for the CLAHE vs no-filter
comparison (both at 30 epochs), is unchanged.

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
`VARIANT`, run the cells. Outputs: `MyDrive/BeeTrackingProject/runs/faster_rcnn/<variant>/`
(`best.pt`, `last.pt`, `train_log.csv`, `config.yaml`, `run_info.json`). Resume after a
disconnect with `--resume`.
80-epoch extension: section 7 of `colab_train.ipynb` copies `original/` to `original_80ep/` and runs
```bash
python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_original_80ep.yaml \
       --name original_80ep --resume                                      # epochs 31-80 (writes config_resume.yaml)
```

Validation on Colab: open `colab_evaluate.ipynb`, run the cells. For each model it runs
```bash
python -m detection.faster_rcnn.predict --weights <run>/best.pt --split val    # -> <run>/val/predictions.json
python -m common.eval_detection --pred <run>/val/predictions.json               # -> metrics_val.json + figures
```
then `detection.comparison.compare_detectors` on the two `metrics_val.json`.
Section 8 evaluates the 80-epoch run the same way and compares it with the 30-epoch run (`frcnn_epochs_val`).

## Results
```
results/
├── train_result/
│   ├── original/
│   │   ├── 30ep/                            30-epoch run: train_log.csv, config.yaml, run_info.json,
│   │   │                                    training_curves.png, summary.md
│   │   └── 80ep_full/                       80-epoch run (epochs 1-30 = the 30-epoch run): same files
│   │                                        + config_resume.yaml (no .pt in git)
│   └── filtered/                            30-epoch CLAHE run
├── val_results/                             30-epoch models
│   ├── {original,filtered}/      metrics_val.json, predict_info.json, pr_curve.png, f1_curve.png,
│   │                             confusion_matrix.png, examples/  (no predictions.json: stays on Drive)
│   └── frcnn_filter_val.{md,csv,png}   no filter vs CLAHE on val (both 30 epochs)
└── val_80ep/                                80-epoch model
    ├── original_80ep/            same files as val_results/original/
    └── frcnn_epochs_val.{md,csv,png}   30 vs 80 epochs on val
```
The 80-epoch model is the Faster R-CNN used in the comparison with YOLOv8n
(`detection/comparison/results/`). Val mAP50-95: 0.582 (30 epochs) → 0.583 (80 epochs, best epoch 39).

Curves of the training runs: `python -m common.plot_training detection/faster_rcnn/results/train_result/original/30ep detection/faster_rcnn/results/train_result/filtered`
(80 epochs: `.../train_result/original/80ep_full`).
