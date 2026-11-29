# Bee Tracking Project — Repository Structure

How the repository is organised, how the stages connect, and where each requirement of the
*Project VISION instructions* is fulfilled. Installation and the commands of each stage are in
[README.md](README.md).

| Member | Folder | Work |
|---|---|---|
| Member 1 | `detection/yolo_model/` | YOLOv8n: data split copy, CLAHE variant, training and evaluation (Colab notebooks) |
| Member 2 | `detection/faster_rcnn/`, `tracking/OC-SORT_tracker/`, `tracking/alternative/` | Faster R-CNN; final tracking pipeline (OC-SORT, ByteTrack, BoT-SORT, evaluation, videos); pre-tracker mask experiment |
| Member 1,2,3 | `tracking/Botsort_Bytetrack_trackers/` | first ByteTrack / BoT-SORT runs, cropped clip, failure frames |
| All | `common/`, `detection/comparison/`, `report/`, root files | shared code, detector selection, report and presentation |

---

## Folder tree

```
Bee-Tracking-Project/
├── README.md                          install, how to run each stage, where the results are
├── PROJECT_STRUCTURE.md               this file
├── requirements.txt                   pinned versions (==) for every stage
├── .gitignore                         data, weights, videos, caches
├── .github/CODEOWNERS
├── docs/                              project instructions + lecture slides (PDF)
│
├── data/                              only README.md and splits/ are in git (the rest is on the Drive)
│   ├── README.md
│   ├── splits/                        THE train / val / test split: train.txt (689), val.txt (148),
│   │                                  test.txt (148), split_info.json (seed 42, statistics, sha256)
│   ├── raw/                           (not in git) bee_dataset_tiled/, continuous_bee_dataset/, videos/
│   └── processed/                     (not in git) built by common/prepare_dataset.py:
│                                      original/, filtered/, continuous/, Video/cropped_video.mp4
│
├── common/                            shared code
│   ├── paths.py                       every path; switches local <-> Colab automatically
│   ├── split_dataset.py               fixed 70/15/15 stratified split (+ --check)
│   ├── preprocessing.py               THE image filters (CLAHE selected), one implementation
│   ├── prepare_dataset.py             data/raw -> data/processed (original, filtered, continuous)
│   ├── colab_setup.py                 copies the dataset zips from the Drive to the Colab disk
│   ├── eval_detection.py              one evaluator: P, R, F1, mAP50, mAP50-95, confusion matrix
│   └── plot_training.py               training curves + summary tables from the training logs
│
├── detection/
│   ├── yolo_model/                    YOLOv8n
│   │   ├── README.md
│   │   ├── configs/datasplit.py       copies the committed split -> data/splits/{train,val,test}/
│   │   ├── data/                      (not in git) local copy of the tiles used by datasplit.py
│   │   ├── notebooks/
│   │   │   ├── YOLOV8_Training_No_Filter.ipynb           training + val/test evaluation, original tiles
│   │   │   ├── YOLOV8_Training_With_Filter_CLAHE.ipynb   same, CLAHE tiles
│   │   │   ├── clahe_filter.py        CLAHE copy of the split -> data/splits_clahe/
│   │   │   └── train_yolov8.py        same training as a local script (1-epoch test)
│   │   └── results/
│   │       ├── original/, filtered/   yolov8n_bee/ (args.yaml, results.csv, curves, final_metrics.csv),
│   │       │                          eval_val/, eval_test/ (PR/F1 curves, confusion matrices)
│   │       └── clahe_preview/         before / after CLAHE examples
│   │
│   ├── faster_rcnn/                   Faster R-CNN ResNet-50 FPN v2 (torchvision)
│   │   ├── README.md
│   │   ├── configs/                   train_original.yaml, train_filtered.yaml (30 epochs),
│   │   │                              train_original_80ep.yaml (continuation to 80 epochs)
│   │   ├── data/dataset.py, transforms.py   YOLO labels -> pixel boxes, augmentations
│   │   ├── model.py                   build / load the model (COCO weights, 2 classes)
│   │   ├── train.py                   training loop: train_log.csv, best.pt / last.pt, run_info.json
│   │   ├── predict.py                 predictions.json on a split (common format)
│   │   ├── colab_train.ipynb, colab_evaluate.ipynb
│   │   └── results/
│   │       ├── train_result/          original/30ep, original/80ep_full, filtered: logs, curves, summaries
│   │       ├── val_results/           30-epoch models, original vs CLAHE (metrics, curves, examples)
│   │       └── val_80ep/              80-epoch model, 30 vs 80 epochs
│   │
│   └── comparison/
│       ├── compare_detectors.py       val metrics of several models -> table + figure
│       └── results/                   detectors_original_val.{md,csv,png}, model_selection.md
│
├── tracking/                          three trackers: OC-SORT, ByteTrack, BoT-SORT (table below)
│   ├── README.md
│   │
│   ├── OC-SORT_tracker/               final pipeline: runs AND evaluates the three trackers
│   │   ├── tracking_common.py         paths, shared settings (imgsz 1920, conf 0.25), GT loading, MOT I/O
│   │   ├── ocsort.yaml                OC-SORT config
│   │   ├── crop_video.py              1. 31 s clip of M01C02 (15:15-15:46, 930 frames)
│   │   ├── check_setup.py             2. label <-> frame alignment (label k = frame 3k+10), timing
│   │   ├── check_imgsz.py                YOLO input-size study
│   │   ├── run_detection.py           3. YOLOv8n once on the clip -> cached detections
│   │   ├── run_trackers.py            4. OC-SORT + ByteTrack + BoT-SORT on the same detections
│   │   ├── evaluate.py                5. TrackEval for the three: HOTA, DetA, AssA, IDF1, MOTA, IDSW + FPS
│   │   ├── plot_comparison.py         6. comparison figure of the three
│   │   ├── render_video.py            7. output video of each tracker (boxes, IDs, trails, labels)
│   │   └── results/                   OC-SORT results
│   │       ├── tracks_mot.txt         OC-SORT tracks (MOTChallenge format)
│   │       ├── run_info.json          settings, number of tracks, tracker FPS
│   │       └── preview_frame40.jpg    (+ ocsort_tracked.mp4, not in git)
│   │
│   ├── results/                       ByteTrack and BoT-SORT results + everything shared by the three
│   │   ├── bytetrack/                 ByteTrack results
│   │   │   ├── tracks_mot.txt, run_info.json, preview_frame40.jpg
│   │   │   └── (bytetrack_tracked.mp4, not in git)
│   │   ├── botsort/                   BoT-SORT results
│   │   │   ├── tracks_mot.txt, run_info.json, preview_frame40.jpg
│   │   │   └── (botsort_tracked.mp4, not in git)
│   │   ├── summary.md, summary.csv    metrics of the three trackers side by side
│   │   ├── tracker_comparison.{png,pdf}
│   │   ├── detections/                cached YOLOv8n detections read by the three trackers (.npz + info)
│   │   ├── ground_truth/gt_mot.txt    labels with pseudo-IDs (MOTChallenge format)
│   │   └── setup_check/               frame_mapping.json, alignment.csv, imgsz_check.csv, images
│   │
│   ├── Botsort_Bytetrack_trackers/    first ByteTrack / BoT-SORT runs (Member 3, kept as history)
│   │   ├── track.py                   ByteTrack + BoT-SORT with ultralytics model.track() on the full video
│   │   ├── track_crop.py              same on the cropped clip + motmetrics (IDF1, MOTA) -> results/
│   │   ├── track_one_frame.py         YOLO test on a single frame
│   │   ├── cropped_video.py           first version of the clip cut
│   │   ├── allignment_check.py        first label / frame overlay check
│   │   ├── errorframes.py             extraction of ID-switch / missed-bee frames
│   │   └── results/                   bytetrack_mot.txt, botsort_mot.txt, ground_truth_mot.txt, summary.txt,
│   │                                  failure_frames/, failure_frames_labelled/ (+ failure_report.txt)
│   │                                  absolute Windows paths, labels compared with frame 3k (10 frames
│   │                                  early): metrics replaced by the final pipeline above
│   │
│   └── alternative/                   pre-tracker mask experiment (did not help)
│       ├── mask_pipeline.py           CLAHE -> LMSF -> Otsu -> morphology
│       ├── feasibility_check.py       measured against the labels (20 frames, 16 settings)
│       └── results/feasibility/       configs.csv, best_setting.json, summary.md, figures
│
├── weights/                           only README.md in git; best.pt = selected YOLOv8n (on the Drive)
│
└── report/
    ├── Bee_Tracking_Technical_Report.docx / .pdf
    ├── figures/, tables/              figures and tables generated by the scripts
    └── presentation/                  VISION_Project_Presentation.pptx, PRESENTATION_GUIDE.md,
                                       JURY_QUESTIONS.md, source/ (build_deck.py + assets)
```

### Where each tracker is

The three trackers use the same detections and the same scripts; only the tracker config differs.

| Tracker | Config | Run | Results | Video | First runs |
|---|---|---|---|---|---|
| OC-SORT | `tracking/OC-SORT_tracker/ocsort.yaml` | `run_trackers.py --trackers ocsort` | `tracking/OC-SORT_tracker/results/` | `ocsort_tracked.mp4` | – |
| ByteTrack | Ultralytics `bytetrack.yaml` (default, unchanged) | `run_trackers.py --trackers bytetrack` | `tracking/results/bytetrack/` | `bytetrack_tracked.mp4` | `Botsort_Bytetrack_trackers/` |
| BoT-SORT | Ultralytics `botsort.yaml` (default, unchanged) | `run_trackers.py --trackers botsort` | `tracking/results/botsort/` | `botsort_tracked.mp4` | `Botsort_Bytetrack_trackers/` |

Comparison of the three: `tracking/results/summary.{md,csv}` and `tracker_comparison.png`.

Not in git (`.gitignore`): `data/raw/`, `data/processed/`, `weights/*.pt`, every `*.mp4` (the tracking videos are
rebuilt by `render_video.py`), `*.zip`, caches.

---

## How the stages connect

```
data/raw/bee_dataset_tiled ──► common/split_dataset.py ──► data/splits/*.txt (committed)
                                                              │
                        common/preprocessing.py (CLAHE) ──────┤
                                                              ▼
      common/prepare_dataset.py ──► data/processed/{original,filtered}   (Faster R-CNN)
      yolo_model/configs/datasplit.py + clahe_filter.py ──► data/splits/{train,val,test}, splits_clahe (YOLO)
                                                              │
                     training on Colab (YOLOv8n, Faster R-CNN, original + CLAHE)
                                                              │
                     validation metrics ──► detection/comparison ──► YOLOv8n selected ──► weights/best.pt
                                                                                             │
data/raw/videos/M01C02_final.mp4 ──► crop_video.py ──► cropped_video.mp4 ──► run_detection.py (cached boxes)
                                                                                             │
data/raw/continuous_bee_dataset ──► labels at frames 3k+10 ──► gt_mot.txt ──► run_trackers.py ──► evaluate.py
```

### Two kinds of "preprocessing"

| | Image filter (the experiment) | Model input handling (model-specific) |
|---|---|---|
| What | CLAHE (clip 2.0, 8 × 8 tiles) applied to the pixels | resize, normalisation, label format, augmentation |
| Where | `common/preprocessing.py` (Faster R-CNN dataset), `yolo_model/notebooks/clahe_filter.py` (same settings) | YOLO: Ultralytics, 640 px. Faster R-CNN: `detection/faster_rcnn/data/`, 800 px |
| Same for both models? | Yes (fair comparison) | No |

### Conventions between the stages

1. **One split.** `data/splits/*.txt`, created once (seed 42, stratified by tile size and bee density),
   used by both detectors and both variants. Check: `python -m common.split_dataset --check`.
2. **One prediction format** (Faster R-CNN, shared evaluator): `predictions.json` =
   `[{"image": "bee_001", "bbox": [x1, y1, x2, y2], "score": 0.91}, ...]`, boxes in original pixels.
3. **One training-log format**: `epoch,train_loss,val_loss,val_map50,val_map50_95,lr`; `common/plot_training.py`
   also reads the Ultralytics `results.csv`.
4. **Selection on validation only**: `detection/comparison/` uses `metrics_val.json` (shared evaluator) and the
   Ultralytics `final_metrics.csv` (val row); the table marks which evaluator produced each row.
5. **Detector -> tracker hand-off**: YOLOv8n runs once on the clip and its boxes are cached
   (`tracking/results/detections/`); every tracker reads the same boxes, so only the tracker changes.
6. **Tracking ground truth**: labels at video frame 3k + 10, pseudo-IDs by IoU ≥ 0.3 between consecutive
   labelled frames, MOTChallenge format (`frame,id,x,y,w,h,conf,-1,-1,-1`).
7. **Results placement**: results of one tracker in its own folder (`OC-SORT_tracker/results/`,
   `results/<tracker>/`); results shared by the trackers or comparing them in `tracking/results/`.

---

## Requirements checklist (*Project VISION instructions*)

| Instruction | Where it is fulfilled |
|---|---|
| **1. Preprocessing**: choose a filter | `common/preprocessing.py` (CLAHE, compared with unsharp, bilateral, gamma) |
| 1.1 Before / after images | `detection/yolo_model/results/clahe_preview/`, `report/presentation/source/assets/filter_*.png`, report §2.2 |
| 1.2 Same detector with and without the filter | YOLO: the two notebooks; Faster R-CNN: `configs/train_original.yaml` vs `train_filtered.yaml` |
| 1.3 Compare, discuss if no gain | `detection/faster_rcnn/results/val_results/frcnn_filter_val.*`, YOLO `final_metrics.csv`, report §3.1 |
| **2. Detection**: two different models | `detection/yolo_model/`, `detection/faster_rcnn/` |
| 2.1 Train / val / test sets | `data/splits/` |
| 2.1 Epochs, pretrained weights, best/last, optimiser, lr | `args.yaml`, `configs/*.yaml`, `run_info.json`, model READMEs |
| 2.1 Train and val loss, under/overfitting | `results.csv` + curves (YOLO), `train_log.csv` + `training_curves.png` (Faster R-CNN) |
| 2.1 Precision, recall, F1, mAP50, mAP50-95, confusion matrix | `final_metrics.csv`, `eval_val/` (YOLO); `metrics_val.json`, `confusion_matrix.png` (Faster R-CNN) |
| 2.2 Select on validation | `detection/comparison/results/detectors_original_val.*`, `model_selection.md` |
| 2.2 Test set for the selected model | `detection/yolo_model/results/original/eval_test/`, `final_metrics.csv` (test row) |
| **3. Tracking**: 2–3 trackers, same detector and video | `tracking/OC-SORT_tracker/run_trackers.py` (OC-SORT, ByteTrack, BoT-SORT) |
| 3.1 HOTA, DetA, AssA, IDF1, MOTA, IDSW + FPS | `tracking/results/summary.{md,csv}`, `tracker_comparison.png` |
| 3.2 Output videos: boxes, IDs, trails | `render_video.py` -> `*_tracked.mp4` (not in git), `preview_frame40.jpg` |
| 3.3 MOT export + evaluation against GT | `tracks_mot.txt` per tracker, `tracking/results/ground_truth/gt_mot.txt`, `evaluate.py` |
| 3.4 Failure cases | report §3.3 and §3.4, `tracking/Botsort_Bytetrack_trackers/results/failure_frames*/` |
| **4.1** Repository + README, requirements, code and configs | `README.md`, `requirements.txt`, `configs/`, fixed seeds, committed split |
| **4.2** Report | `report/Bee_Tracking_Technical_Report.{docx,pdf}` |

---

## Local + Colab workflow

| What | Where |
|---|---|
| Code, configs, small results (json, csv, png, txt) | GitHub |
| Datasets (zips), videos, weights, Colab runs | shared Google Drive `MyDrive/BeeTrackingProject/` |
| Detector training | Google Colab (Tesla T4) |
| Tracking, mask experiment, figures | laptop CPU |

```
MyDrive/BeeTrackingProject/
├── data/          bee_original.zip, bee_filtered.zip, continuous_frames.zip
├── runs/          faster_rcnn/<run>/ (best.pt, last.pt, logs, predictions)
└── weights/       best.pt (YOLOv8n, selected detector)
```
The YOLO notebooks read `MyDrive/splits.zip` / `splits_clahe.zip` and save their runs to
`MyDrive/Bee_Tracking_Project/results*`.

Paths are never hard-coded in the shared code: `common/paths.py` switches between the local folders and
Colab (`/content/data`, Drive) automatically.
