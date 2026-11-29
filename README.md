# Bee Tracking Project

Detection and multi-object tracking of honeybees in infrared hive video (IMT Mines Alès, Machine Vision, Group 4).

```
raw tiles ──► preprocessing ──► detection ─────────────────────────► tracking ──────────────────────► evaluation
              (CLAHE vs none)   YOLOv8n · Faster R-CNN                ByteTrack · BoT-SORT · OC-SORT    HOTA, IDF1, MOTA, IDSW
                                (trained on 312/640 px tiles)          on the 31 s clip of M01C02         on 305 labelled frames
```

| Stage | Main result |
|---|---|
| Preprocessing | CLAHE brings no gain: YOLOv8n val mAP50-95 0.617 (original) vs 0.613 (CLAHE) |
| Detection | **YOLOv8n selected**: val mAP50-95 0.617 / test 0.595; Faster R-CNN R50-FPN v2: val 0.583 |
| Tracking | **ByteTrack best**: HOTA 0.637, IDF1 0.814, 208 ID switches (BoT-SORT 0.636 / 0.810 / 226, OC-SORT 0.623 / 0.788 / 296) |
| Alternative | Pre-tracker mask (CLAHE + LMSF + Otsu + morphology): does not help, recovers 2 % of the missed bees |

Full write-up: [`report/Bee_Tracking_Technical_Report.docx`](report/Bee_Tracking_Technical_Report.docx).
Code: <https://github.com/Limammed/Bee_Tracking_Project_Group_4/>

---

## Contents
1. [Repository layout](#1-repository-layout)
2. [Installation](#2-installation)
3. [Running each stage](#3-running-each-stage)
4. [Where the results are](#4-where-the-results-are)
5. [Reproducibility notes](#5-reproducibility-notes)

---

## 1. Repository layout

```
Bee-Tracking-Project/
├── requirements.txt             pinned Python libraries
├── common/                      shared code: paths, split, filters, dataset builder, evaluator, curves
├── data/                        splits/ committed; raw/ and processed/ come from the shared Drive (not in git)
├── weights/                     best.pt = selected YOLOv8n (not in git)
├── detection/
│   ├── yolo_model/              YOLOv8n: Colab notebooks, data split, CLAHE copy, results
│   ├── faster_rcnn/             Faster R-CNN: model, training, prediction, configs, Colab notebooks, results
│   └── comparison/              detector comparison (table + figure)
├── tracking/
│   ├── OC-SORT_tracker/         the tracking pipeline used for the final results (all 3 trackers) + OC-SORT results
│   ├── alternative/             pre-tracker mask experiment (CLAHE + LMSF + Otsu + morphology)
│   ├── Botsort_Bytetrack_trackers/   first ByteTrack / BoT-SORT scripts (kept for history, see §5)
│   └── results/                 results common to the three trackers (comparison, ByteTrack, BoT-SORT)
└── report/                      technical report, presentation, figures, tables
```

Each stage folder has its own README with more detail:
[`detection/faster_rcnn/README.md`](detection/faster_rcnn/README.md),
[`detection/yolo_model/README.md`](detection/yolo_model/README.md),
[`tracking/README.md`](tracking/README.md), [`data/README.md`](data/README.md).

---

## 2. Installation

### 2.1 Python environment

Python 3.12 (tested locally; Colab uses 3.13). No GPU is needed for tracking: everything in
`tracking/` runs on a laptop CPU.

```bash
git clone https://github.com/Limammed/Bee_Tracking_Project_Group_4.git
cd Bee_Tracking_Project_Group_4
python3 -m venv .venv
source .venv/bin/activate                      # Windows: .venv\Scripts\activate

# without an NVIDIA GPU: CPU build of torch (avoids ~3 GB of CUDA libraries)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
# with an NVIDIA GPU / on Colab
pip install -r requirements.txt
```

All the scripts are run **from the repository root**.

### 2.2 Data and weights (not in git)

The data, the videos and the weights are too large for git. They are on the team's shared Google Drive,
in `MyDrive/BeeTrackingProject/` (`data/`, `weights/`, `runs/`). Place them like this:

```
data/raw/bee_dataset_tiled/        images/ + labels/   985 tiles (312 / 640 px), YOLO labels   -> detection
data/raw/continuous_bee_dataset/   images/ + labels/   305 labelled frames, polygon labels       -> tracking
data/raw/videos/M01C02_final.mp4                       full hive video (1920 x 1200, 30 fps, 20 min)
weights/best.pt                                        YOLOv8n trained on the original tiles (selected detector)
```

Check that your copy of the data matches the committed split:

```bash
python -m common.split_dataset --check        # prints "Split check OK."
```

---

## 3. Running each stage

| Stage | Where it runs | Entry point |
|---|---|---|
| 0. Data split | local | `python -m common.split_dataset` (done once, committed) |
| 1. Preprocessing | local | `python -m common.prepare_dataset` |
| 2a. YOLOv8n training | Google Colab (T4) | `detection/yolo_model/notebooks/*.ipynb` |
| 2b. Faster R-CNN training | Google Colab (T4) | `detection/faster_rcnn/colab_train.ipynb` |
| 2c. Detector comparison | Colab / local | `python -m detection.comparison.compare_detectors` |
| 3. Tracking | local CPU | `tracking/OC-SORT_tracker/*.py` |
| 4. Alternative (mask) | local CPU | `tracking/alternative/feasibility_check.py` |

### Stage 0 — Train / validation / test split (already done)

One fixed split of the 985 tiles, 70 / 15 / 15 % (689 / 148 / 148), seed 42, stratified by tile size
and bee density. Both detectors and both variants use it. **Do not regenerate it**, only check it:

```bash
python -m common.split_dataset --check
```
Lists: `data/splits/{train,val,test}.txt`, statistics and hashes: `data/splits/split_info.json`.

### Stage 1 — Preprocessing

The filters are defined once in [`common/preprocessing.py`](common/preprocessing.py)
(selected filter: CLAHE, clip limit 2.0, 8 × 8 tiles). Build the two dataset variants and the tracking frames:

```bash
python -m common.prepare_dataset              # -> data/processed/original, filtered, continuous
python -m common.prepare_dataset --zip        # + the zips uploaded to the Drive for Colab
```

| Output | Content |
|---|---|
| `data/processed/original/` | raw tiles + YOLO labels, `images/{train,val,test}` |
| `data/processed/filtered/` | same tiles through CLAHE (lossless PNG), same labels |
| `data/processed/continuous/` | the 305 labelled frames, polygons converted to boxes, `frames.csv` |

The YOLO notebooks read their own copy of the split (`data/splits/{train,val,test}/images|labels`):

```bash
mkdir -p detection/yolo_model/data
cp -r data/raw/bee_dataset_tiled detection/yolo_model/data/
python detection/yolo_model/configs/datasplit.py       # -> data/splits/{train,val,test}/
python detection/yolo_model/notebooks/clahe_filter.py  # -> detection/yolo_model/data/splits_clahe/
```
Zip `data/splits/` as `splits.zip` and `splits_clahe/` as `splits_clahe.zip` at the root of `MyDrive` for the notebooks.

### Stage 2 — Detection (Google Colab)

#### 2a. YOLOv8n

Open in Colab and run all cells:
[`YOLOV8_Training_No_Filter.ipynb`](detection/yolo_model/notebooks/YOLOV8_Training_No_Filter.ipynb) (original tiles) and
[`YOLOV8_Training_With_Filter_CLAHE.ipynb`](detection/yolo_model/notebooks/YOLOV8_Training_With_Filter_CLAHE.ipynb) (CLAHE tiles).
Each notebook trains, evaluates on val and test, plots the curves and saves the run to the Drive.

| Setting | Value |
|---|---|
| Model | `yolov8n.pt` (COCO pretrained), Ultralytics 8.4.182 |
| Epochs / patience | 100 / 20 |
| Image size / batch | 640 / 16 |
| Optimiser | AdamW, lr0 0.01, weight decay 0.0005, warm-up 3 epochs |
| Augmentation | Ultralytics defaults: mosaic (off for the last 10 epochs), scale 0.5, horizontal flip 0.5, HSV |
| Seed | 42 |

The exact arguments are saved in `detection/yolo_model/results/<variant>/yolov8n_bee/args.yaml`.
The `best.pt` of the original run is the detector used for tracking: copy it to `weights/best.pt`.

#### 2b. Faster R-CNN ResNet-50 FPN v2

Quick local checks (CPU):
```bash
python -m detection.faster_rcnn.model                                   # forward pass, 4 losses
python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_original.yaml \
       --epochs 1 --limit 8 --name smoke_test                           # training smoke test
```
Training on Colab: [`colab_train.ipynb`](detection/faster_rcnn/colab_train.ipynb) (set `VARIANT`), which runs
```bash
python -m common.colab_setup --parts original                        # data zips from the Drive -> /content/data
python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_original.yaml   # 30 epochs
python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_filtered.yaml   # 30 epochs, CLAHE
python -m detection.faster_rcnn.train --config detection/faster_rcnn/configs/train_original_80ep.yaml \
       --name original_80ep --resume                                 # original run continued to 80 epochs
```
(section 7 of the notebook first copies the finished 30-epoch run to `original_80ep/`, then resumes it.)
Validation: [`colab_evaluate.ipynb`](detection/faster_rcnn/colab_evaluate.ipynb), which runs
```bash
python -m detection.faster_rcnn.predict --weights <run>/best.pt --split val     # -> predictions.json
python -m common.eval_detection --pred <run>/val/predictions.json                # -> metrics_val.json + figures
```
All training settings are in the YAML configs ([`detection/faster_rcnn/configs/`](detection/faster_rcnn/configs/)):
COCO-pretrained, input resized to 800 px (short side), SGD lr 0.01 (momentum 0.9, weight decay 1e-4,
warm-up 300 iterations, ×0.1 after epochs 20 and 26), batch 4, flips + brightness/contrast, AMP, seed 0.

#### 2c. Comparison of the detectors

```bash
python -m detection.comparison.compare_detectors \
    detection/faster_rcnn/results/val_80ep/original_80ep/metrics_val.json \
    detection/yolo_model/results/original/yolov8n_bee/final_metrics.csv \
    --labels "Faster R-CNN R50-FPN v2" "YOLOv8n" --speed - "13.2@Tesla T4" \
    --train-logs detection/faster_rcnn/results/train_result/original/80ep_full/train_log.csv \
                 detection/yolo_model/results/original/yolov8n_bee/results.csv \
    --name detectors_original_val --title "Faster R-CNN vs YOLOv8n on val (original images)"

python -m common.plot_training detection/faster_rcnn/results/train_result/original/30ep \
    detection/faster_rcnn/results/train_result/filtered --labels "FRCNN original" "FRCNN CLAHE" \
    --name frcnn_filter_comparison --title "Faster R-CNN: CLAHE filter vs no filter"
```

### Stage 3 — Tracking (laptop CPU)

The three trackers are the Ultralytics 8.4.182 implementations. They run on **the same cached YOLOv8n
detections**, so only the tracker changes. Shared settings are in
[`tracking/OC-SORT_tracker/tracking_common.py`](tracking/OC-SORT_tracker/tracking_common.py)
(YOLO input 1920 px, confidence 0.25); tracker configs: [`ocsort.yaml`](tracking/OC-SORT_tracker/ocsort.yaml),
and the Ultralytics default `bytetrack.yaml` / `botsort.yaml`.

Run the steps in this order (times measured on an Intel Core Ultra 7 155H):

```bash
python tracking/OC-SORT_tracker/crop_video.py        # 1. 31 s clip 15:15-15:46 of M01C02 -> data/processed/Video/cropped_video.mp4 (930 frames, ~2 min)
python tracking/OC-SORT_tracker/check_setup.py       # 2. label <-> frame alignment (label k = frame 3k+10), timing
python tracking/OC-SORT_tracker/check_imgsz.py       #    (optional) why the frames go to YOLO at 1920 px
python tracking/OC-SORT_tracker/run_detection.py     # 3. YOLOv8n once on the 930 frames -> cached detections (~5 min)
python tracking/OC-SORT_tracker/run_trackers.py      # 4. OC-SORT, ByteTrack, BoT-SORT on the cached detections (~1 min)
python tracking/OC-SORT_tracker/evaluate.py          # 5. HOTA, DetA, AssA, IDF1, MOTA, IDSW with TrackEval -> summary
python tracking/OC-SORT_tracker/plot_comparison.py   # 6. comparison figure
python tracking/OC-SORT_tracker/render_video.py      # 7. output videos (boxes, IDs, trails, labels), H.264
```
Options: `run_trackers.py --trackers bytetrack`, `evaluate.py --trackers ocsort`,
`render_video.py --trackers ocsort --frames 90 --preview 40` (short test video + one frame as .jpg).
Every script prints its description with `--help`.

### Stage 4 — Alternative: pre-tracker mask

Feasibility check of a classical mask (CLAHE → LMSF local mean suppression → Otsu → morphology) meant to
correct YOLO's boxes before ByteTrack, on 20 labelled frames, 16 settings (~1 min):

```bash
python tracking/alternative/feasibility_check.py
```
The filters are in [`tracking/alternative/mask_pipeline.py`](tracking/alternative/mask_pipeline.py).
Result: the mask turns only 2 % of the bees YOLO misses into a usable box and would add about 50 false
boxes per frame, so the full pipeline was not built (report, section 3.4).

---

## 4. Where the results are

| Stage | Location | Content |
|---|---|---|
| Split | `data/splits/` | `train.txt`, `val.txt`, `test.txt`, `split_info.json` |
| YOLOv8n | `detection/yolo_model/results/{original,filtered}/` | `yolov8n_bee/` (args, `results.csv`, curves, `final_metrics.csv`), `eval_val/`, `eval_test/` (PR curves, confusion matrices) |
| Faster R-CNN | `detection/faster_rcnn/results/` | `train_result/` (logs, curves, summaries), `val_results/` (30 epochs, original vs CLAHE), `val_80ep/` (30 vs 80 epochs) |
| Detector comparison | `detection/comparison/results/` | `detectors_original_val.{md,csv,png}`, `model_selection.md` |
| Tracking setup | `tracking/results/setup_check/` | `frame_mapping.json` (label k = frame 3k+10), `alignment.csv`, `imgsz_check.csv`, example images |
| Detections for tracking | `tracking/results/detections/` | `yolov8n_imgsz1920_conf025.npz`, `detection_info.json` |
| Ground truth | `tracking/results/ground_truth/gt_mot.txt` | labels with pseudo-IDs, MOTChallenge format |
| Tracker comparison | `tracking/results/` | `summary.md`, `summary.csv`, `tracker_comparison.{png,pdf}` |
| ByteTrack, BoT-SORT | `tracking/results/{bytetrack,botsort}/` | `tracks_mot.txt`, `run_info.json`, `<tracker>_tracked.mp4`, `preview_frame40.jpg` |
| OC-SORT | `tracking/OC-SORT_tracker/results/` | same files as above |
| Alternative (mask) | `tracking/alternative/results/feasibility/` | `configs.csv` (16 settings), `best_setting.json`, `pipeline_steps.png`, `missed_bees.png`, `summary.md` |
| Report | `report/` | `Bee_Tracking_Technical_Report.docx`, `presentation/`, `figures/`, `tables/` |

Not in git (`.gitignore`): data, weights (`*.pt`), videos (`*.mp4`). The tracking videos are rebuilt by
`render_video.py`; the Colab runs (checkpoints, predictions) are on the Drive in `MyDrive/BeeTrackingProject/runs/`.

---

## 5. Reproducibility notes

- **Versions**: every library is pinned in `requirements.txt`; the YOLOv8n checkpoint records Ultralytics 8.4.182.
- **Seeds**: split 42, YOLOv8n 42, Faster R-CNN 0. GPU training on Colab is not bit-exact from run to run;
  the tracking stage is deterministic: re-running `run_detection.py` + `run_trackers.py` gave byte-identical
  ByteTrack tracks.
- **Label ↔ video alignment**: the 305 labels are one frame in three of the clip, label k = frame **3k + 10**
  (found by `check_setup.py`, stored in `frame_mapping.json`). Every tracking metric uses this mapping.
- **YOLO input size for tracking**: 1920 px. A bee is ~52 px in the video but ~90–100 px in the training tiles;
  at 640 px YOLO finds no bee at all (`imgsz_check.csv`).
- **Ground-truth identities**: the labels have no IDs; pseudo-IDs link each box to the most overlapping box of
  the previous labelled frame (IoU ≥ 0.3). An ID switch undone within 3 frames is not counted.
- **Speed** numbers depend on the machine (CPU timings above: Intel Core Ultra 7 155H, 8 threads).
- **First tracking scripts** (`tracking/Botsort_Bytetrack_trackers/`): absolute Windows paths and the label
  mapping 3k (10 frames early), so their metrics differ from the final ones; the pipeline in
  `tracking/OC-SORT_tracker/` replaces them for all three trackers.
- **Validation vs test**: every choice (filter, detector, tracker settings) was made on the validation split.
  The YOLO notebooks also report the test split for both variants (`eval_test/`); Faster R-CNN was
  evaluated on validation only.
