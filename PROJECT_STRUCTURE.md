# Bee Tracking Project — Repository Structure

Team of 3. Each member **owns one folder** and only pushes changes inside it.
Shared code lives in `common/` and is changed only through a Pull Request that the
other two approve. Code is written locally; training / evaluation / tracking run on
**Google Colab**, with data and weights in a **shared Google Drive**.

| Member   | Owns                   | Responsibility |
|----------|------------------------|----------------|
| Member 1 | `detection/yolo_model/`      | YOLO detector: choice of version/size, training with & without filter, validation evaluation |
| Member 2 | `detection/faster_rcnn/` | Faster R-CNN (ResNet-50 FPN v2, torchvision): same full cycle |
| Member 3 | `tracking/`            | Tracking GT, 2–3 trackers, MOT export, tracking metrics, output videos, failure cases |
| All      | `common/`, `detection/comparison/`, `report/`, root files | Shared code, detector selection, final test evaluation, report |


---

## Two kinds of "preprocessing" — keep them separate

The YOLO model and the second model need different input handling. That is fine,
**as long as the image filter being evaluated is the same for both**.

| | **Image filter** (the experiment) | **Model input preprocessing** (model-specific) |
|---|---|---|
| What | CLAHE (or the filter you choose) applied to pixel values | Resize / letterbox, normalisation, annotation format, augmentations, tiling |
| Example | `apply_clahe(img, clip=2.0, grid=8)` | YOLO: letterbox to `imgsz=640`, YOLO txt. Faster R-CNN: resize min side 800, ImageNet mean/std, COCO json / tensors |
| Lives in | `common/preprocessing.py` — **one implementation** | `detection/<model>/data/` — owned by that member |
| Applied | Once, offline → `data/processed/{original,filtered}/` | On the fly, inside each model's dataloader |
| Same for both models? | **Yes** (required for a fair comparison) | **No** (each model does what it needs) |

Pipeline, for every image, at train **and** inference time:
```
raw image ──► [image filter, or none]  ──► [model-specific transforms] ──► model
              common/preprocessing.py      detection/<model>/data/
```

---

## Folder tree

```
Bee-Tracking-Project/
├── README.md                     # install, how to run EACH stage, where results are     (All) [req 4.1]
├── requirements.txt              # pinned versions (==) for ALL stages — edit via PR     (All) [req 4.1]
├── .gitignore
├── .github/CODEOWNERS
├── PROJECT_STRUCTURE.md          # this file
├── docs/                         # project instructions + lecture slides (PDF)
│
├── data/                         # ⚠ gitignored except README.md and splits/
│   ├── README.md                 # where the raw data is (Drive), how to rebuild processed/
│   ├── raw/                      # original files, never modified
│   │   ├── bee_dataset_tiled/    #   985 tiles → detection
│   │   ├── continuous_bee_dataset/ # 305 frames → tracking
│   │   └── videos/
│   ├── splits/                   # ✅ COMMITTED: train.txt (689) / val.txt (148) / test.txt (148)
│   │                             #    + split_info.json (seed, stats, sha256)          [req 2.1]
│   └── processed/                # built by common/prepare_dataset.py
│       ├── original/             #   canonical format: images/ + YOLO labels/, per split
│       └── filtered/             #   SAME images after the filter, SAME split           [req 1]
│
├── common/                       # 🔒 shared — PR + review by the other two
│   ├── paths.py                  # all paths; switches local ↔ Colab automatically
│   ├── colab_setup.py            # mount Drive, unzip data to /content, print GPU
│   ├── split_dataset.py          # ✅ DONE: fixed-seed 70/15/15 stratified split (+ --check)
│   ├── prepare_dataset.py        # builds processed/ from the split; polygon→bbox, dedupe boxes
│   ├── preprocessing.py          # THE image filter(s): apply_filter(img, name, **params)
│   ├── make_filter_examples.py   # before/after figures → report/figures/          [req 1.1]
│   ├── detector_interface.py     # the Detector API every model implements (see contracts)
│   ├── tiled_inference.py        # model-agnostic sliced inference for 1920×1200 frames
│   ├── eval_detection.py         # ONE evaluator for both models: P, R, F1, mAP50,
│   │                             #   mAP50-95, confusion matrix → metrics.json      [req 2.1]
│   └── plot_training.py          # train/val loss + mAP curves from train_log.csv   [req 2.1]
│
├── detection/
│   ├── yolo_model/               # 👤 Member 1 only
│   │   ├── README.md             # chosen version/size + why, exact commands, settings table
│   │   ├── configs/
│   │   │   ├── train_original.yaml   # epochs, imgsz, batch, optimizer, lr0, weights (COCO), seed
│   │   │   └── train_filtered.yaml   # identical except the dataset                 [req 1.2]
│   │   ├── data/                 # model-specific input handling (dataset yaml for Ultralytics)
│   │   ├── train.py              # saves best.pt + last.pt, writes train_log.csv
│   │   ├── predict.py            # writes predictions.json on a split (common format)
│   │   ├── detector.py           # implements common.detector_interface.Detector
│   │   ├── colab_train.ipynb     # thin launcher (setup → !python train.py ...)
│   │   ├── colab_evaluate.ipynb
│   │   └── results/              # ✅ committed small files only
│   │       ├── original/         #   train_log.csv, curves.png, metrics_val.json,
│   │       └── filtered/         #   confusion_matrix.png, pr_curve.png, examples/
│   │
│   ├── faster_rcnn/              # 👤 Member 2 only — SAME layout and SAME outputs as yolo_model/
│   │   ├── README.md
│   │   ├── configs/{train_original,train_filtered}.yaml
│   │   ├── data/                 # its own: YOLO→COCO conversion, resize, normalisation, aug.
│   │   ├── train.py              # must also save best + last checkpoints, train_log.csv
│   │   ├── predict.py            # → predictions.json in the SAME common format
│   │   ├── detector.py           # implements the same Detector interface
│   │   ├── colab_train.ipynb
│   │   ├── colab_evaluate.ipynb
│   │   └── results/{train_result,val_results}/{original,filtered}/   # train: logs + curves, val: metrics + figures
│   │
│   └── comparison/               # 👥 All
│       ├── compare_detectors.py  # reads */results/*/metrics_val.json → tables + plots [req 2.2]
│       ├── evaluate_test.py      # test set, ONLY the selected model, run ONCE        [req 2.2]
│       └── results/              # comparison_val.csv, filter_effect.csv, metrics_test.json
│
├── tracking/                     # 👤 Member 3 only
│   ├── README.md
│   ├── ground_truth/             # ✅ committed: MOT GT with track IDs for the 305 frames [req 3.3]
│   │   └── M01C02/{gt/gt.txt, seqinfo.ini}
│   ├── configs/                  # one yaml per tracker (e.g. bytetrack, botsort, ocsort)  [req 3.1]
│   ├── run_tracking.py           # --detector {yolo_model,faster_rcnn} --weights --tracker --source
│   ├── export_mot.py             # → frame,id,x,y,w,h,conf,-1,-1,-1                     [req 3.3]
│   ├── evaluate_mot.py           # TrackEval: HOTA, DetA, AssA, IDF1, MOTA, IDSW + FPS   [req 3.1]
│   ├── render_video.py           # boxes + IDs + trajectory trails                       [req 3.2]
│   ├── find_failures.py          # locate ID switches / lost tracks in the results       [req 3.4]
│   ├── colab_tracking.ipynb
│   ├── failure_cases/            # ✅ 3 cases: frames .png + notes.md (what went wrong)  [req 3.4]
│   └── results/
│       ├── mot/                  # predicted MOT txt per tracker
│       ├── metrics/              # tracking_comparison.csv (all trackers, same detector/videos)
│       └── videos/               # ⚠ gitignored (big) — on Drive, link in README        [req 3.2]
│
├── weights/                      # ⚠ gitignored — README.md with Drive links + which run made each
│
└── report/                       # 👥 All                                                 [req 4.2]
    ├── figures/                  # filter examples, curves, confusion matrices, tracking frames
    ├── tables/                   # CSVs copied from results/ folders
    └── report.(tex|docx)         # 4–5 pages: Intro, Methodology, Results, Discussion, Conclusion
```

---

## Contracts between the three parts (agree on day 1)

These are the only points where the parts touch. Fix them early and everyone can
work independently, whatever the second model turns out to be.

### 1. One split, one filter
`common/split_dataset.py` ran once (seed 42, 70/15/15, stratified by resolution and
bee density); `data/splits/*.txt` is committed. Verify with
`python -m common.split_dataset --check`. Both models and both variants (original / filtered) use exactly these
images. Nobody re-splits. Nobody reimplements the filter.

### 2. One prediction format
Every model's `predict.py` writes `predictions.json` — boxes in **original image pixels**,
after undoing that model's own resize/letterbox:
```json
[{"image": "bee_001", "bbox": [x1, y1, x2, y2], "score": 0.91}, ...]
```

### 3. One evaluator
`common/eval_detection.py --pred predictions.json --split val` computes all metrics
**the same way for both models** (Ultralytics and torchvision/COCO metrics differ
slightly, so their built-in numbers must not be compared directly). Output
`metrics_val.json`:
```json
{
  "model": "yolov8s", "variant": "filtered", "split": "val",
  "precision": 0.0, "recall": 0.0, "f1": 0.0, "map50": 0.0, "map50_95": 0.0,
  "tp": 0, "fp": 0, "fn": 0, "conf_threshold": 0.25,
  "epochs": 100, "imgsz": 640, "optimizer": "SGD", "lr0": 0.01, "pretrained": "COCO",
  "best_epoch": 0, "train_time_min": 0.0, "inference_ms": 0.0, "gpu": "Tesla T4", "seed": 0
}
```
plus `confusion_matrix.png` (TP / FP = background detected as bee / FN = missed bee).

### 4. One training log format
`train.py` of both models writes `train_log.csv` with columns
`epoch,train_loss,val_loss,val_map50,val_map50_95,lr` so `common/plot_training.py`
draws comparable curves (needed to discuss under/overfitting and best.pt vs last.pt).

### 5. One detector interface (detector → tracker hand-off)
```python
# common/detector_interface.py
class Detector:
    def __init__(self, weights: str, filter: str | None, conf: float = 0.25,
                 device: str = "cuda", tiled: bool = False): ...
    def predict(self, image_bgr) -> np.ndarray:
        """(N, 5) array: x1, y1, x2, y2, score — original image pixels.
        Applies the same filter the model was trained with, then its own transforms."""
```
Each model folder ships a `detector.py` implementing it. Tracking only ever calls
`Detector.predict()`, so Member 3 never needs to know if the winner is YOLO or not.
→ Use a **detector-agnostic tracker library** (e.g. `boxmot`: ByteTrack, BoT-SORT,
OC-SORT, StrongSORT, DeepOCSORT), not `ultralytics.track()`, which only works with
Ultralytics models.

### 6. Tracking evaluation data
The labels have no track IDs. Member 3 creates MOT ground truth for the 305 continuous
frames (week 1 — critical path). Tracking metrics are computed by running the trackers on
**those 305 frame images** (not the full video, whose frame numbering may differ from the
Roboflow export). The full videos are used for the demo output videos.

### 7. Scale
Tiles are 312/640 px; tracking frames are 1920×1200 with small bees. Each `Detector`
supports `tiled=True` (via `common/tiled_inference.py`) or a larger input size —
check recall on full frames before choosing.

---

## Requirements checklist (from *Project VISION instructions*)

| Instruction | Where it is fulfilled | Owner |
|---|---|---|
| **1. Preprocessing** — choose ≥ 1 filter | `common/preprocessing.py` | All |
| 1.1 Before/after example images | `common/make_filter_examples.py` → `report/figures/` | All |
| 1.2 Same detector trained with & without filter | `configs/train_original.yaml` vs `train_filtered.yaml` — **YOLO required, Faster R-CNN recommended** | M1 (M2) |
| 1.3 Compare / discuss if no gain | `comparison/results/filter_effect.csv` + report Discussion | All |
| **2. Detection** — two different models | `detection/yolo_model/`, `detection/faster_rcnn/` | M1, M2 |
| 2.1 Train/val/test sets | `data/splits/` (committed, fixed seed) | All |
| 2.1 Epochs, weights (COCO vs scratch), best.pt/last.pt, optimizer, lr | `configs/*.yaml` + `metrics_val.json` + model README | M1, M2 |
| 2.1 Train & val loss, under/overfitting | `train_log.csv` → `common/plot_training.py` → `results/*/curves.png` | M1, M2 |
| 2.1 Precision, recall, F1, mAP50, mAP50-95 | `common/eval_detection.py` → `metrics_val.json` | M1, M2 |
| 2.1 Confusion matrix | `common/eval_detection.py` → `confusion_matrix.png` | M1, M2 |
| 2.2 Select on validation (mAP50-95, P, **R**) | `comparison/compare_detectors.py` | All |
| 2.2 Test set only for final selected model | `comparison/evaluate_test.py` (run once) | All |
| **3. Tracking** — 2–3 trackers, same detector & videos | `tracking/configs/` + `run_tracking.py` | M3 |
| 3.2 Output videos: boxes, IDs, trails | `tracking/render_video.py` → Drive | M3 |
| 3.3 MOT format export + evaluation vs GT | `export_mot.py`, `ground_truth/`, `evaluate_mot.py` | M3 |
| 3.4 Three failure cases with frames + explanation | `tracking/failure_cases/` | M3 |
| 3.1 ≥ 3 metrics per tracker (HOTA, DetA, AssA, IDF1, MOTA, IDSW) | `results/metrics/tracking_comparison.csv` | M3 |
| 3.1 Runtime / FPS | `evaluate_mot.py` (detector FPS and tracker FPS separately) | M3 |
| **4.1** Repo + README (install, each stage, results location) | `README.md` + one README per folder | All |
| 4.1 `requirements.txt` with versions | root `requirements.txt` (pinned `==`) | All |
| 4.1 Code + configs to reproduce | `configs/`, fixed seeds, committed splits, Colab launchers | All |
| **4.2** Report 4–5 pages, 5 sections | `report/` | All |

---

## Local development + Colab training

**Rule: code in GitHub, data and weights in Google Drive, notebooks only launch scripts.**

| What | Where |
|------|-------|
| Scripts, configs, small results (json, csv, png) | GitHub |
| Datasets (zipped), videos (~4.9 GB) | Shared Google Drive |
| Training runs, `best.pt` / `last.pt`, output videos | Google Drive |
| Training, evaluation, tracking execution | Colab GPU |

### Shared Google Drive layout
One person creates the folder and shares it. Each member: right-click → **"Add shortcut
to Drive"** into `MyDrive/`, otherwise it is not visible from Colab.
```
MyDrive/BeeTracking/
├── data/
│   ├── bee_original.zip          # data/processed/original, built locally, uploaded once
│   ├── bee_filtered.zip          # data/processed/filtered
│   ├── continuous_frames.zip     # the 305 frames for tracking evaluation
│   └── videos/
├── runs/
│   ├── yolo_model/{original,filtered}/ # Member 1
│   ├── faster_rcnn/{original,filtered}/ # Member 2
│   └── tracking/                     # Member 3
└── weights/                      # final best.pt of each model (tracking hand-off)
```

### Workflow per experiment
1. **Local:** write the script, test it on CPU with a tiny run (1 epoch, ~5 % data).
2. **Push** to your branch.
3. **Colab:** open your `colab_*.ipynb` (File → Open notebook → GitHub):
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   !git clone -b <your-branch> https://github.com/<org>/Bee-Tracking-Project.git
   %cd Bee-Tracking-Project
   !pip install -q -r requirements.txt
   !python -m common.colab_setup          # unzip data from Drive to /content/data
   !python detection/yolo_model/train.py --config detection/yolo_model/configs/train_filtered.yaml
   ```
4. **Results back to git:** small outputs are copied to Drive; download them into your
   `results/` folder locally and commit from your machine (no GitHub token in Colab).

### Colab pitfalls
- Unzip data to `/content/` — training directly from Drive is very slow.
- Sessions disconnect: save checkpoints to Drive, resume from `last.pt`.
- Limited GPU quota: debug locally, spread long runs over the three accounts.
- Record GPU type and seed in `metrics_val.json` (affects FPS / runtime comparison).
- No hard-coded paths — use `common/paths.py`:
  ```python
  import os, sys
  from pathlib import Path
  # env var also works for `!python script.py` subprocesses on Colab
  IN_COLAB   = "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules
  REPO_ROOT  = Path(__file__).resolve().parents[1]
  DRIVE_ROOT = Path("/content/drive/MyDrive/BeeTracking")
  DATA_ROOT  = Path("/content/data") if IN_COLAB else REPO_ROOT / "data" / "processed"
  RUNS_ROOT  = DRIVE_ROOT / "runs" if IN_COLAB else REPO_ROOT / "runs"
  ```
- Notebooks merge badly: logic in `.py`, notebooks short, only edit your own, strip
  outputs (`pip install nbstripout && nbstripout --install`).

---

## Git workflow

- `main` is protected: no direct pushes, merge only through Pull Requests.
- Branches: `yolo/<topic>`, `frcnn/<topic>`, `tracking/<topic>`, `common/<topic>`.
- Before a PR: `git pull --rebase origin main`.
- Only touch your folder. A change to `common/` or `requirements.txt` = its own small PR.
- `requirements.txt`: add your libraries with pinned versions in a PR; check on Colab that
  the YOLO and Faster R-CNN dependencies install together (torch version!).
- Never commit: datasets, videos, `*.pt` / `*.pth`, `runs/`, notebook outputs.

### `.github/CODEOWNERS`
```
/detection/yolo_model/      @member1
/detection/faster_rcnn/   @member2
/tracking/            @member3
/common/              @member1 @member2 @member3
/requirements.txt     @member1 @member2 @member3
```

### `.gitignore`
```
data/raw/
data/processed/
runs/
weights/**/*.pt
weights/**/*.pth
*.mp4
*.avi
*.zip
**/results/videos/
__pycache__/
*.pyc
.venv/
venv/
.ipynb_checkpoints/
.DS_Store
.vscode/
.idea/
```

---

## Suggested plan (deadline 28 November 2026)

| Week | Member 1 (YOLO) | Member 2 (Faster R-CNN) | Member 3 (tracking) |
|------|-----------------|--------------------|---------------------|
| 1 (→ Oct 25) | Together: `prepare_dataset`, `preprocessing`, `paths`, `colab_setup`, splits committed, data on Drive; `detector_interface`, `eval_detection` | Faster R-CNN `data/` adapter | MOT ground truth on the 305 frames |
| 2 (→ Nov 1) | Train original + filtered | Train original + filtered | Tracking pipeline with a pretrained YOLO via the Detector API; TrackEval working |
| 3 (→ Nov 8) | Tune, `metrics_val.json`, curves | Tune, `metrics_val.json`, curves | 2–3 trackers, output videos |
| 4 (→ Nov 15) | Together: compare, select, test-set eval, `best.pt` → Drive | | Final runs with selected detector, FPS, 3 failure cases |
| 5 (→ Nov 28) | Report + README | Report + README | Report + README |
