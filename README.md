# Bee Tracking Project

Detection and multi-object tracking of bees in infrared hive videos
(IMT Mines Alès - VISION project). Pipeline: image preprocessing -> object
detection (YOLO + a second model) -> multi-object tracking.

See `PROJECT_STRUCTURE.md` for the repository layout and team workflow, and
`docs/` for the project instructions.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Get the data from the shared Google Drive (see `data/README.md`).

## Running each stage
1. **Data split** (already done, committed): `python -m common.split_dataset --check`
2. **Preprocessing**: TODO
3. **Detection**: see `detection/yolo_model/README.md` and `detection/faster_rcnn/README.md`
4. **Detector comparison**: TODO
5. **Tracking**: see `tracking/README.md`

## Where the results are
| Stage | Location |
|-------|----------|
| Split | `data/splits/` |
| Detection | `detection/*/results/`, `detection/comparison/results/` |
| Tracking | `tracking/results/`, `tracking/failure_cases/` |
| Weights, videos | Google Drive `MyDrive/BeeTracking/` (links in `weights/README.md`) |
