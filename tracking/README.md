# Tracking

Three trackers compared on the same YOLOv8n detections of a 31-second clip of the hive video, scored on the
305 labelled frames. Everything runs on a laptop CPU (no GPU).

| Tracker | HOTA | DetA | AssA | IDF1 | MOTA | ID switches | Tracker FPS |
|---|---|---|---|---|---|---|---|
| OC-SORT | 0.623 | 0.622 | 0.632 | 0.788 | 0.789 | 296 | 134 |
| **ByteTrack** | **0.637** | 0.622 | **0.660** | **0.814** | 0.791 | **208** | **299** |
| BoT-SORT | 0.636 | 0.622 | 0.659 | 0.810 | **0.795** | 226 | 56 |

Detector (YOLOv8n, imgsz 1920, CPU): 3.4 FPS, so the full pipeline runs at 3.2–3.4 FPS with any tracker.
Details: [`results/summary.md`](results/summary.md), figure [`results/tracker_comparison.png`](results/tracker_comparison.png).

## Folders

```
tracking/
├── OC-SORT_tracker/              the pipeline used for the final results (all three trackers)
│   ├── tracking_common.py        paths and shared settings (imgsz 1920, conf 0.25, IoU thresholds), GT loading
│   ├── ocsort.yaml               OC-SORT config (Ultralytics format; ByteTrack / BoT-SORT use the Ultralytics defaults)
│   ├── crop_video.py             1. clip 15:15-15:46 of M01C02_final.mp4 -> data/processed/Video/cropped_video.mp4
│   ├── check_setup.py            2. label <-> frame alignment, timing
│   ├── check_imgsz.py               (optional) YOLO input size study
│   ├── run_detection.py          3. YOLOv8n once on the 930 frames -> cached detections
│   ├── run_trackers.py           4. the three trackers on the cached detections
│   ├── evaluate.py               5. TrackEval metrics -> results/summary.{md,csv}
│   ├── plot_comparison.py        6. comparison figure
│   ├── render_video.py           7. output videos
│   └── results/                  OC-SORT only: tracks_mot.txt, run_info.json, ocsort_tracked.mp4, preview_frame40.jpg
├── alternative/                  pre-tracker mask experiment (CLAHE + LMSF + Otsu + morphology)
│   ├── mask_pipeline.py          the filters
│   ├── feasibility_check.py      measured against the labels on 20 frames, 16 settings
│   └── results/feasibility/      configs.csv, best_setting.json, summary.md, figures
├── results/                      common to the three trackers
│   ├── setup_check/              frame_mapping.json, alignment.csv, imgsz_check.csv, images
│   ├── detections/               yolov8n_imgsz1920_conf025.npz + detection_info.json
│   ├── ground_truth/gt_mot.txt   labels with pseudo-IDs (MOTChallenge format)
│   ├── bytetrack/, botsort/      tracks_mot.txt, run_info.json, <tracker>_tracked.mp4, preview_frame40.jpg
│   └── summary.md, summary.csv, tracker_comparison.{png,pdf}
└── Botsort_Bytetrack_trackers/   first ByteTrack / BoT-SORT scripts (history, see below)
```

## How to run

From the repository root, with `weights/best.pt` and `data/raw/videos/M01C02_final.mp4` in place
(see the main [README](../README.md#22-data-and-weights-not-in-git)):

```bash
python tracking/OC-SORT_tracker/crop_video.py        # ~2 min, 930 frames (refuses to overwrite, --force to redo)
python tracking/OC-SORT_tracker/check_setup.py
python tracking/OC-SORT_tracker/run_detection.py     # ~5 min (0.29 s per frame)
python tracking/OC-SORT_tracker/run_trackers.py      # --trackers ocsort bytetrack botsort
python tracking/OC-SORT_tracker/evaluate.py
python tracking/OC-SORT_tracker/plot_comparison.py
python tracking/OC-SORT_tracker/render_video.py      # --trackers ocsort --frames 90 --preview 40 for a quick test

python tracking/alternative/feasibility_check.py     # the mask experiment (~1 min)
```

## Method

- **Same detections for every tracker**: YOLOv8n (`weights/best.pt`, original tiles) runs once, the boxes are
  cached, and each tracker reads the same boxes. Tracker speed = `tracker.update()` only.
- **Input size 1920 px**: a bee is ~52 px in the video but ~90–100 px in the training tiles. At 640 px YOLO
  finds no bee (recall 0); at 1920 px recall is 0.88 (`results/setup_check/imgsz_check.csv`).
- **Label alignment**: label k of `continuous_bee_dataset` is frame **3k + 10** of the clip, for all 305 labels
  (high-pass image correlation 0.995 vs 0.967 for frame 3k; `results/setup_check/frame_mapping.json`).
- **Ground truth**: the labels have no identities; pseudo-IDs link each box to the most overlapping box of the
  previous labelled frame (IoU ≥ 0.3): 305 frames, 26,817 bees, 327 pseudo-IDs.
- **Metrics**: TrackEval 1.3.0. HOTA, DetA, AssA averaged over IoU 0.05–0.95; MOTA, IDSW, IDF1 at IoU 0.5.
  The trackers run on all 930 frames and are scored on the 305 labelled ones; an ID switch undone within
  3 frames is not seen.
- **Videos**: tracked box + ID in the colour of the track, 1 s trail, labels as dashed green boxes (each label
  held for 3 frames), H.264 so they play in PowerPoint and browsers.

## First scripts (`Botsort_Bytetrack_trackers/`)

The first ByteTrack / BoT-SORT runs, kept unchanged for history. They use absolute Windows paths and compare
label k with frame 3k (10 frames too early), so their metrics (e.g. ByteTrack IDF1 0.795, 63 ID switches) are
not comparable with the table above. The pipeline in `OC-SORT_tracker/` replaces them for the three trackers.
