# Tracking results: OC-SORT, ByteTrack, BoT-SORT

Detector: YOLOv8n (original images), imgsz 1920, conf 0.25, same cached detections for every tracker. Video: 930 frames, 30 fps, 1920x1200.
Ground truth: 305 labelled frames (video frame 3k+10), 26817 bees, 327 pseudo-IDs. Metrics: TrackEval 1.3.0.

| Tracker | HOTA | DetA | AssA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|---|---|
| OC-SORT | 0.623 | 0.622 | 0.632 | 0.788 | 0.789 | 296 |
| ByteTrack | **0.637** | 0.622 | **0.660** | **0.814** | 0.791 | **208** |
| BoT-SORT | 0.636 | **0.622** | 0.659 | 0.810 | **0.795** | 226 |

| Tracker | Recall | Precision | IDP | IDR | FP | FN | Frag | unique_ids |
|---|---|---|---|---|---|---|---|---|
| OC-SORT | 0.866 | 0.930 | 0.818 | 0.761 | 1749 | 3608 | 642 | 325 |
| ByteTrack | 0.864 | 0.930 | 0.845 | 0.785 | 1745 | 3644 | 622 | 337 |
| BoT-SORT | 0.867 | 0.932 | 0.840 | 0.782 | 1705 | 3556 | 612 | 324 |

| Tracker | Detector FPS | Tracker FPS | Detector + tracker FPS |
|---|---|---|---|
| OC-SORT | 3.390 | 133.800 | 3.310 |
| ByteTrack | 3.390 | 299.400 | 3.360 |
| BoT-SORT | 3.390 | 55.700 | 3.200 |

Speed on Intel(R) Core(TM) Ultra 7 155H (CPU, 8 threads). Detector FPS = YOLO pre-process + inference + NMS per frame; tracker FPS = tracker.update() only.

Notes:
- HOTA, DetA, AssA: mean over IoU thresholds 0.05-0.95. MOTA, IDSW, IDF1: IoU 0.5.
- Scored on the 305 labelled frames only; an ID switch undone within 3 frames is not counted.
- Pseudo-IDs come from linking labels between labelled frames (IoU >= 0.3): identities are approximate.
- unique_ids = track IDs created over all 930 frames.
