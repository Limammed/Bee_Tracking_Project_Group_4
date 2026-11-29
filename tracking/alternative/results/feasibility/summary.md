# Feasibility check: pre-tracker mask (CLAHE → LMSF + Otsu → morphology)

Script: `tracking/alternative/feasibility_check.py` (filters in `tracking/alternative/mask_pipeline.py`).
Data: 20 labelled frames from the tuning half (labels 0–149, video frames 10–457), 1,778 labelled bees, of which YOLO misses 253 (14 %).
YOLOv8n `weights/best.pt`, imgsz 1920, no retraining. "Missed" = no YOLO box at IoU ≥ 0.5 with conf ≥ 0.25,
the setting used for tracking.

Bees are darker than the comb in the IR video (77 vs 100 grey levels), so
LMSF = max(local mean − image, 0). 16 settings were tested: CLAHE on/off × LMSF window 51/101/151/201 px ×
morphology (open 3, close 5) or (open 5, close 9). All settings are in `configs.csv`.

## Result: the mask fails the test

| | Best mask setting¹ | Range over the 16 settings |
|---|---|---|
| Labelled bees covered by the mask (≥ 30 % of the box) | 59.6 % | 10–77 % |
| Mask blobs usable as boxes (IoU ≥ 0.5): recall / precision | 32.8 % / 30.9 % | recall 8–33 % |
| Blobs that merge 2+ bees | 17.2 % (34.5 % of bees are in one) | 4–25 % |
| False blobs per frame (no bee) | 31.1 | 9–68 |
| **Bees YOLO misses, turned into a usable box by the mask** | **2.0 %** | **0–3.6 %** |
| **Boxes the "add" step would create per frame / share that are real missed bees** | **49.5 / 0.3 %** | 36–111 / ≤ 0.4 % |
| "Remove" step (YOLO boxes with < 10 % mask): false boxes / real bees removed | 19 / 50 | always more real bees than false boxes |
| Otsu threshold over the 20 frames (flicker check) | 24.9 ± 0.2 | std ≤ 0.9 |

¹ Selected by blob F1: CLAHE, LMSF 101 px, open 5, close 9, min area 300 px.

**Reference without any filter:** YOLO's own low-score boxes (conf 0.05–0.25) recover **43.5 %** of the
missed bees at IoU 0.5, versus **2–4 %** for the mask.

## Why

- **Recovering missed bees:** the bees YOLO misses are the hard cases: touching another bee, half hidden,
  in shadow, at the image edge (`missed_bees.png`). The mask often covers them (47 %), but as part of a blob
  that also holds other bees or dark background, so the blob's box does not fit the bee.
- **Adding boxes:** the threshold also keeps the dark wooden frame, the gaps between combs and the dark cell
  centres (`pipeline_steps.png`, panels 4–6). Adding blobs would create about 50 false boxes per frame,
  hence new false tracks, the opposite of the goal.
- **Removing boxes:** removing YOLO boxes with no mask would drop 2.6 real bees for each false box.
- **What works:** CLAHE + LMSF do remove the flicker (Otsu threshold stable within ±1 grey level), and
  CLAHE helps the mask (coverage 60–77 % with CLAHE vs 10–42 % without). That isn't enough.

## Decision

Don't build the mask → ByteTrack pipeline: on these numbers it can only add false tracks or remove real bees.

## Finding for the next step

ByteTrack's second matching stage uses boxes with conf 0.1–0.25 (Ultralytics `bytetrack.yaml`:
`track_low_thresh: 0.1`, `track_high_thresh: 0.25`). The cached detections were saved at conf ≥ 0.25,
so this stage has received **no box** in any tracking run so far. Those low-score boxes recover 43.5 % of the
missed bees. Re-running detection at conf 0.1 gives ByteTrack the low-score stage it was designed with,
with no new filter and no retraining.
