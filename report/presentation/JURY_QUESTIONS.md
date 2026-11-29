# Jury questions: preparation sheet

Questions the jury is likely to ask about the project, with a short answer based only on our real results
(sources in brackets). "Slide N" = slide of `VISION_Project_Presentation.pptx`.
Section 11 lists the **difficult questions** (weak points): read it first.

Answer pattern: **short answer first** (one sentence, with the number), then one reason, then stop.
If you do not know: say so, and say how you would check it. Never guess a number.

---

## 1. Project and data

**1.1 What is the goal of the project?**
Detect every bee in infrared hive images and follow each bee across the frames of a video with a stable ID:
preprocessing → detection (2 detectors compared) → tracking (2 trackers compared) → evaluation.

**1.2 What data did you use?**
Two labelled datasets: 985 image tiles (312 or 640 px) for detection, and 305 labelled consecutive frames
(26,817 boxes after cleaning) for tracking, plus the hive video `M01C02_final.mp4` (1920×1200).

**1.3 How did you split the data? (slide 2)**
Once, 70 / 15 / 15 → 689 / 148 / 148 tiles (8,529 / 1,958 / 1,907 boxes), seed 42, stratified by tile size
(312 / 640 px) and by number of bees per tile (low / mid / high). The lists are committed with a checksum
(`data/splits/`, `split_info.json`): every model and variant uses exactly the same images.

**1.4 Why stratify?**
So that train, val and test each contain the same mix of small / large tiles and easy / crowded tiles.
A random split could put most crowded tiles in one part and bias the comparison.

**1.5 What is each part used for?**
Train: learning. Val: every choice (filter, detector, epochs, confidence threshold). Test: used once, at the
end, for the selected model only (slide 7).

**1.6 Did you clean the labels?**
In the tracking dataset the polygons were converted to boxes and 74 near-duplicate boxes (IoU > 0.9) were
removed. Ultralytics also drops one exact duplicate label in val (1,957 boxes instead of 1,958).

**1.7 How many bees per image?**
About 88 labelled bees per frame on average in the tracking frames. Tiles vary; that is why the split is
stratified by bee count.

---

## 2. Preprocessing (slide 3)

**2.1 Which filters did you try?**
Six variants were compared on the 148 val tiles: none, CLAHE, unsharp mask, bilateral, gamma, CLAHE + unsharp.
CLAHE (clip limit 2.0, grid 8×8) was selected and used for training.

**2.2 Why CLAHE?**
Chosen by visual inspection: the infrared lighting is uneven across the hive and CLAHE equalises contrast
locally. The numbers on slide 3 were measured **after** training, to explain the result, not to choose the filter.

**2.3 What do the two charts on slide 3 measure?**
Mean over the 148 val tiles (`source/filter_stats.py`):
- RMS contrast = standard deviation of the pixels: none 41.3 → CLAHE 49.4 (contrast goes up);
- bee / background separation d = |mean(background) − mean(inside bee boxes)| / pooled std:
  none 0.83 → CLAHE 0.50 (separation goes down).

**2.4 So why did CLAHE not help? (slides 3 and 5)**
It raises the contrast of everything, the honeycomb included: the comb gains as much as the bees, so bees
stand out less (d 0.83 → 0.50). And the detectors already learn their own contrast features from the raw
images. Result: −0.004 val mAP50-95 for both detectors, within training noise.

**2.5 Then why keep the original images?**
No gain, and one step less: no preprocessing to reproduce on every video frame at inference time.

**2.6 Did you try the other filters in training?**
No. Only "none" and CLAHE were trained (4 runs: 2 detectors × 2 variants). The other filters were only
measured on images.

**2.7 Is the CLAHE image grayscale?**
Yes, the filtered images are saved as grayscale PNG. The infrared images carry no colour information anyway.

---

## 3. Data augmentation (slide 2)

**3.1 Which augmentations?**
Train split only. YOLOv8n (Ultralytics): mosaic 1.0, horizontal flip 0.5, HSV jitter (0.015 / 0.7 / 0.4),
scale 0.5, translate 0.1. Faster R-CNN (ours): horizontal and vertical flip 0.5 each, brightness / contrast
±20 % with probability 0.5.

**3.2 Why are they different?**
Each framework's standard recipe: Ultralytics' defaults for YOLO, and a simple torchvision pipeline for
Faster R-CNN. Vertical flips are valid for bees seen from above. We did not tune augmentation; it is a
difference between the two runs, along with others (section 6).

**3.3 Why no augmentation on val / test?**
They must measure the model on real, unmodified images.

---

## 4. The detectors (slide 4)

**4.1 Why these two models?**
One per family: YOLOv8n is one-stage (one pass, very fast); Faster R-CNN is two-stage (proposals then
classification, classically accurate). The comparison shows the speed / accuracy trade-off on our data.

**4.2 Explain YOLOv8n in two sentences.**
A CSP/C2f backbone extracts features, an FPN + PAN neck mixes scales, and an anchor-free head predicts boxes
and scores in one pass; NMS keeps the best boxes. 3.0 M parameters.

**4.3 Explain Faster R-CNN in two sentences.**
A ResNet-50 + FPN backbone, a Region Proposal Network that proposes candidate regions, RoI Align that crops
their features, and a head that classifies and refines each box. 43 M parameters (torchvision
`fasterrcnn_resnet50_fpn_v2`).

**4.4 Were they pretrained?**
Yes, both on COCO, then fine-tuned on our bee tiles.

**4.5 Input sizes?**
YOLOv8n: 640 px (letterbox). Faster R-CNN: resized so that the short side is 800 px (long side ≤ 1333).

**4.6 Training settings?**
YOLOv8n: 100 epochs, batch 16, AdamW, lr0 0.01, patience 20, seed 42 (`args.yaml`).
Faster R-CNN: batch 4, SGD lr 0.01 (momentum 0.9, weight decay 1e-4), 300 warmup iterations, lr ÷10 after
epochs 20 and 26, mixed precision, seed 0; then continued to 80 epochs (section 5).

**4.7 Why batch 4 for Faster R-CNN?**
Memory on a free Colab T4 with 800 px images (plan: 2–4). The backbone uses frozen BatchNorm, so small
batches train fine. Peak GPU memory was about 3.1–3.3 GB.

**4.8 Did you test other models (SSD, RetinaNet, YOLOv5, DETR)?**
No. They were considered but **not implemented or tested** (slide 4).

---

## 5. Training and the 80 epochs

**5.1 How long did training take? (slide 4)**
On a Colab T4: YOLOv8n 100 epochs in 22 min; Faster R-CNN 80 epochs in 150 min.

**5.2 Why 80 epochs for Faster R-CNN and 100 for YOLO?**
Faster R-CNN was first trained for 30 epochs (58 min). It was then continued from epoch 30 to 80 with a
second learning-rate cycle (0.001 for epochs 31–65, 0.0001 for 66–80), to check whether longer training
closes the gap with YOLO.

**5.3 Did the 50 extra epochs help?**
Barely: val mAP50-95 0.582 (30 epochs) → 0.583 (80 epochs), best at epoch 39. That is within training noise.
Faster R-CNN had already levelled off at about 0.58.

**5.4 Is there overfitting?**
For Faster R-CNN after epoch 30, yes: the train loss kept falling (0.217 → 0.127) while the val loss rose
(0.480 → 0.536). The extra epochs mostly fit the training images. `best.pt` keeps the best val epoch (39),
so the model we report is not the last, overfitted one.

**5.5 How did you "continue" the training?**
`last.pt` saves everything at each epoch: weights, optimizer momentum, scheduler position, mixed-precision
scaler, best score. The run was resumed from epoch 30 with a new config that only changes the learning rate
from epoch 31; epochs 1–30 are exactly the original run (on a copy, so the 30-epoch run is kept).

**5.6 Was YOLOv8n still improving?**
Yes, its best epoch is the last one (100). It is not fully saturated; training longer could still help.

**5.7 How do you choose the model checkpoint?**
The epoch with the highest val mAP50-95 (`best.pt`), for both detectors.

**5.8 Did you repeat runs with different seeds?**
No, one run per setting (free Colab time). That is why we treat differences below about 0.01 as noise.

---

## 6. Detection evaluation (slides 5, 6, 7)

**6.1 What is mAP50-95?**
Average precision averaged over IoU thresholds 0.50, 0.55, …, 0.95 (COCO 101-point AP). It rewards boxes
that are well placed, not only bees that are found. mAP50 uses IoU 0.5 only.

**6.2 Why is mAP50-95 your main criterion?**
The trackers match boxes between frames by IoU: well-placed boxes give more reliable associations.

**6.3 Precision, recall, F1: at which threshold?**
At the confidence threshold that maximises F1 on val, with a match at IoU ≥ 0.5. For Faster R-CNN (80 epochs)
the threshold is 0.73: 1,641 TP, 201 FP, 317 FN.

**6.4 Results on val (slide 6)?**
YOLOv8n 0.617 mAP50-95 / 0.900 mAP50 / F1 0.851; Faster R-CNN 0.582 / 0.892 / F1 0.867 (30-epoch run, shown on slides 5 and 6; after 80 epochs 0.583 / 0.884 / 0.864).

**6.5 Test results (slide 7)?**
YOLOv8n only (the selected model), run once: test mAP50-95 0.595, mAP50 0.901, precision 0.910,
recall 0.813, F1 0.859. Close to val (0.617), so the choice made on val holds on unseen tiles.

**6.6 Why is test lower than val?**
Different images (148 unseen tiles); a gap of about 0.02 is normal and the model was selected on val, which
gives a small optimistic bias on val. Same order of magnitude: no sign of a problem.

**6.7 What kind of errors does Faster R-CNN make?**
Of its 201 false positives, 132 are badly placed boxes (the bee is there but IoU < 0.5), 66 are background
and 3 are duplicates. The weakness is box placement, which matches its lower mAP50-95.

**6.8 Why does Faster R-CNN have a higher F1 but a lower mAP?**
F1 is at IoU 0.5 only (finding the bee); mAP50-95 also rewards precise placement. Faster R-CNN finds the bees
as well as YOLO but places the boxes less precisely. And the F1 gap (0.012) is within the evaluator difference.

---

## 7. Comparison and decision (slides 5–6)

**7.1 Which detector did you select and why?**
YOLOv8n on the original images: higher val mAP50-95 (0.617 vs 0.582, +0.035; 0.583 after 80 epochs), 14× fewer parameters
(3.0 M vs 43 M), about 4× faster on the same T4 (≈ 13 ms vs ≈ 52 ms per image), and no filtering step.

**7.2 Is the comparison fair?**
Same split, same 148 val images, both COCO-pretrained. But the evaluators differ (Ultralytics `val()` for
YOLO, our pycocotools-equivalent evaluator for Faster R-CNN): differences below about 0.01 are not
meaningful. The 0.035 mAP50-95 gap is well above that; the precision / recall / F1 gaps (≤ 0.02) are not.

**7.3 Why not evaluate YOLO with your own evaluator too?**
Honest answer: it would make the comparison stricter, and it is the first thing we would add. Both evaluators
use the same principles (COCO 101-point AP, F1-optimal threshold), so the conclusion should not change for a
gap of 0.035.

**7.4 How was speed measured?**
Both on a Tesla T4. YOLOv8n: Ultralytics log, pre-process + inference + post-process ≈ 13.2 ms/image.
Faster R-CNN: one model call on an image already on the GPU (resize and post-processing included, mixed
precision) ≈ 52.2 ms/image. Not measured identically, so "≈ 4×" is indicative.

**7.5 Is it fair to compare a "nano" model with a ResNet-50 model?**
The sizes are deliberately different (light vs heavy family). The smallest YOLO already wins on mAP50-95; a
larger YOLO (s / m) would likely widen the gap. Faster R-CNN could improve with tuning (anchor sizes,
input size), which we did not try; more epochs did not help.

**7.6 Which Faster R-CNN model is shown on slides 5 and 6?**
The same one on both slides: the 30-epoch run on original images (0.582 / 0.892 / 0.867), which has the same
training length as its CLAHE variant. It was then continued to 80 epochs (curve on slide 6): 0.583, only +0.001,
so the comparison with YOLO does not change (gap 0.035 at 30 epochs, 0.034 at 80).

---

## 8. Tracking method (slides 8–9)

**8.1 How does tracking work?**
Tracking-by-detection: YOLOv8n detects the bees in each frame; the tracker predicts where each existing track
should be (Kalman filter, constant velocity), then matches predictions and new detections by IoU with the
Hungarian algorithm. Matched detections keep their ID; unmatched ones start new tracks.

**8.2 ByteTrack vs BoT-SORT?**
ByteTrack also uses low-confidence detections in a second association step, which recovers partly hidden
bees. BoT-SORT = ByteTrack plus camera-motion compensation (and optional appearance features).

**8.3 Why are their results so close?**
The camera is fixed, so BoT-SORT's camera-motion compensation brings almost nothing. A truly different third
tracker (e.g. OC-SORT) is in the next steps.

**8.4 Which tracking settings?**
Ultralytics `bytetrack.yaml` / `botsort.yaml` with their default parameters, detection confidence 0.25,
input size 1920, on a 31 s clip of `M01C02` (15:15–15:46, 930 frames).

**8.5 The detector was trained on 312 / 640 px tiles. How do you run it on 1920×1200 frames?**
We run YOLOv8n on the full frame at input size 1920, close to the native resolution, so bees keep roughly the
pixel size they had in the training tiles. 1920 found the most bees in our tests. Tiled (sliced) inference
is the other option; it was not used for the tracking results.

**8.6 Why YOLOv8n for tracking and not Faster R-CNN?**
It is the selected detector (better box placement, much faster on every frame). Tracking with Faster R-CNN
was not run.

---

## 9. Tracking evaluation (slide 10)

**9.1 What are IDF1, MOTA and ID switches?**
- IDF1: share of detections that carry the correct identity over time (identity consistency).
- MOTA: 1 − (misses + false positives + ID switches) / number of ground-truth boxes (overall accuracy).
- ID switch: a ground-truth bee that changes predicted ID.

**9.2 Results?**
ByteTrack IDF1 0.795, MOTA 0.728, 63 ID switches, 180 IDs created; BoT-SORT 0.793 / 0.732 / 57, 175 IDs.
Precision ≈ 0.92, recall ≈ 0.80 for both. 26,891 labelled bees evaluated.

**9.3 You had no true identities in the labels. How did you compute IDF1?**
The tracking labels have boxes but no IDs. We linked the boxes of consecutive labelled frames with IoU ≥ 0.3
to create pseudo-IDs (one labelled frame every 3 video frames), then evaluated with `motmetrics`
(detection match at IoU ≥ 0.5). This is approximate (401 pseudo-IDs, many very short), so IDF1 and ID
switches are approximate too. It is our main limitation.

**9.4 Why 180 IDs when there are about 88 bees per frame?**
Bees enter and leave the field, and each ID switch or lost track creates a new ID. Fewer unique IDs
(closer to the number of bees) = fewer identity breaks.

**9.5 The failure report counts 85 switches for ByteTrack, the table 63. Why?**
Two counting rules. The table is `motmetrics`, which keeps an existing match when it is still valid. The
failure-frame script counts every change of the matched ID (frame by frame, Hungarian at IoU ≥ 0.3), so it
counts more. We use the `motmetrics` value for results and the script only to find example frames.

**9.6 Why is FPS so low (1.3)?**
It includes detection on full 1920 px frames and writing the annotated output video, not only the tracker.
It is not a real-time measurement.

**9.7 Show us a failure case. (slide 10)**
ByteTrack frame 483: bee 280 changes ID from 152 to 165 (magenta) in a crowded area where bees touch and
overlap. Failure types saved: ID switches and frames with many missed bees (≥ 25 % of labelled bees missed),
in crowded or occluded regions.

**9.8 Why are there misses?**
Recall is about 0.80: partly hidden bees, bees on the edge of the frame and bees pressed together are found
with low confidence or merged into one box.

---

## 10. Limits and next steps (slide 11)

**10.1 What are the main limitations?**
- Tracking ground truth uses pseudo-IDs (approximate IDF1 / ID switches).
- One training run per setting (no repeated seeds).
- Different evaluators for YOLO and Faster R-CNN (±0.01).
- Tracking evaluated on one 31 s clip of one video.
- Speed timings not measured identically for the two detectors.

**10.2 What is the next-step pipeline on slide 11?**
A plan, **not implemented yet**: on every frame, CLAHE → LMSF mask with Otsu thresholding → morphological
refinement → YOLOv8n → tracker, to separate bees from the comb and reduce ID switches and misses.

**10.3 Why add CLAHE again if it did not help detection?**
On its own it did not help; the plan is to use it as the first step of a mask that removes the comb
background, which is a different use. It has to be tested; we make no claim about the result.

**10.4 What else would you try?**
A larger YOLO (s / m) or longer YOLO training (still improving at epoch 100), a tracker with appearance or
motion cues (OC-SORT), labels with true IDs for tracking, evaluation on other videos.

---

## 11. Difficult questions (prepare these)

**11.1 "Your Faster R-CNN got 50 more epochs and gained 0.001. Was it worth it?"**
Yes as an experiment: it shows the gap with YOLO is not due to training length (best at epoch 39, then
overfitting). No in accuracy. We report it as a negative result.

**11.2 "Isn't the 0.035 gap just the evaluator?"**
The evaluators agree to about ±0.01 (same COCO 101-point AP); 0.035 is three times that. The
precision / recall / F1 gaps (≤ 0.02) we do **not** claim as meaningful.

**11.3 "You chose CLAHE before measuring. Isn't that backwards?"**
Yes, CLAHE was chosen visually. We then tested it the right way (training with and without it on the same
split), found no gain, and measured why. The decision (no filter) comes from the training results.

**11.4 "Your tracking ground truth is made by an algorithm. Can we trust IDF1?"**
Only approximately. The detection part (precision / recall / MOTA misses and FPs) is reliable; the identity
part (IDF1, ID switches) depends on the pseudo-ID linking. True IDs would be needed for an exact value.

**11.5 "Why not train the trackers?"**
ByteTrack and BoT-SORT (without re-ID) have no learned part: they use the detector's boxes, a Kalman filter
and IoU matching. Only their thresholds could be tuned; we used the defaults.

**11.6 "Your test score is lower than val. Did you overfit to val?"**
Slightly optimistic val is expected because choices were made on val. Test (0.595) stays close to val
(0.617), and test was used only once, after all choices.

**11.7 "Why is the decision slide's speed for Faster R-CNN 52 ms if earlier you said 13 s?"**
The 13 s/image was a CPU measurement of the 30-epoch model. The 52 ms is on a T4 GPU, measured when the
80-epoch model was evaluated. Only the GPU numbers are compared.

**11.8 "What did each member do?"**
Member 1: YOLOv8 (`detection/yolo_model/`). Member 2: Faster R-CNN (`detection/faster_rcnn/`). Member 3:
tracking (`tracking/`). Shared: data split and preprocessing (`common/`), comparison, report.
(Adapt with what each person actually did.)

**11.9 General questions: answer personally, briefly**
- What was the hardest part? / What would you do differently? / What did you learn?
- Suggestions: honest evaluation without true IDs; making two frameworks comparable (same split, shared
  evaluator); working with Colab limits (resume from checkpoints).

---

## 12. Numbers to know by heart

| Topic | Number |
|---|---|
| Tiles | 985 = 689 train / 148 val / 148 test (70 / 15 / 15, seed 42) |
| Boxes | 8,529 / 1,958 / 1,907 |
| CLAHE | clip 2.0, grid 8; separation d 0.83 → 0.50; −0.004 mAP50-95 for both detectors |
| YOLOv8n val | mAP50-95 **0.617**, mAP50 0.900, F1 0.851 |
| YOLOv8n test | mAP50-95 **0.595**, mAP50 0.901, F1 0.859 |
| YOLOv8n | 3.0 M parameters, 100 epochs, 22 min, ≈ 13 ms/image (T4) |
| Faster R-CNN val (slides 5–6, 30 ep) | mAP50-95 **0.582**, mAP50 0.892, F1 0.867 (80 ep: 0.583 / 0.884 / 0.864, best epoch 39) |
| Faster R-CNN | 43 M parameters, 80 epochs, 150 min, ≈ 52 ms/image (T4) |
| Gap | +0.035 mAP50-95 for YOLOv8n (+0.034 vs the 80-epoch model) |
| ByteTrack | IDF1 **0.795**, MOTA 0.728, 63 ID switches, 180 IDs |
| BoT-SORT | IDF1 0.793, MOTA 0.732, 57 ID switches, 175 IDs |
| Tracking clip | 31 s, 930 frames, 305 labelled frames, ~88 bees per labelled frame, 26,891 bees evaluated |
