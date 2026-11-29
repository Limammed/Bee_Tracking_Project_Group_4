# Presentation guide

Deck: `VISION_Project_Presentation.pptx` (11 slides, 16:9, white background, navy + amber).
The slides carry little text on purpose: the explanations are in each slide's **speaker notes**.
About **10–12 minutes** in total (≈ 1–1.5 min per slide), then questions.

## Files

| File | Use |
|---|---|
| `VISION_Project_Presentation.pptx` | The deck. Tracking video embedded on slide 7 |
| `bytetrack_tracking_demo.mp4` | The same video as a separate file (H.264, 1280×800, 31 s), for Canva or as a backup. Not in git (`*.mp4` is ignored): share it through Drive |
| `tracking_poster.jpg` | Video cover image (frame at 20 s) |
| `source/assets/` | Real project images used on the slides (filter outputs, predictions, raw frame, tracking and failure-case crops) |
| `source/build_deck.py` | Rebuilds the deck from the project results (`python report/presentation/source/build_deck.py`) |
| `source/make_icons.py` | Renders the pipeline icons to `source/assets/icons/` (Font Awesome Free, license CC BY 4.0: credit "Icons: Font Awesome" if the slides are published) |
| `source/filter_stats.py` | Recomputes the filter numbers on slide 2 (`python -m report.presentation.source.filter_stats`) |

## Slide by slide: what is shown and the one sentence to land

| # | Slide | Visual | Key message | Speaker (suggestion) |
|---|---|---|---|---|
| 1 | Title | Image chain: raw frame → CLAHE → detection → tracking → IDF1 | Find each bee and keep its identity, in five stages | Any |
| 2 | Data preparation | 5-step data pipeline + 70/15/15 split bar + data augmentation per model (tracking data: in the notes) | One fixed, stratified split (689 / 148 / 148) shared by every model; test only for the final result | Member 1 or 2 |
| 3 | Preprocessing | 6 filtered tiles + 2 bar charts (contrast, bee/background separation) | CLAHE raises contrast, but the comb gains as much as the bees | Member 1 or 2 |
| 4 | Two detectors | Input tile → architecture stages (icons) → real prediction, for each model + comparison table | One model per family; SSD, RetinaNet, YOLOv5, DETR **not tested** | Members 1 + 2 |
| 5 | 4 configurations | 2×2 real predictions + bar chart (mAP50-95, mAP50, F1); Faster R-CNN: the two 30-epoch runs | CLAHE gives no gain (−0.004 for both) | Members 1 + 2 |
| 6 | Decision | Training curves (YOLOv8n 100 epochs, Faster R-CNN 80 epochs) + bar chart YOLOv8n vs Faster R-CNN on original images (mAP50-95, mAP50, F1; same runs and values as slide 5) + parameters and speed note | YOLOv8n, original images: best mAP50-95, 14× lighter | Member 1 or 2 |
| 7 | Test set | Ground truth vs prediction on a test tile + validation vs test chart | Chosen on validation; on unseen test tiles mAP50-95 0.595, close to validation | Member 1 or 2 |
| 8 | Tracking | Process chain + real tracking zoom + 2 tracker cards | Detector gives boxes; tracker gives identities | Member 3 |
| 9 | Video | Embedded video | Same number = same bee; point out one ID switch | Member 3 |
| 10 | Tracking results | Bar chart + small table + real failure frame | IDF1 ≈ 0.79 for both; errors in crowded areas | Member 3 |
| 11 | Conclusion | Achieved + planned per-frame pipeline (CLAHE → LMSF mask + Otsu → morphological refinement → YOLOv8n → tracker) + thank you | The next step is planned, not tested yet | All |

## Questions the jury is likely to ask

- **Why is CLAHE not better if it increases contrast?** It increases the contrast of everything, the honeycomb included: the bee/background separation drops from 0.83 to 0.50 on the 148 val tiles. The detectors already learn their own contrast features from the raw images.
- **Did you choose CLAHE with these numbers?** No. CLAHE was chosen on visual inspection (uneven IR lighting). The numbers on slide 2 were measured afterwards to explain the training result.
- **How was the data split?** Once, 70 / 15 / 15 with seed 42, stratified by tile size (312 / 640 px) and bees per tile, so each part has the same mix of easy and crowded tiles. The lists are committed with a checksum; every model and variant uses exactly the same images.
- **Is the YOLO vs Faster R-CNN comparison fair?** Same split and same val images. The evaluators differ (Ultralytics vs our pycocotools-equivalent evaluator), so differences below about 0.01 are not meaningful. The mAP50-95 gap (0.035; 0.034 with the 80-epoch model) is larger than that; the precision/recall/F1 gaps (≤ 0.02) are not clearly.
- **Faster R-CNN speed?** About 52 ms per image on the same T4, against about 13 ms for YOLOv8n: roughly 4× slower. The two timings are not measured in exactly the same way (ours: model call on an image already loaded; Ultralytics: pre-process + inference + post-process), so the ratio is indicative.
- **Were the test images used to choose the model?** No. All choices were made on validation; slide 7 reports the selected model on test.
- **Why 80 epochs for Faster R-CNN?** It was first trained for 30 epochs (58 min on a T4), then the same run was continued to 80 epochs with a second learning-rate cycle (0.001 for epochs 31–65, 0.0001 for 66–80), 150 min in total. It gained only +0.001 (0.582 → 0.583, best at epoch 39): it had already levelled off, and after epoch 30 the val loss went up while the train loss kept going down (the extra epochs fit the training images). YOLOv8n: 100 epochs, 22 min, still improving at the end.
- **Which Faster R-CNN is on slides 5 and 6?** The same 30-epoch run on original images (0.582 / 0.892 / 0.867), so both slides show identical numbers; it is also the run with the same training length as its CLAHE variant. The original variant was then continued to 80 epochs (training curve on slide 6): 0.583, +0.001, which does not change the comparison.
- **What is the next-step pipeline?** A plan, not yet implemented: CLAHE, then an LMSF mask with Otsu thresholding, then morphological refinement, on every frame before detection and tracking, to reduce ID switches and missed bees.
- **How were tracking identities evaluated without true IDs?** The labelled boxes of consecutive frames were linked with IoU ≥ 0.3 to create pseudo-IDs. That is approximate (401 GT IDs, many very short), so IDF1 and ID switches are approximate too. This is our main limitation.
- **Why are ByteTrack and BoT-SORT so close?** BoT-SORT = ByteTrack + camera-motion compensation, and the camera is fixed. A truly different third tracker (e.g. OC-SORT) is in the next steps.
- **Why does FPS look low (1.3)?** It includes detection on full 1920 px frames and writing the output video, not just tracking.

## Colour code in the pipelines

Grey = input data / frame · amber = preprocessing (and Faster R-CNN on slide 3, as in the charts) · navy = detection / YOLOv8n · teal = tracking.

## Numbers to know by heart

YOLOv8n original: val mAP50-95 **0.617**, mAP50 0.900, test mAP50-95 **0.595**, 3.0 M parameters, ≈ 13 ms/image on T4.
Faster R-CNN original, 80 epochs: val mAP50-95 **0.583** (0.582 at 30 epochs), mAP50 0.884, 43 M parameters, ≈ 52 ms/image on T4.
CLAHE effect: **−0.004** mAP50-95 for both.
ByteTrack: IDF1 **0.795**, MOTA 0.728, 63 ID switches. BoT-SORT: 0.793 / 0.732 / 57.
Data: 985 tiles (689 / 148 / 148); tracking clip 31 s, 930 frames, 305 labelled frames, ~88 bees per labelled frame.

## Canva import: what to check

The deck uses only native PowerPoint elements: text boxes, shapes, native charts (slides 3, 5, 6, 7, 10), two tables (slides 4, 10), separate pictures and one embedded video. It has **not** been tested inside Canva. After uploading it to Canva, check:

1. **Slide 9 video**: if it does not play, delete it and upload `bytetrack_tracking_demo.mp4` in the same place.
2. **Charts** (slides 3, 5, 6, 7, 10): Canva may convert them to its own charts or to images. Check the values against the speaker notes (all exact values are written there). Slide 5's axis starts at 0.5.
3. **Tables** (slides 4, 10): check the column widths.
4. **Fonts**: everything is Arial. Check that no text box wraps onto an extra line.
5. **Speaker notes**: Canva may not import them; they stay in the .pptx.

The layout was checked with an approximate renderer (no LibreOffice/PowerPoint was available), not with PowerPoint or Canva itself. Open the .pptx once in PowerPoint, LibreOffice or Google Slides before the presentation.
