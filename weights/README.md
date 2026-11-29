# Weights

Model weights are NOT stored in git (`*.pt` is ignored). They are on the shared Google Drive:
`MyDrive/BeeTrackingProject/weights/` (Faster R-CNN checkpoints: `MyDrive/BeeTrackingProject/runs/faster_rcnn/<run>/`).

| File | Model | Variant | Run | Used for |
|------|-------|---------|-----|----------|
| `weights/best.pt` | YOLOv8n (Ultralytics 8.4.182) | original tiles (no filter) | 100 epochs, seed 42, Colab T4; val mAP50-95 0.617, test 0.595 | tracking (all trackers) |

`weights/best.pt`: 6,512,874 bytes, SHA-256 `a241ed32838cb95496a3b9b71226f995d6c2027bf5b893878d50d2e2b6782f29`.
Check your copy with `sha256sum weights/best.pt`.

Faster R-CNN (not used for tracking): `best.pt` / `last.pt` of the runs `original` (30 epochs), `filtered`
(30 epochs, CLAHE) and `original_80ep` (80 epochs, best epoch 39, val mAP50-95 0.583), in
`MyDrive/BeeTrackingProject/runs/faster_rcnn/`. Load them with `detection.faster_rcnn.model.load_model`.
