# Training summary: original_80ep

Source: `train_log.csv` · device Tesla T4

| Run | Best epoch | val mAP50-95 | val mAP50 | Last-epoch mAP50-95 | Min val loss (epoch) | Train time (min) | Peak GPU mem (GB) |
|---|---|---|---|---|---|---|---|
| original_80ep | 39/80 | **0.583** | 0.884 | 0.578 | 0.469 (22) | 150.5 | 3.25 |

## Selected epochs

| Epoch | train loss | val loss | val mAP50 | val mAP50-95 | lr |
|---|---|---|---|---|---|
| 1 | 0.921 | 0.672 | 0.804 | 0.406 | 6e-03 |
| 5 | 0.504 | 0.589 | 0.868 | 0.501 | 1e-02 |
| 10 | 0.406 | 0.545 | 0.881 | 0.536 | 1e-02 |
| 20 | 0.309 | 0.516 | 0.881 | 0.544 | 1e-03 |
| 26 | 0.227 | 0.479 | 0.892 | 0.579 | 1e-04 |
| 39 ★ best | 0.180 | 0.490 | 0.884 | 0.583 | 1e-03 |
| 65 | 0.137 | 0.532 | 0.874 | 0.576 | 1e-04 |
| 80 | 0.127 | 0.536 | 0.875 | 0.578 | 1e-04 |

- mAP50-95 went from 0.406 (epoch 1) to 0.583 (epoch 39), +0.177.
- Learning rate divided by 10 after epoch(s) 20, 26, 65.
- Final val loss - train loss = 0.409 (a growing gap means overfitting).
- Last 5 epochs: val mAP50-95 0.577 ± 0.001 (stable plateau if the std is small).
