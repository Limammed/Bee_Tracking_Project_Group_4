# Training summary: No filter

Source: `train_log.csv` · device Tesla T4

| Run | Best epoch | val mAP50-95 | val mAP50 | Last-epoch mAP50-95 | Min val loss (epoch) | Train time (min) | Peak GPU mem (GB) |
|---|---|---|---|---|---|---|---|
| No filter | 28/30 | **0.581** | 0.892 | 0.581 | 0.469 (22) | 57.9 | 3.07 |

## Selected epochs

| Epoch | train loss | val loss | val mAP50 | val mAP50-95 | lr |
|---|---|---|---|---|---|
| 1 | 0.921 | 0.672 | 0.804 | 0.406 | 6e-03 |
| 5 | 0.504 | 0.589 | 0.868 | 0.501 | 1e-02 |
| 10 | 0.406 | 0.545 | 0.881 | 0.536 | 1e-02 |
| 20 | 0.309 | 0.516 | 0.881 | 0.544 | 1e-03 |
| 26 | 0.227 | 0.479 | 0.892 | 0.579 | 1e-04 |
| 28 ★ best | 0.219 | 0.474 | 0.892 | 0.581 | 1e-04 |
| 30 | 0.217 | 0.480 | 0.892 | 0.581 | 1e-04 |

- mAP50-95 went from 0.406 (epoch 1) to 0.581 (epoch 28), +0.175.
- Learning rate divided by 10 after epoch(s) 20, 26.
- Final val loss - train loss = 0.263 (a growing gap means overfitting).
- Last 5 epochs: val mAP50-95 0.581 ± 0.001 (stable plateau if the std is small).
