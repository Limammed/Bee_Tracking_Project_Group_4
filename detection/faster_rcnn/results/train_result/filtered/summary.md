# Training summary: CLAHE

Source: `train_log.csv` · device Tesla T4

| Run | Best epoch | val mAP50-95 | val mAP50 | Last-epoch mAP50-95 | Min val loss (epoch) | Train time (min) | Peak GPU mem (GB) |
|---|---|---|---|---|---|---|---|
| CLAHE | 29/30 | **0.577** | 0.886 | 0.577 | 0.480 (17) | 57.9 | 3.07 |

## Selected epochs

| Epoch | train loss | val loss | val mAP50 | val mAP50-95 | lr |
|---|---|---|---|---|---|
| 1 | 0.920 | 0.656 | 0.814 | 0.409 | 6e-03 |
| 5 | 0.503 | 0.579 | 0.868 | 0.487 | 1e-02 |
| 10 | 0.395 | 0.531 | 0.867 | 0.525 | 1e-02 |
| 20 | 0.295 | 0.523 | 0.878 | 0.540 | 1e-03 |
| 26 | 0.215 | 0.490 | 0.886 | 0.574 | 1e-04 |
| 29 ★ best | 0.212 | 0.483 | 0.886 | 0.577 | 1e-04 |
| 30 | 0.209 | 0.483 | 0.887 | 0.577 | 1e-04 |

- mAP50-95 went from 0.409 (epoch 1) to 0.577 (epoch 29), +0.169.
- Learning rate divided by 10 after epoch(s) 20, 26.
- Final val loss - train loss = 0.274 (a growing gap means overfitting).
- Last 5 epochs: val mAP50-95 0.576 ± 0.001 (stable plateau if the std is small).
