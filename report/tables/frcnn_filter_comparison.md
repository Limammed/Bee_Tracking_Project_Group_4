# Faster R-CNN: CLAHE filter vs no filter

Reference: **No filter**. Values on the validation set (148 images). Stability = mean ± std of val mAP50-95 over the last 5 epochs.

| Run | Best epoch | val mAP50-95 | Δ vs ref | val mAP50 | Δ vs ref | Stability (last 5) | Min val loss | Train time (min) |
|---|---|---|---|---|---|---|---|---|
| No filter | 28/30 | **0.581** | - | 0.892 | - | 0.581 ± 0.001 | 0.469 | 57.9 |
| CLAHE | 29/30 | **0.577** | -0.004 | 0.886 | -0.006 | 0.576 ± 0.001 | 0.480 | 57.9 |

## Reading

- **CLAHE** vs **No filter**: best mAP50-95 -0.0038 (-0.7 %), noise level ±0.0013 → slightly worse (small gap, one training run per setting). Higher mAP50-95 at 5/30 epochs.
- The decision uses the best epoch (best.pt), the difference must exceed about twice the variation of the last 5 epochs to be meaningful.
