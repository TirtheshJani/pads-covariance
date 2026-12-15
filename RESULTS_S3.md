# Stage 3 results

Preregistration: `PREREGISTRATION_STAGE3.md`; departures: `STAGE3_DEVIATIONS.md`.

## T4 (confirmatory, judged at 0.0125)

Deep_raw minus LDA, AUC over 50 test folds: -0.088 (95% interval -0.142 to -0.034), p = 0.002, probability inside the margin 0.041. Verdict: **against**.

A network trained from scratch on the full raw signals, with its form chosen inside each training set, did not improve on LDA; a gain of 0.04 AUC is excluded (-0.088, 95% interval -0.142 to -0.034).

## Exploratory arms (no verdicts)

| Arm | AUC (SD) | Difference from Deep_raw (95% interval) | Balanced accuracy (%) |
|---|---|---|---|
| E1, clinical block added | 0.771 (0.054) | +0.101 (+0.042 to +0.160) | 69.7 |
| E2, no augmentation | 0.685 (0.066) | +0.015 (-0.036 to +0.065) | 62.1 |
| E3, healthy people as a third class | 0.638 (0.060) | -0.032 (-0.091 to +0.028) | 59.7 |
| E4, flagged labels left out of training | 0.663 (0.057) | -0.007 (-0.058 to +0.043) | 60.8 |
| E5, accelerometer only | 0.648 (0.068) | -0.022 (-0.089 to +0.045) | 60.3 |
| E6, rank average with LDA | 0.747 (0.059) | +0.077 (+0.046 to +0.108) | - |

Every number comes from `out/tables/s3_t4.csv` and `out/tables/s3_arms.csv` (`python src/analysis_s3.py t4`; `python src/analysis_s3.py arm E1` to `E6`).
