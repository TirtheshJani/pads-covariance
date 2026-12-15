# Frozen definitions for the PADS follow-up study

Fixed before any experiment below was run. A later change goes in the section
"Deviations" at the end, with the reason, and the result it touches is then labelled
exploratory.

Code names below refer to `src/` from the planned study.

## 1. Data, folds, metric

- People: the 390 PD and DD people returned by `data.load("pd_vs_dd")`. Label `y`: 0 = PD, 1 = DD.
- Folds: the 50 test folds of the planned study (10 splits x 5 folds), read from the saved fold bundles
  `out/models/pd_vs_dd/split{S}_fold{F}.joblib` (`train_rows`). No new split is drawn.
- Primary metric: AUC per test fold, `roc_auc_score(y, score)`, where a higher score means more DD-like.
- Secondary metrics: balanced accuracy, sensitivity for PD, specificity for DD.
- Interval: `analyze.corrected_t` on the 50 paired fold differences (Nadeau-Bengio factor
  1/50 + 78/312, 95%, two-sided). The p-value is two-sided from t = mean / se with 49 degrees of freedom.
- Margins: 0.04 in AUC and 3 points of balanced accuracy, as in the planned study.

## 2. The three confirmatory tests

Each test is the paired AUC difference d = new model minus baseline over the 50 folds.

| Test | New model | Baseline |
|---|---|---|
| T1 | `LDA_w_plus_T` (movement directions plus tremor block) | `LDA_w` |
| T2 | `LDA_w_plus_QC` (movement directions plus clinical block) | `LDA_w` |
| T3 | `FT_net` (fine-tuned pretrained network, movement data only) | `LDA` |

Verdict rule, applied to the 95% interval [lo, hi] of d and to the Holm-adjusted p-value over the
three tests (alpha 0.05):

- supported: lo > 0 and adjusted p < 0.05. If also hi < 0.04, the wording is "supported, smaller than the margin".
- against: hi < 0.04 and not supported (a gain as large as the margin is excluded).
- inconclusive: anything else.

This rule is one-sided in spirit and differs from the two-sided rule coded for H2 in
`analyze.hypotheses`. The report must say so.

Secondary number for each test: the probability that the true difference lies inside the margin,
P(|delta| < 0.04), with delta distributed as mean + se * t(49). It is reported and decides nothing.

Everything else is exploratory: `MiniRocket_LR`, `Frozen_ssl_LDA`, `Frozen_inrtl_LDA`, `Scratch_net`,
`LDA_w_plus_QC_noalc`, `LDA_w_plus_T_QC`, `RankAvg_LDA_FT`, and every analysis in section 6.

## 3. Block models (tests T1 and T2)

For an outer fold with saved bundle `b` and training rows `tr`, the movement block is built exactly as
in `extensions.train_q`: `Z = b["pca"].transform(b["scaler"].transform(X))[:, :M_lda]`, divided by the
training standard deviation of each column (ddof = 1). `LDA_w` is `RDA(1.0, gamma_lda)` on that block.
A new block is appended as extra columns and the same `RDA(1.0, gamma_lda)` is fitted.

Tremor block T (for `LDA_w_plus_T`), from the tremor table of section 4:

1. Missing values are replaced by the training median of the column. A column that is all missing or
   constant on the training rows is dropped for that fold.
2. Columns are standardised with the training mean and standard deviation (ddof = 1).
3. `DualPCA` is fitted on the training rows. The first M_T directions are kept and divided by their
   training standard deviation.
4. M_T is chosen from {2, 5, 10, 20} by the inner 5-fold split `extensions.inner(y[tr])`, taking the
   value with the highest mean inner AUC of the LDA on [movement block, tremor block]. Ties go to the
   smaller M_T. Steps 1 to 3 are label-free and are fitted once on the outer training rows; the inner
   folds refit only the LDA.

Clinical block QC (for `LDA_w_plus_QC`): the 30 questionnaire items of `extensions.questionnaire`, plus
the columns `handedness`, `appearance_in_kinship`, `appearance_in_first_grade_kinship` and
`effect_of_alcohol_on_tremor` of `out/meta.csv`. True or false columns become 1 or 0. A text column
becomes one indicator column for each level seen in the 390 people except its most frequent level;
a missing value is its own level. All columns are standardised with the training mean and standard
deviation (ddof = 1; a zero standard deviation is set to 1). No PCA.
`LDA_w_plus_QC_noalc` is the same without the `effect_of_alcohol_on_tremor` columns.
`LDA_w_plus_T_QC` uses both blocks, with the M_T already chosen for `LDA_w_plus_T`.

## 4. Tremor table (seven families, 1,554 columns per person)

Input for one person: the array of shape (132, 976) at 100 Hz in the authors' channel order
(`features.CHANNELS`: task, then wrist, then sensor, then axis). A recording is one task, one wrist
and one sensor: an array x of shape (3, 976). There are 44 recordings per person.

Shared quantities for a recording:

- S(f): `scipy.signal.welch(x, fs=100, window="hann", nperseg=256, noverlap=128, detrend="constant",
  scaling="density")` on each axis, summed over the three axes. The sum does not change when the watch
  is rotated.
- Tremor band B: the frequency bins with 3 <= f <= 12 Hz. `tb = log10(sum of S over B)`.
- u(t): the first principal component of x after removing the mean of each axis.

Family 1, tremor peak and flag (4 values per recording):

- f_max: the bin in B with the largest S.
- `peakpow` = log10(sum of S over bins with |f - f_max| <= 1 Hz).
- `prom` = log10(S(f_max) / median of S over 2 <= f <= 20 Hz).
- `flag` = 1 if f_max is a local maximum (S larger than at both neighbouring bins, the neighbours may
  lie outside B) and S(f_max) >= 3 x that median. Otherwise 0.
- `fpeak` = f_max if flag = 1, otherwise missing.

Family 2, tremor stability (2 values, only where flag = 1, otherwise missing): band-pass u(t) with a
second-order Butterworth filter run forward and backward (`sosfiltfilt`) between max(1, fpeak - 2) and
fpeak + 2 Hz. Take the upward zero crossings with linear interpolation, drop those in the first and
last 0.5 s, and turn the times between crossings into frequencies f_i. With fewer than 10 cycles both
values are missing.

- `tsi` = interquartile range of f_(i+1) - f_i (the tremor stability index of di Biase et al. 2017).
- `fsd` = standard deviation of f_i (ddof = 1).

Family 3, harmonic content (1 value, only where flag = 1):
`harm` = log10(sum of S over |f - 2 fpeak| <= 1 Hz / sum of S over |f - fpeak| <= 1 Hz).

Family 7, orientation-free spectrum (23 values per recording): Welch with the authors' settings
(`fs=100, nperseg=100, scaling="density"`) on each axis, summed over the axes, log10 of the bins
1 to 19 Hz (`rot_bp_1Hz` to `rot_bp_19Hz`); and the standard deviation of the vector length
|x(t)| on four equal segments (`mag_std_seg1` to `mag_std_seg4`).

Family 5, task contrasts (6 values for each wrist and sensor), with rest = mean of tb over Relaxed1
and Relaxed2:

- `c_posture` = tb(StretchHold) - rest
- `c_action` = mean of tb over DrinkGlas and TouchNose, minus rest
- `c_mental` = mean of tb over RelaxedTask1 and RelaxedTask2, minus rest
- `c_weight` = tb(HoldWeight) - tb(StretchHold)
- `c_late` = tb of samples 488 to 975 minus tb of samples 0 to 487 of StretchHold (Welch with
  nperseg = 128, noverlap = 64 on each half)
- `c_fshift` = fpeak(HoldWeight) - fpeak(StretchHold), missing unless both flags are 1

The dataset page says the weight is held for 5 s in each hand, so no early-against-late contrast is
defined on HoldWeight.

Family 6, coherence (44 values per person): `scipy.signal.coherence(a, b, fs=100, nperseg=256,
noverlap=128)`, mean over B.

- `coh_lr`, for each task and sensor (22): u of the left wrist against u of the right wrist.
- `coh_ag`, for each task and wrist (22): u of the accelerometer against u of the gyroscope.

Family 4, side ordering: for each person, the more-affected wrist is the wrist with the larger sum of
tb over the 11 gyroscope ("Rotation") recordings (a tie goes to the left wrist). No label is used.
Every value that belongs to one wrist (families 1, 2, 3, 7 and 5, and `coh_ag`) is stored as `more_*`
and `less_*` in place of left and right. For families 1, 2, 3 and 5 the absolute difference
`absdiff_*` = |more - less| is added. `coh_lr` belongs to both wrists and is stored once.

Column count: 30 x 44 + 24 + 44 + 7 x 22 + 6 x 2 = 1,554.

## 5. The model ladder

Rung 1, `MiniRocket_LR`: the (132, 976) array of each person goes through a multivariate MiniRocket
transform (10,000 kernels requested, random_state 42) fitted on the outer training people. Then
`StandardScaler` and `LogisticRegression(class_weight="balanced", max_iter=3000)` with C chosen from
{1e-4, 1e-3, 1e-2, 1e-1} by inner 5-fold balanced accuracy, as for `LogReg_all` in `train.fit_fold`.

Rung 2, `Frozen_ssl_LDA`: accelerometer only, in g. Each of the 22 accelerometer recordings is
resampled from 100 Hz to 30 Hz with `scipy.signal.resample_poly(x, 3, 10, axis=-1)` (293 samples) and
padded at the end by reflection to 300 samples. It passes through the feature extractor of `harnet10`
(`torch.hub.load("OxWearables/ssl-wearables", "harnet10", class_num=2, pretrained=True)`) in eval mode,
giving 1,024 numbers. The two wrists are averaged within each task, which gives 11 x 1,024 = 11,264
columns per person. These go through the planned-study LDA arm unchanged: `StandardScaler`, `DualPCA`, M from
`M_GRID` and gamma from `GAMMA_GRID` chosen jointly by inner 5-fold balanced accuracy, `RDA(1.0, gamma)`.
`Frozen_inrtl_LDA` is the same with the InrtlWrist network, and exists only if its weights download and
its own documentation states the input format.

Rung 3, `FT_net` (test T3). In each outer fold the network is `harnet10`, unless `Frozen_inrtl_LDA`
exists and has the higher mean inner balanced accuracy in that fold. Recipe for `harnet10`:

- Input: the 22 accelerometer recordings of a person, prepared as in rung 2.
- Encoder: the pretrained feature extractor, all weights trainable, BatchNorm layers kept in eval mode.
- Head: `Linear(1024, 1)` gives one logit z for each recording. Person logit =
  bias + sum over the 11 tasks of softmax(a)_task x mean of z over the two wrists, with a learned
  vector a of length 11 that starts at zero.
- Loss: `BCEWithLogitsLoss` with `pos_weight` = number of PD / number of DD among the fitting people.
- Optimiser: AdamW, learning rate 1e-4 for the encoder and 1e-3 for the head and a, weight decay 1e-2,
  batches of 16 people, at most 50 epochs.
- Early stopping: validation loss on 20% of the outer training people
  (`StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)`), patience 8 epochs, best weights restored.
- Augmentation, training people only, drawn anew each epoch: one random 3-D rotation for each wrist,
  applied to all recordings of that wrist; the two wrists swapped with probability 0.5. No time-warping.
- Scaling: none. Signals stay in g. No recording, person or axis is rescaled.
- Seeds: seed_k = 42 + 10 x split + fold + 1000 x k for k = 0 to 4. The person score is the mean of
  the five sigmoid outputs. The predicted class is DD when the score exceeds 0.5.
- Control, `FT_shuffled`: split 0 only (5 folds), k = 0 only, with the labels of the training people
  permuted by `numpy.random.default_rng(42)`. The mean test AUC must lie between 0.40 and 0.60. If it
  does not, T3 is not reported until the cause is found.
- Stop rules: the first fold is timed. If the projected time for 50 folds x 5 seeds exceeds 24 hours,
  k runs from 0 to 2 only. If `FT_net` and its control do not finish within the compute budget,
  T3 is reported as not completed.

Rung 4, `Scratch_net` (optional): the rung 3 recipe with `pretrained=False` and BatchNorm in training mode.

Rung 5: `LDA_w_plus_T_QC` (section 3), and `RankAvg_LDA_FT`, the mean of the within-test-fold
fractional ranks of the `LDA_w_plus_T_QC` and `FT_net` scores. The rank average has an AUC only.

## 6. Descriptive analyses (no tests)

- Variance retained: for each fold bundle, cumulative sum of `pca.eigvals_` divided by its total, at
  M = 2, 3, 5, 8, 10, 15, 20, 30, 40, 50.
- Person bootstrap: 2,000 stratified resamples of the 390 people (seed 42). In each resample the fold
  metric is recomputed in every test fold from the saved scores, averaged over the 50 folds, and the
  difference between two models is taken. The interval is the 2.5th to 97.5th percentile.
- Coverage: within each test fold people are ranked by |score - threshold|. Results are pooled within
  a split and reported at coverage 100% down to 20% in steps of 10: error rate and balanced accuracy
  among the retained people, mean and standard deviation over the 10 splits.
- Calibration: for models whose score is a log-odds (LDA family, logistic regression), p = sigmoid(score),
  10 equal-count bins pooled within a split, expected calibration error and Brier score.
- AUC of PD against each DD condition, with `corrected_t` intervals.
- Repeatability: Spearman correlation across the 390 people between the two halves of Relaxed,
  RelaxedTask and Entrainment for each of the 31 feature types and 12 channels.

## 7. What is not allowed

- No feature, grid or recipe value in this file changes after a test-fold result of a model that
  uses it has been seen.
- No model is added to the three tests, and no test changes its baseline.
- No scaler, imputer, PCA, MiniRocket transform, early stopping or augmentation is fitted on or
  applied with knowledge of a test person.

## Deviations

None so far.
