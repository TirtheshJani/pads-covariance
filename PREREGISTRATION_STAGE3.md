# Preregistration, stage 3: a network trained from scratch on the raw signals

**Fixed before any stage 3 model is trained.** After being frozen, this file is not edited. Any departure goes in `STAGE3_DEVIATIONS.md` with the reason.

## 1. Why a third stage, and what is already known

Stages 1 and 2 are finished and their verdicts stand. The third test of stage 2 used a network pretrained on other data. The course does not allow pretrained models, so that test is not part of the submission, and the submission has no confirmatory test of a deep network. Stage 3 supplies one, with a network that is designed for this dataset and trained from random weights only.

Stated openly: this stage is planned after seeing the earlier results on the same 390 people. Those results (a network with a borrowed architecture trained from scratch reached AUC 0.732; LDA reached 0.758; MiniRocket reached 0.782 in an exploratory run) shaped the design. The earlier networks saw 3 of the 6 sensor channels at 30 Hz. The stage 3 network sees all 6 channels of both wrists at 100 Hz. The honest expectation is a tie with LDA. The stage is built so that a tie is also a result: if the interval excludes a gain of 0.04 AUC, the report can say that a tuned deep network given the full raw signals does no better than a linear model on summary features.

## 2. Data, people and folds

- People: the same 390 (276 PD, 114 DD). Label 1 is DD.
- Folds: `out/folds.csv` as it is (10 repeats of 5 folds). No new folds, no person removed.
- Input: the project's raw recordings as already loaded for the gyroscope network: 11 tasks, 2 wrists, 6 channels per wrist (accelerometer x, y, z and gyroscope x, y, z), 976 samples at 100 Hz. No resampling. Per person the input is 11 tensors of 12 channels by 976 samples (left wrist channels, then right wrist channels).
- Scaling: each of the 12 channels is centred and scaled with the mean and standard deviation of the training people of the fold, pooled over tasks and time. Nothing is estimated from test people.
- The 79 healthy participants are not used in the primary model.
- No pretrained weights of any kind. Every tensor starts from the framework's default random initialisation under the fixed seed.

## 3. The model, `Deep_raw`

One encoder is shared by the 11 tasks. Each task's 12 by 976 tensor passes through the encoder and becomes a 128-number vector. A learned 128-number task embedding is added to it. An attention layer (one linear layer giving one weight per task, softmax over the 11 tasks) forms the weighted mean of the 11 vectors. Dropout 0.3, then one linear layer gives two outputs (PD, DD).

Three encoder candidates. For each outer training set, one is chosen by the inner procedure of Section 5.

- **A, residual network.** Stem: 1-D convolution, 32 filters, kernel 7, stride 2, batch normalisation, ReLU. Then three stages of two residual blocks each with 32, 64 and 128 filters and kernels 7, 5 and 3; the first block of stages two and three has stride 2. Global average pooling over time.
- **B, multi-scale network.** Three modules in sequence. Each module runs three parallel 1-D convolutions with kernels 9, 19 and 39 and a max-pooling branch (pool 3, then a kernel-1 convolution), 32 filters per branch, concatenated to 128 channels, batch normalisation, ReLU, with a residual link from module input to output. Global average pooling over time.
- **C, spectral network.** For each channel, the log power spectrum by Welch's method (segments of 256 samples, half overlap, Hann window), keeping the bins from 0 to 25 Hz. The 12 spectra form a 12-channel input. Three 1-D convolutions over frequency with 32, 64 and 128 filters, kernel 5, batch normalisation, ReLU, then global average pooling. The spectrum is a fixed transform, not learned.

The parameter count of each candidate is reported.

## 4. Training recipe (fixed)

- Loss: cross-entropy with class weights inverse to the class counts of the fitting people.
- Optimiser: AdamW, learning rate 0.001, weight decay 0.01, cosine decay to zero over the maximum number of epochs. The learning rate is not tuned.
- Batches of 32 people. At most 80 epochs.
- Early stopping: `finetune.split_fit_val` (a stratified 20% of the training people, drawn with the seed), patience 12 epochs on validation loss, best weights restored. This split lies inside the training people of the fold and produces no reported score.
- Augmentation, training people only, drawn anew for every batch: a random crop of 768 consecutive samples (validation and test use all 976); one random rotation of up to 15 degrees per wrist, applied to its accelerometer and gyroscope axes alike; one amplitude factor per person drawn uniformly from 0.9 to 1.1; each task dropped from the attention mean with probability 0.1. Candidate C applies the crop and the amplitude factor before the spectrum and uses no rotation.
- Seeds: seed_k = 42 + 10 x split + fold + 1000 x k for k = 0 to 4, as in stage 2. Determinism settings as in stage 2.
- The training loss and validation loss of every epoch of every final network are saved (`out/tables/s3_history.csv`).

## 5. Choosing the encoder inside each training set

For each of the 50 outer training sets (312 people): a stratified 3-fold split of those people (seed 42 + 10 x split + fold). Each candidate is trained once per inner fold with seed k = 0 and the recipe of Section 4, and scored by AUC on the held-out inner third. The candidate with the highest mean inner AUC is chosen; ties go to A, then C, then B. The chosen candidate is then trained five times (k = 0 to 4) on the whole outer training set. The person score is the mean over the five networks of the probability of DD. The outer test people are used once, for that score.

## 6. The confirmatory test, T4

- Comparison: `Deep_raw` minus `LDA`, AUC, over the same 50 test folds.
- Statistic: `analyze.corrected_t` (Nadeau and Bengio correction, test fraction 78/312), two-sided, 95% interval.
- Because T4 is the fourth confirmatory test of the project, it is judged at 0.05 / 4 = 0.0125. The earlier verdicts are not recomputed and do not change.
- Verdict: **supported** if the lower end of the interval is above 0 and p is below 0.0125. **Against** if the upper end is below 0.04. **Inconclusive** otherwise.
- Secondary, descriptive, no verdict: balanced accuracy, precision, recall and F1 with DD as the positive class at the fixed threshold 0.5 on the mean probability; the difference in balanced accuracy from LDA with its corrected interval; the confusion matrix; AUC for each DD condition (essential tremor, atypical parkinsonism, multiple sclerosis, other) against PD; how often each candidate was chosen.

## 7. Checks and stop rules

- **Shuffled labels.** Before the full run, repeat 0 (5 folds, candidate A, one seed) with the training labels permuted. The mean test AUC must lie between 0.40 and 0.60. If it does not, stop: something leaks.
- **Timing.** The first outer fold is timed in full (inner selection and five final networks). If the projected time for T4 exceeds 14 GPU hours, the inner split becomes 2-fold. If it still exceeds 14 hours, candidate B is dropped. No other change is allowed.
- **Completion rule.** T4 needs all 50 folds. If it is incomplete it is reported as not completed, with no verdict and no partial figure.
- **Results are reported whatever they are.** No candidate, setting, seed or threshold is changed after the first outer test score has been computed.

## 8. Exploratory arms (no verdicts)

Run only after T4 is complete, in this order, each on all 50 folds with five seeds, using for each outer fold the encoder already chosen for T4 (no new selection). Each is compared with `Deep_raw` by the corrected interval and labelled exploratory. Any incomplete arm is left out and named as not run.

1. **E1, with the clinical block.** The 34 columns of `blocks.clinical_table` (scaled on the training people) pass through one linear layer of 16 units with ReLU and are concatenated to the attention output before the final layer. Also compared descriptively with `LDA_w_plus_QC`. This is not a new test of the stage 2 question about the clinical block.
2. **E2, no augmentation.** Section 4 without the augmentation.
3. **E3, healthy participants as a helper class.** The 79 healthy people are added to every training set as a third output class. They are never test people. The PD against DD score is the probability of DD divided by the sum of the probabilities of PD and DD.
4. **E4, training without ambiguous labels.** People whose diagnosis comment names a competing or uncertain diagnosis, by the list in `docs/LABEL_COMMENTS.md` (which must be committed before this arm starts), are removed from the fitting and validation people only. Every test fold keeps all its people. The same arm is run for LDA on the CPU.
5. **E5, accelerometer only.** The 6 gyroscope channels are removed.
6. **E6, average with LDA.** The mean of the within-fold fractional ranks of `Deep_raw` and `LDA`. AUC only. No training.

## 9. What will be said for each outcome of T4

- **Supported:** "A network trained from scratch on the raw signals improved AUC over LDA by [x] ([interval])."
- **Against:** "A network trained from scratch on the full raw signals, with its form chosen inside each training set, did not improve on LDA; a gain of 0.04 AUC is excluded ([interval])."
- **Inconclusive:** "The network neither improved on LDA nor excluded a gain of 0.04 AUC ([interval])."

In every case the report states that stage 3 was planned after the earlier results were known, on the same people.
