# Do Parkinson's disease and other movement disorders differ in spread? Gaussian class models on the PADS smartwatch dataset

COMP 5011 final project, Tirthesh Jani. Code for every number, table and figure in the report and slides.

## Quick start

Every result in the report came from the conda environment `pads` (Python 3.11.18 from conda-forge, with PyTorch 2.6.0 for CUDA 12.4 installed via pip); see **Packages** below for two ways to rebuild it. The PADS recordings are not redistributed here (licence CC BY-NC-SA 4.0); `run_all.py` downloads them from PhysioNet when a step needs them.

**(a) Fast check without training (about one minute, no download).** These commands read only the saved predictions
and logs in `out/` and fit no model:

    python src/analysis_v2.py
    python src/extra_pairs.py
    python src/addendum.py
    python src/clinical_only.py table
    python src/finetune_gyro.py table
    python src/confusion.py
    python src/operating_points.py
    python src/repeat_sensitivity.py
    python src/analysis_s3.py t4
    python src/analysis_s3.py arm E1        (then E2, E3, E4, E5 and E6)

The tables they write in `out/tables/` are identical in content to the ones shipped (on Windows some line endings
differ; the PDF figures differ only in their creation date). This was checked on a fresh copy of the repository with
no data and no `out/meta.csv`. `clinical_only.py` and `finetune_gyro.py` import PyTorch (the CPU build is enough here).

**(b) Prediction from the saved models.** Download the model archives (Trained models, below) and unpack each in this
folder with `tar -xf <archive>` (their paths already start with `out/`), then:

    python -c "import run_all; run_all.download()"
    python src/features.py
    python src/predict.py

The first command downloads the preprocessed PADS files (about 240 MB) into `data/preprocessed/`; the second builds the
feature table (`out/features.npy`, `out/meta.csv`); `predict.py` only loads the 50 saved fold models of the planned
study and writes `out/predictions_pd_vs_dd.csv` and `out/fold_metrics_pd_vs_dd.csv`. It fits nothing. The later model
families are applied the same way by the `predict` step of their own scripts (tables below).

**(c) Full rebuild.** `python run_all.py --nshards 8` runs every CPU step from the downloaded files (How to run, below);
`--scratch` adds the two exploratory networks trained from random weights and `--stage3` adds stage 3. Both need a
CUDA GPU.

**Left out of this course version.** Test T3 and the exploratory models built on it used a network pretrained
on other data (fine-tuned network, its shuffled-label control, frozen embeddings and the rank average), which the
course does not allow. Their code, predictions and results are omitted from this repository. T3 still counts as one of
the three tests in the Holm correction. No script in this repository loads a pretrained network
(`tests/test_no_pretrained.py`; `tools/run_without_hub.py` runs any script with every `torch.hub` loader disabled).

## What it does

On the PADS smartwatch dataset (PhysioNet, doi 10.13026/m0w9-zx22) it tests whether people with
Parkinson's disease (PD, 276) and people with other movement disorders (DD, 114) differ in how spread
out they are (covariance), and whether Gaussian models that use this (LDA, QDA, RDA and a model of PD
alone) separate the two groups better than the published approach. The 4,092 hand-crafted features
and the 5 outer folds are the dataset authors' own, so only the model changes.

## How to run

Python 3.11. Install the packages, then run one script:

    pip install -r requirements.txt
    python run_all.py --nshards 8

`run_all.py` downloads the preprocessed PADS files (about 240 MB) into `data/preprocessed/` if they are
not there, then runs every step below in order. With 8 processes the steps of the planned study (1 to 10) took 58.5 minutes on a
16-core laptop CPU; the full CPU run with the later steps was not timed in one go
(estimate: 1 to 2 hours). Steps 1 to 7 need no GPU. Step 8 trains the neural networks with PyTorch and uses a CUDA GPU if one is present
(about 8 minutes on an RTX 4080; it falls back to the CPU, where it is much slower). Install the GPU build of PyTorch with
`pip install torch --index-url https://download.pytorch.org/whl/cu124`.

| Step | Script | Output in `out/` |
|---|---|---|
| 1. Feature table (469 x 4,092) | `src/features.py` | `features.npy`, `meta.csv` |
| 2. H1: is DD more spread out? | `src/h1_spread.py` | `h1_results.json`, `h1_per_condition.csv` |
| 3. Training, nested CV, 10 splits x 5 folds | `src/train.py` | `folds/`, `models/`, `choices_*.csv` |
| 4. Prediction from saved models only | `src/predict.py` | `predictions_*.csv`, `fold_metrics_*.csv` |
| 5. Checks: shuffled labels, PD vs healthy | `train.py --shuffle-labels`, `--task pd_vs_hc` | as above |
| 6. Leave one DD condition out, learning curves | `src/extra_experiments.py` | `loco.csv`, `learning_curve.csv` |
| 7. Tables and figures | `src/analyze.py` | `tables/`, `figures/` |
| 8. Extension experiments, training (GPU) | `src/extensions.py train` | `models_ext/` |
| 9. Extension experiments, prediction from saved models | `src/extensions.py predict` | `predictions_ext.csv`, `choices_ext.csv` |
| 10. Extension tables and figures, shared-errors analysis | `src/analyze_ext.py` | `tables/ext_*`, `figures/fig_ext_*` |

Training and prediction are separate: `train.py` saves the fitted scaler, PCA and every model for each
outer fold to `out/models/<task>/splitS_foldF.joblib`, and `predict.py` only loads them. The fold
assignments are saved to `out/folds/` so any run can be stopped and restarted.

## Files

- `src/config.py`: paths, seed (42), grids for M, gamma and lambda, the 3-point and 0.04-AUC margins.
- `src/features.py`: the authors' feature code (Welch band powers 1 to 19 Hz plus three amplitude statistics on four segments, for each of 132 channels).
- `src/models.py`: dual PCA, RDA (lambda = 1 is LDA, lambda = 0 is QDA) and the PD-only Gaussian (Mahalanobis distance), written for this project.
- `src/data.py`: loading, the authors' class-by-sex sample weights.
- `src/gpu_nets.py`: PyTorch code for the extension experiments: the authors' feed-forward network (rebuilt from their `nn.py`), the autoencoder, and the RDA search with every setting free. Several networks of the same shape train at once as one batched model.
- `src/extensions.py`: the four extension experiments on the same 50 folds (authors' network on all features; RDA with every setting free; PCA-residual and autoencoder models of PD alone; the 30-item questionnaire). `train` saves the fitted models, `predict` only loads them.
- `src/analyze_ext.py`: tables and figures for the extensions, the shared-errors analysis over ten models, seen-versus-unseen AUC for the leave-one-condition-out check, and the cohort table.
- `src/train.py`, `src/predict.py`, `src/h1_spread.py`, `src/extra_experiments.py`, `src/analyze.py`: as in the table.
- `PREREGISTRATION_ADDENDUM.md`, `src/addendum.py`: secondary summaries of the three preregistered tests, fixed after the results were known and before they were computed. They change no verdict.
- `src/confusion.py`, `src/operating_points.py`, `src/repeat_sensitivity.py`: confusion matrices, operating points and the rescoring without the possible repeated people, from saved predictions only.
- `docs/MATH_NOTES.md`: the mathematics behind each model; every `Math:` docstring line in `src/` points to it.
- `docs/REPEAT_CHECK.md` (possible repeated people, with an erratum) and `docs/LABEL_COMMENTS.md` (participants whose diagnosis comment names a competing or uncertain diagnosis; subject numbers and counts only, no comment text), with `tools/label_comments.py`.
- `supplement/TJani_COMP5011_PADS_extended_report.pdf`: the extended report, with every analysis of the course version.
- `tools/check_numbers_subset.py`: checks that every number in the main report also appears in the extended report or in `tools/numbers_allow_12p.csv` (each with its source table), and that no pretrained model is named.

## Notes

- Split 0 of the outer loop uses the dataset authors' folds (`RepeatedStratifiedKFold(n_splits=5, random_state=42)` on the PD and DD rows in `file_list.csv` order); splits 1 to 9 are random stratified splits with seeds 43 to 51.
- The authors' SVM (RBF, C in {0.1, 1, 10, 100}, standardised features, class-by-sex weights) is rebuilt from their public code; on their folds it gives 66.3% balanced accuracy against their stored 66.25%.
- The authors' feed-forward network on all features is rebuilt in `src/gpu_nets.py` (LeakyReLU, AdamW, learning rate 0.001, batches of 16, early stopping with patience 10 on a 10% validation split, their layer grid chosen by inner 5-fold CV). It keeps the weights with the best validation loss. On the authors' folds it gives 67.9% against their stored 70.77%; their random seeds are not available.
- The extension experiments were added after the planned results were known and are exploratory.
- Data licence: PADS is licensed under CC BY-NC-SA 4.0 (Varghese et al., 2024, PhysioNet `doi:10.13026/m0w9-zx22`). Raw recordings and `out/meta.csv` are not redistributed here; see **Licence and attribution** below.

Package versions used: numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0, torch 2.6.0 (CUDA 12.4).


## Checks added after review

    python src/review_checks.py

Fits no model. It reads the saved predictions and fold results and also the feature table with each person's sex, so
it needs the first two commands of (b) in the quick start (the download and `src/features.py`). Writes `out/tables/review_checks.json`, `review_sex_rescoring.csv` (balanced accuracy within men, within women and on sex-matched test sets) and `review_learning_curve_intervals.csv` (LDA minus the authors' SVM at each training share, corrected intervals), and evaluates the hypotheses under the tests of the earlier design (Box's M, one-sided tests, 0.05 non-inferiority).

## Result files in `out/`

`h1_results.json`, `h1_per_condition.csv` (H1), `tables/hypotheses_H2_H3.json` and `tables/ext_results.json` (paired differences with intervals), `folds.csv` (outer fold of every person in every split), `fold_metrics_*.csv`, `choices_*.csv` (settings chosen in each fold), `figures/`. `requirements.txt` lists the packages; PyTorch 2.6.0 (CUDA 12.4 build) is needed for `src/gpu_nets.py` and `src/extensions.py`.

## Packages

Python 3.11 with numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, scikit-learn 1.9.1, matplotlib 3.11.2, joblib 1.6.0 and torch 2.6.0 (install the GPU build with `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`). The same list is in `requirements.txt` in this folder.

Two routes give this environment. The first is the conda environment that produced the results: `conda env create -f environment.yml` (conda-forge, Python 3.11.18), then install the PyTorch wheel with `pip install https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp311-cp311-win_amd64.whl` (PyTorch is installed separately via pip and is not listed in `environment.yml`). The second route is `pip install -r requirements.txt` in a plain Python 3.11 environment, plus the same PyTorch wheel. Under the pip route 2 of the tests differ by about 0.00001 because of BLAS rounding (scores differ by at most 1.4e-5; predicted classes and AUC are identical).

## Follow-up analysis

The definitions of this run were frozen in `PREREGISTRATION.md` before any of it was run.

The run reuses the 50 saved folds (`out/models/pd_vs_dd/`), draws no new split and writes new files only:
tables `out/tables/v2_*`, figures `out/figures/fig_v2_*`, predictions `out/predictions_v2.csv`, models `out/models_v2/`.

Run these after `python run_all.py --nshards 8`, in this order:

| Step | Command (from this folder) | Output in `out/` |
|---|---|---|
| Variance kept by M directions | `python src/variance_retained.py` | `tables/v2_variance_retained.csv`, `figures/fig_v2_variance_retained.*` |
| Person bootstrap of the planned comparisons | `python src/analysis_v2.py bootstrap` | `tables/v2_person_bootstrap.csv` |
| Coverage, calibration, AUC per condition | `python src/trust.py` | `tables/v2_coverage.csv`, `v2_calibration.csv`, `v2_auc_per_condition.csv`, `figures/fig_v2_coverage.*` |
| Repeatability of the features | `python src/repeatability.py` | `tables/v2_feature_repeatability*.csv` |
| Tremor table (469 x 1,554) | `python src/tremor_features.py` | `features_tremor.npy`, `features_tremor_names.csv`, `tables/v2_tremor_flag_rates.csv` |
| Tremor block model (test T1) | `python src/blocks.py train --part T`, then `predict --part T` | `models_v2/blocks_T_*`, `choices_v2_blocks.csv` |
| Network from random weights, harnet10 layout (exploratory, GPU) | `python src/finetune.py train`, then `predict`, then `log` | `models_v2/scratch_*`, `v2_ft_log.csv` |
| Exploratory pairs and detectable differences | `python src/extra_pairs.py` | `tables/v2_extra_pairs.csv`, `tables/v2_detectable_difference.csv` |
| Clinical block models (test T2) | `python src/blocks.py train --part QC`, then `predict --part QC` | `models_v2/blocks_QC_*` |
| Clinical block alone (exploratory) | `python src/clinical_only.py train`, then `predict`, then `table` | `models_extra/clinical_only_*`, `predictions_v2_extra.csv`, `tables/v2_extra_clinical_only.csv` |
| Network from random weights with the gyroscope (exploratory, GPU) | `python src/finetune_gyro.py train`, then `predict`, `log`, `table` | `models_extra/scratchgyro_*`, `predictions_v2_extra.csv`, `v2_extra_gyro_log.csv`, `tables/v2_extra_gyro.csv` |
| MiniRocket (second environment, see below) | `python src/rocket.py train --nshards 6` once per shard, then `predict` | `models_v2/rocket_*` |
| Tests T1 and T2 (Holm over the three preregistered tests), the ladder, the figure | `python src/analysis_v2.py` | `tables/v2_tests.csv`, `v2_ladder.csv`, `figures/fig_v2_ladder.*` |
| Secondary summaries of T1 and T2 (addendum) | `src/addendum.py` | `tables/v2_addendum_tests.csv`, `tables/v2_addendum_sensitivity.csv`, `tables/v2_addendum_rows.tex`, `figures/fig_verdicts.*` |
| Tests | `pytest -q` | |

As before, training and prediction are separate: every `train` step saves what it fits to `out/models_v2/`, and every
`predict` step only loads and appends rows to `out/predictions_v2.csv`. `finetune.py train` skips networks whose file
exists, so it can be stopped and restarted.

The `score` column of the prediction files (label 1 is DD, so a higher score means more DD-like) holds, for each model family: for LDA, QDA, RDA and every LDA with added blocks (including the clinical block alone and the frozen embeddings), the difference of the two classes' Gaussian log-densities with equal priors, that is the log-odds of DD if the classes were equally large (`models.RDA.decision_function`); for logistic regression, including the one on MiniRocket features, its log-odds (`decision_function`); for the networks of the follow-up and the later checks, the mean of the sigmoid outputs of the networks of that fold (`finetune.py predict`, `finetune_gyro.py predict`); and for the rank average, the mean of the two models' fractional ranks within each test fold (`blocks.rank_average`). Of the planned-study models, the SVMs give their signed distance from the boundary, the random forest and the small network on the M directions their predicted probability of DD, and the model of PD alone its squared Mahalanobis distance from PD (`predict.py`, `models.py`). The scores rank people; they are not calibrated risks.

New files in `src/`: `v2io.py` (reads the fold bundles, appends predictions), `analysis_v2.py` (paired test, Holm,
verdict rule, margin probability, person bootstrap, tables and figure), `variance_retained.py`, `trust.py`, `repeatability.py`, `tremor_features.py`, `blocks.py`,
`scratch_encoder.py` (input and random-weight harnet10 layout of the networks from random weights), `finetune.py`, `rocket.py`. Each has a test file in `tests/`. Of the files of the planned study, the source files
changed only by added `Math:` docstring lines that point to `docs/MATH_NOTES.md`; `run_all.py` gained the later
steps; this README, `requirements.txt` and `.gitignore` were updated; and `out/meta.csv` (participant details and
free-text diagnosis comments) is no longer included, because `src/features.py` rebuilds it from the PADS files.

GPU: `finetune.py`, `finetune_gyro.py` and `deep_raw.py` run every network on a CUDA GPU and stop if there is none;
they never fall back to the CPU. They switch TF32 off and make cuDNN deterministic, so a network's output does not depend on the batch it is
in. Install the GPU build of PyTorch 2.6.0 as written in `requirements.txt`. The LDA models, logistic regression and
MiniRocket are CPU methods and run as `PREREGISTRATION.md` defines them.

MiniRocket needs a second environment, because its library (aeon 1.6.0, with numba 0.63.1) does not support
numpy 2.4: Python 3.11 with numpy 2.3.5, scipy 1.17.1, pandas 2.3.3, scikit-learn 1.9.1, joblib 1.6.0, aeon 1.6.0 and
pytest. Run `src/rocket.py` and `pytest tests/test_rocket.py` there; in the main environment that test is skipped.

The fold bundles of the planned study were regenerated with `python run_all.py --nshards 8`. Across the regenerated outputs (`out/tables/ext_summary.csv`, `out/tables/main_results_pd_vs_dd.csv`, and `out/figures/fig_ext_ceiling.png`), logistic regression on all features differs slightly in 3 of 50 folds because its solver is iterative (mean AUC 0.776039, SD 0.045), and the autoencoder's GPU training is not bit-reproducible (mean AUC 0.610). The folds, the settings chosen by inner cross-validation, and every predicted class of the other models are identical.

## Stage 3: a network designed for the raw signals

Fixed in `PREREGISTRATION_STAGE3.md` before any network of this stage saw the data; planned after
the earlier results were known on the same 390-person cohort (within every fold, training and test
participants remain strictly disjoint). Deviations and checks are in `STAGE3_DEVIATIONS.md`. `Deep_raw`
sees all 11 tasks, both wrists and six channels per wrist at 100 Hz; one of three encoders (residual, multi-scale,
spectral) is chosen inside each training set, and every weight starts from a random initialisation. Test T4 compares
it with LDA in AUC over the 50 folds (judged at 0.05/4 = 0.0125). Six exploratory arms (E1 to E6, no verdicts) change
one thing each.

| Step | Command (from this folder) | Output in `out/` |
|---|---|---|
| Shuffled-label check (repeat 0, GPU) | `python src/deep_raw.py shuffled` | `tables/s3_shuffled.csv` |
| T4: inner choice of the encoder and five final networks per fold (GPU) | `python src/deep_raw.py train --all` | `models/s3/`, `s3_progress.md` |
| T4: prediction from the saved networks, training logs | `python src/deep_raw.py predict --all`, then `log` | `predictions_s3.csv`, `tables/s3_history.csv`, `tables/s3_inner.csv` |
| T4: test, tables and figures | `python src/analysis_s3.py t4` | `tables/s3_t4.csv`, `s3_summary.csv`, `s3_confusion.csv`, `s3_per_condition.csv`, `s3_choice_counts.csv`, `figures/fig_s3_*` |
| E4 for LDA (CPU) | `python src/deep_raw_arms.py lda-e4 --shard i --nshards n` for each shard, then `lda-e4 --merge` | `predictions_s3.csv`, `tables/s3_lda_e4_choices.csv` |
| Arms E1 to E5 (GPU) | `python src/deep_raw_arms.py train --arm E1`, then `predict --arm E1` (same for E2 to E5) | `models/s3/`, `predictions_s3.csv` |
| Arm E6 (rank average with LDA, no training) | `python src/deep_raw_arms.py predict --arm E6` | `predictions_s3.csv` |
| Arm comparisons | `python src/analysis_s3.py arm E1` (to E6) | `tables/s3_arms.csv` |

The preregistered shuffled-label check failed (mean test AUC 0.605, limit 0.60). `tools/s3_shuffled_diagnostics.py`
holds the search for a leak that followed (`tables/s3_shuffled_diagnostics.csv`, `tables/s3_shuffled_null.csv`); it
found none, and T4 was run as preregistered (`STAGE3_DEVIATIONS.md`).

## Compute used

Network from random weights (Scratch_net): 250 networks (50 folds x 5 seeds), 3.0 GPU hours (`out/v2_ft_log.csv`,
column `seconds`). Rebuild of the planned study:
58.5 minutes with 8 processes. Network with the gyroscope: 250 networks, 2.9 GPU hours (`out/v2_extra_gyro_log.csv`,
column `seconds`). Stage 3, test T4: 450 inner and 250 final networks, 2.92 GPU hours (`out/s3_progress.md`).
Stage 3, arms: arms E1 to E5 trained 1,250 networks in 8.4 GPU hours (sum of the training time logged in each network). GPU: NVIDIA GeForce RTX 4080 Laptop GPU.

## Trained models

Every saved model of this submission is stored in the four `.tar` archives below on Google Drive (excluded from GitHub because of file size):

- Google Drive folder: `https://drive.google.com/drive/folders/1wmLrxiq6WtrcVJ2TJwMf6EbvPecN1M2R?usp=sharing`

Extract each archive in the repository root with `tar -xf <archive>`; the paths inside already start with `out/`. None holds a pretrained network.

| Archive | Size | SHA-256 | Holds |
|---|---|---|---|
| `pads_models_planned_study.tar` | 0.87 GB | `22c469929bfc26a5a45243916c6a525696149734679a54865c0d41bbc810b5e4` | `models/pd_vs_dd/` (the 50 fold bundles of the planned study) and `models_ext/` |
| `pads_models_followup.tar` | 5.30 GB | `c09cfd77941e9027a602bfd485c63d47a286ea852e098ea4ba91aec9647d508c` | `models_v2/` of the follow-up without the pretrained networks: networks from random weights, tremor and clinical blocks, MiniRocket |
| `pads_models_extra_checks.tar` | 5.25 GB | `999f4daea16c76c9489983e7e695569b1f660073581e66c72d9936fcc1804815` | `models_extra/`: QC_only fold models and Scratch_gyro_net networks |
| `pads_models_stage3.tar` | 2.35 GB | `9faf0269887f3eda2adc0781ad4fbb70691e5d5ab141e3932bfd0353dec2b42a` | `models/s3/`: the stage 3 networks (T4 and arms E1 to E5) and the encoder chosen in each fold |

An earlier archive also holds the pretrained network of T3; it is not part of this submission.

## Licence and attribution

- **Upstream dataset:** The Parkinson's Disease Smartwatch (PADS) dataset (version 1.0.0) by J. Varghese, A. Brenner, L. Plagwitz, C. van Alen, M. Fujarski, and T. Warnecke (PhysioNet, 2024, `doi:10.13026/m0w9-zx22`; *npj Parkinson's Disease* 10:9, 2024, `doi:10.1038/s41531-023-00625-7`) is licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). Raw recordings and `out/meta.csv` (including free-text diagnosis comments) are not included in this repository.
- **Derived outputs:** Files in this repository containing de-identified PADS subject IDs, condition labels, fold assignments, or participant metadata tables (`out/predictions_*.csv`, `out/folds.csv`, `out/folds/*.csv`, `docs/REPEAT_CHECK.md`, and `docs/LABEL_COMMENTS.md`) are derived from PADS and are shared under **CC BY-NC-SA 4.0** (non-commercial, share-alike).
- **Code:** Original code in `src/`, `tests/`, `tools/`, and `run_all.py` is released under the MIT Licence (except where adapted from the dataset authors' public `pads-project` repository, cited in the report).

