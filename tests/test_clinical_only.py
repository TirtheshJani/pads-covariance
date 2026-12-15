# tests/test_clinical_only.py
import numpy as np
from clinical_only import fit_fold, score_fold


def test_scaling_uses_training_rows_only():
    rng = np.random.default_rng(0)
    C = rng.normal(size=(40, 5)); y = np.r_[np.zeros(20, int), np.ones(20, int)]
    tr = np.r_[np.arange(0, 15), np.arange(20, 35)]
    a = fit_fold(C, y, tr, 0.1)
    C2 = C.copy(); C2[np.setdiff1d(np.arange(40), tr)] += 100.0      # change test rows only
    b = fit_fold(C2, y, tr, 0.1)
    assert np.allclose(a["clin_mean"], b["clin_mean"]) and np.allclose(a["clin_sd"], b["clin_sd"])


def test_one_score_per_test_person_and_dd_scores_higher():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(30, int), np.ones(30, int)]
    C = rng.normal(size=(60, 4)); C[y == 1, 0] += 3.0
    tr = np.r_[np.arange(0, 20), np.arange(30, 50)]; te = np.setdiff1d(np.arange(60), tr)
    s, p = score_fold(fit_fold(C, y, tr, 0.1), C, te)
    assert s.shape == (len(te),) and p.shape == (len(te),)
    assert s[y[te] == 1].mean() > s[y[te] == 0].mean()
