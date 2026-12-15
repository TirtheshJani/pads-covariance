import numpy as np
import pandas as pd
import joblib
import pytest
import blocks as B
from config import OUT
from data import load
from models import RDA


@pytest.fixture(scope="module")
def fold00():
    X, y, meta = load("pd_vs_dd")
    return X, y, meta, joblib.load(OUT / "models" / "pd_vs_dd" / "split0_fold0.joblib")


def saved(model):
    P = pd.read_csv(OUT / "predictions_ext.csv")
    return P[(P.split == 0) & (P.fold == 0) & (P.model == model)].sort_values("row")


def test_movement_block_reproduces_lda_w(fold00):
    X, y, meta, b = fold00; tr = b["train_rows"]; s = saved("LDA_w")
    m = RDA(1.0, float(b["choices"]["gamma_lda"])).fit(B.movement_block(b, X, tr), y[tr])
    assert np.allclose(m.decision_function(B.movement_block(b, X, s["row"].values)), s["score"].values, atol=1e-6)


def test_questionnaire_block_reproduces_lda_w_plus_q(fold00):
    X, y, meta, b = fold00; tr = b["train_rows"]; s = saved("LDA_w_plus_Q"); te = s["row"].values
    C, names = B.clinical_table(meta); C = C[:, :30]; mu, sd = B.scale(C, tr)
    m = RDA(1.0, float(b["choices"]["gamma_lda"])).fit(np.c_[B.movement_block(b, X, tr), (C[tr] - mu) / sd], y[tr])
    assert np.allclose(m.decision_function(np.c_[B.movement_block(b, X, te), (C[te] - mu) / sd]), s["score"].values, atol=1e-6)


def table(n=60, p=12, seed=0):
    F = np.random.default_rng(seed).normal(size=(n, p))
    F[np.random.default_rng(seed + 1).random((n, p)) < 0.2] = np.nan
    return F


def test_tremor_block_drops_empty_and_constant_columns():
    F = table(); tr = np.arange(40)
    F[tr, 3] = np.nan                                    # all missing on the training rows
    F[tr, 5] = 7.0                                       # constant on the training rows
    F[tr[1:], 8] = np.nan                                # a single value: constant after the median is filled in
    fit = B.fit_tremor_block(F, tr)
    assert set(fit["keep"]) == set(range(12)) - {3, 5, 8}
    out = B.apply_tremor_block(fit, F, np.arange(60), 5)
    assert out.shape == (60, 5) and np.isfinite(out).all()


def test_missing_values_get_the_training_median_not_the_global_one():
    F = np.zeros((6, 3)); F[:, 0] = [1, 2, 3, 100, 200, np.nan]; F[:, 1] = [0, 1, 2, 3, 4, 5]; F[:, 2] = [5, 3, 4, 1, 2, 0]
    fit = B.fit_tremor_block(F, np.arange(3))
    assert fit["median"][list(fit["keep"]).index(0)] == 2      # median of 1, 2, 3; the global median would be 3


def test_tremor_block_ignores_rows_outside_training():
    F = table(); tr = np.arange(40); a = B.fit_tremor_block(F, tr)
    G = F.copy(); G[40:] = np.random.default_rng(9).normal(5, 3, G[40:].shape)
    c = B.fit_tremor_block(G, tr)
    for k in ("median", "keep", "mean", "sd", "dir_sd"):
        assert np.array_equal(a[k], c[k])
    assert np.array_equal(a["pca"].components_, c["pca"].components_)
    assert np.array_equal(B.apply_tremor_block(a, F, tr, 5), B.apply_tremor_block(c, G, tr, 5))


def test_noise_block_does_not_change_inner_auc(fold00):
    X, y, meta, b = fold00; tr = b["train_rows"]; g = float(b["choices"]["gamma_lda"]); Zm = B.movement_block(b, X, tr)
    noise = np.random.default_rng(0).normal(size=(len(tr), 20)); base = B.inner_auc(Zm, y[tr], g)
    best = max(B.inner_auc(np.c_[Zm, noise[:, :m]], y[tr], g) for m in B.M_T_GRID)
    assert abs(best - base) < 0.03


def test_clinical_table(monkeypatch):
    meta = pd.DataFrame({"handedness": ["A", "A", "A", "B", None], "appearance_in_kinship": [True, False, True, False, True],
                         "appearance_in_first_grade_kinship": [True, None, None, False, None],
                         "effect_of_alcohol_on_tremor": ["Unknown", "Unknown", "Improvement", "Unknown", "No effect"]})
    monkeypatch.setattr(B, "questionnaire", lambda m: np.arange(150, dtype=np.float32).reshape(5, 30))
    C, names = B.clinical_table(meta)
    assert names[:30] == [f"q{k:02d}" for k in range(1, 31)] and (C[:, :30] == np.arange(150).reshape(5, 30)).all()
    assert names[30:33] == ["handedness_B", "handedness_missing", "appearance_in_kinship"]
    assert C[:, 30].tolist() == [0, 0, 0, 1, 0] and C[:, 31].tolist() == [0, 0, 0, 0, 1] and C[:, 32].tolist() == [1, 0, 1, 0, 1]
    assert set(np.unique(C[:, 30:])) == {0.0, 1.0}
    assert sorted(names[33:35]) == ["appearance_in_first_grade_kinship_False", "appearance_in_first_grade_kinship_True"]


def test_clinical_table_on_the_390_people(fold00):
    C, names = B.clinical_table(fold00[2])
    assert C.shape == (390, 37) and len(set(names)) == 37 and np.isfinite(C).all()
    assert names[30:] == ["handedness_left", "appearance_in_kinship", "appearance_in_first_grade_kinship_True",
                          "appearance_in_first_grade_kinship_False", "effect_of_alcohol_on_tremor_No effect",
                          "effect_of_alcohol_on_tremor_Improvement", "effect_of_alcohol_on_tremor_Worsening"]
    assert sum(n.startswith("effect_of_alcohol_on_tremor") for n in names) == 3

