# tests/test_deep_raw_arms.py
"""Tests for src/deep_raw_arms.py (stage 3 exploratory arms, PREREGISTRATION_STAGE3.md Section 8). CPU only."""
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
import deep_raw as D
import deep_raw_arms as A
from config import OUT
from features import CHANNELS, TASKS


def test_accelerometer_only_keeps_the_six_accelerometer_channels():
    for t in range(11):
        names = [CHANNELS[i] for i in D.CH12[t][A.ACC_ONLY]]
        assert all("_Acceleration_" in n for n in names) and len(set(names)) == 6


def test_flagged_rows_are_the_people_listed_in_label_comments():
    y, meta = D.people()
    rows = A.flagged_rows(meta)
    assert len(rows) == 44 and (np.bincount(y[rows], minlength=2) == [24, 20]).all()


def test_fold_inputs_e3_adds_healthy_people_who_are_never_tested():
    y, meta = D.people()
    b = D.outer_folds()[0]
    X = torch.zeros(469, 1, 12, 4)
    extra = {"hc_rows": np.arange(390, 469)}
    tr, clin, cs = A.fold_inputs("E3", X, np.r_[y, np.full(79, 2)], b, extra)
    assert set(range(390, 469)) <= set(tr.tolist()) and not set(range(390, 469)) & set(b["test_rows"].tolist())
    assert len(tr) == 312 + 79 and clin is None


def test_fold_inputs_e4_removes_flagged_people_from_training_only():
    y, meta = D.people()
    b = D.outer_folds()[3]
    flagged = A.flagged_rows(meta)
    tr, _, _ = A.fold_inputs("E4", torch.zeros(390, 1, 12, 4), y, b, {"flagged": flagged})
    assert not set(tr.tolist()) & set(flagged.tolist()) and set(tr.tolist()) < set(b["train_rows"].tolist())
    assert len(tr) == len(np.setdiff1d(b["train_rows"], flagged))


def test_fold_inputs_e1_scales_the_clinical_block_on_training_people():
    y, meta = D.people()
    C = A.clinical(meta)
    b = D.outer_folds()[0]
    X = torch.zeros(390, 1, 12, 4, dtype=torch.float32)
    tr, clin, cs = A.fold_inputs("E1", X, y, b, {"C": C})
    Z = clin.numpy()[tr]
    assert clin.shape == (390, 37) and np.allclose(Z.mean(0), 0, atol=1e-5)
    keep = C[tr].std(0, ddof=1) > 0
    assert np.allclose(Z[:, keep].std(0, ddof=1), 1, atol=1e-4)
    C2 = C.copy(); C2[b["test_rows"]] = 99.0                                     # the test people do not move the scaling
    _, clin2, cs2 = A.fold_inputs("E1", X, y, b, {"C": C2})
    assert np.allclose(cs[0], cs2[0]) and np.allclose(cs[1], cs2[1])


def test_rank_average_on_a_hand_made_fold():
    P = pd.DataFrame({"split": 0, "fold": 0, "row": [0, 1, 2, 3] * 2, "id": "x", "condition": "c", "y": [0, 0, 1, 1] * 2,
                      "model": ["Deep_raw"] * 4 + ["LDA"] * 4, "score": [0.1, 0.5, 0.4, 0.9, -3.0, 0.2, 1.0, 9.0], "pred": 0})
    r = A.rank_average(P, "Deep_raw", "LDA", "avg").sort_values("row")
    assert r["score"].tolist() == [0.25, 0.625, 0.625, 1.0] and r["pred"].isna().all() and list(r.columns) == D.COLS


@pytest.mark.parametrize("name", ["split0_fold0", "split7_fold3"])
def test_lda_reimplementation_reproduces_the_saved_lda(name):
    """With nobody removed, the LDA arm of lda-e4 gives the saved planned-study choice, scores and classes."""
    from data import load
    X, y, meta = load("pd_vs_dd")
    b = joblib.load(OUT / "models" / "pd_vs_dd" / f"{name}.joblib")
    tr = b["train_rows"]; te = np.setdiff1d(np.arange(390), tr)
    s, p, M, g = A.lda_fit_score(X, y, tr, te)
    assert (M, g) == (int(b["choices"]["M_lda"]), float(b["choices"]["gamma_lda"]))
    P = pd.read_csv(OUT / "predictions_pd_vs_dd.csv")
    old = P[(P["model"] == "LDA") & (P["split"] == b["split"]) & (P["fold"] == b["fold"])].sort_values("row")
    assert old["row"].tolist() == te.tolist()
    assert np.allclose(s, old["score"].values, atol=1e-6) and (p == old["pred"].values).all()


def test_each_arm_variant_trains_and_scores_on_tiny_data():
    X, y = torch.from_numpy(np.random.default_rng(0).normal(size=(12, 11, 12, 976)).astype(np.float32)), np.array([0, 1] * 6)
    s = D.channel_scale(X, np.arange(12))
    clin = torch.randn(12, 37)
    net, log = D.fit_one(X, y, np.arange(8), np.arange(8, 12), 1, "A", s, clin=clin, max_epochs=1)          # E1
    assert D.predict_proba(net, X, np.arange(12), s, clin).shape == (12, 2)
    y3 = np.array([0, 1, 2] * 4)
    net3, _ = D.fit_one(X, y3, np.arange(9), np.arange(9, 12), 1, "C", s, n_out=3, max_epochs=1)            # E3
    p3 = D.predict_proba(net3, X, np.arange(12), s)
    assert p3.shape == (12, 3) and ((D.dd_score(p3) > 0) & (D.dd_score(p3) < 1)).all()
    X6 = X[:, :, A.ACC_ONLY].contiguous(); s6 = D.channel_scale(X6, np.arange(12))
    for cand in "ABC":                                                                                      # E5
        n6, _ = D.fit_one(X6, y, np.arange(8), np.arange(8, 12), 1, cand, s6, max_epochs=1)
        assert n6.n_in == 6 and D.predict_proba(n6, X6, np.arange(12), s6).shape == (12, 2)
    n2, lg = D.fit_one(X, y, np.arange(8), np.arange(8, 12), 1, "B", s, augment=False, max_epochs=1)      # E2
    assert lg["epochs"] == 1
