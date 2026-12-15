# tests/test_folds.py
"""Tests for the outer folds and the authors' sample weights."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import pytest
from config import OUT
from train import make_folds
from data import balanced_weights

Y = np.r_[np.zeros(276, int), np.ones(114, int)]


def test_make_folds_structure():
    f = make_folds(Y, 10)
    assert len(f) == 3900
    for s, g in f.groupby("split"):
        assert sorted(g["row"]) == list(range(390)), f"split {s}: not every person held out exactly once"
    for (s, k), g in f.groupby(["split", "fold"]):
        dd = Y[g["row"].values].sum()
        assert abs(dd - len(g) * 114 / 390) <= 1, f"split {s} fold {k}: {dd} DD among {len(g)}"


@pytest.mark.skipif(not (OUT / "folds.csv").exists(), reason="saved folds not present")
def test_saved_folds_are_the_ones_make_folds_builds():
    saved = pd.read_csv(OUT / "folds.csv")
    y = saved.drop_duplicates("row").sort_values("row")["y"].values
    assert len(y) == 390
    built = make_folds(y, 10)
    key = ["split", "fold", "row"]
    pd.testing.assert_frame_equal(saved[key].sort_values(key).reset_index(drop=True),
                                  built[key].sort_values(key).reset_index(drop=True), check_dtype=False)


def test_balanced_weights_equal_total_per_class_and_sex():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 101)
    sex = rng.choice(["male", "female"], 101)
    w = balanced_weights(y, sex)
    totals = [w[(y == a) & (sex == b)].sum() for a in (0, 1) for b in ("male", "female")]
    np.testing.assert_allclose(totals, totals[0])
    assert np.isclose(w.sum(), 101)
