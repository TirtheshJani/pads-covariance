import numpy as np
import pytest
pytest.importorskip("aeon")        # MiniRocket lives in the second environment; this file is skipped in the main one
import joblib
from sklearn.metrics import roc_auc_score
import rocket


def synthetic(n, seed):
    """n series per class of shape (132, 976): a 10 Hz sine against a 4 Hz sine, in 6 channels, plus noise everywhere."""
    rng = np.random.default_rng(seed); t = np.arange(976) / 100
    S = rng.normal(0, 1.0, (2 * n, 132, 976)).astype(np.float32); y = np.r_[np.zeros(n, int), np.ones(n, int)]
    for i in range(2 * n):
        S[i, 30:36] += np.sin(2 * np.pi * (10 if y[i] == 0 else 4) * t + rng.uniform(0, 2 * np.pi)).astype(np.float32)
    return S, y


def test_pipeline_separates_two_frequencies_and_does_not_refit():
    S, y = synthetic(40, 0); T, yt = synthetic(40, 1)
    model = rocket.fit(S, y)
    before = joblib.hash(model["transform"])
    s, p = rocket.score(model, T)
    assert roc_auc_score(yt, s) > 0.95
    assert joblib.hash(model["transform"]) == before          # prediction did not refit the transform
    assert np.array_equal(rocket.score(model, T[:5])[0], s[:5])   # a person's score does not depend on who else is scored
