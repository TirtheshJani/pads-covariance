# tests/test_extra_pairs.py
import numpy as np
import pandas as pd
from extra_pairs import detectable, detectable_table, pairs_table


def test_detectable_matches_hand_value():
    # t(49, 0.975) + t(49, 0.80) = 2.0096 + 0.8489 = 2.8585
    assert abs(detectable(0.01) - 0.028585) < 1e-4


def test_detectable_table_recovers_se_from_interval():
    tests = pd.DataFrame({"test": ["T"], "new": ["a"], "base": ["b"], "metric": ["auc"],
                          "mean": [0.0], "lo": [-0.02009575], "hi": [0.02009575]})
    out = detectable_table(tests)
    assert abs(out["se"].iloc[0] - 0.01) < 1e-6


def test_pairs_table_uses_paired_folds():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.6, 0.8, 50)
    keys = pd.DataFrame({"split": np.repeat(range(10), 5), "fold": np.tile(range(5), 10)})
    fm = pd.concat([keys.assign(model="A", auc=base + 0.02), keys.assign(model="B", auc=base)])
    out = pairs_table(fm, pairs=[("A", "B")])
    assert abs(out["mean"].iloc[0] - 0.02) < 1e-12
