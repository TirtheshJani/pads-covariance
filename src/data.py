"""Load the feature table and the PD-vs-DD subset."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from config import OUT


def load(task="pd_vs_dd"):
    X = np.load(OUT / "features.npy")
    meta = pd.read_csv(OUT / "meta.csv", dtype={"id": str})
    if task == "pd_vs_dd":
        m = meta["label"].isin([1, 2]).values
        y = (meta["label"].values[m] == 2).astype(int)       # 0 = PD, 1 = DD
    elif task == "pd_vs_hc":
        m = meta["label"].isin([0, 1]).values
        y = (meta["label"].values[m] == 0).astype(int)       # 0 = PD, 1 = healthy
    meta = meta[m].reset_index(drop=True)
    dur = meta["age"] - meta["age_at_diagnosis"]
    meta["duration"] = dur.where((dur >= 0) & (meta["age_at_diagnosis"] > 0))
    return X[m], y, meta


def balanced_weights(y, c):
    """Authors' sample weights: equal total weight for every (class, sex) cell."""
    k = np.array([f"{a}_{b}" for a, b in zip(y, c)])
    u, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    return (len(k) / (len(u) * cnt))[inv]
