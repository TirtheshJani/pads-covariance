# src/operating_points.py
"""Operating points from saved predictions (descriptive, added after the planned
results, supplement only). For each held-out fold, the threshold is set from that fold's own scores so that a fixed share
of its PD people is correctly passed (score at or below the threshold), and the share of DD people found (score above the
threshold) is recorded; the reverse fixes the share of DD found (score at or above the threshold) and records the share of
PD passed (score below it). Mean and SD over the 50 folds. Because each threshold is chosen on the scores it is then
judged on, these figures are optimistic. DD is the positive class and a higher score means more DD, as in the results
table. Reads prediction files only; fits nothing.
Usage: python src/operating_points.py [model ...]   (default: LDA LogReg_all SVM_authors LDA_w_plus_QC)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from config import OUT
from confusion import predictions

DEFAULT = ["LDA", "LogReg_all", "SVM_authors", "LDA_w_plus_QC"]
PCTS = (80, 90)


def needed(pct, n):
    """Smallest whole number of people that is at least pct percent of n (integer arithmetic, no rounding error)."""
    return (pct * n + 99) // 100


def threshold_pd_passed(y, s, pct):
    """Lowest threshold that passes at least pct percent of the PD people (y == 0)."""
    pd_s = np.sort(np.asarray(s)[np.asarray(y) == 0])
    return pd_s[needed(pct, len(pd_s)) - 1]


def threshold_dd_found(y, s, pct):
    """Highest threshold that finds at least pct percent of the DD people (y == 1)."""
    dd_s = np.sort(np.asarray(s)[np.asarray(y) == 1])[::-1]
    return dd_s[needed(pct, len(dd_s)) - 1]


def dd_found_at_pd_passed(y, s, pct):
    y, s = np.asarray(y), np.asarray(s)
    return float((s[y == 1] > threshold_pd_passed(y, s, pct)).mean())


def pd_passed_at_dd_found(y, s, pct):
    y, s = np.asarray(y), np.asarray(s)
    return float((s[y == 0] < threshold_dd_found(y, s, pct)).mean())


def by_fold(P, model):
    d = P[P["model"] == model]
    rows = []
    for (split, fold), g in d.groupby(["split", "fold"]):
        y, s = g["y"].values.astype(int), g["score"].values.astype(float)
        for pct in PCTS:
            rows.append({"model": model, "split": split, "fold": fold, "fixed": f"PD passed {pct}%", "measured": "DD found",
                         "value": dd_found_at_pd_passed(y, s, pct)})
            rows.append({"model": model, "split": split, "fold": fold, "fixed": f"DD found {pct}%", "measured": "PD passed",
                         "value": pd_passed_at_dd_found(y, s, pct)})
    return pd.DataFrame(rows)


def table(models=DEFAULT, P=None, path=OUT / "tables" / "operating_points.csv"):
    P = predictions() if P is None else P
    f = pd.concat([by_fold(P, m) for m in models], ignore_index=True)
    tab = (f.groupby(["model", "fixed", "measured"], sort=False)["value"]
             .agg(mean="mean", sd=lambda v: v.std(ddof=1), folds="count").reset_index())
    if path is not None:
        tab.to_csv(path, index=False)
    return tab


if __name__ == "__main__":
    print(table(sys.argv[1:] or DEFAULT).round(3).to_string(index=False))
