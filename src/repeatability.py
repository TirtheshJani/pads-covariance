"""Repeatability of the planned-study features (PREREGISTRATION.md section 6, descriptive): Spearman correlation across
the 390 people between the two recordings of Relaxed, RelaxedTask and Entrainment, for each of the 31 feature
types on each of the 12 channels. Writes out/tables/v2_feature_repeatability.csv and ..._summary.csv.
Usage: python repeatability.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from scipy.stats import spearmanr
from config import OUT
from data import load
from features import feature_names

PAIRS = [("Relaxed1", "Relaxed2"), ("RelaxedTask1", "RelaxedTask2"), ("Entrainment1", "Entrainment2")]


def column_pairs():
    """(name in the first recording, name in the second, column index, column index) for every repeated feature."""
    names = feature_names(); col = {n: i for i, n in enumerate(names)}
    return [(n, b + n[len(a):], col[n], col[b + n[len(a):]]) for a, b in PAIRS for n in names if n.startswith(a + "_")]


def table(X):
    rows = []
    for na, nb, i, j in column_pairs():
        channel, feature = na.split("__")
        rows.append({"task_pair": na.split("_")[0][:-1], "channel": channel.split("_", 1)[1], "feature": feature,
                     "feature_type": feature if feature.startswith("bp_") else feature.split("_seg")[0],
                     "column_a": na, "column_b": nb, "spearman": spearmanr(X[:, i], X[:, j])[0]})
    return pd.DataFrame(rows)


def summary(tab):
    q = lambda g, by: g["spearman"].describe()[["count", "25%", "50%", "75%"]].rename(
        columns={"count": "pairs", "25%": "q1", "50%": "median", "75%": "q3"}).reset_index().rename(columns={by: "group"}).assign(by=by)
    order = {f: k for k, f in enumerate([f"bp_{h}Hz" for h in range(1, 20)] + ["std", "absenergy", "absmax"])}
    ft = q(tab.groupby("feature_type"), "feature_type").sort_values("group", key=lambda s: s.map(order))
    tp = q(tab.groupby("task_pair", sort=False), "task_pair")
    al = q(tab.assign(all="all").groupby("all"), "all")
    return pd.concat([ft, tp, al], ignore_index=True)[["by", "group", "pairs", "q1", "median", "q3"]].astype({"pairs": int})


if __name__ == "__main__":
    X, y, meta = load("pd_vs_dd")
    tab = table(X); tab.to_csv(OUT / "tables" / "v2_feature_repeatability.csv", index=False)
    s = summary(tab); s.to_csv(OUT / "tables" / "v2_feature_repeatability_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
