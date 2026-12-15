# src/confusion.py
"""Confusion matrices of PD against DD from saved predictions (descriptive,
added after the planned results). For each model, the 2 x 2 counts are summed within each of the 10 repeats (each person
is tested once per repeat), then the mean and range over the repeats are reported. Rows are the true class; DD is the
positive class, as in the report's results table. Reads prediction files only; fits nothing.
Usage: python src/confusion.py [model ...]       (default: LDA LogReg_all SVM_authors)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from config import OUT

DEFAULT = ["LDA", "LogReg_all", "SVM_authors"]
FILES = ["predictions_pd_vs_dd.csv", "predictions_ext.csv", "predictions_v2.csv", "predictions_v2_extra.csv", "predictions_s3.csv"]


def predictions():
    return pd.concat([pd.read_csv(OUT / f, dtype={"id": str}) for f in FILES if (OUT / f).exists()], ignore_index=True)


def by_repeat(P, model):
    """One row per repeat (split): tn, fp, fn, tp with DD positive; every person must appear once in the repeat."""
    d = P[P["model"] == model]
    rows = []
    for s, g in d.groupby("split"):
        assert g["row"].is_unique, f"{model}, split {s}: a person is scored twice"
        y, p = g["y"].values.astype(int), g["pred"].values.astype(int)
        rows.append({"model": model, "split": int(s), "tn": int(((y == 0) & (p == 0)).sum()), "fp": int(((y == 0) & (p == 1)).sum()),
                     "fn": int(((y == 1) & (p == 0)).sum()), "tp": int(((y == 1) & (p == 1)).sum())})
    return pd.DataFrame(rows)


def summary(cm):
    """Mean and range over repeats of each cell, two rows per model (true PD, true DD), and the pooled recalls."""
    m = cm["model"].iloc[0]
    sens_pd = cm["tn"].sum() / (cm["tn"].sum() + cm["fp"].sum())
    spec_dd = cm["tp"].sum() / (cm["tp"].sum() + cm["fn"].sum())
    out = []
    for true, (a, b) in (("PD", ("tn", "fp")), ("DD", ("fn", "tp"))):
        out.append({"model": m, "true_class": true, "repeats": len(cm),
                    "pred_PD_mean": cm[a].mean(), "pred_PD_min": cm[a].min(), "pred_PD_max": cm[a].max(),
                    "pred_DD_mean": cm[b].mean(), "pred_DD_min": cm[b].min(), "pred_DD_max": cm[b].max(),
                    "pooled_recall": sens_pd if true == "PD" else spec_dd})
    return pd.DataFrame(out)


def table(models=DEFAULT, P=None, path=OUT / "tables" / "confusion_pd_vs_dd.csv"):
    P = predictions() if P is None else P
    tab = pd.concat([summary(by_repeat(P, m)) for m in models], ignore_index=True)
    if path is not None:
        tab.to_csv(path, index=False)
    return tab


if __name__ == "__main__":
    print(table(sys.argv[1:] or DEFAULT).round(1).to_string(index=False))
