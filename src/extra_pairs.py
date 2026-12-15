# src/extra_pairs.py
"""Exploratory paired differences quoted in the report but not in v2_tests.csv, and the smallest AUC difference
each preregistered test could detect. Added after the follow-up results were known; exploratory.
Reads saved predictions and out/tables/v2_tests.csv only; fits no model.
Usage: python src/extra_pairs.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from scipy import stats
from config import OUT
from analysis_v2 import load_predictions, fold_metrics, paired_test

T = OUT / "tables"
PAIRS = [("MiniRocket_LR", "LDA_w_plus_T"), ("MiniRocket_LR", "LDA"),
         ("LDA_w_plus_QC_noalc", "LDA_w_plus_QC"), ("LDA_w_plus_T_QC", "LDA_w_plus_QC")]   # course version: no pretrained model


def detectable(se, df=49, alpha=0.05, power=0.80):
    """Smallest true difference that a two-sided t test at level alpha finds with the given power, for standard error se."""
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * se)


def pairs_table(fm, pairs=PAIRS):
    return pd.DataFrame([{"new": a, "base": b, "metric": "auc", **paired_test(fm, a, b, "auc")} for a, b in pairs])


def detectable_table(tests):
    t = tests[(tests["metric"] == "auc") & tests["mean"].notna()].copy()       # T3 is not part of this submission
    t["se"] = (t["hi"] - t["mean"]) / stats.t.ppf(0.975, 49)
    t["detectable_80"] = [detectable(s) for s in t["se"]]
    t["detectable_80_holm_first_step"] = [detectable(s, alpha=0.05 / 3) for s in t["se"]]
    return t[["test", "new", "base", "mean", "lo", "hi", "se", "detectable_80", "detectable_80_holm_first_step"]]


def main():
    fm = fold_metrics(load_predictions())
    pairs_table(fm).to_csv(T / "v2_extra_pairs.csv", index=False)
    detectable_table(pd.read_csv(T / "v2_tests.csv")).to_csv(T / "v2_detectable_difference.csv", index=False)
    print("wrote out/tables/v2_extra_pairs.csv and out/tables/v2_detectable_difference.csv")


if __name__ == "__main__":
    main()
