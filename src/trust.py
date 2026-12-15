"""When to trust a prediction (PREREGISTRATION.md section 6, descriptive, no tests):
coverage against error, calibration, and the AUC of PD against each DD condition.
Reads the saved prediction files only.
Usage: python trust.py [model ...]     (default: LDA LogReg_all LDA_w LDA_w_plus_Q)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import OUT
from analyze import corrected_t
from analysis_v2 import load_predictions, FOLD

T = OUT / "tables"; F = OUT / "figures"
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
COLOURS = ["#888888", "#4a5fc1", "#c07a2c", "#b04040", "#3a8a5f", "#7a4fa3", "#222222"]


def threshold(P, model):
    """0 for a model whose saved class is score > 0, 0.5 for one whose class is score > 0.5; anything else fails.
    Math: PRML sections 1.5.1 and 1.5.4 (see docs/MATH_NOTES.md)"""
    d = P[P["model"] == model]
    for thr in (0.0, 0.5):
        if (d["pred"] == (d["score"] > thr)).all():
            return thr
    raise ValueError(f"{model}: pred is neither score > 0 nor score > 0.5")


def is_log_odds(model):
    return model.startswith(("LDA", "RDA", "QDA", "LogReg"))


def coverage_table(P, model, thresholds):
    """Error rate and balanced accuracy among the people kept at each coverage.
    In every test fold the ceil(coverage x n) people furthest from the threshold are kept; they are pooled
    within a split, and the mean and standard deviation are taken over the splits.
    Math: PRML section 1.5.3 (see docs/MATH_NOTES.md)"""
    d = P[P["model"] == model]; thr = thresholds[model]
    rank = (d["score"] - thr).abs().groupby([d["split"], d["fold"]]).rank(method="first", ascending=False)
    n = d.groupby(FOLD)["row"].transform("size")
    wrong = (d["score"] > thr).astype(int) != d["y"]
    rows = []
    for c in COVERAGES:
        keep = rank <= np.ceil(c * n - 1e-9)
        err = wrong[keep].groupby(d["split"][keep]).mean()
        ba = 1 - wrong[keep].groupby([d["split"][keep], d["y"][keep]]).mean().unstack().mean(axis=1, skipna=False)
        rows.append({"model": model, "coverage": c, "people_kept_per_split": keep.sum() / d["split"].nunique(),
                     "error_mean": err.mean(), "error_sd": err.std(), "ba_mean": ba.mean(), "ba_sd": ba.std()})
    return pd.DataFrame(rows)


def calibration(P, model):
    """p = sigmoid(score); 10 equal-count bins pooled within a split; expected calibration error and Brier score."""
    r = []
    for _, g in P[P["model"] == model].groupby("split"):
        p, y = expit(g["score"].values), g["y"].values
        bins = np.array_split(np.argsort(p, kind="stable"), 10)
        r.append((sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins), np.mean((p - y) ** 2)))
    r = np.array(r)
    return {"model": model, "ece_mean": r[:, 0].mean(), "ece_sd": r[:, 0].std(ddof=1),
            "brier_mean": r[:, 1].mean(), "brier_sd": r[:, 1].std(ddof=1)}


def auc_per_condition(P, model):
    """AUC of PD against one DD condition at a time, over the test folds that hold at least one such person."""
    d = P[P["model"] == model]; rows = []
    for c in sorted(set(d["condition"]) - {"Parkinson's"}):
        a = np.array([roc_auc_score(g["y"], g["score"]) for _, g in d[(d["y"] == 0) | (d["condition"] == c)].groupby(FOLD)
                      if g["y"].sum() > 0])
        m, lo, hi = corrected_t(a)
        rows.append({"model": model, "condition": c, "people": d[d["condition"] == c]["row"].nunique(), "folds": len(a),
                     "auc_mean": m, "auc_lo": lo, "auc_hi": hi})
    return pd.DataFrame(rows)


def _merge(path, new):
    """Keep the rows of other models already in the table, replace the rows of the models in `new`."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["model"].isin(new["model"].unique())], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def figure(cov):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
    for (m, g), col in zip(cov.groupby("model", sort=False), COLOURS):
        x = g["coverage"] * 100
        for ax, k in zip(axs, ("error", "ba")):
            ax.fill_between(x, (g[k + "_mean"] - g[k + "_sd"]) * 100, (g[k + "_mean"] + g[k + "_sd"]) * 100, color=col, alpha=0.12, lw=0)
            ax.plot(x, g[k + "_mean"] * 100, color=col, marker="o", ms=2.5, lw=1.1, label=m)
    axs[0].set_ylabel("error rate among people kept, %"); axs[1].set_ylabel("balanced accuracy among people kept, %")
    axs[0].set_title("(a) Error against coverage", loc="left", fontsize=9); axs[1].set_title("(b) Balanced accuracy", loc="left", fontsize=9)
    for ax in axs:
        ax.set_xlabel("coverage: % of people the model answers for"); ax.invert_xaxis()
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(F / f"fig_v2_coverage.{ext}", dpi=250)
    plt.close(fig)


def run(models):
    P = load_predictions(); P = P[P["model"].isin(models)]
    thr = {m: threshold(P, m) for m in models}
    cov = _merge(T / "v2_coverage.csv", pd.concat([coverage_table(P, m, thr) for m in models], ignore_index=True))
    cal = [calibration(P, m) for m in models if is_log_odds(m)]
    if cal:
        _merge(T / "v2_calibration.csv", pd.DataFrame(cal))
    _merge(T / "v2_auc_per_condition.csv", pd.concat([auc_per_condition(P, m) for m in models], ignore_index=True))
    figure(cov)
    two = cov[cov["coverage"].isin([1.0, 0.8])].pivot(index="model", columns="coverage", values="error_mean").mul(100).round(1)
    print("error rate, %, at 100% and 80% coverage (Nazari et al. report 30.5 and 25.0):")
    print(two[[1.0, 0.8]].to_string())


if __name__ == "__main__":
    run(sys.argv[1:] or ["LDA", "LogReg_all", "LDA_w", "LDA_w_plus_Q"])
