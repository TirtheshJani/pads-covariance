"""Analysis shared by every step of the follow-up study (PREREGISTRATION.md sections 1, 2 and 6).
Reads the planned-study prediction files and out/predictions_v2.csv. Never fits a model.
Course version: test T3 used a pretrained network, which the course does not allow, so its model and
result are not part of this submission. T3 still counts as one of the three tests in the Holm correction (its p is
treated as missing: ranked last).
Usage: python analysis_v2.py            (every v2 table and figure)
       python analysis_v2.py bootstrap  (only the person bootstrap of the planned-study pairs)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from config import OUT, MARGIN_AUC, MARGIN_BA
from analyze import corrected_t

T = OUT / "tables"
FOLD = ["split", "fold"]
# pairs whose fold-based interval is in the planned-study report (new, base, metric)
PAIRS_PLANNED = [("RDA_free", "LDA", "balanced_accuracy"), ("RDA", "LogReg_all", "balanced_accuracy"),
              ("RDA", "SVM_authors", "balanced_accuracy"), ("LDA_w_plus_Q", "LDA_w", "balanced_accuracy"),
              ("LDA_w_plus_Q", "LDA_w", "auc")]


def load_predictions():
    files = [OUT / "predictions_pd_vs_dd.csv", OUT / "predictions_ext.csv", OUT / "predictions_v2.csv"]
    return pd.concat([pd.read_csv(f, dtype={"id": str}) for f in files if f.exists()], ignore_index=True)


def fold_metrics(P):
    """One row per split, fold and model. The three class metrics are NaN when `pred` is NaN."""
    rows = []
    for (s, f, m), g in P.groupby(FOLD + ["model"]):
        y, p = g["y"].values, g["pred"].values
        sens = spec = np.nan
        if not np.isnan(p).any():
            sens, spec = np.mean(p[y == 0] == 0), np.mean(p[y == 1] == 1)
        rows.append({"split": s, "fold": f, "model": m, "auc": roc_auc_score(y, g["score"].values),
                     "balanced_accuracy": (sens + spec) / 2, "sensitivity_PD": sens, "specificity_DD": spec})
    return pd.DataFrame(rows)


def p_inside(mean, se, margin=MARGIN_AUC, df=49):
    """P(|delta| < margin) with delta distributed as mean + se * t(df)."""
    if se == 0:
        return float(abs(mean) < margin)
    return float(stats.t.cdf((margin - mean) / se, df) - stats.t.cdf((-margin - mean) / se, df))


def paired_test(fm, new, base, col="auc", margin=MARGIN_AUC):
    """Paired difference new minus base over the folds: corrected interval, two-sided p, margin probability."""
    piv = fm.pivot(index=FOLD, columns="model", values=col)
    d = (piv[new] - piv[base]).values
    k = len(d)
    if np.ptp(d) == 0:                                   # no variance over the folds (planned-study RDA minus LDA)
        m = float(d[0])
        return {"mean": m, "lo": m, "hi": m, "p": 1.0 if m == 0 else 0.0, "p_inside_margin": p_inside(m, 0, margin, k - 1)}
    m, lo, hi = corrected_t(d)
    se = (hi - m) / stats.t.ppf(0.975, k - 1)
    return {"mean": float(m), "lo": float(lo), "hi": float(hi), "p": float(2 * stats.t.sf(abs(m / se), k - 1)),
            "p_inside_margin": p_inside(m, se, margin, k - 1)}


def holm(p):
    """Holm-adjusted p-values. A NaN entry (a test that was not completed) still counts as a test,
    is ranked last and stays NaN, so the other tests are not corrected less because of it."""
    names = sorted(p, key=lambda k: (np.isnan(p[k]), p[k]))
    out, run = {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (len(p) - i) * p[k])) if not np.isnan(p[k]) else np.nan
        out[k] = run
    return {k: out[k] for k in p}


def verdict(lo, hi, p_adj, margin=MARGIN_AUC):
    """The rule of PREREGISTRATION.md section 2."""
    if lo > 0 and p_adj < 0.05:
        return "supported, smaller than the margin" if hi < margin else "supported"
    return "against" if hi < margin else "inconclusive"


def _resample_counts(y, B, seed):
    """counts[b, i] = how often person i is drawn in resample b (drawn with replacement inside each class)."""
    rng = np.random.default_rng(seed)
    W = np.zeros((B, len(y)))
    for c in np.unique(y):
        mem = np.where(y == c)[0]
        np.add.at(W, (np.arange(B)[:, None], mem[rng.integers(0, len(mem), (B, len(mem)))]), 1)
    return W


def _weighted_metric(g, Wp, Wn, col):
    """Fold metric of one model in every resample; g holds the fold's test people sorted by row."""
    y = g["y"].values
    if col == "auc":
        s = g["score"].values
        C = (s[y == 1][:, None] > s[y == 0][None, :]) + 0.5 * (s[y == 1][:, None] == s[y == 0][None, :])
        return ((Wp @ C) * Wn).sum(1) / (Wp.sum(1) * Wn.sum(1))
    p = g["pred"].values
    return ((Wn * (p[y == 0] == 0)).sum(1) / Wn.sum(1) + (Wp * (p[y == 1] == 1)).sum(1) / Wp.sum(1)) / 2


def person_bootstrap(P, new, base, col, B=2000, seed=42):
    """Person bootstrap of the difference new minus base (PREREGISTRATION.md section 6).
    The fitted models and their saved scores stay fixed; only the test people are resampled.
    `mean` is the difference on the people as they are; lo and hi are the 2.5th and 97.5th percentiles.
    A test fold with a single class after resampling is skipped in that resample (counted in `skipped`)."""
    P = P[P["model"].isin([new, base])].sort_values("row")
    people = P.drop_duplicates("row")
    W = np.vstack([np.ones(len(people)), _resample_counts(people["y"].values, B, seed)])   # row 0 = as observed
    col_of = pd.Series(np.arange(len(people)), index=people["row"].values)
    tot, n = np.zeros(B + 1), np.zeros(B + 1)
    for _, g in P.groupby(FOLD):
        gn, gb = g[g["model"] == new], g[g["model"] == base]
        assert (gn["row"].values == gb["row"].values).all()
        Wf = W[:, col_of[gn["row"].values].values]; y = gn["y"].values
        Wp, Wn = Wf[:, y == 1], Wf[:, y == 0]
        ok = (Wp.sum(1) > 0) & (Wn.sum(1) > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = _weighted_metric(gn, Wp, Wn, col) - _weighted_metric(gb, Wp, Wn, col)
        tot[ok] += d[ok]; n += ok
    d = tot / n
    return {"mean": float(d[0]), "lo": float(np.percentile(d[1:], 2.5)), "hi": float(np.percentile(d[1:], 97.5)),
            "skipped": int((P.groupby(FOLD).ngroups - n[1:]).sum())}


def bootstrap_table(pairs=PAIRS_PLANNED):
    """out/tables/v2_person_bootstrap.csv: the person-bootstrap interval beside the fold-based one."""
    P = load_predictions(); fm = fold_metrics(P[P["model"].isin({m for a, b, _ in pairs for m in (a, b)})])
    rows = []
    for new, base, col in pairs:
        t = paired_test(fm, new, base, col); b = person_bootstrap(P, new, base, col)
        rows.append({"new": new, "base": base, "metric": col, "fold_mean": t["mean"], "fold_lo": t["lo"], "fold_hi": t["hi"],
                     "boot_mean": b["mean"], "boot_lo": b["lo"], "boot_hi": b["hi"], "B": 2000, "seed": 42,
                     "folds_skipped": b["skipped"]})
    tab = pd.DataFrame(rows); tab.to_csv(T / "v2_person_bootstrap.csv", index=False)
    return tab


TESTS = {"T1": ("LDA_w_plus_T", "LDA_w"), "T2": ("LDA_w_plus_QC", "LDA_w")}
HOLM_FAMILY = ("T1", "T2", "T3")          # T3: preregistered, not part of the course submission, still counted
LADDER = [("LDA", "LDA (planned study)", "baseline"),
          ("LDA_w", "LDA on scaled directions (planned study)", "baseline of T1 and T2"),
          ("MiniRocket_LR", "MiniRocket + logistic regression", "exploratory"),
          ("Scratch_net", "Network from random weights (borrowed architecture)", "exploratory"),
          ("LDA_w_plus_T", "LDA + tremor block", "confirmatory (T1)"),
          ("LDA_w_plus_Q", "LDA + questionnaire (planned study)", "exploratory"),
          ("LDA_w_plus_QC", "LDA + clinical block", "confirmatory (T2)"),
          ("LDA_w_plus_QC_noalc", "LDA + clinical block without the alcohol item", "exploratory"),
          ("LDA_w_plus_T_QC", "LDA + tremor and clinical blocks", "exploratory")]


def tests_table(fm):
    """One primary row (AUC, with verdict) and one secondary row (balanced accuracy, no verdict) for T1 and T2, and one
    row for T3, which is not part of this submission. A test whose new model has no predictions reads "not completed";
    T3 and such a test still count in the Holm correction over the three preregistered tests."""
    have = set(fm["model"])
    res = {t: paired_test(fm, n, b, "auc") if n in have else None for t, (n, b) in TESTS.items()}
    adj = holm({t: res[t]["p"] if res.get(t) else np.nan for t in HOLM_FAMILY})
    rows = []
    for t, (n, b) in TESTS.items():
        head = {"test": t, "new": n, "base": b}
        if res[t] is None:
            rows.append({**head, "metric": "auc", "role": "primary", "verdict": "not completed"})
            continue
        r = res[t]
        rows.append({**head, "metric": "auc", "role": "primary", **r, "p_holm": adj[t], "margin": MARGIN_AUC,
                     "verdict": verdict(r["lo"], r["hi"], adj[t])})
        rows.append({**head, "metric": "balanced_accuracy", "role": "secondary", **paired_test(fm, n, b, "balanced_accuracy", MARGIN_BA),
                     "margin": MARGIN_BA, "verdict": ""})
    rows.append({"test": "T3", "new": "", "base": "LDA", "metric": "auc", "role": "primary",
                 "verdict": "not part of this submission (pretrained network); counted in Holm"})
    cols = ["test", "new", "base", "metric", "role", "mean", "lo", "hi", "p", "p_holm", "p_inside_margin", "margin", "verdict"]
    return pd.DataFrame(rows).reindex(columns=cols)


def ladder_table(fm):
    rows = []
    for m, label, role in LADDER:
        g = fm[fm["model"] == m]
        if g.empty:
            continue
        mu, lo, hi = corrected_t(g["auc"].values)
        rows.append({"model": m, "label": label, "role": role, "folds": len(g),
                     "ba_mean": g["balanced_accuracy"].mean(), "ba_sd": g["balanced_accuracy"].std(),
                     "auc_mean": mu, "auc_sd": g["auc"].std(), "auc_lo": lo, "auc_hi": hi,
                     "sensitivity_PD": g["sensitivity_PD"].mean(), "specificity_DD": g["specificity_DD"].mean()})
    return pd.DataFrame(rows)


def ladder_figure(lad):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    colour = lambda role: "#b04040" if role.startswith("confirmatory") else ("#888888" if role.startswith("baseline") else "#4a5fc1")
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(lad) + 0.9))
    for i, r in enumerate(lad[::-1].itertuples()):
        c = colour(r.role)
        ax.plot([r.auc_lo, r.auc_hi], [i, i], color=c, lw=1.5); ax.scatter([r.auc_mean], [i], color=c, s=16, zorder=3)
        ax.text(r.auc_hi + 0.006, i, f"{r.auc_mean:.3f}", va="center", fontsize=6.5, color=c)
    ax.axvline(lad.loc[lad["model"] == "LDA", "auc_mean"].iloc[0], color="0.7", lw=0.6, ls=":")
    ax.set_yticks(range(len(lad))); ax.set_yticklabels(lad["label"][::-1], fontsize=6.5)
    ax.set_xlabel("AUC, PD against DD (mean over 50 test folds, corrected 95% interval)", fontsize=7.5)
    ax.set_title("Grey: baselines of the planned study. Red: preregistered tests T1 and T2. Blue: exploratory.", loc="left", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"fig_v2_ladder.{ext}", dpi=250)
    plt.close(fig)


def main():
    import trust
    P = load_predictions(); have = set(P["model"])
    fm = fold_metrics(P[P["model"].isin([m for m, _, _ in LADDER])])
    tests_table(fm).to_csv(T / "v2_tests.csv", index=False)
    lad = ladder_table(fm); lad.to_csv(T / "v2_ladder.csv", index=False); ladder_figure(lad)
    bootstrap_table(PAIRS_PLANNED + [(n, b, c) for n, b in TESTS.values() if n in have for c in ("auc", "balanced_accuracy")])
    trust.run([m for m in ("LDA_w_plus_T_QC",) if m in have])
    print(pd.read_csv(T / "v2_tests.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["bootstrap"]:
        print(bootstrap_table().round(4).to_string(index=False))
    elif not sys.argv[1:]:
        main()
    else:
        sys.exit(__doc__)
