"""Summarise every saved result into tables and figures for the report and slides.
Reads out/*.csv and out/h1_results.json; writes out/tables/*.csv and out/figures/*.png|pdf."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import OUT, MARGIN_BA, MARGIN_AUC

T = OUT / "tables"; F = OUT / "figures"
T.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"Majority": "Always predict PD", "LogReg_age_sex": "Logistic regression, age + sex",
         "SVM_authors": "Authors' SVM, all features", "LogReg_all": "Logistic regression, all features",
         "RDA_all_directions": "RDA, all directions", "LogReg_M": "Logistic regression, M dirs",
         "SVM_M": "SVM, M dirs", "RF_M": "Random forest, M dirs", "MLP_M": "Neural network, M dirs",
         "LDA": "LDA (shared spread)", "QDA": "QDA (own spread)", "RDA": "RDA (spread chosen by CV)",
         "PD_only": "Model of PD alone"}
ORDER = list(NAMES)


def corrected_t(d, n_train=312, n_test=78, level=0.95):
    """Nadeau-Bengio corrected resampled t interval for a mean over k overlapping folds.
    Math: not in PRML; Nadeau and Bengio 2003 (see docs/MATH_NOTES.md)"""
    k = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt((1 / k + n_test / n_train) * v)
    h = stats.t.ppf(0.5 + level / 2, k - 1) * se
    return m, m - h, m + h


def main_table(task="pd_vs_dd"):
    fm = pd.read_csv(OUT / f"fold_metrics_{task}.csv")
    cols = ["balanced_accuracy", "auc", "sensitivity_PD", "specificity_DD", "precision_DD", "f1_DD"]
    g = fm.groupby("model")[cols]
    tab = (g.mean() * 100).round(1).astype(str) + " (" + (g.std() * 100).round(1).astype(str) + ")"
    tab = tab.reindex([m for m in ORDER if m in tab.index]); tab.index = [NAMES[m] for m in tab.index]
    tab.to_csv(T / f"main_results_{task}.csv")
    a0 = fm[fm.split == 0].groupby("model")[cols].mean().mul(100).round(1)
    a0 = a0.reindex([m for m in ORDER if m in a0.index]); a0.index = [NAMES[m] for m in a0.index]
    a0.to_csv(T / f"authors_folds_only_{task}.csv")
    return fm


def hypotheses(fm):
    piv = fm.pivot_table(index=["split", "fold"], columns="model", values=["balanced_accuracy", "auc"])
    d2 = (piv["balanced_accuracy"]["RDA"] - piv["balanced_accuracy"]["LDA"]).values
    m, lo, hi = corrected_t(d2)
    if lo > 0: v2 = "supports H2"
    elif lo > -MARGIN_BA and hi < MARGIN_BA: v2 = "against H2 (no meaningful difference)"
    elif hi < 0: v2 = "against H2 (LDA higher)"
    else: v2 = "inconclusive"
    d3 = (piv["auc"]["PD_only"] - piv["auc"]["LogReg_M"]).values
    m3, lo3, hi3 = corrected_t(d3)
    v3 = "supports H3" if lo3 > -MARGIN_AUC else ("against H3" if hi3 < -MARGIN_AUC else "inconclusive")
    ch = pd.read_csv(OUT / "choices_pd_vs_dd.csv")
    out = {"H2_RDA_minus_LDA_BA": {"mean": m, "ci95": [lo, hi], "verdict": v2,
                                   "folds_where_RDA_differs_from_LDA": int((ch.lam_rda < 1).sum()), "n_folds": len(ch),
                                   "raw_best_lambda_counts": ch.lam_best_raw.value_counts().to_dict(),
                                   "chosen_M_counts": ch.M_lda.value_counts().to_dict()},
           "H3_PDonly_minus_LogReg_AUC": {"mean": m3, "ci95": [lo3, hi3], "verdict": v3,
                                          "chosen_M_pd_counts": ch.M_pd.value_counts().to_dict()}}
    d = (piv["balanced_accuracy"]["QDA"] - piv["balanced_accuracy"]["LDA"]).values
    mq, lq, hq = corrected_t(d); out["sensitivity_QDA_minus_LDA_BA"] = {"mean": mq, "ci95": [lq, hq]}
    for k in ("SVM_authors", "LogReg_all"):
        d = (piv["balanced_accuracy"]["RDA"] - piv["balanced_accuracy"][k]).values
        mm, l, h = corrected_t(d); out[f"RDA_minus_{k}_BA"] = {"mean": mm, "ci95": [l, h]}
    json.dump(out, open(T / "hypotheses_H2_H3.json", "w"), indent=2, default=float)
    return out


def per_condition(task="pd_vs_dd"):
    p = pd.read_csv(OUT / f"predictions_{task}.csv")
    p = p[p.y == 1]
    t = p.groupby(["model", "condition"]).pred.mean().unstack().mul(100).round(1)
    t = t.reindex([m for m in ORDER if m in t.index]); t.index = [NAMES[m] for m in t.index]
    t.to_csv(T / "recall_per_DD_condition.csv")
    return t


def fig_results(fm):
    models = [m for m in ORDER if m in fm.model.unique()]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    data = [fm[fm.model == m].balanced_accuracy.values * 100 for m in models]
    pos = np.arange(len(models))
    ours = {"LDA", "QDA", "RDA", "PD_only"}
    for i, (m, d) in enumerate(zip(models, data)):
        col = "#4a5fc1" if m in ours else "#888888"
        ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(d)), d, s=6, color=col, alpha=0.35, lw=0)
        ax.plot([i - 0.3, i + 0.3], [np.mean(d)] * 2, color=col, lw=2)
    ax.axhline(50, color="0.6", lw=0.8, ls=":")
    ax.axhline(66.25, color="#c07a2c", lw=0.8, ls="--"); ax.text(0.6, 64.6, "authors' stored SVM on their folds, 66.25%", ha="left", fontsize=7, color="#c07a2c")
    ax.set_xticks(pos); ax.set_xticklabels([NAMES[m] for m in models], rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("Balanced accuracy, % (50 test folds)")
    ax.set_title("PD vs DD: no model clearly beats the authors' SVM", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(F / "fig_results_ba.png", dpi=250); fig.savefig(F / "fig_results_ba.pdf"); plt.close(fig)


def fig_h1():
    h = json.load(open(OUT / "h1_results.json"))
    pc = pd.read_csv(OUT / "h1_per_condition.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    lab = ["All DD vs PD"] + [f"{c} ({n})" for c, n in zip(pc.condition.str.replace("Other Movement Disorders", "Other disorders"), pc.n)]
    vals = [h["main"]["R"]] + list(pc.R_vs_PD)
    y = np.arange(len(vals))[::-1]
    ax.axvspan(0.91, 1.10, color="0.9", lw=0); ax.axvline(1, color="0.5", lw=0.8)
    ax.scatter(vals, y, color=["#b04040"] + ["#c07a2c"] * len(pc), zorder=3, s=18)
    lo, hi = h["main"]["ci95_R"]; ax.plot([lo, hi], [y[0], y[0]], color="#b04040", lw=1.5)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=7); ax.set_xlabel("Average variance ratio R (vs PD)")
    ax.set_title("(a) DD spread relative to PD", loc="left", fontsize=8)
    ax = axs[1]
    fu = h["followup"]
    ax.barh([1, 0], [fu["within_over_PD"], fu["between_over_PD"]], color=["#e8a35a", "#4a5fc1"])
    ax.axvline(1, color="0.5", lw=0.8)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["within each\ncondition", "between\nconditions"], fontsize=7)
    ax.set_xlabel("Part of DD's variance (PD = 1)")
    ax.set_title("(b) Where DD's spread comes from", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_h1_spread.png", dpi=250); fig.savefig(F / "fig_h1_spread.pdf"); plt.close(fig)


def fig_pairs(hyp, fm):
    piv = fm.pivot_table(index=["split", "fold"], columns="model", values=["balanced_accuracy", "auc"])
    ch = pd.read_csv(OUT / "choices_pd_vs_dd.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
    ax = axs[0]
    lams = [0.0, 0.25, 0.5, 0.75, 1.0]
    cnt = [int((ch.lam_best_raw == l).sum()) for l in lams]
    ax.bar(range(5), cnt, color=["#c07a2c"] * 4 + ["#4a5fc1"])
    for i, c in enumerate(cnt):
        ax.text(i, c + 0.8, str(c), ha="center", fontsize=7)
    ax.set_xticks(range(5)); ax.set_xticklabels(["0\n(QDA)", "0.25", "0.5", "0.75", "1\n(LDA)"], fontsize=7)
    ax.set_ylabel("outer folds (of 50)"); ax.set_xlabel("lambda with the best inner score", fontsize=7)
    ax.set_title("(a) H2: CV picks a shared spread", loc="left", fontsize=8)
    ax = axs[1]
    d = (piv["auc"]["PD_only"] - piv["auc"]["LogReg_M"]).values
    r = hyp["H3_PDonly_minus_LogReg_AUC"]
    ax.axvspan(-MARGIN_AUC, max(0.12, d.max() + 0.01), color="#e6f6e6", zorder=0)
    ax.hist(d, bins=20, color="0.8")
    ax.axvline(-MARGIN_AUC, color="#3c8a3c", lw=0.8, ls="--"); ax.axvline(0, color="0.4", lw=0.8)
    yl = ax.get_ylim()[1]
    ax.plot(r["ci95"], [yl * 0.9] * 2, color="#b04040", lw=2); ax.scatter([r["mean"]], [yl * 0.9], color="#b04040", zorder=3, s=14)
    ax.set_xlabel("PD-only minus logistic regression, AUC", fontsize=7); ax.set_ylabel("test folds")
    ax.set_title("(b) H3: " + r["verdict"] + f" (mean {r['mean']:+.2f})", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_h2_h3.png", dpi=250); fig.savefig(F / "fig_h2_h3.pdf"); plt.close(fig)


def extras():
    out = {}
    if (OUT / "loco.csv").exists():
        lo = pd.read_csv(OUT / "loco.csv")
        g = lo.groupby(["held_out", "model"]).agg(called=("held_called_DD", "sum"), n=("n_held_test", "sum"),
                                                  auc=("auc_PD_vs_held", "mean"), pd_recall=("PD_recall", "mean"))
        g["recall_unseen"] = (g.called / g.n * 100).round(1)
        g["auc"] = g.auc.round(3); g["pd_recall"] = (g.pd_recall * 100).round(1)
        g[["recall_unseen", "auc", "pd_recall"]].to_csv(T / "leave_one_condition_out.csv"); out["loco"] = True
    if (OUT / "learning_curve.csv").exists():
        lc = pd.read_csv(OUT / "learning_curve.csv")
        fm = pd.read_csv(OUT / "fold_metrics_pd_vs_dd.csv")
        full = fm[fm.model.isin(["LDA", "RDA", "PD_only", "SVM_authors"])][["split", "fold", "model", "balanced_accuracy", "auc"]].assign(fraction=1.0)
        lc = pd.concat([lc, full])
        t = lc.groupby(["model", "fraction"])[["balanced_accuracy", "auc"]].mean().mul(100).round(1)
        t.to_csv(T / "learning_curve.csv")
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        for m, col in [("SVM_authors", "#888888"), ("LDA", "#4a5fc1"), ("RDA", "#22307a"), ("PD_only", "#c07a2c")]:
            d = t.loc[m]; ax.plot(d.index * 312, d.balanced_accuracy, "o-", ms=3, color=col, label=NAMES[m])
        ax.set_xlabel("training people"); ax.set_ylabel("balanced accuracy, %"); ax.legend(frameon=False, fontsize=6)
        ax.set_title("Learning curves", loc="left", fontsize=8)
        fig.tight_layout(); fig.savefig(F / "fig_learning_curve.png", dpi=250); fig.savefig(F / "fig_learning_curve.pdf"); plt.close(fig)
    return out


def main():
    fm = main_table()
    hyp = hypotheses(fm)
    per_condition()
    fig_results(fm); fig_h1(); fig_pairs(hyp, fm)
    for t in ("pd_vs_dd_shuffled", "pd_vs_hc"):
        if (OUT / f"fold_metrics_{t}.csv").exists():
            main_table(t)
    extras()
    print(json.dumps(hyp, indent=1, default=float))


if __name__ == "__main__":
    main()
