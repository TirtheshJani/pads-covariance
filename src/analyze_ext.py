"""Tables and figures for the extension experiments (extensions.py) and the error-overlap analysis.
Reads out/predictions_pd_vs_dd.csv and out/predictions_ext.csv; writes out/tables/ext_*.csv|json and out/figures/fig_ext_*.png|pdf."""
import sys, pathlib, json, itertools
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, cohen_kappa_score, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import OUT, MARGIN_BA, MARGIN_AUC
from analyze import corrected_t
from data import load

T = OUT / "tables"; F = OUT / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
SET = ["SVM_authors", "NN_all", "LogReg_all", "RDA_all_directions", "LogReg_M", "SVM_M", "RF_M", "MLP_M", "LDA", "QDA"]
SHORT = {"SVM_authors": "SVM (authors)", "NN_all": "Network (authors)", "LogReg_all": "LogReg, all", "RDA_all_directions": "RDA, all dirs",
         "LogReg_M": "LogReg, M", "SVM_M": "SVM, M", "RF_M": "Forest, M", "MLP_M": "Small net, M", "LDA": "LDA", "QDA": "QDA"}
CONDS = ["Parkinson's", "Essential Tremor", "Atypical Parkinsonism", "Multiple Sclerosis", "Other Movement Disorders"]


def fold_table(P):
    rows = []
    for (s, f, m), d in P.groupby(["split", "fold", "model"]):
        r = {"split": s, "fold": f, "model": m, "auc": roc_auc_score(d.y, d.score)}
        if d.pred.notna().all():
            r.update(balanced_accuracy=balanced_accuracy_score(d.y, d.pred), sensitivity_PD=recall_score(d.y, d.pred, pos_label=0),
                     specificity_DD=recall_score(d.y, d.pred, pos_label=1))
        rows.append(r)
    return pd.DataFrame(rows)


def diff(fm, a, b, col):
    p = fm.pivot_table(index=["split", "fold"], columns="model", values=col)
    m, lo, hi = corrected_t((p[a] - p[b]).values)
    return {"mean": float(m), "ci95": [float(lo), float(hi)]}


def review_extras(P0, P):
    """Analyses asked for in review: seen-versus-unseen AUC per condition, spread of per-condition recall,
    cohort description, and the sex-matched H1 check over all 200 draws."""
    out = {}
    loco = pd.read_csv(OUT / "loco.csv"); rows = []
    for m in ["LDA", "PD_only", "SVM_authors"]:
        d = P0[P0.model == m]
        for c in CONDS[1:]:
            seen = [roc_auc_score(g.y, g.score) for _, g in d[(d.y == 0) | (d.condition == c)].groupby(["split", "fold"]) if g.y.sum() > 0]
            un = loco[(loco.model == m) & (loco.held_out == c)].auc_PD_vs_held.dropna()
            rows.append({"model": m, "condition": c, "auc_seen": np.mean(seen), "auc_unseen": un.mean(), "drop": np.mean(seen) - un.mean()})
    pd.DataFrame(rows).round(3).to_csv(T / "ext_loco_seen_vs_unseen.csv", index=False)
    dd = P[(P.y == 1) & P.pred.notna()]
    r = dd.groupby(["model", "condition", "split"]).pred.mean().mul(100).groupby(["model", "condition"]).agg(["mean", "std"]).round(1)
    r.to_csv(T / "ext_recall_per_condition_mean_sd.csv")
    X, y, meta = load("pd_vs_dd")
    _, _, mh = load("pd_vs_hc"); hc = mh[mh.condition == "Healthy"]
    coh = []
    for name, g in list(meta.groupby("condition")) + [("All DD", meta[y == 1]), ("Healthy", hc)]:
        coh.append({"group": name, "n": len(g), "age_mean": g.age.mean(), "age_sd": g.age.std(), "male_pct": (g.gender == "male").mean() * 100,
                    "duration_median": g.duration.median(), "duration_missing": int(g.duration.isna().sum())})
    pd.DataFrame(coh).round(1).to_csv(T / "ext_cohort.csv", index=False)
    # sex-matched H1 over 200 draws, each with its own permutation p-value
    from h1_spread import zscore, theta_t
    rng = np.random.default_rng(42)
    male = (meta["gender"] == "male").values; share = male[y == 1].mean()
    pm, pf = np.where((y == 0) & male)[0], np.where((y == 0) & ~male)[0]
    keep = min(int(round(share / (1 - share) * len(pf))), len(pm)); Rs, ps = [], []
    for _ in range(200):
        idx = np.r_[np.where(y == 1)[0], pf, rng.choice(pm, keep, replace=False)]
        Z = zscore(X[idx]); yy = y[idx]
        for k in (0, 1):
            Z[yy == k] -= Z[yy == k].mean(0)
        q = (Z ** 2).mean(1); t0 = theta_t(q, yy)[1]
        tp = np.array([theta_t(q, rng.permutation(yy))[1] for _ in range(1000)])
        ps.append((1 + (tp >= t0).sum()) / 1001); Rs.append(np.exp(theta_t(q, yy)[0]))
    out["h1_sex_matched_200_draws"] = {"R_median": float(np.median(Rs)), "p_median": float(np.median(ps)), "p_range": [float(min(ps)), float(max(ps))],
                                        "share_p_below_0.05": float(np.mean(np.array(ps) < 0.05))}
    return out


def main():
    P0 = pd.read_csv(OUT / "predictions_pd_vs_dd.csv"); PE = pd.read_csv(OUT / "predictions_ext.csv")
    P = pd.concat([P0, PE], ignore_index=True)
    fm = fold_table(P); fm.to_csv(OUT / "fold_metrics_ext.csv", index=False)
    g = fm.groupby("model")
    summ = pd.DataFrame({"BA_mean": g.balanced_accuracy.mean() * 100, "BA_sd": g.balanced_accuracy.std() * 100,
                         "AUC_mean": g.auc.mean(), "AUC_sd": g.auc.std(),
                         "sens_PD": g.sensitivity_PD.mean() * 100, "spec_DD": g.specificity_DD.mean() * 100,
                         "BA_split0": fm[fm.split == 0].groupby("model").balanced_accuracy.mean() * 100}).round(3)
    summ.to_csv(T / "ext_summary.csv")
    res = {}
    ch = pd.read_csv(OUT / "choices_ext.csv")
    # 1. authors' network
    res["network"] = {"arch_counts": ch.nn_arch.value_counts().to_dict(), "median_epochs": float(ch.nn_epochs.median()),
                      "NN_minus_SVM_authors_BA": diff(fm, "NN_all", "SVM_authors", "balanced_accuracy"),
                      "NN_minus_LDA_BA": diff(fm, "NN_all", "LDA", "balanced_accuracy"),
                      "NN_minus_LogReg_all_BA": diff(fm, "NN_all", "LogReg_all", "balanced_accuracy"),
                      "inner_ba_by_arch": {c[6:]: float(ch[c].mean()) for c in ch.columns if c.startswith("inner_")}}
    # 2. PD-only ladder
    res["pd_only"] = {"k_ae_counts": ch.ae_k.value_counts().to_dict(), "k_pca_counts": ch.pdpca_k.value_counts().to_dict(),
                      "AE_minus_Gaussian_AUC": diff(fm, "PD_autoencoder", "PD_only", "auc"),
                      "AE_minus_PCAresid_AUC": diff(fm, "PD_autoencoder", "PD_pca_residual", "auc"),
                      "AE_minus_LogReg_M_AUC": diff(fm, "PD_autoencoder", "LogReg_M", "auc"),
                      "PCAresid_minus_LogReg_M_AUC": diff(fm, "PD_pca_residual", "LogReg_M", "auc")}
    # 3. questionnaire
    res["questionnaire"] = {"LDAwQ_minus_LDAw_BA": diff(fm, "LDA_w_plus_Q", "LDA_w", "balanced_accuracy"),
                            "LDAwQ_minus_LDAw_AUC": diff(fm, "LDA_w_plus_Q", "LDA_w", "auc"),
                            "LDAwQ_minus_LogRegQ_BA": diff(fm, "LDA_w_plus_Q", "LogReg_Q", "balanced_accuracy"),
                            "LDAw_minus_LDA_BA": diff(fm, "LDA_w", "LDA", "balanced_accuracy")}
    rec = PE[PE.model.isin(["LogReg_Q", "LDA_w", "LDA_w_plus_Q", "NN_all"]) & (PE.y == 1)].groupby(["model", "condition"]).pred.mean().unstack().mul(100).round(1)
    rec.to_csv(T / "ext_recall_per_condition.csv")
    # 3b. RDA with every setting free (no rule favouring LDA)
    res["rda_free"] = {"lambda_counts": ch.rf_lam.value_counts().sort_index().to_dict(), "M_counts": ch.rf_M.value_counts().sort_index().to_dict(),
                       "folds_with_lambda_below_1": int((ch.rf_lam < 1).sum()),
                       "mean_inner_gain_over_best_LDA": float((ch.rf_inner_ba - ch.rf_inner_ba_best_lda).mean()),
                       "RDAfree_minus_LDA_BA": diff(fm, "RDA_free", "LDA", "balanced_accuracy"),
                       "RDAfree_minus_LDA_AUC": diff(fm, "RDA_free", "LDA", "auc")}
    res.update(review_extras(P0, P))
    # 4. error overlap over the ten two-group models
    D = P[P.model.isin(SET)].copy(); D["err"] = (D.pred != D.y).astype(int)
    E = D.groupby(["row", "model"]).err.mean().unstack()[SET]
    info = D.drop_duplicates("row").set_index("row")[["y", "condition"]].loc[E.index]
    W = E > 0.5; nw = W.sum(axis=1); n = len(SET)
    c = E.corr().values[np.triu_indices(n, 1)]
    kap = [cohen_kappa_score(W[a], W[b]) for a, b in itertools.combinations(SET, 2)]
    anyright = (~W).any(axis=1)
    mv = D.groupby(["split", "fold", "row"]).agg(y=("y", "first"), v=("pred", "mean")).reset_index(); mv["pred"] = (mv.v > 0.5).astype(int)
    mvba = mv.groupby(["split", "fold"]).apply(lambda d: balanced_accuracy_score(d.y, d.pred))
    best = fm[fm.model.isin(SET)].groupby("model").balanced_accuracy.mean()
    res["overlap"] = {"n_models": n, "n_people": int(len(E)),
                      "share_wrong_all": float((nw == n).mean()), "share_wrong_most": float((nw >= n - 2).mean()),
                      "share_right_all": float((nw == 0).mean()), "share_right_most": float((nw <= 2).mean()),
                      "expected_wrong_all_if_independent": float(np.prod(W.mean())), "expected_right_all_if_independent": float(np.prod(1 - W.mean())),
                      "mean_pairwise_corr_error_rate": float(c.mean()), "min_pairwise_corr": float(c.min()),
                      "mean_kappa": float(np.mean(kap)), "kappa_range": [float(min(kap)), float(max(kap))],
                      "oracle_BA_any_model_right": float(np.mean([anyright[info.y == 0].mean(), anyright[info.y == 1].mean()])),
                      "majority_vote_BA": float(mvba.mean()), "majority_vote_BA_sd": float(mvba.std()),
                      "best_single_model": best.idxmax(), "best_single_BA": float(best.max())}
    bc = pd.concat([info.condition, (nw == n).rename("wrong_all"), (nw >= n - 2).rename("wrong_most"), (nw <= 2).rename("right_most")], axis=1)
    byc = bc.groupby("condition").agg(n=("wrong_all", "size"), wrong_all=("wrong_all", "mean"), wrong_most=("wrong_most", "mean"), right_most=("right_most", "mean"))
    byc = byc.loc[CONDS]; (byc.assign(**{k: (byc[k] * 100).round(1) for k in ["wrong_all", "wrong_most", "right_most"]})).to_csv(T / "ext_overlap_by_condition.csv")
    # exploratory: who are the PD people that most models call DD?
    _, _, meta = load("pd_vs_dd"); meta = meta.loc[E.index]
    pdm = (info.y == 0).values; hard = pdm & (nw >= n - 2).values; easy = pdm & (nw <= 2).values
    ex = {}
    for col in ["age", "duration"]:
        a, b = meta[col].values[hard], meta[col].values[easy]; a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        ex[col] = {"median_hard": float(np.median(a)), "median_easy": float(np.median(b)), "n_hard": int(len(a)), "n_easy": int(len(b)),
                   "p_mannwhitney": float(stats.mannwhitneyu(a, b).pvalue)}
    ex["male_share"] = {"hard": float((meta["gender"].values[hard] == "male").mean()), "easy": float((meta["gender"].values[easy] == "male").mean())}
    res["overlap"]["hard_PD_vs_easy_PD"] = ex
    json.dump(res, open(T / "ext_results.json", "w"), indent=2, default=float)

    # figure: people x models error map, and shares by condition
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
    order = []
    for cnd in CONDS:
        idx = info.index[info.condition == cnd]; order += list(E.loc[idx].mean(axis=1).sort_values().index)
    ax = axs[0]
    im = ax.imshow(E.loc[order].values.T, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
    pos, ticks = 0, []
    for cnd in CONDS:
        k = int((info.condition == cnd).sum()); ax.axvline(pos - 0.5, color="#c07a2c", lw=0.8); ticks.append(pos + k / 2); pos += k
    ax.set_yticks(range(len(SET))); ax.set_yticklabels([SHORT[m] for m in SET], fontsize=6.5)
    ax.set_xticks(ticks); ax.set_xticklabels(["PD (276)", "ET", "\nAP", "MS", "\nother"], fontsize=6.5); ax.tick_params(axis="x", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("error rate over 10 splits", fontsize=6.5); cb.ax.tick_params(labelsize=6)
    ax.set_title("(a) Per-person error rate under each model", loc="left", fontsize=8)
    ax = axs[1]
    yy = np.arange(len(CONDS))[::-1]
    ax.barh(yy, byc.wrong_most * 100, color="#b04040", height=0.6)
    for y_, v, k in zip(yy, byc.wrong_most * 100, byc.n):
        ax.text(v + 1, y_, f"{v:.0f}%", va="center", fontsize=7)
    ax.set_yticks(yy); ax.set_yticklabels([f"{c_.replace('Other Movement Disorders', 'Other disorders')} ({k})" for c_, k in zip(CONDS, byc.n)], fontsize=6.5)
    ax.set_xlim(0, max(60, byc.wrong_most.max() * 100 + 12)); ax.set_xlabel(f"% misclassified by at least {n - 2} of {n} models", fontsize=7.5)
    ax.set_title("(b) Who they are", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_ext_overlap.png", dpi=250); fig.savefig(F / "fig_ext_overlap.pdf"); plt.close(fig)

    # figure: what moves the ceiling (BA with corrected 95% intervals of the mean)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    items = [("QDA", "QDA", "#888888"), ("SVM_authors", "SVM (authors)", "#888888"), ("NN_all", "Network (authors)", "#888888"),
             ("LDA", "LDA", "#888888"), ("RDA_free", "RDA, all settings free", "#888888"), ("LogReg_all", "LogReg, all features", "#888888"),
             ("LogReg_Q", "Questionnaire only", "#c07a2c"), ("LDA_w_plus_Q", "LDA + questionnaire", "#b04040")]
    for i, (m, lab, col) in enumerate(items):
        d = fm[fm.model == m].balanced_accuracy.values * 100; mu, lo, hi = corrected_t(d)
        ax.plot([lo, hi], [i, i], color=col, lw=1.5); ax.scatter([mu], [i], color=col, s=16, zorder=3)
        ax.text(hi + 0.6, i, f"{mu:.1f}", va="center", fontsize=6.5, color=col)
    ax.axhline(5.5, color="0.7", lw=0.6, ls=":")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([i_[1] for i_ in items], fontsize=6.5)
    ax.set_xlabel("balanced accuracy, % (mean, 95% interval)", fontsize=7.5)
    ax.set_title("(a) What moves the ceiling", loc="left", fontsize=8)
    ax = axs[1]
    items = [("PD_only", "Gaussian (Mahalanobis)"), ("PD_pca_residual", "PCA residual (linear)"), ("PD_autoencoder", "Autoencoder"), ("LogReg_M", "Two-group LogReg")]
    for i, (m, lab) in enumerate(items):
        d = fm[fm.model == m].auc.values; mu, lo, hi = corrected_t(d); col = "#888888" if m == "LogReg_M" else "#4a5fc1"
        ax.plot([lo, hi], [i, i], color=col, lw=1.5); ax.scatter([mu], [i], color=col, s=16, zorder=3)
        ax.text(hi + 0.008, i, f"{mu:.2f}", va="center", fontsize=6.5, color=col)
    ax.axvline(0.5, color="0.7", lw=0.6, ls=":")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([i_[1] for i_ in items], fontsize=6.5); ax.set_xlabel("AUC (mean, 95% interval)", fontsize=7.5)
    ax.set_title("(b) Models of PD alone", loc="left", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_ext_ceiling.png", dpi=250); fig.savefig(F / "fig_ext_ceiling.pdf"); plt.close(fig)
    print(summ.to_string()); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
