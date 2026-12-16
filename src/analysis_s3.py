# src/analysis_s3.py
"""Stage 3 analysis (PREREGISTRATION_STAGE3.md, Sections 6 and 8). Reads saved predictions, the saved training logs
(out/tables/s3_history.csv, s3_inner.csv, written by `deep_raw.py log`) and nothing else; fits no model.
  t4      the confirmatory test T4 (Deep_raw minus LDA, AUC, corrected t, judged at 0.05 / 4 = 0.0125) and its
          secondary summaries: out/tables/s3_t4.csv, s3_summary.csv, s3_confusion.csv, s3_per_condition.csv,
          s3_choice_counts.csv; out/figures/fig_s3_curves.pdf and fig_s3_architecture.pdf. Every number of the tables
          is computed a second time from the prediction file by an independent route before anything is written.
  arm E#  one row of out/tables/s3_arms.csv for an exploratory arm (no verdict).
Usage: python src/analysis_s3.py t4 ; python src/analysis_s3.py arm E1"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from config import OUT, MARGIN_AUC, MARGIN_BA
from analysis_v2 import paired_test, FOLD
import confusion
import trust

T, F = OUT / "tables", OUT / "figures"
NAME, BASE = "Deep_raw", "LDA"
ALPHA_T4 = 0.05 / 4                                          # T4 is the fourth confirmatory test of the project
ARM_NAMES = {"E1": "Deep_raw_E1_clinical", "E2": "Deep_raw_E2_no_augmentation", "E3": "Deep_raw_E3_healthy_helper",
             "E4": "Deep_raw_E4_clean_labels", "E5": "Deep_raw_E5_accelerometer", "E6": "Deep_raw_E6_rank_avg_LDA"}


def fold_metrics(P, models):
    """One row per model, split and fold: AUC, balanced accuracy, recall of PD and of DD, precision and F1 of DD
    (DD positive, the saved class `pred`, which for the networks is the mean probability of DD above 0.5)."""
    rows = []
    for (m, s, f), g in P[P["model"].isin(models)].groupby(["model"] + FOLD):
        y, p = g["y"].values.astype(int), g["pred"].values
        row = {"model": m, "split": s, "fold": f, "auc": roc_auc_score(y, g["score"].values)}
        if not np.isnan(p.astype(float)).any():
            p = p.astype(int)
            tp, fp, fn = ((y == 1) & (p == 1)).sum(), ((y == 0) & (p == 1)).sum(), ((y == 1) & (p == 0)).sum()
            sens, spec = np.mean(p[y == 0] == 0), np.mean(p[y == 1] == 1)
            prec = tp / (tp + fp) if tp + fp else 0.0
            row.update(balanced_accuracy=(sens + spec) / 2, sensitivity_PD=sens, recall_DD=spec, precision_DD=prec,
                       f1_DD=2 * prec * spec / (prec + spec) if prec + spec else 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def t4_verdict(lo, hi, p, alpha=ALPHA_T4, margin=MARGIN_AUC):
    """Section 6: supported if the lower end is above 0 and p is below 0.0125; against if the upper end is below 0.04;
    inconclusive otherwise. (If both hold, the gain is supported and smaller than the margin.)"""
    if lo > 0 and p < alpha:
        return "supported, smaller than the margin" if hi < margin else "supported"
    return "against" if hi < margin else "inconclusive"


def sentence(row):
    """The wording of the preregistration, Section 9."""
    iv = f"{row['mean']:+.3f}, 95% interval {row['lo']:+.3f} to {row['hi']:+.3f}"
    if row["verdict"].startswith("supported"):
        return f"A network trained from scratch on the raw signals improved AUC over LDA by {row['mean']:.3f} ({iv})."
    if row["verdict"] == "against":
        return ("A network trained from scratch on the full raw signals, with its form chosen inside each training set, "
                f"did not improve on LDA; a gain of 0.04 AUC is excluded ({iv}).")
    return f"The network neither improved on LDA nor excluded a gain of 0.04 AUC ({iv})."


def auc_by_ranks(y, s):
    """AUC from the Mann-Whitney U statistic with mid-ranks: the second, independent computation."""
    r = stats.rankdata(s)
    n1, n0 = int(np.sum(y == 1)), int(np.sum(y == 0))
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def second_check(P, fm, models):
    """Recompute every fold's AUC (ranks) and balanced accuracy (counts) from the prediction rows and compare."""
    for (m, s, f), g in P[P["model"].isin(models)].groupby(["model"] + FOLD):
        r = fm[(fm["model"] == m) & (fm["split"] == s) & (fm["fold"] == f)].iloc[0]
        y = g["y"].values.astype(int)
        assert abs(auc_by_ranks(y, g["score"].values) - r["auc"]) < 1e-12, (m, s, f, "auc")
        if "balanced_accuracy" in r and not pd.isna(r["balanced_accuracy"]):
            p = (g["score"].values > 0.5).astype(int) if m.startswith(NAME) else g["pred"].values.astype(int)
            assert (p == g["pred"].values.astype(int)).all() or not m.startswith(NAME), (m, s, f, "pred")
            ba = 0.5 * (np.mean(p[y == 0] == 0) + np.mean(p[y == 1] == 1))
            assert abs(ba - r["balanced_accuracy"]) < 1e-12, (m, s, f, "ba")


def summary_rows(fm, models):
    rows = []
    for m in models:
        g = fm[fm["model"] == m]
        row = {"model": m, "folds": len(g)}
        for c in ("balanced_accuracy", "auc", "sensitivity_PD", "recall_DD", "precision_DD", "f1_DD"):
            if c in g:
                row[f"{c}_mean"], row[f"{c}_sd"] = g[c].mean(), g[c].std()
        if "balanced_accuracy" in g:
            row["balanced_accuracy_split0"] = g[g["split"] == 0]["balanced_accuracy"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def choice_counts():
    inner = pd.read_csv(T / "s3_inner.csv")
    ch = inner.drop_duplicates(["split", "fold"])[["split", "fold", "choice"]]
    assert len(ch) == 50
    means = inner.groupby("cand")["inner_auc"].mean()
    return pd.DataFrame([{"candidate": c, "folds_chosen": int((ch["choice"] == c).sum()), "mean_inner_auc": means.get(c, np.nan)}
                         for c in "ABC"])


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def curves_figure(path=F / "fig_s3_curves.pdf"):
    """Training and validation loss against epoch for the five final networks of repeat 0, fold 0 (from the saved
    histories), with the epoch whose weights were kept (lowest validation loss) marked."""
    plt = style()
    h = pd.read_csv(T / "s3_history.csv")
    h = h[(h["arm"] == "T4") & (h["split"] == 0) & (h["fold"] == 0)]
    fig, axs = plt.subplots(1, 5, figsize=(7.0, 1.9), sharey=True)
    for k, ax in enumerate(axs):
        g = h[h["k"] == k].sort_values("epoch")
        ax.plot(g["epoch"], g["train_loss"], color="#4a5fc1", lw=1.1, label="training")
        ax.plot(g["epoch"], g["val_loss"], color="#b04040", lw=1.1, label="validation")
        be = int(g["best_epoch"].iloc[0])
        ax.axvline(be, color="0.4", lw=0.7, ls="--")
        ax.set_title(f"seed k = {k} (kept: epoch {be})", fontsize=7.5, loc="left")
        ax.set_xlabel("epoch", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("class-weighted cross-entropy", fontsize=7.5)
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Deep_raw, repeat 0, fold 0 (candidate {h['cand'].iloc[0]}): loss per epoch; dashed line = weights kept",
                 fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=250)
    plt.close(fig)


def architecture_figure(path=F / "fig_s3_architecture.pdf"):
    """Block drawing of Deep_raw with matplotlib patches; all text 7 pt or larger."""
    plt = style()
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef1fb", ec="#4a5fc1", fs=7.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="0.25"))

    ys = [31, 22.5, 7]
    labels = ["task 1: Relaxed1", "task 2: Relaxed2", "task 11: Entrainment2"]
    for y, lab in zip(ys, labels):
        box(0.5, y, 18.5, 5.5, f"{lab}\n12 channels \u00d7 976 samples", fc="#f5f5f5", ec="0.45", fs=7)
    ax.text(9.75, 17.2, "...", ha="center", va="center", fontsize=10)
    box(25, 6, 20, 31, "shared encoder\n(one of A, B, C,\nchosen inside each\ntraining set)\n\nA: residual network\nB: multi-scale network\nC: log Welch spectrum\n+ convolutions\n\n$\\rightarrow$ 128 numbers per task")
    for y in ys:
        arrow(19.6, y + 2.75, 25, y + 2.75)
    box(51, 17, 13, 9, "+ learned task\nembedding\n(128 per task)")
    arrow(45.5, 21.5, 51, 21.5)
    box(69, 17, 13, 9, "attention:\none weight per\ntask (softmax\nover 11 tasks)")
    arrow(64.5, 21.5, 69, 21.5)
    box(86.5, 17, 12.5, 9, "weighted mean\ndropout 0.3\nlinear layer\n$\\rightarrow$ P(PD), P(DD)")
    arrow(82.5, 21.5, 86.5, 21.5)
    ax.text(51, 9.5, "Training only: crop of 768 samples, rotation of each wrist up to 15 degrees,\n"
                     "amplitude factor 0.9 to 1.1, each task dropped from the mean with probability 0.1.\n"
                     "Random initial weights; class-weighted cross-entropy; AdamW; early stopping.\n"
                     "Person score: mean P(DD) of five networks (seeds).", fontsize=7, va="center", ha="left")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=250)
    plt.close(fig)


def t4():
    P = confusion.predictions()
    assert P[P["model"] == NAME].groupby(FOLD).ngroups == 50 and (P["model"] == NAME).sum() == 3900, "T4 needs all 50 folds"
    fm = fold_metrics(P, [NAME, BASE])
    second_check(P, fm, [NAME, BASE])
    r = paired_test(fm, NAME, BASE, "auc")
    se = (r["hi"] - r["mean"]) / stats.t.ppf(0.975, 49)
    row = {"test": "T4", "new": NAME, "base": BASE, "metric": "auc", "auc_new": fm[fm["model"] == NAME]["auc"].mean(),
           "auc_base": fm[fm["model"] == BASE]["auc"].mean(), **r, "se": se, "alpha": ALPHA_T4, "margin": MARGIN_AUC}
    row["verdict"] = t4_verdict(r["lo"], r["hi"], r["p"])
    row["sentence"] = sentence(row)
    d = (fm[fm["model"] == NAME].set_index(FOLD)["auc"] - fm[fm["model"] == BASE].set_index(FOLD)["auc"]).values
    assert abs(d.mean() - r["mean"]) < 1e-12 and len(d) == 50                      # second computation of the difference
    pd.DataFrame([row]).to_csv(T / "s3_t4.csv", index=False)
    s = summary_rows(fm, [NAME, BASE])
    ba = paired_test(fm, NAME, BASE, "balanced_accuracy", MARGIN_BA)
    s = pd.concat([s, pd.DataFrame([{"model": f"{NAME} minus {BASE}, balanced accuracy", "ba_diff_mean": ba["mean"],
                                     "ba_diff_lo": ba["lo"], "ba_diff_hi": ba["hi"], "ba_diff_p": ba["p"]}])], ignore_index=True)
    s.to_csv(T / "s3_summary.csv", index=False)
    cm = confusion.summary(confusion.by_repeat(P, NAME))
    cm.to_csv(T / "s3_confusion.csv", index=False)
    pc = pd.concat([trust.auc_per_condition(P, m) for m in (NAME, BASE)], ignore_index=True)
    pc.to_csv(T / "s3_per_condition.csv", index=False)
    choice_counts().to_csv(T / "s3_choice_counts.csv", index=False)
    curves_figure(); architecture_figure()
    print(pd.DataFrame([row]).drop(columns="sentence").T.to_string())
    print(row["sentence"])


def arm(e):
    P = confusion.predictions()
    name = ARM_NAMES[e]
    for m in (name, NAME):
        assert P[P["model"] == m].groupby(FOLD).ngroups == 50, f"{m} is incomplete: an unfinished arm is not reported"
    models = [name, NAME] + (["LDA_w_plus_QC"] if e == "E1" else []) + (["LDA_E4_clean_labels", BASE] if e == "E4" else [])
    fm = fold_metrics(P, models)
    second_check(P, fm, [name, NAME])
    r = paired_test(fm, name, NAME, "auc")
    g = fm[fm["model"] == name]
    row = {"arm": e, "model": name, "role": "exploratory", "auc_mean": g["auc"].mean(), "auc_sd": g["auc"].std(),
           "auc_minus_Deep_raw": r["mean"], "auc_lo": r["lo"], "auc_hi": r["hi"], "auc_p": r["p"]}
    if "balanced_accuracy" in g and g["balanced_accuracy"].notna().all():
        b = paired_test(fm, name, NAME, "balanced_accuracy", MARGIN_BA)
        row.update(ba_mean=g["balanced_accuracy"].mean(), ba_sd=g["balanced_accuracy"].std(), ba_minus_Deep_raw=b["mean"],
                   ba_lo=b["lo"], ba_hi=b["hi"], precision_DD=g["precision_DD"].mean(), recall_DD=g["recall_DD"].mean(),
                   f1_DD=g["f1_DD"].mean(), sensitivity_PD=g["sensitivity_PD"].mean())
    if e == "E1":
        c = paired_test(fm, name, "LDA_w_plus_QC", "auc")
        row.update(auc_minus_LDA_w_plus_QC=c["mean"], vs_qc_lo=c["lo"], vs_qc_hi=c["hi"])
    if e == "E4":
        c = paired_test(fm, "LDA_E4_clean_labels", BASE, "auc")
        row.update(lda_e4_auc_mean=fm[fm["model"] == "LDA_E4_clean_labels"]["auc"].mean(), lda_e4_minus_LDA=c["mean"],
                   lda_e4_lo=c["lo"], lda_e4_hi=c["hi"])
    path = T / "s3_arms.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    out = pd.concat([old[old["arm"] != e] if len(old) else old, pd.DataFrame([row])], ignore_index=True).sort_values("arm")
    out.to_csv(path, index=False)
    print(pd.DataFrame([row]).T.to_string())


if __name__ == "__main__":
    if sys.argv[1:] == ["t4"]:
        t4()
    elif len(sys.argv) == 3 and sys.argv[1] == "arm" and sys.argv[2] in ARM_NAMES:
        arm(sys.argv[2])
    else:
        sys.exit(__doc__)
