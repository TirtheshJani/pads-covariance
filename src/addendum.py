# src/addendum.py
"""Secondary summaries of the preregistered tests, as fixed in PREREGISTRATION_ADDENDUM.md,
after the follow-up results were known. They describe the same results from other angles and change no verdict.
Course version: T1 and T2 only. T3 used a pretrained network and is not part of this submission;
it still counts in the Holm correction over three tests (analysis_v2.HOLM_FAMILY).
Reads saved predictions and tables only; fits no model.
Usage: python src/addendum.py"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from config import OUT, MARGIN_AUC, MARGIN_BA
from analysis_v2 import (FOLD, TESTS, HOLM_FAMILY, load_predictions, fold_metrics, paired_test, holm, verdict,
                         _resample_counts, _weighted_metric)

T = OUT / "tables"
DF = 49                                    # 50 test folds minus 1
ALPHA_HOLM = 0.05 / 3                      # level of the first Holm step over three tests
LEVEL_HOLM = 1 - ALPHA_HOLM                # 98.33%
MARGINS_ALT = [0.03, 0.05]                 # AUC margins on either side of the preregistered 0.04
GAINS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]


def se_of(mean, hi, df=DF):
    """Standard error behind a corrected 95% interval with upper end hi."""
    return float((hi - mean) / stats.t.ppf(0.975, df))


def t_interval(mean, se, level, df=DF):
    h = stats.t.ppf(0.5 + level / 2, df) * se
    return float(mean - h), float(mean + h)


def tail_probabilities(mean, se, margin, df=DF):
    """P(delta > 0) and P(delta > margin), with delta distributed as mean + se * t(df), the convention of
    PREREGISTRATION.md section 2. Both restate the mean and its standard error; neither is new evidence."""
    return float(stats.t.sf(-mean / se, df)), float(stats.t.sf((margin - mean) / se, df))


def bootstrap_draws(P, new, base, col, B=2000, seed=42):
    """The B resampled differences behind analysis_v2.person_bootstrap, with the same resampling and seed.
    Returns the difference on the people as they are, and the array of B resampled differences."""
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
    return float(d[0]), d[1:]


def percentile_interval(draws, level):
    a = 100 * (1 - level) / 2
    return float(np.percentile(draws, a)), float(np.percentile(draws, 100 - a))


def verdict_chances(se, gain, margin=MARGIN_AUC, df=DF, alpha_step=ALPHA_HOLM):
    """Chance of each verdict when the true difference is `gain`. The estimate is taken as gain + se * t(df), with se
    fixed at its observed value. "Supported" is judged at the strictest Holm step, so its chance is a lower bound."""
    c_sup = stats.t.ppf(1 - alpha_step / 2, df) * se                  # estimate needed for "supported"
    c_ag = min(margin - stats.t.ppf(0.975, df) * se, c_sup)           # estimate below which the verdict is "against"
    p_sup = float(stats.t.sf((c_sup - gain) / se, df))
    p_ag = float(stats.t.cdf((c_ag - gain) / se, df))
    return {"supported": p_sup, "against": p_ag, "inconclusive": max(0.0, 1 - p_sup - p_ag)}


def summary_table(fm, P, tests=TESTS):
    """One row per test and metric: the corrected interval at 95% and at the Holm level, the person-bootstrap interval
    at both levels, the tail probabilities, and for AUC the verdict under the preregistered and the neighbouring margins."""
    res = {t: paired_test(fm, n, b, "auc") for t, (n, b) in tests.items()}
    adj = holm({t: res[t]["p"] if t in res else np.nan for t in dict.fromkeys(list(HOLM_FAMILY) + list(tests))})
    rows = []
    for t, (n, b) in tests.items():
        for col, margin in (("auc", MARGIN_AUC), ("balanced_accuracy", MARGIN_BA)):
            r = res[t] if col == "auc" else paired_test(fm, n, b, col, margin)
            se = se_of(r["mean"], r["hi"])
            lo_h, hi_h = t_interval(r["mean"], se, LEVEL_HOLM)
            _, draws = bootstrap_draws(P, n, b, col)
            b95, bh = percentile_interval(draws, 0.95), percentile_interval(draws, LEVEL_HOLM)
            p0, pm = tail_probabilities(r["mean"], se, margin)
            row = {"test": t, "new": n, "base": b, "metric": col, "role": "primary" if col == "auc" else "secondary",
                   "mean": r["mean"], "se": se, "lo95": r["lo"], "hi95": r["hi"], "lo_holm": lo_h, "hi_holm": hi_h,
                   "boot_lo95": b95[0], "boot_hi95": b95[1], "boot_lo_holm": bh[0], "boot_hi_holm": bh[1],
                   "p": r["p"], "p_gt_zero": p0, "p_gt_margin": pm, "p_inside_margin": r["p_inside_margin"],
                   "margin": margin}
            if col == "auc":
                row.update({"p_holm": adj[t], "verdict": verdict(r["lo"], r["hi"], adj[t]),
                            **{f"verdict_margin_{m}": verdict(r["lo"], r["hi"], adj[t], m) for m in MARGINS_ALT}})
            rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(tab):
    rows = []
    for r in tab[tab["metric"] == "auc"].itertuples():
        rows += [{"test": r.test, "se": r.se, "true_gain": g, **verdict_chances(r.se, g)} for g in GAINS]
    return pd.DataFrame(rows)


def check_against_saved(tab, tables=T):
    """Stop if the numbers that were already published are not reproduced."""
    old = pd.read_csv(tables / "v2_tests.csv"); boot = pd.read_csv(tables / "v2_person_bootstrap.csv")
    for r in tab.itertuples():
        o = old[(old["test"] == r.test) & (old["metric"] == r.metric)].iloc[0]
        b = boot[(boot["new"] == r.new) & (boot["base"] == r.base) & (boot["metric"] == r.metric)].iloc[0]
        assert np.allclose([r.mean, r.lo95, r.hi95, r.p], [o["mean"], o["lo"], o["hi"], o["p"]], atol=1e-10), \
            f"{r.test} {r.metric}: corrected interval differs from v2_tests.csv"
        assert np.allclose([r.boot_lo95, r.boot_hi95], [b["boot_lo"], b["boot_hi"]], atol=1e-10), \
            f"{r.test} {r.metric}: person bootstrap differs from v2_person_bootstrap.csv"


def _signed(x):
    return f"${x:+.3f}$"


def _prob(p):
    return "$<0.001$" if p < 0.001 else ("$>0.999$" if p > 0.999 else f"{p:.3f}")


def latex_rows(tab):
    """Body rows of the report's table of secondary summaries (AUC), so that no number is typed by hand.
    In the last column S, A and I stand for supported, against and inconclusive at margins 0.03, 0.04 and 0.05."""
    short = lambda v: "S" if v.startswith("supported") else ("A" if v == "against" else "I")
    rows = []
    for r in tab[tab["metric"] == "auc"].to_dict("records"):
        pair = lambda a, b: f"{_signed(r[a])} to {_signed(r[b])}"
        verdicts = " / ".join(short(r[k]) for k in ("verdict_margin_0.03", "verdict", "verdict_margin_0.05"))
        rows.append(" & ".join([r["test"], pair("lo95", "hi95"), pair("lo_holm", "hi_holm"), pair("boot_lo95", "boot_hi95"),
                                pair("boot_lo_holm", "boot_hi_holm"), _prob(r["p_gt_zero"]), _prob(r["p_gt_margin"]),
                                verdicts]) + "\\tabularnewline")
    return "\n".join(rows) + "\n"


def _value(frame, key):
    return frame.loc[frame["quantity"] == key, "value"].iloc[0]


def verdict_figure(tab, tables=T, figures=OUT / "figures"):
    """Every planned and preregistered comparison against zero and against its margin, in three panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    h1 = pd.read_csv(tables / "h1_results.csv"); hyp = pd.read_csv(tables / "hypotheses_H2_H3.csv")
    boot = pd.read_csv(tables / "v2_person_bootstrap.csv")
    r_lo, r_hi = json.loads(_value(h1, "main.ci95_R")); r_mean = float(_value(h1, "main.R"))
    h2 = boot[(boot["new"] == "RDA_free") & (boot["metric"] == "balanced_accuracy")].iloc[0]
    h3_lo, h3_hi = json.loads(_value(hyp, "H3_PDonly_minus_LogReg_AUC.ci95"))
    h3_mean = float(_value(hyp, "H3_PDonly_minus_LogReg_AUC.mean"))
    red, blue, grey = "#b04040", "#4a5fc1", "0.35"
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1, 2.2]})

    a1.axvspan(0.91, 1.10, color="0.9", lw=0); a1.axvline(1, color=grey, lw=0.6)
    a1.plot([r_lo, r_hi], [0, 0], color=red, lw=2.2); a1.scatter([r_mean], [0], color=red, s=16, zorder=3)
    a1.set_yticks([0]); a1.set_yticklabels(["H1"]); a1.set_ylim(-1, 1)
    a1.set_xlabel("spread of DD / spread of PD"); a1.set_title("(a) ratio; band 0.91 to 1.10", loc="left", fontsize=8)

    a2.axvline(0, color=grey, lw=0.6)
    for m in (-100 * MARGIN_BA, 100 * MARGIN_BA):
        a2.axvline(m, color=grey, lw=0.6, ls="--")
    a2.plot([100 * h2["fold_lo"], 100 * h2["fold_hi"]], [0, 0], color=red, lw=2.2)
    a2.scatter([100 * h2["fold_mean"]], [0], color=red, s=16, zorder=3)
    a2.set_yticks([0]); a2.set_yticklabels(["H2"]); a2.set_ylim(-1, 1)
    a2.set_xlabel("balanced accuracy, points"); a2.set_title("(b) RDA, all free, minus LDA", loc="left", fontsize=8)

    a3.axvline(0, color=grey, lw=0.6)
    for m in (-MARGIN_AUC, MARGIN_AUC):
        a3.axvline(m, color=grey, lw=0.6, ls="--")
    auc = tab[tab["metric"] == "auc"].set_index("test")
    names = ["T2", "T1", "H3"]
    for i, t in enumerate(names):
        if t == "H3":
            a3.plot([h3_lo, h3_hi], [i, i], color=red, lw=2.2); a3.scatter([h3_mean], [i], color=red, s=16, zorder=3)
            continue
        r = auc.loc[t]
        a3.plot([r["lo_holm"], r["hi_holm"]], [i, i], color=red, lw=0.7)
        a3.plot([r["lo95"], r["hi95"]], [i, i], color=red, lw=2.2); a3.scatter([r["mean"]], [i], color=red, s=16, zorder=3)
        a3.plot([r["boot_lo95"], r["boot_hi95"]], [i - 0.28, i - 0.28], color=blue, lw=1.4)
    a3.set_yticks(range(len(names))); a3.set_yticklabels(names); a3.set_ylim(-0.8, len(names) - 0.4)
    a3.set_xlabel("AUC difference"); a3.set_title("(c) new model minus comparator", loc="left", fontsize=8)
    for ax in (a1, a2, a3):
        ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figures / f"fig_verdicts.{ext}", dpi=250)
    plt.close(fig)


def main():
    P = load_predictions()
    P = P[P["model"].isin({m for pair in TESTS.values() for m in pair})]
    tab = summary_table(fold_metrics(P), P)
    check_against_saved(tab)
    tab.to_csv(T / "v2_addendum_tests.csv", index=False)
    sensitivity_table(tab).to_csv(T / "v2_addendum_sensitivity.csv", index=False)
    (T / "v2_addendum_rows.tex").write_text(latex_rows(tab))
    verdict_figure(tab)
    print(tab.round(4).to_string(index=False))
    print("wrote out/tables/v2_addendum_tests.csv, v2_addendum_sensitivity.csv, v2_addendum_rows.tex and out/figures/fig_verdicts.*")


if __name__ == "__main__":
    main()
