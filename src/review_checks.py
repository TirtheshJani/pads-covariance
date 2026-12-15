"""Checks added after an external review of the report. No model is trained here:
everything is computed from the saved predictions, the saved fold metrics and the feature table.
  1. Sex: balanced accuracy within men, within women, and on sex-matched test sets.
  2. Learning curves: LDA minus the authors' SVM at each training share, with corrected intervals.
  3. The three hypotheses under the test rules of an earlier version of the study design.
Run: python src/review_checks.py
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score as bacc
from config import OUT, SEED
from data import load

T = OUT / "tables"; res = {}

def corr_t(d, n_train=312, n_test=78):
    k = len(d); m = d.mean(); se = np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    h = stats.t.ppf(0.975, k - 1) * se
    return m, m - h, m + h, se

# ---------- 1. sex ----------
X, y, meta = load("pd_vs_dd")
male = (meta["gender"].astype(str).str.lower().str[0] == "m").values
pr = pd.concat([pd.read_csv(OUT / "predictions_pd_vs_dd.csv"), pd.read_csv(OUT / "predictions_ext.csv")])
pr["male"] = male[pr["row"].values]
models = ["LogReg_age_sex", "SVM_authors", "NN_all", "LogReg_all", "LDA", "QDA", "RDA_free", "PD_only", "LDA_w_plus_Q"]
rng = np.random.default_rng(SEED); rows = []
for mdl in models:
    d = pr[pr.model == mdl]
    allb, men, wom, mat = [], [], [], []
    for s, g in d.groupby("split"):                     # one split = every person tested once
        yy, pp, mm = g.y.values, g.pred.values, g.male.values
        allb.append(bacc(yy, pp)); men.append(bacc(yy[mm], pp[mm])); wom.append(bacc(yy[~mm], pp[~mm]))
        pdm = np.where((yy == 0) & mm)[0]; n_keep = int(((yy == 0) & ~mm).sum() * mm[yy == 1].mean() / (1 - mm[yy == 1].mean()))
        draws = []
        for _ in range(200):                             # drop PD men at random until PD matches DD's share of men
            drop = rng.choice(pdm, len(pdm) - n_keep, replace=False); keep = np.ones(len(yy), bool); keep[drop] = False
            draws.append(bacc(yy[keep], pp[keep]))
        mat.append(np.mean(draws))
    rows.append(dict(model=mdl, BA_all=np.mean(allb), BA_men=np.mean(men), BA_women=np.mean(wom),
                     BA_mean_of_sexes=(np.mean(men) + np.mean(wom)) / 2, BA_sex_matched=np.mean(mat), PD_men_kept=n_keep))
sex = pd.DataFrame(rows).set_index("model"); (sex.drop(columns="PD_men_kept") * 100).round(1).assign(PD_men_kept=sex.PD_men_kept).to_csv(T / "review_sex_rescoring.csv")
res["sex"] = {k: {c: round(float(v) * 100, 1) for c, v in r.items() if c != "PD_men_kept"} for k, r in sex.iterrows()}
res["sex_counts"] = dict(PD_men=int(((y == 0) & male).sum()), PD_women=int(((y == 0) & ~male).sum()),
                         DD_men=int(((y == 1) & male).sum()), DD_women=int(((y == 1) & ~male).sum()), PD_men_kept=int(sex.PD_men_kept.iloc[0]))

# ---------- 2. learning-curve intervals ----------
lc = pd.read_csv(OUT / "learning_curve.csv"); fm = pd.read_csv(OUT / "fold_metrics_pd_vs_dd.csv")
full = fm[fm.model.isin(["LDA", "SVM_authors"])][["split", "fold", "model", "balanced_accuracy", "auc"]].assign(fraction=1.0)
lc = pd.concat([lc, full]); rows = []
for fr, g in lc.groupby("fraction"):
    for met in ["balanced_accuracy", "auc"]:
        w = g.pivot_table(index=["split", "fold"], columns="model", values=met)
        m, lo, hi, _ = corr_t((w["LDA"] - w["SVM_authors"]).values, n_train=312 * fr)
        rows.append(dict(fraction=fr, metric=met, LDA=w["LDA"].mean(), SVM_authors=w["SVM_authors"].mean(), diff=m, lo=lo, hi=hi))
lcd = pd.DataFrame(rows); lcd.round(4).to_csv(T / "review_learning_curve_intervals.csv", index=False)
res["learning_curve"] = lcd.round(4).to_dict("records")

# ---------- 3. the first-draft (26 Nov) rules ----------
ch = pd.read_csv(OUT / "choices_pd_vs_dd.csv"); M_mode = int(ch.M_lda.mode()[0])
Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
U, S, _ = np.linalg.svd(Z, full_matrices=False)
def box_m(A, lab):
    n = len(A); out = (n - 2) * np.linalg.slogdet(np.cov(np.vstack([A[lab == 0] - A[lab == 0].mean(0), A[lab == 1] - A[lab == 1].mean(0)]).T) * (n - 1) / (n - 2))[1]
    for k in (0, 1):
        out -= ((lab == k).sum() - 1) * np.linalg.slogdet(np.cov(A[lab == k].T))[1]
    return out
bm = {}
for M in (10, 20, 30, 40, 50):
    A = U[:, :M] * np.sqrt(len(Z) - 1)                    # first M components, each scaled to unit variance
    obs = box_m(A, y)
    C = A.copy(); C[y == 0] -= C[y == 0].mean(0); C[y == 1] -= C[y == 1].mean(0)   # centre each class, then shuffle labels
    r = np.random.default_rng(SEED); null = np.array([box_m(C, r.permutation(y)) for _ in range(10000 if M == M_mode else 2000)])
    bm[M] = dict(box_M=round(float(obs), 1), p=float((1 + (null >= obs).sum()) / (1 + len(null))), perms=len(null))
res["boxM"] = dict(M_most_often_chosen=M_mode, folds_choosing_it=int((ch.M_lda == M_mode).sum()), by_M=bm)

fe = pd.read_csv(OUT / "fold_metrics_ext.csv")
w = fe.pivot_table(index=["split", "fold"], columns="model", values="balanced_accuracy")
wa = fe.pivot_table(index=["split", "fold"], columns="model", values="auc")
def one_sided(d, null):                                   # H0: mean <= null, corrected resampled t
    m, lo, hi, se = corr_t(d); t = (m - null) / se if se > 0 else float("nan")
    return dict(mean=float(m), lo=float(lo), hi=float(hi), t=float(t), p=float(1 - stats.t.cdf(t, len(d) - 1)) if se > 0 else 1.0)
res["H2_rule_based"] = one_sided((w["RDA"] - w["LDA"]).values, 0.0)
res["H2_free"] = one_sided((w["RDA_free"] - w["LDA"]).values, 0.0)
res["H3_noninferiority_0.05"] = one_sided((wa["PD_only"] - wa["LogReg_M"]).values, -0.05)
p = np.array([bm[M_mode]["p"], res["H2_free"]["p"], res["H3_noninferiority_0.05"]["p"]]); o = np.argsort(p)
adj = np.empty(3); run = 0
for rank, i in enumerate(o):
    run = max(run, min(1, (3 - rank) * p[i])); adj[i] = run
res["holm_H1_H2_H3"] = [float(a) for a in adj]
json.dump(res, open(T / "review_checks.json", "w"), indent=1)
print(json.dumps(res, indent=1))
