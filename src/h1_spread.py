"""H1: is the DD group more spread out than the PD group?  Run once on all 390 people.
Writes out/h1_results.json and out/h1_per_condition.csv."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from config import OUT, SEED
from data import load
from models import DualPCA

B_PERM, B_BOOT = 10000, 2000
rng = np.random.default_rng(SEED)


def zscore(X):
    return (X - X.mean(0)) / X.std(0, ddof=1)


def theta_t(q, g):
    """log ratio of average variance (DD over PD) and its studentised version,
    from per-person squared residual norms q (already centred within group)."""
    a, b = q[g == 1], q[g == 0]
    th = np.log(a.mean()) - np.log(b.mean())
    se = np.sqrt(a.var(ddof=1) / (len(a) * a.mean() ** 2) + b.var(ddof=1) / (len(b) * b.mean() ** 2))
    return th, th / se


def h1_core(X, y, perm=True):
    """Math: PRML sections 4.1.4 and 4.1.6 (see docs/MATH_NOTES.md)"""
    Xc = X.copy()
    for k in (0, 1):
        Xc[y == k] -= Xc[y == k].mean(0)
    q = (Xc ** 2).mean(1)
    corr = {k: (y == k).sum() / ((y == k).sum() - 1) for k in (0, 1)}
    R = (q[y == 1].mean() * corr[1]) / (q[y == 0].mean() * corr[0])
    th, t = theta_t(q, y)
    out = {"R": float(R), "log_R": float(np.log(R)), "t": float(t)}
    if perm:
        tp = np.array([theta_t(q, rng.permutation(y))[1] for _ in range(B_PERM)])
        out["p_one_sided"] = float((1 + (tp >= t).sum()) / (1 + B_PERM))
    return out


def bootstrap_R(X, y):
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    Rs = []
    for _ in range(B_BOOT):
        a = X[rng.choice(i1, len(i1))]; b = X[rng.choice(i0, len(i0))]
        Rs.append(a.var(0, ddof=1).mean() / b.var(0, ddof=1).mean())
    return [float(np.percentile(Rs, 2.5)), float(np.percentile(Rs, 97.5))]


def logdet_test(X, y, M=10):
    Z = DualPCA(M).fit(X).transform(X)
    def ld(Zg):
        return np.linalg.slogdet(np.cov(Zg, rowvar=False))[1]
    Zc = Z.copy()
    for k in (0, 1):
        Zc[y == k] -= Zc[y == k].mean(0)
    obs = ld(Zc[y == 1]) - ld(Zc[y == 0])
    null = []
    for _ in range(B_PERM):
        yp = rng.permutation(y)
        null.append(ld(Zc[yp == 1]) - ld(Zc[yp == 0]))
    return {"logdet_diff_10dirs": float(obs), "p_one_sided": float((1 + (np.array(null) >= obs).sum()) / (1 + B_PERM)),
            "variance_ratio_per_direction": [float(v) for v in Zc[y == 1].var(0, ddof=1) / Zc[y == 0].var(0, ddof=1)]}


def decomposition(X, y, cond):
    """Split DD's average variance into within-condition and between-condition parts
    (law of total variance), and test the between part by shuffling condition labels within DD.
    Math: PRML sections 4.1.4 and 4.1.6 (see docs/MATH_NOTES.md)"""
    D = X[y == 1]; c = cond[y == 1]
    def parts(D, c):
        mu = D.mean(0); w = b = 0.0
        for k in np.unique(c):
            Dk = D[c == k]; f = len(Dk) / len(D)
            w += f * Dk.var(0).mean(); b += f * ((Dk.mean(0) - mu) ** 2).mean()
        return w, b
    w, b = parts(D, c)
    null = np.array([parts(D, rng.permutation(c))[1] for _ in range(2000)])
    pd_var = X[y == 0].var(0).mean()
    return {"total_DD_over_PD": float((w + b) / pd_var), "within_over_PD": float(w / pd_var),
            "between_over_PD": float(b / pd_var), "between_share": float(b / (w + b)),
            "between_null_mean_share": float(null.mean() / (w + b)),
            "p_between": float((1 + (null >= b).sum()) / (1 + len(null)))}


def main():
    X, y, meta = load("pd_vs_dd")
    Z = zscore(X)
    res = {"n_PD": int((y == 0).sum()), "n_DD": int((y == 1).sum())}
    res["main"] = h1_core(Z, y); res["main"]["ci95_R"] = bootstrap_R(Z, y)
    res["logdet"] = logdet_test(Z, y)
    cond = meta["condition"].values
    res["followup"] = decomposition(Z, y, cond)
    # per-condition spread relative to PD (descriptive)
    pdv = Z[y == 0].var(0, ddof=1).mean()
    rows = [{"condition": k, "n": int((cond == k).sum()), "R_vs_PD": float(Z[cond == k].var(0, ddof=1).mean() / pdv)}
            for k in ["Essential Tremor", "Atypical Parkinsonism", "Multiple Sclerosis", "Other Movement Disorders"]]
    pd.DataFrame(rows).to_csv(OUT / "h1_per_condition.csv", index=False)
    # check 1: sex-matched (drop PD men at random until PD has DD's share of men), 200 draws
    male = (meta["gender"] == "male").values
    share = male[y == 1].mean(); pd_m, pd_f = np.where((y == 0) & male)[0], np.where((y == 0) & ~male)[0]
    n_keep = int(round(share / (1 - share) * len(pd_f)))
    Rs, ps = [], []
    for _ in range(200):
        idx = np.r_[np.where(y == 1)[0], pd_f, rng.choice(pd_m, min(n_keep, len(pd_m)), replace=False)]
        r = h1_core(zscore(X[idx]), y[idx], perm=False); Rs.append(r["R"])
    res["check_sex_matched"] = {"DD_male_share": float(share), "PD_men_kept": int(min(n_keep, len(pd_m))),
                                "R_median": float(np.median(Rs)), "R_range": [float(min(Rs)), float(max(Rs))]}
    idx = np.r_[np.where(y == 1)[0], pd_f, rng.choice(pd_m, min(n_keep, len(pd_m)), replace=False)]
    res["check_sex_matched"]["one_draw_test"] = h1_core(zscore(X[idx]), y[idx])
    # check 2: features adjusted for age and disease duration
    A = meta[["age", "duration"]].copy(); A["duration"] = A["duration"].fillna(A["duration"].median())
    A = np.c_[np.ones(len(A)), A.values]
    beta, *_ = np.linalg.lstsq(A, Z, rcond=None)
    res["check_age_duration_adjusted"] = h1_core(zscore(Z - A @ beta), y)
    res["duration_missing_or_implausible"] = int(meta["duration"].isna().sum())
    # check 3: leave one person out
    loo = []
    for i in range(len(y)):
        k = np.ones(len(y), bool); k[i] = False
        loo.append(h1_core(Z[k], y[k], perm=False)["R"])
    res["check_leave_one_out_R_range"] = [float(min(loo)), float(max(loo))]
    # Holm over H1 and its follow-up
    p = sorted([("H1", res["main"]["p_one_sided"]), ("H1_followup", res["followup"]["p_between"])], key=lambda x: x[1])
    res["holm"] = {p[0][0]: min(1.0, 2 * p[0][1]), p[1][0]: min(1.0, max(2 * p[0][1], p[1][1]))}
    json.dump(res, open(OUT / "h1_results.json", "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
