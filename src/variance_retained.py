"""How much of the variance of the 4,092 standardised features the first M principal directions keep
(PREREGISTRATION.md section 6). Reads the eigenvalues saved in each planned-study fold bundle; fits nothing.
Writes out/tables/v2_variance_retained.csv and out/figures/fig_v2_variance_retained.png|pdf.
Usage: python variance_retained.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import OUT, M_GRID
import v2io


def retained(eigvals, M):
    return float(eigvals[:M].sum() / eigvals.sum())


def table():
    rows = []
    for b in v2io.bundles():
        e = b["pca"].eigvals_
        n, p = len(b["train_rows"]), b["scaler"].n_features_in_
        ratio = e.sum() / (n * p)            # standardised columns: total variance is n x p (less for constant columns)
        total = e.sum()
        if not 0.99 <= ratio <= 1.0001:      # eigenvalues were truncated: take the total from the data instead
            print(f"split {b['split']} fold {b['fold']}: eigenvalue sum / (n p) = {ratio:.5f}, total recomputed from features.npy")
            X = np.load(OUT / "features.npy")[pd.read_csv(OUT / "meta.csv")["label"].isin([1, 2]).values]
            Xs = b["scaler"].transform(X[b["train_rows"]]); total = ((Xs - Xs.mean(0)) ** 2).sum()
        for M in M_GRID:
            rows.append({"block": "fold", "stat": "", "split": b["split"], "fold": b["fold"], "M": M,
                         "retained": retained(e, M) * e.sum() / total, "M_lda_chosen": int(b["choices"]["M_lda"]),
                         "eigsum_over_np": ratio})
    folds = pd.DataFrame(rows)
    summ = folds.groupby("M")["retained"].agg(["mean", "min", "max"]).stack().rename("retained").reset_index()
    summ = summ.rename(columns={"level_1": "stat"}).assign(block="summary")
    return pd.concat([folds, summ], ignore_index=True)[list(folds.columns)]


def figure(tab):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    s = tab[tab["block"] == "summary"].pivot(index="M", columns="stat", values="retained") * 100
    chosen = tab[tab["block"] == "fold"].drop_duplicates(["split", "fold"])["M_lda_chosen"].median()
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.fill_between(s.index, s["min"], s["max"], color="#4a5fc1", alpha=0.25, lw=0, label="minimum to maximum over 50 folds")
    ax.plot(s.index, s["mean"], color="#4a5fc1", marker="o", ms=3, lw=1.2, label="mean over 50 folds")
    ax.axvline(chosen, color="#b04040", lw=0.9, ls="--", label=f"median chosen M = {chosen:g}")
    ax.set_xlabel("number of principal directions M"); ax.set_ylabel("variance retained, %")
    ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(0.97, 0.05))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"fig_v2_variance_retained.{ext}", dpi=250)
    plt.close(fig)


def main():
    tab = table()
    tab.to_csv(OUT / "tables" / "v2_variance_retained.csv", index=False)
    figure(tab)
    print(tab[tab["block"] == "summary"].pivot(index="M", columns="stat", values="retained").round(4).to_string())
    print("eigenvalue sum / (n p): min %.5f max %.5f" % (tab["eigsum_over_np"].min(), tab["eigsum_over_np"].max()))


if __name__ == "__main__":
    main()
