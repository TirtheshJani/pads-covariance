"""Read the planned-study fold bundles and append model rows to out/predictions_v2.csv.
No split is drawn here: the folds are the `train_rows` saved in out/models/pd_vs_dd/."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import joblib
from config import OUT

COLS = ["split", "fold", "model", "row", "id", "condition", "y", "score", "pred"]
PRED = OUT / "predictions_v2.csv"


def bundles(shard=0, nshards=1):
    """The 50 base bundles sorted by split and fold (or every nshards-th of them, for parallel runs)."""
    paths = sorted((OUT / "models" / "pd_vs_dd").glob("split*_fold*.joblib"), key=lambda p: [int(k) for k in re.findall(r"\d+", p.stem)])
    return [joblib.load(p) for j, p in enumerate(paths) if j % nshards == shard]


def test_rows(b, n=390):
    return np.setdiff1d(np.arange(n), b["train_rows"])


def append_predictions(df):
    """Add rows to out/predictions_v2.csv; rows of the same model names already there are replaced."""
    df = df[COLS]
    if PRED.exists():
        old = pd.read_csv(PRED, dtype={"id": str})
        df = pd.concat([old[~old["model"].isin(df["model"].unique())], df])
    df.to_csv(PRED, index=False)
