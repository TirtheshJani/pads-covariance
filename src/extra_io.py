# src/extra_io.py
"""Where the exploratory checks added after the follow-up write (QC_only, Scratch_gyro_net). Kept apart from the
tagged v2 files: analysis_v2.load_predictions() does not read this file."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from config import OUT
import v2io

EXTRA = OUT / "predictions_v2_extra.csv"
MODELS_X = OUT / "models_extra"


def append_extra(df):
    """Add rows to out/predictions_v2_extra.csv; rows of the same model names already there are replaced."""
    df = df[v2io.COLS]
    if EXTRA.exists():
        old = pd.read_csv(EXTRA, dtype={"id": str})
        df = pd.concat([old[~old["model"].isin(df["model"].unique())], df])
    df.to_csv(EXTRA, index=False)
