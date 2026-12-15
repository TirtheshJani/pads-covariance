"""Paths and fixed settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "preprocessed"          # PhysioNet PADS 1.0.0 preprocessed/ folder
OUT = ROOT / "out"                              # every result, model and figure is written here
SEED = 42                                       # same seed as the dataset authors
N_SPLITS = 10                                   # repeated outer splits (split 0 = authors' folds)
N_FOLDS = 5
# Math: PRML section 1.4 (see docs/MATH_NOTES.md): 4,092 features and 312 training people need reduction
M_GRID = [2, 3, 5, 8, 10, 15, 20, 30, 40, 50]   # number of PCA directions
GAMMA_GRID = [0.01, 0.05, 0.1, 0.3, 0.6]        # shrinkage towards s*I
LAMBDA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]       # 1 = LDA, 0 = QDA
MARGIN_BA = 0.03                                # smallest difference worth caring about
MARGIN_AUC = 0.04
