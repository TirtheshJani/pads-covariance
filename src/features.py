"""Build the feature table: one row per person, 4,092 hand-crafted features.

The four feature functions are copied from the PADS authors' code
(imigitlab.uni-muenster.de/published/pads-project, project/ml/feature_extraction.py),
so the features are exactly theirs: 19 Welch log band powers (1-19 Hz) plus the
standard deviation, sum of absolute values and maximum absolute value on each of
four equal segments, i.e. 31 features for each of 132 channels.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.signal import welch
from config import DATA, OUT

TASKS = ["Relaxed1", "Relaxed2", "RelaxedTask1", "RelaxedTask2", "StretchHold", "HoldWeight",
         "DrinkGlas", "CrossArms", "TouchNose", "Entrainment1", "Entrainment2"]
CHANNELS = [f"{t}_{s}_{w}_{a}" for t in TASKS for w in ["LeftWrist", "RightWrist"]
            for s in ["Acceleration", "Rotation"] for a in ["X", "Y", "Z"]]


def bandpower(x, srate=100, steps=100, cut=(1, 20)):
    _, pxx = welch(x, fs=srate, nperseg=steps, scaling="density")
    return np.log10(pxx[cut[0]:cut[1]])


def _segments(x):
    n = int(len(x) / 4)
    return [x[k * n:(k + 1) * n] for k in range(4)]


def std_windowed(x):
    return [np.std(s) for s in _segments(x)]


def abs_energy_windowed(x):
    return [np.sum(np.abs(s)) for s in _segments(x)]


def abs_max_windowed(x):
    return [np.max(np.abs(s)) for s in _segments(x)]


def person_features(data):
    """data: (132, 976) array for one person -> 4,092 features in the authors' order."""
    parts = [np.apply_along_axis(f, 1, data) for f in
             (bandpower, std_windowed, abs_energy_windowed, abs_max_windowed)]
    return np.concatenate(parts, axis=1).flatten()


def feature_names():
    per = [f"bp_{h}Hz" for h in range(1, 20)] + [f"{s}_seg{k}" for s in ("std", "absenergy", "absmax") for k in range(1, 5)]
    return [f"{c}__{p}" for c in CHANNELS for p in per]


def build():
    meta = pd.read_csv(DATA / "file_list.csv", dtype={"id": str})
    X = np.stack([person_features(np.fromfile(DATA / "movement" / f"{int(i):03d}_ml.bin",
                                              dtype=np.float32).reshape((-1, 976))) for i in meta["id"]])
    assert X.shape == (469, 4092), X.shape
    assert meta["condition"].value_counts().to_dict()["Parkinson's"] == 276
    assert np.isfinite(X).all()
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "features.npy", X)
    meta.to_csv(OUT / "meta.csv", index=False)
    return X, meta


if __name__ == "__main__":
    X, meta = build()
    print("feature table", X.shape)
    print(meta["condition"].value_counts().to_string())
