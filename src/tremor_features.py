"""The tremor table of PREREGISTRATION.md section 4: seven families, 1,554 columns per person, no label used.
A recording is one task, one wrist and one sensor: an array x of shape (3, 976) at 100 Hz.
Writes out/features_tremor.npy (469 x 1,554, NaN = missing), out/features_tremor_names.csv and
out/tables/v2_tremor_flag_rates.csv.
Usage: python tremor_features.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import signal
from config import DATA, OUT
from features import TASKS

FS = 100
SENSORS = ["Acceleration", "Rotation"]
REC = (["flag", "prom", "peakpow", "fpeak", "tsi", "fsd", "harm"] + [f"rot_bp_{h}Hz" for h in range(1, 20)]
       + [f"mag_std_seg{k}" for k in range(1, 5)])                       # 30 values per recording; the first 7 are families 1 to 3
CONTRASTS = ["c_posture", "c_action", "c_mental", "c_weight", "c_late", "c_fshift"]
NAN = float("nan")


def _psd(x, nperseg=256, noverlap=128):
    """S(f): Welch spectrum of each axis, summed over the three axes (unchanged when the watch is rotated)."""
    f, p = signal.welch(x, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, detrend="constant", scaling="density")
    return f, p.sum(0)


def _band(f):
    return (f >= 3) & (f <= 12)


def _tb(x, nperseg=256, noverlap=128):
    f, S = _psd(x, nperseg, noverlap)
    return np.log10(S[_band(f)].sum())


def principal(x):
    """u(t): first principal component of x after removing the mean of each axis.
    Its sign is fixed from u itself (largest excursion positive), so a rotated watch gives the same u."""
    xc = x - x.mean(1, keepdims=True)
    u = np.linalg.eigh(xc @ xc.T)[1][:, -1] @ xc
    return -u if u[np.argmax(np.abs(u))] < 0 else u


def _stability(u, fpeak):
    """tsi and fsd from the cycle-by-cycle frequency of u around the tremor peak."""
    sos = signal.butter(2, [max(1.0, fpeak - 2), fpeak + 2], "bandpass", fs=FS, output="sos")
    v = signal.sosfiltfilt(sos, u)
    i = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    t = (i + v[i] / (v[i] - v[i + 1])) / FS                               # upward zero crossings, linear interpolation
    t = t[(t >= 0.5) & (t <= (len(u) - 1) / FS - 0.5)]
    fi = 1 / np.diff(t)
    if len(fi) < 10:
        return NAN, NAN
    q1, q3 = np.percentile(np.diff(fi), [25, 75])
    return q3 - q1, fi.std(ddof=1)


def _recording(x):
    f, S = _psd(x); B = _band(f)
    k = np.where(B)[0][np.argmax(S[B])]; fmax = f[k]
    med = np.median(S[(f >= 2) & (f <= 20)])
    near = lambda c: S[np.abs(f - c) <= 1].sum()
    flag = bool(S[k] > S[k - 1] and S[k] > S[k + 1] and S[k] >= 3 * med)
    out = {"flag": float(flag), "prom": np.log10(S[k] / med), "peakpow": np.log10(near(fmax)),
           "fpeak": fmax if flag else NAN, "tsi": NAN, "fsd": NAN, "harm": NAN}
    u = principal(x)
    if flag:
        out["tsi"], out["fsd"] = _stability(u, fmax)
        out["harm"] = np.log10(near(2 * fmax) / near(fmax))
    bp = np.log10(signal.welch(x, fs=FS, nperseg=100, scaling="density")[1].sum(0)[1:20])     # the authors' Welch settings
    out.update({f"rot_bp_{h}Hz": bp[h - 1] for h in range(1, 20)})
    mag = np.linalg.norm(x, axis=0); n = len(mag) // 4
    out.update({f"mag_std_seg{j + 1}": np.std(mag[j * n:(j + 1) * n]) for j in range(4)})
    return out, np.log10(S[B].sum()), u


def recording_features(x):
    """The 30 values of families 1, 2, 3 and 7 for one recording x of shape (3, 976)."""
    return _recording(np.asarray(x, dtype=float))[0]


def _coh(a, b):
    f, c = signal.coherence(a, b, fs=FS, nperseg=256, noverlap=128)
    return c[_band(f)].mean()


def person_features(data):
    """data: (132, 976) array of one person in the authors' channel order -> 1,554 values in feature_names() order."""
    x = np.asarray(data, dtype=float).reshape(11, 2, 2, 3, -1)            # task, wrist, sensor, axis, time
    rec = np.empty((11, 2, 2, 30)); tb = np.empty((11, 2, 2)); u = np.empty((11, 2, 2, x.shape[-1]))
    for t in range(11):
        for w in range(2):
            for s in range(2):
                d, tb[t, w, s], u[t, w, s] = _recording(x[t, w, s])
                rec[t, w, s] = [d[k] for k in REC]
    T = {name: i for i, name in enumerate(TASKS)}
    rest = tb[[T["Relaxed1"], T["Relaxed2"]]].mean(0)
    sh, hw = T["StretchHold"], T["HoldWeight"]
    con = np.empty((2, 2, 6))                                             # wrist, sensor, contrast
    con[..., 0] = tb[sh] - rest
    con[..., 1] = tb[[T["DrinkGlas"], T["TouchNose"]]].mean(0) - rest
    con[..., 2] = tb[[T["RelaxedTask1"], T["RelaxedTask2"]]].mean(0) - rest
    con[..., 3] = tb[hw] - tb[sh]
    con[..., 4] = [[_tb(x[sh, w, s][:, 488:], 128, 64) - _tb(x[sh, w, s][:, :488], 128, 64) for s in range(2)] for w in range(2)]
    con[..., 5] = rec[hw, :, :, 3] - rec[sh, :, :, 3]                     # fpeak is NaN unless the flag is 1
    coh_lr = np.array([[_coh(u[t, 0, s], u[t, 1, s]) for s in range(2)] for t in range(11)])
    coh_ag = np.array([[_coh(u[t, w, 0], u[t, w, 1]) for w in range(2)] for t in range(11)])
    more = 0 if tb[:, 0, 1].sum() >= tb[:, 1, 1].sum() else 1             # larger gyroscope tremor-band power; a tie goes to the left
    side = [more, 1 - more]
    rec, con, coh_ag = rec[:, side], con[side], coh_ag[:, side]
    return np.concatenate([rec.transpose(1, 0, 2, 3).ravel(), con.ravel(), coh_lr.ravel(), coh_ag.T.ravel(),
                           np.abs(rec[:, 0, :, :7] - rec[:, 1, :, :7]).ravel(), np.abs(con[0] - con[1]).ravel()])


def feature_names():
    sides = ["more", "less"]
    return ([f"{sd}_{t}_{s}_{k}" for sd in sides for t in TASKS for s in SENSORS for k in REC]
            + [f"{sd}_{s}_{c}" for sd in sides for s in SENSORS for c in CONTRASTS]
            + [f"coh_lr_{t}_{s}" for t in TASKS for s in SENSORS]
            + [f"{sd}_{t}_coh_ag" for sd in sides for t in TASKS]
            + [f"absdiff_{t}_{s}_{k}" for t in TASKS for s in SENSORS for k in REC[:7]]
            + [f"absdiff_{s}_{c}" for s in SENSORS for c in CONTRASTS])


def never_missing(name):
    return name.endswith(("_flag", "_prom", "_peakpow", "_c_posture", "_c_action", "_c_mental", "_c_weight", "_c_late", "_coh_ag")) \
        or "_rot_bp_" in name or "_mag_std_" in name or name.startswith("coh_lr_")


def flag_rates(F, meta):
    """Share of recordings with flag = 1 by task, sensor and class. Descriptive; the flag rule does not change after it."""
    names = feature_names(); cls = meta["label"].map({1: "PD", 2: "DD", 0: "healthy"}).values; rows = []
    for t in TASKS:
        for s in SENSORS:
            v = F[:, [names.index(f"{sd}_{t}_{s}_flag") for sd in ("more", "less")]]
            rows.append({"task": t, "sensor": s, **{c: v[cls == c].mean() for c in ("PD", "DD", "healthy")},
                         **{f"recordings_{c}": int(v[cls == c].size) for c in ("PD", "DD", "healthy")}})
    return pd.DataFrame(rows)


def build():
    meta = pd.read_csv(OUT / "meta.csv", dtype={"id": str})
    F = np.stack([person_features(np.fromfile(DATA / "movement" / f"{int(i):03d}_ml.bin", dtype=np.float32).reshape(-1, 976))
                  for i in meta["id"]])
    names = feature_names()
    assert F.shape == (469, 1554), F.shape
    assert not np.isinf(F).any()
    assert not np.isnan(F[:, [j for j, n in enumerate(names) if never_missing(n)]]).any()
    np.save(OUT / "features_tremor.npy", F)
    pd.DataFrame({"column": range(len(names)), "name": names, "share_missing": np.isnan(F).mean(0)}).to_csv(
        OUT / "features_tremor_names.csv", index=False)
    flag_rates(F, meta).to_csv(OUT / "tables" / "v2_tremor_flag_rates.csv", index=False)
    return F


if __name__ == "__main__":
    F = build()
    print("tremor table", F.shape, "share missing %.3f" % np.isnan(F).mean())
