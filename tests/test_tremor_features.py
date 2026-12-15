import numpy as np
import pytest
import tremor_features as TF

N, FS = 976, 100
t = np.arange(N) / FS


def noise(seed=0, sd=0.05, shape=(3, N)):
    return np.random.default_rng(seed).normal(0, sd, shape)


def sine(freq=5.0, amp=1.0):
    x = noise(); x[0] += amp * np.sin(2 * np.pi * freq * t)
    return x


def wandering():
    rng = np.random.default_rng(0)
    f = np.empty(N); f[0] = 5.0
    for i in range(1, N):                                 # random walk reflected at 4 and 6 Hz
        f[i] = f[i - 1] + rng.normal(0, 0.05)
        f[i] = 8 - f[i] if f[i] < 4 else (12 - f[i] if f[i] > 6 else f[i])
    x = noise(); x[0] += np.sin(2 * np.pi * np.cumsum(f) / FS)
    return x


def test_pure_sine_is_flagged_at_its_frequency():
    r = TF.recording_features(sine())
    assert r["flag"] == 1 and abs(r["fpeak"] - 5) <= 0.4 and r["tsi"] < 0.2
    assert len(r) == 30 and list(r) == TF.REC


def test_white_noise_has_no_tremor_values():
    r = TF.recording_features(noise())
    assert r["flag"] == 0
    assert all(np.isnan(r[k]) for k in ("fpeak", "tsi", "fsd", "harm"))
    assert all(np.isfinite(r[k]) for k in TF.REC if k not in ("fpeak", "tsi", "fsd", "harm"))


def test_wandering_frequency_is_less_stable():
    a, b = TF.recording_features(wandering()), TF.recording_features(sine())
    assert a["flag"] == 1 and a["tsi"] > b["tsi"] and a["fsd"] > b["fsd"]


def test_second_harmonic_raises_harm():
    x = sine(); x[0] += 0.5 * np.sin(2 * np.pi * 10 * t)
    assert TF.recording_features(x)["harm"] >= TF.recording_features(sine())["harm"] + 0.5


def test_rotating_the_watch_changes_nothing():
    Q = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    for x in (sine(), wandering()):
        a, b = TF.recording_features(x), TF.recording_features(Q @ x)
        for k in TF.REC:
            assert b[k] == pytest.approx(a[k], rel=1e-3 if k in ("tsi", "fsd") else 1e-6), k


def person(seed=0):
    return np.random.default_rng(seed).normal(0, 1.0, (132, N))


def test_names():
    names = TF.feature_names()
    assert len(names) == 1554 and len(set(names)) == 1554
    assert TF.person_features(person()).shape == (1554,)


def test_swapping_the_wrists_changes_no_side_ordered_value():
    d = person(); d[:60] += np.sin(2 * np.pi * 5 * t)        # some tremor so that flags, fpeak and tsi exist
    swapped = d.reshape(11, 2, 6, N)[:, ::-1].reshape(132, N)
    a, b = TF.person_features(d), TF.person_features(swapped)
    keep = [j for j, n in enumerate(TF.feature_names()) if n.startswith(("more_", "less_", "absdiff_", "coh_lr_"))]
    assert len(keep) == 1554
    assert np.allclose(a[keep], b[keep], rtol=1e-9, atol=1e-12, equal_nan=True)
    assert np.isfinite(a).sum() > 1400


def test_more_affected_side_follows_gyroscope_tremor_power():
    d = person(); g = d.reshape(11, 2, 2, 3, N); g[:, 1, 1] *= 3            # right wrist, gyroscope: stronger
    f = dict(zip(TF.feature_names(), TF.person_features(d)))
    assert f["more_Relaxed1_Rotation_peakpow"] > f["less_Relaxed1_Rotation_peakpow"] + 0.5


def test_coherence_between_wrists():
    names = TF.feature_names(); lr = [j for j, n in enumerate(names) if n.startswith("coh_lr_")]
    d = person()
    assert (TF.person_features(d)[lr] < 0.5).all()
    same = d.reshape(11, 2, 6, N).copy(); same[:, 1] = same[:, 0]
    assert (TF.person_features(same.reshape(132, N))[lr] > 0.95).all()


def test_task_contrasts_use_the_right_recordings():
    d = person(); g = d.reshape(11, 2, 2, 3, N)
    g[TF.TASKS.index("StretchHold")] *= 10                                  # ten times the amplitude: +2 in log10 power
    f = dict(zip(TF.feature_names(), TF.person_features(d)))
    assert f["more_Acceleration_c_posture"] == pytest.approx(2, abs=0.2)
    assert f["more_Acceleration_c_weight"] == pytest.approx(-2, abs=0.2)
    assert abs(f["more_Acceleration_c_action"]) < 0.2 and abs(f["more_Acceleration_c_late"]) < 0.3
