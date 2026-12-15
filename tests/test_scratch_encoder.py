# tests/test_scratch_encoder.py
"""Tests of the input of the networks from random weights (random-weight architectures only)."""
import numpy as np
import pytest
import torch
import scratch_encoder as S
from features import TASKS, CHANNELS


def test_accel_recordings_picks_the_accelerometer_rows():
    data = np.repeat(np.arange(132, dtype=float)[:, None], 976, axis=1)
    out = S.accel_recordings(data)
    assert out.shape == (11, 2, 3, 300) and out.dtype == np.float32
    for t, task in enumerate(TASKS):
        for w, wrist in enumerate(("LeftWrist", "RightWrist")):
            for a, axis in enumerate("XYZ"):
                c = CHANNELS.index(f"{task}_Acceleration_{wrist}_{axis}")
                assert abs(out[t, w, a, 150] - c) <= 1e-4 * c          # the resampling filter has a small passband ripple


def test_resampling_keeps_a_5_hz_peak():
    data = np.zeros((132, 976)); data[S.ACC[4, 1, 2]] = np.sin(2 * np.pi * 5 * np.arange(976) / 100)
    x = S.accel_recordings(data)[4, 1, 2]
    assert len(x) == 300
    f = np.fft.rfftfreq(4096, 1 / 30)
    assert abs(f[np.argmax(np.abs(np.fft.rfft(x * np.hanning(300), 4096)))] - 5) < 0.3
    assert abs(np.sqrt(np.mean(x[30:270] ** 2)) - np.sqrt(0.5)) < 0.01      # same amplitude: no rescaling


def test_encoder_is_built_with_random_weights_only(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.hub, "load", lambda *a, **k: seen.append(k) or type("N", (), {"feature_extractor": "fx"})())
    assert S.encoder() == "fx" and seen and all(k.get("pretrained") is False for k in seen)
