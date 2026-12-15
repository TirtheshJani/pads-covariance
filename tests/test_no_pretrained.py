# tests/test_no_pretrained.py
"""Course version: verify no pretrained network appears in the runnable code, in the
saved predictions, or in the tables. The tokens are built at run time so that this file does not match itself."""
import pathlib, re, subprocess, sys
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRETRAINED_MODELS = ["FT" + "_net", "FT" + "_shuffled", "Frozen" + "_ssl_LDA", "Frozen" + "_inrtl_LDA", "RankAvg" + "_LDA_FT"]
CODE = sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "tools").glob("*.py")) + [ROOT / "run_all.py"]


def test_the_pretrained_module_is_gone_and_nothing_imports_it():
    assert not (ROOT / "src" / "embed.py").exists()
    for p in CODE:
        assert not re.search(r"^\s*(from embed import|import embed\b)", p.read_text(encoding="utf-8"), re.M), p.name


@pytest.mark.parametrize("token", ["pretrained=" + "True", "pretrained = " + "True"] + PRETRAINED_MODELS)
def test_no_pretrained_token_in_the_course_code(token):
    assert [p.name for p in CODE if token in p.read_text(encoding="utf-8")] == []


def test_harnet_architecture_only_in_the_scratch_network_code():
    """Scratch_net and Scratch_gyro_net use the harnet10 layout with random weights; nothing else mentions it."""
    assert {p.name for p in CODE if "harnet" in p.read_text(encoding="utf-8")} <= {"scratch_encoder.py", "finetune.py"}
    assert "pretrained=False" in (ROOT / "src" / "scratch_encoder.py").read_text(encoding="utf-8")


def test_no_pretrained_model_in_saved_predictions_or_tables():
    for p in sorted((ROOT / "out").glob("predictions*.csv")):
        assert not set(pd.read_csv(p, usecols=["model"])["model"]) & set(PRETRAINED_MODELS), p.name
    for p in sorted((ROOT / "out" / "tables").glob("*.csv")) + sorted((ROOT / "out" / "tables").glob("*.tex")):
        text = p.read_text(encoding="utf-8")
        assert not [m for m in PRETRAINED_MODELS if m in text], p.name


def test_hub_is_blocked_by_the_wrapper(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("import torch.hub\ntorch.hub.load('a', 'b')\n")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "run_without_hub.py"), str(probe)], capture_output=True, text=True)
    assert r.returncode != 0 and "torch.hub was called" in r.stderr
