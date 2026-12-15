import pandas as pd
import extra_io
import v2io


def row(model, score):
    return pd.DataFrame([{"split": 0, "fold": 0, "model": model, "row": 1, "id": "001", "condition": "PD",
                          "y": 0, "score": score, "pred": 0}])


def test_append_extra_replaces_only_the_same_model_and_never_touches_v2(tmp_path, monkeypatch):
    monkeypatch.setattr(extra_io, "EXTRA", tmp_path / "extra.csv")
    monkeypatch.setattr(v2io, "PRED", tmp_path / "pred.csv")
    extra_io.append_extra(row("A", 0.1)); extra_io.append_extra(row("B", 0.2)); extra_io.append_extra(row("A", 0.3))
    out = pd.read_csv(tmp_path / "extra.csv", dtype={"id": str})
    assert sorted(out["model"]) == ["A", "B"]
    assert out.loc[out["model"] == "A", "score"].item() == 0.3
    assert out["id"].tolist() == ["001", "001"] and list(out.columns) == v2io.COLS
    assert not (tmp_path / "pred.csv").exists()
