# tests/test_label_comments.py
import sys, pathlib
import pandas as pd
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import label_comments as LC

META = pathlib.Path(__file__).resolve().parents[1] / "out" / "meta.csv"


def test_rule_on_made_up_comments():
    assert LC.flag(1, "IPS mixed type, Essential Tremor") and LC.flag(1, "Starting MSA-P") and LC.flag(1, "Restless legs only")
    assert not LC.flag(1, "IPS mixed type, restless legs") and not LC.flag(1, "IPS with dystonia") and not LC.flag(1, None)
    assert LC.flag(2, "IPS tremordominant type") and LC.flag(2, "Unknown tremor") and LC.flag(2, "Possible MSA-C")
    assert not LC.flag(2, "Essential tremor, THS") and not LC.flag(2, "Dystonia of unknown cause") and not LC.flag(2, "-")


@pytest.mark.skipif(not META.exists() or "disease_comment" not in pd.read_csv(META, nrows=1).columns,
                    reason="needs out/meta.csv with the comment field (run src/features.py after the download)")
def test_script_and_document_list_the_same_people():
    pdf, ddf = LC.flagged()
    assert (pdf, ddf) == LC.listed()
    assert len(pdf) == 24 and len(ddf) == 20
