# tools/label_comments.py
"""Identify which PD and DD participants have a diagnosis comment that names a
competing or uncertain diagnosis. The rule is applied to the `disease_comment` field of out/meta.csv (built from the
PhysioNet participant files by src/features.py). It prints subject numbers and counts only; no comment text is copied
anywhere. docs/LABEL_COMMENTS.md holds the rule in words, the counts and the list; tests/test_label_comments.py checks
that this script and that list agree.

Rule (keywords are matched without regard to case, except "IPS"):
  PD label:  flagged if the comment names a movement disorder from the DD side (essential tremor, atypical
             parkinsonism, PSP, MSA, Lewy body disease, vascular parkinsonism, monosymptomatic tremor) as the
             diagnosis, a second diagnosis or a differential; or marks uncertainty ("unclear", SWEDD); or names restless
             legs or dystonia without naming PD ("IPS").
  DD label:  flagged if the comment names PD ("IPS") as the diagnosis or a differential; or marks the diagnosis as
             uncertain: SWEDD, a tremor of unknown cause, "maybe", "possible", resting tremor without a presynaptic
             deficit, or a starting hypokinetic-rigid syndrome.
Usage: python tools/label_comments.py"""
import sys, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PD_KEYS = ["essential tremor", "atypical parkinsonism", "psp", "msa", "lewy", "vascular", "monosymptomatic", "swedd", "unclear"]
DD_UNCERTAIN = ["maybe", "possible ", "possible-", "without presynaptic", "starting hypokinetic"]


def flag(label, comment):
    """label 1 = PD, 2 = DD (out/meta.csv coding)."""
    s = "" if pd.isna(comment) else str(comment)
    low = s.lower()
    if label == 1:
        return any(k in low for k in PD_KEYS) or ("IPS" not in s and ("restless" in low or "dystonia" in low))
    return ("IPS" in s or "swedd" in low or ("unknown" in low and "tremor" in low)
            or any(k in low for k in DD_UNCERTAIN) or low.startswith("possible"))


def flagged(meta=None):
    """Subject numbers (int) of the flagged PD and DD participants, as two sorted lists."""
    m = pd.read_csv(ROOT / "out" / "meta.csv", dtype={"id": str}) if meta is None else meta
    m = m[m["label"].isin([1, 2])]
    f = [flag(l, c) for l, c in zip(m["label"], m["disease_comment"])]
    ids = m["id"].astype(int).values
    return (sorted(int(i) for i, l, x in zip(ids, m["label"], f) if x and l == 1),
            sorted(int(i) for i, l, x in zip(ids, m["label"], f) if x and l == 2))


def listed():
    """The two lists as written in docs/LABEL_COMMENTS.md (lines starting 'PD flagged:' and 'DD flagged:')."""
    out = {}
    for line in (ROOT / "docs" / "LABEL_COMMENTS.md").read_text(encoding="utf-8").splitlines():
        for key in ("PD flagged:", "DD flagged:"):
            if line.startswith(key):
                out[key[:2]] = [int(x) for x in line[len(key):].replace(",", " ").split()]
    return out.get("PD", []), out.get("DD", [])


if __name__ == "__main__":
    pdf, ddf = flagged()
    print(f"PD flagged: {len(pdf)} of 276; DD flagged: {len(ddf)} of 114")
    print("PD flagged:", ", ".join(f"{i:03d}" for i in pdf))
    print("DD flagged:", ", ".join(f"{i:03d}" for i in ddf))
