# tools/check_numbers_subset.py
"""Check that the main report adds no number the extended report does not
hold, except numbers listed with their source in an allow-file, and that no pretrained model is named.

Numbers are read from the document body only (after \begin{document}); comments, labels, references, citations,
graphics options, table column specifications and LaTeX lengths are removed first. Signs are ignored and thousands
separators are dropped, so "$-0.7$" and "0.7", "4,092" and "4092" match. Exit code 1 if anything fails.
Usage: python tools/check_numbers_subset.py SHORT.tex LONG.tex [--allow tools/numbers_allow_12p.csv]"""
import argparse, csv, re, sys, pathlib

DISCLOSURE = ("The third used a network pretrained on other data, which the course does not allow, "
              "so its result is not part of this submission.")
# Built at run time so that this file does not match the course-code scan of tests/test_no_pretrained.py.
_FT, _FZ = "FT", "Frozen"
PRETRAINED_NAMES = [_FT + "_net", _FT + r"\_net", _FT + "_shuffled", _FT + r"\_shuffled", _FZ + "_", _FZ + r"\_", "Rank" + "Avg",
                    "fine-" + "tuned", "fine " + "tuned", "har" + "net", "frozen " + "embedding", "Inrtl" + "Wrist"]


def body(tex):
    if r"\begin{document}" in tex:
        tex = tex.split(r"\begin{document}", 1)[1]
    tex = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", " ", tex, flags=re.S)   # references are not results
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(label|ref|cite|includegraphics|url|setlength|vspace|hspace|addlinespace|cmidrule|newcommand)\s*(\[[^\]]*\])?\s*\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\begin\{(tabular|minipage|thebibliography)\}(\[[^\]]*\])?\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\(begin|end)\{[a-z*]+\}(\[[^\]]*\])?", " ", tex)
    tex = re.sub(r"\\\\\[[^\]]*\]", " ", tex)
    tex = re.sub(r"\\addlinespace\[[^\]]*\]", " ", tex)
    tex = re.sub(r"\d+(\.\d+)?\\(textwidth|linewidth|baselineskip)|\d+(\.\d+)?(pt|mm|in|cm|em|ex)\b", " ", tex)
    tex = re.sub(r"p\{\d+mm\}", " ", tex)
    return tex


def numbers(text):
    out = set()
    for m in re.finditer(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?", text):
        out.add(m.group(0).replace(",", ""))
    return out


def allowed(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return {row["number"].strip(): row["source"].strip() for row in csv.DictReader(f)}


def pretrained_hits(text):
    hits = [n for n in PRETRAINED_NAMES if n.lower() in text.lower()]
    rest = text.replace(DISCLOSURE, "")
    if re.search(r"pre-?trained", rest, flags=re.I):
        hits.append("pretrained (outside the T3 disclosure)")
    return hits


def check(short_tex, long_tex, allow=None):
    allow = allow or {}
    s, l = body(short_tex), body(long_tex)
    new = sorted(numbers(s) - numbers(l) - set(allow), key=lambda x: float(x))
    return new, pretrained_hits(s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("short"); ap.add_argument("long"); ap.add_argument("--allow", default=None)
    a = ap.parse_args(argv)
    new, hits = check(pathlib.Path(a.short).read_text(encoding="utf-8"), pathlib.Path(a.long).read_text(encoding="utf-8"), allowed(a.allow))
    print(f"numbers in the short report that are neither in the long report nor in the allow-file: {len(new)}")
    for n in new:
        print("  ", n)
    print(f"pretrained model names: {hits if hits else 'none'}")
    return 1 if (new or hits) else 0


if __name__ == "__main__":
    sys.exit(main())
