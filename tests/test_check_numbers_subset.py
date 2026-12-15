# tests/test_check_numbers_subset.py
"""Tests for tools/check_numbers_subset.py (report number-subset check)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import check_numbers_subset as c

LONG = r"""\documentclass{article}\begin{document}
LDA reached 68.6\% (SD 6.0) on 4,092 features; RDA was $-0.7$ points (interval $-4.0$ to $+2.7$) \cite{x} \label{sec:a}.
\begin{tabular}{@{}lcc@{}} a & 0.758 \\ \end{tabular} \includegraphics[width=0.5\textwidth]{fig1.pdf}
\end{document}"""


def test_subset_passes_and_ignores_signs_separators_and_markup():
    short = r"\begin{document}LDA: 68.6\% on 4092 features, RDA 0.7 points (4.0 to 2.7), AUC 0.758 \ref{sec:a}.\end{document}"
    new, hits = c.check(short, LONG)
    assert new == [] and hits == []


def test_new_number_fails_unless_allowed():
    short = r"\begin{document}LDA found 42\% of DD.\end{document}"
    assert c.check(short, LONG)[0] == ["42"]
    assert c.check(short, LONG, {"42": "out/tables/operating_points.csv"})[0] == []


def test_pretrained_names_fail_but_the_disclosure_is_allowed():
    ok = r"\begin{document}" + c.DISCLOSURE + r"\end{document}"
    assert c.check(ok, LONG)[1] == []
    bad = r"\begin{document}The fine-tuned network FT\_net was pretrained.\end{document}"
    hits = c.check(bad, LONG)[1]
    assert "fine-tuned" in hits and r"FT\_net" in hits and "pretrained (outside the T3 disclosure)" in hits


def test_preamble_and_comments_are_ignored():
    short = "\\usepackage[margin=0.8in]{geometry}\\begin{document}% 99 in a comment\nText 68.6.\\end{document}"
    assert c.check(short, LONG)[0] == []
