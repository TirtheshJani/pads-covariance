# Addendum to the frozen definitions: secondary summaries of T1, T2 and T3

Written after the results of the three preregistered tests and two exploratory checks were known.
`PREREGISTRATION.md` is not changed by this file. This addendum was fixed before `src/addendum.py` was run on the saved predictions.

## 1. What was already known when this was written

Everything below was known, so nothing in this addendum is a new test and nothing in it can change a verdict.

- The three verdicts (AUC, corrected 95% interval, Holm over three tests): T1 +0.001 (-0.017 to +0.018),
  against; T2 +0.060 (+0.006 to +0.114), p 0.029, Holm p 0.088, inconclusive; T3 -0.022 (-0.081 to +0.038),
  against.
- The secondary metric, balanced accuracy, in points: T1 -0.9 (-3.9 to +2.1); T2 +5.7 (-0.3 to +11.8);
  T3 -2.6 (-8.9 to +3.8).
- The 95% person-bootstrap intervals of `PREREGISTRATION.md` section 6. AUC: T1 -0.009 to
  +0.010; T2 +0.020 to +0.102; T3 -0.068 to +0.026. Balanced accuracy, points: T1 -2.2 to +0.3; T2 +1.7 to
  +10.0; T3 -6.3 to +1.2.
- The probability that each difference lies inside the margin: 1.000, 0.228 and 0.711.
- The two exploratory checks (clinical block alone; gyroscope channels).

The quantities of section 2 that are arithmetic on these numbers (A1, A2, A4 and A5) can be worked out by hand
from them. The only quantity that nobody has seen is the person-bootstrap interval at the 98.33% level (A3).

## 2. What is fixed here

For each of T1, T2 and T3, on AUC (primary) and on balanced accuracy (secondary), from the saved predictions
and with no model fitted:

- A1. The corrected interval of `analyze.corrected_t` at the 98.33% level (1 - 0.05/3), beside the 95% one.
  98.33% is the level that Holm's method applies to the smallest of three p-values.
- A2. For AUC only: the verdict that the rule of `PREREGISTRATION.md` section 2 gives when the margin is 0.03
  and when it is 0.05, beside the preregistered 0.04. The interval and the Holm-adjusted p do not change.
- A3. The person bootstrap exactly as defined in `PREREGISTRATION.md` section 6 (2,000 stratified resamples of
  the 390 people, seed 42, fitted models and saved scores fixed): the 95% interval, and
  the 98.33% interval, which is the 0.8333th to the 99.1667th percentile of the same 2,000 resampled
  differences. No other person-level method is added.
- A4. The probabilities that the true difference is above zero and above the margin, with the difference
  distributed as mean + se x t(49), the convention already used for the probability inside the margin.
- A5. For AUC only: the chance of each verdict when the true difference is 0, 0.02, 0.04, 0.06, 0.08 or 0.10,
  taking the estimate as the true difference + se x t(49) with se fixed at its observed value, and judging
  "supported" at the strictest Holm step (0.05/3). This is a sensitivity analysis of the design. It does not
  use the estimated differences.
- A6. One figure that shows the intervals of H1, H2, H3, T1, T2 and T3 against zero and against their margins.

Code: `src/addendum.py`, tests in `tests/test_addendum.py`. Outputs: `out/tables/v2_addendum_tests.csv`,
`out/tables/v2_addendum_sensitivity.csv`, `out/tables/v2_addendum_rows.tex` and `out/figures/fig_verdicts.*`.
No tagged file is changed. The script stops if it does not reproduce the corrected intervals of
`out/tables/v2_tests.csv` and the 95% bootstrap intervals of `out/tables/v2_person_bootstrap.csv`.

## 3. How the results are read

1. No verdict changes. T1 and T3 stay "against" and T2 stays "inconclusive", whatever A1 to A5 show.
2. Every number of A1 to A5 is reported for all three tests, whatever it shows.
3. No result of this addendum is described as a test that was passed or failed. The person bootstrap is
   described as supporting evidence at most, and the same sentence states its limit: it leaves out the
   variation that comes from refitting the models on other training people.
4. The sentence about the 98.33% person-bootstrap interval of T2 is fixed now, for both outcomes.
   If the interval lies above zero: "The 98.33% interval of the person bootstrap also lies above zero."
   If it includes zero: "The 98.33% interval of the person bootstrap includes zero."
   Either sentence is followed by: "The person bootstrap leaves out the variation that comes from refitting
   the models, so it describes these 390 people and these fitted models, and the verdict of T2 stays
   inconclusive."
5. The script is run once on the saved predictions. If it stops on the reproduction check, the cause is
   reported and nothing is adjusted to make it pass.

## 4. What is not done

These changes would each turn T2 into "supported" on the same data. None is made, because each would be chosen
after the result was seen: a one-sided p-value; taking T1 or T3 out of the Holm correction or testing T2
first in a fixed order; more repeats, folds or seeds; another metric, margin or interval level as the primary
one; replacing the corrected interval by the person bootstrap for the verdict.

## Deviations

None so far.
