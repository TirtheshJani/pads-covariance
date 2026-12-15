# Diagnosis comments that name a competing or uncertain diagnosis

Each PADS participant file has a free-text diagnosis comment. This file records which PD and DD participants have a
comment that names a competing diagnosis (a condition from the other side of the PD against DD split) or marks the
diagnosis as uncertain. Only subject numbers and counts are given; no comment text is copied. The rule is applied by
`tools/label_comments.py` to the `disease_comment` field of `out/meta.csv`; `tests/test_label_comments.py` checks that
the script and the lists below agree. Every comment of the 390 PD and DD participants was read once by hand to set the
rule, and the keyword form of the rule reproduces that reading exactly.

## Rule

- **PD label (276 people).** Flagged if the comment names a movement disorder from the DD side (essential tremor,
  atypical parkinsonism, PSP, MSA, Lewy body disease, vascular parkinsonism, monosymptomatic tremor) as the diagnosis,
  as a second diagnosis or as a differential; or marks the diagnosis as uncertain (unclear cause, SWEDD); or names only
  restless legs or only dystonia, without naming PD. Other illnesses listed beside PD (for example restless legs with
  PD, epilepsy, hypertension, surgery) and treatment notes (deep brain stimulation, pumps) are not flags.
- **DD label (114 people).** Flagged if the comment names PD (idiopathic Parkinson syndrome) as the diagnosis or as a
  differential; or marks the diagnosis as uncertain: SWEDD, a tremor of unknown cause, "maybe" or "possible", resting
  tremor and hypokinesia without a presynaptic deficit, or a starting hypokinetic-rigid syndrome. A named disease whose
  cause alone is uncertain (for example a dystonia of unknown cause, or a drug-induced tremor with a probable drug) is
  not a flag.

## Counts

- PD: 24 of 276 flagged (8.7%).
- DD: 20 of 114 flagged (17.5%).

An initial keyword scan flagged 24 PD and 16 DD records. The PD count agrees, while the DD count rises to 20 because
the hand reading also counts tremors of unknown cause, "maybe" or "possible" diagnoses and a starting hypokinetic-rigid
syndrome as uncertain.

## Lists (subject numbers)

PD flagged: 009, 020, 026, 059, 087, 115, 120, 128, 129, 136, 267, 268, 279, 303, 309, 322, 333, 342, 356, 360, 398, 400, 461, 467
DD flagged: 002, 007, 016, 018, 023, 032, 042, 111, 123, 130, 164, 178, 291, 298, 326, 359, 367, 404, 414, 451

## Uses

- Limitations of the report: the shares above are the worst-case noise rates of the label-noise bound, which
  treats every flagged row as wrongly labelled.
- Exploratory arm E4 of stage 3 (`PREREGISTRATION_STAGE3.md`, Section 8): these people are removed from the fitting
  and early-stopping people only; every test fold keeps all its people.
