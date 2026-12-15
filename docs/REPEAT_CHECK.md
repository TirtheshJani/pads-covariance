# Possible repeated participants

**Question.** Four groups of PD subject numbers share condition, diagnosis comment, age, age at diagnosis, sex and
handedness: 039 and 435; 089, 094 and 189; 279, 333 and 400; 375 and 468. Subject 356 is a weaker match to the last
group. Some of these may be the same person measured on two or three visits. No recording is a copy of another, so the signals cannot settle the question.

**Method.** Within each group, compare the fields that a second visit could change little or not at all: height,
weight, the two kinship fields, the alcohol item, and the 30 answers of the non-motor questionnaire. Sources: the
original PhysioNet files `patients/patient_NNN.json` and `questionnaire/questionnaire_response_NNN.json` (PADS
1.0.0), which were checked to agree field by field with `out/meta.csv` and `data/preprocessed/questionnaire/NNN_ml.bin`
for all 11 subjects (no mismatch). The diagnosis comment was compared for equality only; no comment text is copied
here. Base rate: over 5,000 random pairs of PD participants, the number of differing questionnaire answers had mean
11.8, 5th percentile 6, and 2 or fewer differences in 0.46% of pairs.

**Verdict rule.** "Likely same person": every stable field agrees (height within 1 cm), and the questionnaire differs
in at most 2 answers. "Different people": height differs by more than 5 cm, or the questionnaire differs in more
answers than a typical random pair's 5th percentile (6) together with another field. "Unclear": anything between.

## Group 1: 039 and 435

| Field | 039 | 435 |
|---|---|---|
| Age | 78 | 78 |
| Age at diagnosis | 59 | 59 |
| Sex | male | male |
| Handedness | right | right |
| Height (cm) | 170 | 170 |
| Weight (kg) | 94 | 90 |
| Kinship: any relative | False | False |
| Kinship: first-degree relative | missing | missing |
| Effect of alcohol on tremor | No effect | Unknown |

Questionnaire answers that differ (of 30): 039 and 435: 2. Diagnosis comment identical.
Weight differs by 4 kg and the alcohol answer differs ("No effect", then "Unknown"); everything else agrees.
**Verdict: likely same person.**

## Group 2: 089, 094 and 189

| Field | 089 | 094 | 189 |
|---|---|---|---|
| Age | 69 | 69 | 69 |
| Age at diagnosis | 67 | 67 | 67 |
| Sex | male | male | male |
| Handedness | right | right | right |
| Height (cm) | 187 | 186 | 175 |
| Weight (kg) | 94 | 91 | 110 |
| Kinship: any relative | False | True | False |
| Kinship: first-degree relative | missing | True | False |
| Effect of alcohol on tremor | No effect | No effect | Unknown |

Questionnaire answers that differ (of 30): 089 and 094: 6; 089 and 189: 10; 094 and 189: 10. Diagnosis comment identical.
189 is 11 to 12 cm shorter and 16 to 19 kg heavier than 089 and 094, and 10 answers differ: **189 is a different
person from 089 and 094.** 089 and 094 differ by 1 cm in height and 3 kg in weight, but their kinship answers disagree
(no relative against a first-degree relative) and 6 answers differ: **089 and 094: unclear.**

## Group 3: 279, 333 and 400

| Field | 279 | 333 | 400 |
|---|---|---|---|
| Age | 69 | 69 | 69 |
| Age at diagnosis | 64 | 64 | 64 |
| Sex | male | male | male |
| Handedness | right | right | right |
| Height (cm) | 191 | 191 | 191 |
| Weight (kg) | 92 | 92 | 94 |
| Kinship: any relative | False | False | False |
| Kinship: first-degree relative | missing | missing | False |
| Effect of alcohol on tremor | Unknown | Unknown | No effect |

Questionnaire answers that differ (of 30): 279 and 333: 0; 279 and 400: 0; 333 and 400: 0. Diagnosis comment identical.
Height, kinship and all 30 answers agree; weight differs by 2 kg in 400, and 400 answers the first-degree kinship and
alcohol items where 279 and 333 left them missing or unknown. **Verdict: likely same person (all three).**

## Group 4: 375 and 468, with 356

| Field | 375 | 468 | 356 |
|---|---|---|---|
| Age | 76 | 76 | 76 |
| Age at diagnosis | 73 | 73 | 73 |
| Sex | male | male | male |
| Handedness | right | right | right |
| Height (cm) | 198 | 198 | 176 |
| Weight (kg) | 118 | 118 | 106 |
| Kinship: any relative | False | False | False |
| Kinship: first-degree relative | missing | missing | False |
| Effect of alcohol on tremor | No effect | No effect | No effect |

Questionnaire answers that differ (of 30): 375 and 468: 0; 375 and 356: 12; 468 and 356: 12. Diagnosis comment identical for 375 and 468,
different for 356. 375 and 468 agree in every field and every answer: **likely same person.** 356 is 22 cm shorter,
12 kg lighter and differs in 12 answers: **356 is a different person.**

## Rows for the sensitivity check

Rows marked "likely same person" or "unclear" are left out of the sensitivity rescoring; this list is fixed here, before any
rescoring is seen. Row = position among the 390 PD and DD people in `out/meta.csv` order (the `row` of `out/folds.csv`).

| Subject | Row | Verdict |
|---|---|---|
| 039 | 33 | likely same person |
| 435 | 363 | likely same person |
| 279 | 231 | likely same person |
| 333 | 275 | likely same person |
| 400 | 335 | likely same person |
| 375 | 313 | likely same person |
| 468 | 388 | likely same person |
| 089 | 74 | unclear |
| 094 | 79 | unclear |

Surplus rows if each likely or unclear group is one person: 1 (group 1) + 1 (089 and 094) + 2 (group 3) + 1
(group 4) = 5 of 390. 189 and 356 stay in. The folds were drawn by subject number, so the same person could sit in
a training set and a test set of the same fold; every model saw the same folds, so the comparisons are paired.

## Erratum

The verdict rule above says "likely same person" needs every stable field to agree. Groups 1 and 3 do not meet that
wording: in group 1 the weight differs by 4 kg and the alcohol answer differs ("No effect", then "Unknown"); in group 3
the weight of 400 differs by 2 kg, and 400 answers two items that 279 and 333 left missing or unknown. The verdicts
given read weight as able to change between visits and a missing answer as no disagreement, which the rule does not
say. By the rule as written, groups 1 and 3 are "unclear". The row list for the sensitivity check does not change under either
reading, because rows marked "likely same person" and rows marked "unclear" are both left out of the rescoring; the 9
rows and every number of `out/tables/repeat_sensitivity.csv` stay as they are. What changes is the wording: these
subject numbers share condition, diagnosis comment, age, age at diagnosis, sex, handedness and height (within 1 cm),
not every recorded detail.
