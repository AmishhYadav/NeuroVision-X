# Unit 1 — Dice, lesion-wise Dice, and the empty-region convention

Goal: be able to say what a Dice number does and does not see, and why the same model
gets different ET scores under different conventions.

## Read

1. `src/neurovision/metrics/segmentation.py`, `dice_score` (line 146). Read the whole
   docstring, including what happens when the reference region is empty.
2. `src/neurovision/metrics/lesionwise.py`, module docstring (lines 1–68): the five steps
   and the formula for lesion-wise Dice.
3. `docs/research_docs/claims_and_evidence.md`, claim C1, the "Empty-ET caveat" sentence.
4. `docs/research_docs/claims_and_evidence.md`, claim C29 (voxel-wise and lesion-wise ET
   side by side).
5. `docs/research_docs/semester_report/report.md`, §6.4 "Lesion-wise scoring" (line 418).
6. `docs/research_docs/lessons.md`, the entry beginning "Report agreement is NOT monotonic
   in Dice".

## Do by hand

Made-up numbers. One region (ET), five cases. Voxel counts:

| Case | Reference voxels | Predicted voxels | Overlap voxels |
|---|---|---|---|
| a | 100 | 90 | 85 |
| b | 0 | 0 | 0 |
| c | 0 | 3 | 0 |
| d | 50 | 60 | 40 |
| e | 20 | 0 | 0 |

1. Compute Dice per case: 2 × overlap / (reference + predicted). For an empty reference,
   use the rule in `dice_score`'s docstring with `ignore_empty=False`.
2. Mean Dice over all five cases under that rule.
3. Mean Dice over the cases that remain if empty-reference cases are dropped.
4. Lesion-wise: a reference has four lesions. The model matched two of them (per-lesion
   Dice 0.90 and 0.80), missed one, and also predicted one lesion that matches nothing.
   Apply the lesion-wise formula from the module docstring.

## Questions to answer in your half-page

1. Why can two models with nearly identical voxel Dice differ a lot in lesion-wise Dice?
   Use the docstring's satellite-lesion picture in your own example.
2. What does the default empty-reference convention reward, and what does it punish? Why
   does that matter for ET in particular?
3. Why was the C1 margin quoted on all 189 test cases and also on the 184 cases with
   reference ET? What does the empty-ET caveat say about the first number?
4. In C29, nnU-Net's lead over `neurovision` was larger on lesion-wise ET than on voxel
   ET (−0.0309 against −0.0170). What kind of error does lesion-wise scoring weigh more
   heavily, and why would that widen the gap?
5. Why does the lessons entry say a better Dice did not give a better report? State the
   mechanism the entry names, and what the entry says it has not proved.

## Your half-page

Written: ____ (by the author, without help)

<br>

<details>
<summary>Answer key (check only after writing)</summary>

Exercise 1: a 0.8947, b 1.0, c 0.0, d 0.7273, e 0.0

Exercise 2: 0.5244

Exercise 3: 0.5407

Exercise 4: 0.425

</details>
