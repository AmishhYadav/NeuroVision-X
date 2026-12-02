# Author notes — six study units (MasterPlan W8.1)

These worksheets exist so that the author can explain the project's methods and results
in their own words. Each one gives a reading list, one pencil exercise, and the questions
the half-page must answer. None of them gives the answers, apart from the numeric key for
the pencil exercise at the bottom of each file.

## The rule

**The half-page is written by the author alone.** No assistant, no model, no copied text,
no looking at the answer key first. Write it from memory after the reading and the
exercise, in about half a page, and date it. If a question cannot be answered, that is the
finding: go back to the reading, then write again. The explain-back gate is
`MasterPlan.md` §B3 rule 9 (a section enters the report or paper only after the author has
explained it back in their own words), and the task is W8.1 in §W8.

Order of work per unit: read, do the exercise on paper, write the half-page, then check
the answer key for the exercise only.

## Units

| Unit | File | Topic | Status |
|---|---|---|---|
| 1 | `unit1_dice.md` | Dice, lesion-wise Dice, the empty-region convention | [ ] |
| 2 | `unit2_statistics.md` | Paired bootstrap, Wilcoxon, Holm, "inconclusive" is not "equal", TOST | [ ] |
| 3 | `unit3_conformal_risk_control.md` | Conformal risk control from the formula, by hand on ten numbers | [ ] |
| 4 | `unit4_exchangeability_and_change.md` | Exchangeability and the three kinds of change | [ ] |
| 5 | `unit5_nnunet_recipe.md` | What nnU-Net did that the project's recipe did not | [ ] |
| 6 | `unit6_selective_prediction.md` | Selective prediction and risk-coverage | [ ] |

Change `[ ]` to `[x]` only when the half-page is written and dated. W8.1 is done when all
six half-pages sit in this directory (`MasterPlan.md` §W8).

## Where the half-pages go

Each worksheet ends with an empty "Your half-page" section. Write it there, in the same
file, below the date line.

## Notes on the sources

- Numbers in the worksheets carry a claim ID (`claims_and_evidence.md`) or a note number
  (`experiments.md`). Numbers inside the pencil exercises are made up and say so.
- Where a worksheet says "read the function", read the code, not only its docstring.
- The U-Net and `neurovision` arms did not share a training loss (note 76). Keep that in
  mind in units 2 and 5.
