# Unit 5 — What nnU-Net did that the project's recipe did not

Goal: explain why the architecture claim was withdrawn, and say exactly which things differed
between the arms, including the ones that were never separated.

## Read

1. `docs/research_docs/experiments.md`, note 61 (line 2821): the Gate A run, its cost, and
   how nnU-Net's predictions were scored through the same post-processing chain as every
   other arm.
2. `docs/research_docs/experiments.md`, note 76 (line 3898): the loss audit. Read the table.
3. `paper/sections/appendix_b.tex`, §"Arms and recipe" (line 20) and the table after it.
4. `docs/research_docs/preregistrations/preregistration_strong_baseline.md`: §"Why the
   obvious version of this test would be wrong" (line 37) and §"Arms" (line 56).
5. `docs/research_docs/claims_and_evidence.md`: C1, C2 and C29.
6. Papers: `isensee2021nnunet` (nnU-Net) and `isensee2024nnunetrevisited` (nnU-Net
   Revisited) in `paper/refs.bib`. For the second, the project's own summary is in
   `docs/research_docs/related_work.md` §4.3 (line 190); read that first.

## Do by hand

Made-up numbers. ET Dice on one test set for four arms:

| Arm | ET Dice |
|---|---|
| A: plain U-Net, plain loss | 0.80 |
| B: A made wider (more parameters), plain loss | 0.81 |
| C: dual encoder, multitask loss with deep supervision | 0.83 |
| D: dual encoder, plain loss | (never trained) |

1. Compute C − A, B − A and C − B.
2. Which of "effect of width", "effect of architecture" and "effect of the loss" can be
   computed from A, B and C alone? Which one needs arm D? Put the numeric answers in
   the order you computed them.

Then, on paper, build a three-column table: setting, nnU-Net arm, `neurovision` arm. Fill
it from note 61, note 76 and appendix B. At least: epochs, training time in GPU hours,
loss, deep supervision, plan or configuration source.

## Questions to answer in your half-page

1. What did nnU-Net's own configuration and recipe include that the project's
   `neurovision` and U-Net arms did not? Take the list from your table.
2. Which two things changed at once between the U-Net and `neurovision`, and why does
   that stop anyone attributing the C1 margin to architecture? What exactly does note 76
   say the project cannot say?
3. Why was Gate A pre-registered before any nnU-Net number existed, and what did the
   pre-registration say would make the test invalid?
4. nnU-Net also had more training time than `neurovision`. Give the ratio from note 61.
   Does that make the Gate A verdict unfair to `neurovision`, and why or why not?
5. After Gate A, how is C1 allowed to be quoted, and what must always appear beside it?
6. C2 says most of the margin over the U-Net is not explained by parameter count. What
   did the width-matched control isolate, and what did it leave mixed together?

## Your half-page

Written: ____ (by the author, without help)

<br>

<details>
<summary>Answer key (check only after writing)</summary>

Exercise 1: C − A = 0.03, B − A = 0.01, C − B = 0.02

Exercise 2: 0.01 (width), 0.02 (architecture and loss together); loss alone: not computable

</details>
