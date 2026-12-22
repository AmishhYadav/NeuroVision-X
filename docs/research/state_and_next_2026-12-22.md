# Where the project stands and what is left (2026-12-22, IST)

Written by Claude at the author's request: whole-project check, both models' numbers, which one the tool
runs, what can still be improved. Numbers come from notes 47–83; the board is `MasterPlan.md` §B5.

## 1. The two models

Mean Dice, whole tumour / core / enhancing. Bold = better.

| Cohort (cases) | `neurovision` | nnU-Net |
|---|---|---|
| BraTS test (189) | 0.932 / 0.916 / 0.871 | **0.942 / 0.925 / 0.888** |
| BraTS-Africa, SSA (60) | 0.896 / 0.785 / **0.778** | **0.920 / 0.809** / 0.762 |
| BraTS-Africa lockbox (34) | 0.906 / 0.834 / 0.803 | **0.933 / 0.871 / 0.835** |
| UCSF lockbox (235) | 0.915 / **0.791 / 0.819** | **0.927** / 0.680 / 0.685 |
| Children, PED (99) | 0.849 / 0.439 / 0.563 | **0.891 / 0.487 / 0.578** |

Boundary error on BraTS test (mean HD95, mm, lower is better): 7.1 / 5.0 / 4.2 against **4.1 / 4.1 / 3.7**.

nnU-Net is the better segmenter in 13 of 15 cells. It loses UCSF because 71 of those patients have no
tumour core and it draws one in 53 of them (median 4.7 cm³); `neurovision` does so in 24 (median 0.2 cm³).
Part of that may be a labelling difference, see note 80.

**The tool keeps `neurovision`.** The rule was written before any combination was scored: no cohort-region
cell may fall more than 0.01 below today's model. Only `neurovision` passes. A wrong "there is a core" in a
report is a worse mistake than an outline that is one point less exact, and the refusal gate, the predicted
Dice and the conformal thresholds are all fitted on `neurovision`.

## 2. Left to do

**Tool.** Nothing blocks use. Optional:
- A check on a real tablet or phone (never done; needs the device).
- Accept a dropped folder, not only a `.zip`.
- One study needs about 16 GB of memory. Close other heavy programs first.

**Paper.** The analyses are finished. Added today: the false tumour cores a miss-rate bound cannot see (note
80), and a check that 27 of the 33 violations on shifted cohorts survive another calibration set (note 81).
One does not: `neurovision` tumour core on UCSF, by 0.0004, and the paper says so. Also added: a bound on both
errors, missed and over-drawn tumour (note 83). It exists on BraTS and breaks for tumour core on every shifted cohort.
The paper is now 8 pages plus a 5-page supplement (journal limit 14 together); the old long supplement is archived as
`paper/extended.tex`. Left:

| Item | Who |
|---|---|
| Affiliation, address, institutional e-mail, ORCID, conflict of interest, funding, own role, review not needed (bold text in `paper/main.pdf`) | author |
| Cover letter: four reviewers, overlap with the course report (`paper/submission/cover_letter.md`) | author |
| W7.4 licence, data terms, image-derived files in the git history, weights | author decides |
| W3.3 PED four-label decomposition: masks now come from TCIA, no account needed (`ped_labels_download_guide.md`); downloaded and matched 2026-12-22, 90 patients | author's yes to deposit the protocol, then Claude |
| W5.6 second internal review (March 2027), W5.7 one outside reader and a clinician | author finds readers |
| W8 explain-backs, last by choice, but due before submission | author |
| W5.8 submit, 2027-04-15 | author |

## 3. What would improve the model

In order of value for effort.

1. **Teach it "no core".** Only 6 of the 875 training cases have no tumour core, so neither model has learnt
   to say "none". This is the one retraining with a measured reason. Design: fine-tune nnU-Net on BraTS
   training plus half of the UCSF grade 2–3 patients, test on the other half, swap, and require no loss on
   BraTS test. Rough cost 6–15 GPU-hours per half (scaled from about 59 GPU-hours for the full 1,000-epoch
   run, not measured). It uses up UCSF as untouched data **for the new model**; the published lockbox result
   is not affected. Written and registered before it runs.
2. **Test the veto.** nnU-Net's outline, with the core removed when `neurovision` sees none, scored best of
   everything tried (0.867 against 0.854) and failed the rule by 0.007. No training needed, but it needs an
   adult cohort nobody has looked at yet.
3. **A bound on over-drawing.** Done the same day (note 83, exploratory): it makes the error visible and does not
   cure it. What is left is to put it in the onboarding kit, which on the lockbox recommended two thresholds with
   poor masks (note 82). That suits the capstone.

Not worth doing: more `neurovision` training for accuracy. A second seed, heavier augmentation and the
gating ablation all came back inconclusive (notes 48, 49), and nnU-Net already shows what a stronger recipe
gives on the same 875 cases.
