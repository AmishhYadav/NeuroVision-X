# Draft study protocol: does NeuroVision-X measure tumours correctly on our hospital's own scans?

**Written 2026-12-31 (IST) by Claude as a starting text. It is a draft and nobody has approved it.** The author, a
neuroradiologist and the ethics committee must change it before it is used. Text in `<angle brackets>` is a decision or
a fact only they can fill in. Why this study comes first: `path_to_practice.md`.

## In one paragraph

NeuroVision-X is a research program that outlines a brain tumour on MRI, reports its volume with a range, and is meant to
refuse when it should not be trusted. All its results so far come from public collections from other countries. This study
runs it on 100 past scans of this hospital, compares it with what a neuroradiologist outlines, and says whether its range
and its refusals can be believed here. No patient is contacted, no treatment changes, and no image leaves the hospital.

## Questions

1. **Main question.** For what share of patients does the expert's whole-tumour volume lie inside the 90% range the
   program prints?
2. How often does it accept a scan and still draw an unusable outline (Dice below 0.7 for the whole tumour or the core)?
3. How often does it refuse, and why?
4. How far is its volume from the expert's, compared with how far two experts are from each other?

## Patients

- **In:** adults (18 or older) with a diffuse glioma, first MRI before any operation, radiotherapy or drug treatment, with T1,
  T1 with contrast, T2 and FLAIR. Consecutive, working backwards from `<date>`, until 100 are analysed.
- **Out:** earlier treatment; a missing sequence; motion so strong that the radiologist cannot outline the tumour.
- Every excluded patient is counted with the reason. **Thick slices are not a reason to exclude**: they are common in daily
  work, and the program must show what it does with them (it warns up to 6.6 mm and refuses beyond).

## Before the first scan: do we mean the same thing by "tumour core"?

The program calls enhancing tumour and necrosis "core" and counts non-enhancing tumour with the oedema. In children, whose
experts count solid non-enhancing tumour as core, this difference alone explained nearly all of the missed core (note 84).
The radiologist and the author look at five scans that are not in the study and write down the rule used here. If the
definitions differ, the core is reported but judged only descriptively.

## Reference outlines

- **Reader A** (`<name, years of experience>`) outlines all 100 scans. To save time they may correct a draft. **The draft must
  come from another model than the one under test**, otherwise the reference leans towards the program.
- **Twenty of the 100, chosen at random before the start,** are outlined from an empty mask by reader A and by
  **reader B** (`<name>`), neither seeing any program output. They show how far two experts differ, and whether starting from a
  draft pulls reader A.
- Work: about an hour per scan from scratch (Lotan et al., AJNR 2022), less than half of that when correcting. In all roughly
  60 to 100 hours for reader A and 20 for reader B.

## What is judged, and how

| Question | Number | "Yes" if | "No" if |
|---|---|---|---|
| 1. The range holds | patients whose whole-tumour volume is outside it, exact 95% interval | the interval ends at or below 10% (at most 4 of 100) | it starts above 10% (17 or more of 100) |
| 2. Few silent failures | accepted scans with an unusable outline, exact 95% interval | the same rule | the same rule |

In between, the answer is "not decided". Everything else is described with intervals: refusals by reason, Dice and volume
error for whole tumour, core and enhancing part, results by slice thickness, scanner field strength and tumour grade, and the two
readers against each other.

**Why 100 patients.** If the range truly misses 2 to 3% of patients, a study of 100 answers "yes" in 82 to 95% of cases; with 60
only in 46 to 66%. If it truly misses one in four, 100 patients show it in 98%.

**Fixed before the first scan:** the version of the program (code commit and hash of the weights), every threshold, this
document, and the list of 20. They are deposited at `<OSF or Zenodo>`, so that nobody can move the goal afterwards.

## How it runs: two commands

1. **Read.** Every examination is a folder or a zip named by its study number.
   `scripts/audit_studies.py run --studies <folder> --out <audit> --prior-treatment none --diagnosis glioma` puts each one through the program, once. It writes down which
   version of the program is used and stops if that ever changes. Call it again and it reads only what is new.
2. **Outline.** The radiologist opens `<audit>/for_reader/<number>/` in ITK-SNAP or 3D Slicer. It holds the four sequences lying exactly on each other, with the skull, and nothing
   of the program's result. Labels: 1 necrosis, 2 oedema and non-enhancing tumour, 3 enhancing tumour. Saved as `<number>.nii.gz`.
3. **Compare.** `scripts/audit_studies.py compare --out <audit> --references <outlines>` checks that every outline fits its images and writes a one-page report that starts with
   the two answers, then the folder for `scripts/onboard_site.py` (the miss-rate bound for this hospital).

The files it writes carry study numbers only. The folder `<audit>/jobs/` holds the patients' data and stays in the hospital.

## Data and privacy

- The program runs on one laptop **inside the hospital, without internet**; a scan takes a few minutes.
- `<Name>` exports the scans, removes names, numbers and dates, and gives each a study number. The list that links study number
  and patient stays with the hospital and is destroyed on `<date>`.
- A 3D head scan can show a face. If images must ever leave the hospital, only versions without skull and face may.
- What leaves the hospital: a table with study number, age group, scanner, slice thickness, volumes, Dice values and refusals.
- The program's output is not written into the record and not shown to anyone who treats the patient.

## Ethics

Past data, no contact, risk limited to privacy. The Indian Council of Medical Research requires approval by an ethics
committee also for past data and lets the committee waive consent when data are anonymised and the risk is minimal
(Ethical Guidelines for AI in Healthcare, 2023). Application: `<committee, form, date>`. Ask at the same time whether they want
the regulator (CDSCO) informed; a run on live patients will need that question answered first.

## After the study

| Result | Next step |
|---|---|
| Both "yes" | Silent run on new patients for about three months, with its own approval |
| The range fails, outlines are fine | Refit the range on half of these scans, test it on the other half, repeat on new patients |
| Outlines fail | No further step here. Report it; look for the cause (thickness, definition, scanner) |

The result is published whichever way it falls.

## Who does what

| Person | Task | Time |
|---|---|---|
| `<Neuroradiologist, study lead>` | Definition of core, reader A, application | 60 to 100 h |
| `<Second reader>` | 20 scans from scratch | 20 h |
| `<Hospital data person>` | Export and anonymisation | `<...>` |
| `<Author>` | Installs and freezes the program, runs it, analysis, report | `<...>` |
| `<Teacher>` | Agreement between college and hospital on data, authorship and ownership, before any data move | `<...>` |
