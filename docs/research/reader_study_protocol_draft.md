# Draft protocol: would a radiologist work with these outlines?

**Written 2026-12-31 (IST) by Claude as a starting text. It is a draft and nobody has approved it.** The author, their teacher and a
neuroradiologist must change it before anyone reads a case. Text in `<angle brackets>` is a decision or a fact only they can fill in.
Why this comes before the audit in a hospital: it needs no patient data of a hospital, only an evening per doctor.

## In one paragraph

No doctor has judged an outline of NeuroVision-X so far. All our numbers say how well its outlines overlap with a reference; none says
whether a radiologist would use them. In this study radiologists look at `<52>` tumours on public scans. Each scan is shown twice, with two outlines
called A and B. One is the program's, the other is the reference of the public collection. The page does not say which is which. The
readers say how much each outline would have to be corrected, which one they prefer, and which one they think the computer drew.
Before they see any outline they measure the enhancing tumour with two lines, as they would for a tumour board. This shows how far the
program's own measurement is from a radiologist's, and how far two radiologists are from each other.

## Questions

1. **Main question.** Do readers accept the program's outlines as often as the reference outlines? Accepted means "use it as it is" or "small
   corrections".
2. Do the program's own warnings (CAUTION, REFUSE) fall on the outlines that readers reject? Until now the warnings were tuned to an
   overlap with the reference below 0.7, which is our own idea of "unusable".
3. Which outline do readers prefer, and can they tell which one the computer drew?
4. How often do two readers agree with each other?
5. How far are the program's two diameters (longest, and longest at right angles to it) from the ones the readers draw before they see an
   outline? The yardstick is the difference between two readers.

## Cases

The patients of our test split whose complete hospital examination is public (UPenn-GBM, licence CC BY 4.0, 52 patients), sent through the whole
program: DICOM in, sorting of the sequences, registration, removal of the skull, outline. The program never trained on them. All cases that produced an
outline are shown, also those the program would have refused. `<Final number after the run of hospital_studies_protocol.md.>`

## Readers

- At least two radiologists who read brain MRI every week: `<name, years of experience>`, `<name, years of experience>`.
- Not the author, and nobody who has seen results of this program on these cases.
- The readers do not talk about cases until both have sent their files.

## Before the first case: do we mean the same thing by "tumour core"?

The page explains it: enhancing tumour and necrosis are core, solid tumour that does not enhance counts with the oedema. If a reader disagrees with this
rule, note it and let them judge by the rule on the page all the same.

**How to measure** (also on the page): on the slice where the enhancing tumour is largest, from outer edge to outer edge, across a necrotic centre too; if there
are several tumours, the largest one. The program measures by the same rule (`docs/research_docs/protocols/two_diameters_protocol.md`).

## How blinding is kept

- The letters are drawn at random, half of the cases have the program as A. The key is a separate file that stays with the author.
- Both outlines get the same light rounding, because the reference was moved into the program's frame and has small steps at its border.
- Cases carry numbers, not names, and every reader sees them in a different random order.
- The last question of every case checks whether it worked.
- The two lines are drawn first, on the scan alone, starting from the middle slice. Once the outlines are shown, the lines cannot be changed.

## What is counted

| Question | Number | Reading |
|---|---|---|
| 1 | Share accepted, program minus reference, patient by patient, averaged over the readers, 95% interval from drawing patients | "As acceptable" if the interval stays above -15 points `<a neuroradiologist sets this margin>`; "worse" if it lies wholly below 0; otherwise "not decided" |
| 2 | Of the program's rejected outlines, the share it had warned about; of its accepted ones, the share it had warned about | Described with exact intervals |
| 3 | Preferences, exact sign test per reader; right and wrong guesses | Described |
| 4 | Share of cases on the same side of "accepted"; weighted kappa on the four steps | Described |
| 5 | Per reader against the program, against the reference outline and against the other reader: median difference of both diameters in mm, share of cases whose products differ by more than 25% (the growth RANO calls progression), cases where only one side sees enhancing tumour. Median time for the two lines | Described. "As close as a colleague" only if both median differences between program and reader are no larger than those between the two readers |

**What 52 cases can show.** The answer depends on how often a reader accepts only one of the two outlines. Simulated with the same counting, for one reader and equally good
outlines:

| A reader accepts only one of the two in | Interval, plus or minus | Chance to conclude "as acceptable" |
|---|---|---|
| 10% of cases | 8 points | 89% |
| 20% | 12 points | 66% |
| 30% | 15 points | 46% |

If the program is truly 15 points worse, the wrong conclusion comes in about 2.5% of studies. A second reader makes the interval narrower. The readers count as fixed: two
people say nothing about radiologists in general.

**Fixed before the first case, and deposited at `<OSF or Zenodo>` by the author:** this protocol, the version of the program (code commit, hash of the weights,
thresholds), the name of the kit (printed in `key.csv`, computed from its content) and the hash of `key.csv`. The key itself is published after the last reading.

## Practical

```
.venv/bin/python scripts/reader_kit.py build --cases <list.csv> --out outputs/reader_kit/<name> --credit "<source and licence>"
.venv/bin/python scripts/reader_kit.py score --key outputs/reader_kit/<name>/key.csv --answers answers_R1.csv answers_R2.csv --out results/reader_kit/<name>
```

- Give the reader the folder `kit/` (about 6 MB per case, so roughly 300 MB) and a code such as R1. **Never `key.csv`.**
- They open `index.html` in a browser. Nothing is installed and nothing is sent anywhere; the page works without internet.
- About three to four minutes per case with the two lines, so roughly three hours in all. They can stop and go on later on the same computer, and send back the file from the button "Download my
  answers". A partly finished file is usable, because the order is random.
- The licence CC BY 4.0 allows passing the images on if the source is named; the page names it. The authors of the collection removed the faces. Nobody
  should try to restore them.

## Ethics

Public, de-identified images; no patient is contacted and no result goes to anyone who treats a patient. The readers take part as experts. Ask the
college whether their taking part needs a form: `<committee, answer, date>`. Readers are named in the paper only with their consent; whether they become authors is agreed before
the first case.

## What it cannot show

- Accepting an outline is an opinion, not proof that it is right. Readers see axial slices of four sequences, not the patient.
- One hospital, scans before treatment, and the same source as part of the training data. It says nothing about scans of another hospital.
- Two outlines side by side may look better or worse than one alone.
- It does not test whether the program saves time. That needs readers who correct outlines with a clock running. The page only records how long the two
  lines take by hand.

The result is published whichever way it falls.
