# What can go wrong: risk file, first draft

**Written 2026-12-31 (IST) by Claude for the author.** The regulator asks for a risk file (ISO 14971). This is the first page of one, not one: a real risk file needs a
clinician who rates the harm, limits that were agreed before measuring, and a signature. What it already has is unusual for a student project: nearly every line has a
measured rate behind it.

**How to read it.** "How often" is what we measured with the deployed model, with the note in `experiments.md`. "Unusable" means a Dice under 0.7 for the whole tumour or
its core. A "silent failure" is an unusable outline that the tool hands over without refusing. "What is left" is the honest remainder.

## A. The outline is wrong and nobody notices

| # | What goes wrong | How often | What the tool does | What is left |
|---|---|---|---|---|
| A1 | **A child's scan.** Children's tumours are mostly solid tissue without contrast uptake, which the model was not taught to call core | Silent failure in 49.5% of 99 children (note 47) | Reads the age from the file and refuses under 18 | A file without an age gives only a warning. The person uploading must answer |
| A2 | **A scan after surgery or radiotherapy.** The hole left by surgery is drawn as tumour | 48% of the hole is called core; 47% of outlines unusable; the quality gate passes 33% of visits with an unusable one (note 87) | Asks at upload; "yes" is refused, "not known" is a warning | A wrong answer. A model for these scans is in training |
| A3 | **Another hospital, other scanners.** | Silent failure 4.2% on scans like the training data, 18.3% in sub-Saharan Africa. The quality gate stopped 1 of 12 unusable outlines there (notes 47, 86) | Warns or refuses when the predicted quality is low | The gate is not a safety net. Every hospital needs its own check first (`hospital_audit_protocol_draft.md`) |
| A4 | **Another disease:** metastasis, meningioma, lymphoma, abscess, or no tumour at all | **Not measured.** Metastases are next (`other_disease_protocol.md`) | Asks at upload, refuses on "no", warns on "not sure" | A wrong or careless answer. Hospitals see more metastases than gliomas, and before a biopsy "not sure" is the honest answer |
| A5 | **Uneven brightness across the image** (strong bias field) | Silent failure rises from 4% to 38% at the strongest level, refusals only from 4% to 12% (note 71) | A check of the brightness is built into the gate and switched off until its study is read (`shading_protocol.md`) | Halving the promised miss rate does not cover this fault (0 of 12 cells repaired, note 89) |
| A6 | **Small tumours** | Core under 1 mL: half of it missed on average (5 patients before surgery; 60% in 16 after surgery) (note 87) | Nothing specific | The reader must search the scan for small lesions without the tool |
| A7 | **A core where there is none.** It makes a slow tumour look like an aggressive one | In 24 of 71 patients whose reference has no core, 7 of them over 1 mL (note 80). A core of at most 1 mL was false in 17 of 35 adults, a larger one in 7 of 615 (note 92) | The gate cautions in most of these; the report and the page say how often so small a core was not there, and ask for a look at the contrast image | The reader must look. A false core over 1 mL gets no such note |

## B. The number misleads

| # | What goes wrong | How often | What the tool does | What is left |
|---|---|---|---|---|
| B1 | **The true volume lies outside the printed range** | At a promise of 90%, three models and three adult cohorts from elsewhere: never clearly broken for the whole tumour, broken in 7 of 18 cases for the core and the enhancing part; on children always (note 85) | The range is built but switched off until the front end is measured on whole heads | Show it for the whole tumour only. Never for the core until a hospital has checked it |
| B2 | **A change between two visits that is only a change of image** | 7 mm slices alone move the enhancing volume by more than 40% in 20% of patients (note 85) | Warns about thick slices, refuses very thick ones. Compares two visits on one page and says there that no error range exists yet and that the images alone can change a volume | An error range for the change exists only for a model that is not switched on. Somebody can still compare two printed reports by hand |

## C. The images were prepared wrongly

| # | What goes wrong | How often | What the tool does | What is left |
|---|---|---|---|---|
| C1 | **The wrong series is taken** for one of the four sequences | Being measured on 116 whole examinations (`hospital_studies_protocol.md`) | Refuses when a sequence is missing; names the chosen series in the result | A wrong pick that looks plausible |
| C2 | **The skull removal cuts tumour away** | 41 of 90 studies lost more than a tenth of the tumour, but these had arrived without a skull (note 88). Whole heads: being measured | Detects studies without a skull | Depends on the measurement now running |
| C3 | **Two patients or two days mixed in one upload** | Built in tests only | Refuses | A file with a wrong patient number inside |
| C4 | **Left and right exchanged** | Never seen; the letters are tied to the scan's geometry by a test | Letters on every view, the outline returned in the scan's own geometry | Not yet checked in a hospital's viewer |
| C5 | **Two runs give two answers** | Until the end of November the outline changed from run to run (Dice 0.74 to 0.98 with itself). After the fix three studies run twice were identical (note 75) | Fixed random numbers, one thread for the registration | Another computer may still differ slightly |

## D. People and use

| # | What goes wrong | How often | What the tool does | What is left |
|---|---|---|---|---|
| D1 | **The reader trusts it too much** and stops looking | **Never measured** | "Research use only", reasons for every warning | The reading with two radiologists is the first test (`reader_study_protocol_draft.md`) |
| D2 | **It refuses good scans** and is ignored | It refused 48 of 260 usable studies from adults elsewhere (18%, note 86) | Says why | Annoyance is a risk: people work around tools that say no |
| D3 | **Patient details leak** | Not tested by an outsider | Runs on the hospital's own computer, sends nothing out | No user accounts, no log of who looked, job folders hold names until deleted |
| D4 | **The program changes without anyone noticing** | | Every result names code version and weights; the audit stops if they change | No formal procedure for changes yet |

## The five that matter most, in my judgement

1. **A4, another disease.** It will happen in the first week, and only an honest answer at upload stops it. Being measured now.
2. **A3, another hospital.** Known, large, and only local data can answer it.
3. **D1, too much trust.** Everything else depends on a reader who still looks.
4. **A2, scans after treatment.** One wrong click defeats the protection.
5. **A5, uneven brightness.** The gate misses most of it, and a simple check might catch it.

A clinician should reorder this list. That conversation is a good first meeting.

## What a real risk file still needs

- Severity of each harm, rated by a clinician, and what rate is acceptable, fixed before the next measurement.
- For each line: who checks that the protection works, how, and when it was last checked.
- Risks that a protection creates (D2 is one).
- What happens after release: who collects errors, and who may stop the tool.
