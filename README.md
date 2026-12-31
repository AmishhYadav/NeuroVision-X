# NeuroVision-X

**A brain-tumour MRI pipeline, and a study of when its own safeguards can be trusted.**

Give it the original scanner files of one examination (T1, contrast-enhanced T1, T2, FLAIR). It aligns the scans, removes the
skull, draws the tumour in three nested regions, and then says one of three things: proceed, caution, or refuse. Around it stands
the research question: a segmentation model can be wrapped in a statistical limit on missed tumour and in a gate that refuses bad
masks. Do those promises survive a new hospital, a new population, a scan after surgery?

**Research software. Not a medical device, not evaluated with clinicians, not for clinical use.**

---

## What was found

Every line has a numbered claim with its evidence in
[`claims_and_evidence.md`](docs/research_docs/claims_and_evidence.md). *Exploratory* means the question was not registered before the
data were seen.

| Question | Answer | Claim |
|---|---|---|
| Does the limit on missed tumour hold on patients like those it was set on? | Yes, in 50 of 54 tested settings, for three models of different strength | C34 |
| And elsewhere? | No. It breaks in 7 of 12 settings on African adults and on children, for every model. It broke again on 34 African patients held back for one test | C34, C42 |
| Does a stronger model fix it? | It changes the size of the violations, not their number | C34 |
| What if "tumour core" means something else there? | In children the reference counts tissue as core that adult references do not. No threshold repairs that | C34, C47 |
| What restores it? | For whole tumour, 5 to 40 labelled local cases, depending on the limit wanted | C39 |
| What does the limit not see? | Tumour drawn where there is none. A limit on both errors fails for tumour core at every other hospital (*exploratory*) | C46 |
| Can the tool give a volume with an honest range? | For whole tumour in adults yes; for tumour core and enhancing tumour not at a new hospital (*exploratory*) | C48 |
| What about scans after surgery? | The limit breaks in 49 of 50 settings. The models call almost half of the surgical cavity tumour core and miss small remnants (*exploratory*). The tool therefore asks, and refuses treated patients | C51 |
| Does the gate catch bad masks? | Too few. The pipeline returns a usable mask for 85% / 78% / 24% of studies (BraTS / African adults / children) and lets an unusable one through in 4% / 18% / 50% | C20, C21 |
| What happens with DICOM files as input? | On 90 DICOM studies of a public challenge, 39% were refused for thick slices, most of them usable where that could be checked, so slices up to 6.6 mm now pass with a caution. The skull of these studies had been removed before publication, which we first overlooked: our own skull removal then cut tumour away in 24 of 90. Whole heads are being measured now | C25, C49 |

**No claim to a better network is made.** The deployed model beats a plain U-Net on enhancing tumour by +0.0267 Dice (+0.0165 on
the 184 patients who have any), but the two did not share a training loss, and nnU-Net beats both:

| Model (189 test patients) | Enhancing | Core | Whole |
|---|---|---|---|
| Baseline U-Net | 0.844 | 0.906 | 0.928 |
| `neurovision` (dual encoder, deployed) | 0.871 | 0.916 | 0.932 |
| nnU-Net | 0.888 | 0.925 | 0.942 |

`neurovision` stays in the tool because on 71 patients without a tumour core it draws one in 24, nnU-Net in 53 (C44). The idea the
network was built on, steering the fusion by where the two encoders disagree, made no measurable difference (C3).

The paper is in [`paper/`](paper/) (`main.tex` and `supplement.tex`, written for IEEE JBHI; `extended.tex` has every table).

---

## The tool

```bash
app/start.sh        # then open http://localhost:8000
```

`/clinical` takes a `.zip` of DICOM files of one examination and, on a laptop (measured on a MacBook Pro M4, no graphics card),
works through these steps in a few minutes:

1. **Checks** that it is one patient and one examination, that all four sequences are there, that slices are not too thick; asks for
   the age and whether the patient has been treated. Children, treated patients and mixed uploads are refused with a reason.
2. **Prepares** the scans: conversion, alignment to the SRI24 atlas, skull removal.
3. **Draws** whole tumour, tumour core and enhancing tumour.
4. **Judges its own mask** with a model that predicts its accuracy: proceed, caution or refuse. A refusal is a result, not an error.
5. **Shows** the slices, a 3D view with anatomy, volumes, a report that names its limits, and two examinations side by side.
6. **Exports** the mask as a DICOM segmentation, the volumes as a DICOM measurement report, and the report as a file or a printout.

`/app` browses the already computed test cases. Details: [`app/README.md`](app/README.md). What it would take to use this with
patients: [`path_to_practice.md`](docs/research/path_to_practice.md).

---

## What is happening now

Phase 2, from a mask to a measurement, before and after treatment
([plan and status](docs/research/phase2_measurement_plan.md), [plain-language version](docs/research/phase2_explained.md)): a better
skull removal, one model for scans before and after surgery, volume ranges, and a sealed cohort from a hospital in Warsaw that no
model may see before its protocol is public.

---

## Set up

Python 3.11. Three environments, so that training, analysis and the clinical tool do not break each other
([`reproducibility.md`](docs/research_docs/reproducibility.md) §5 has the exact versions):

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e .     # training, evaluation, tests
#   requirements-analysis.txt    .venv-analysis: atlas and report analyses
#   requirements-clinical.txt    .venv-clinical: DICOM, registration, skull removal, the web tool
```

On Kaggle, install `requirements.txt` without `torch` and `torchvision`; the comment at its top says why.

```bash
.venv/bin/python -m pytest        # the whole suite on the CPU, about two minutes
.venv/bin/ruff check . && .venv/bin/black --check .
cd app/frontend && npm test
```

## Train and evaluate

Every step is configured with Hydra; no path is written into the code.

```bash
python scripts/preprocess.py                                  # BraTS 2021, about 5 minutes for 1,251 cases
python scripts/make_splits.py                                 # already frozen in configs/data/splits.yaml
python scripts/smoke_test.py                                  # real pipeline, synthetic data, seconds
python scripts/train.py +experiment=neurovision               # the same command starts and resumes
python scripts/evaluate.py inference.evaluation.save_logits=true
```

Training needs one graphics card with 16 GB; everything after it runs on a CPU from the saved outputs. Each result has its
command and result file in [`reproducibility.md`](docs/research_docs/reproducibility.md) §11 to §13. Small result files are tracked
in [`results/`](results/), and the numbers in the paper are checked against them by `scripts/audit_report_numbers.py`.

---

## Where things are

| Path | Contents |
|---|---|
| `src/neurovision/` | The library: data, models, losses, metrics, inference, uncertainty, anatomy, reporting, analysis |
| `scripts/`, `configs/` | One command per step, and its settings |
| `app/` | The web tool: FastAPI backend, React frontend |
| `knowledge/` | Versioned tables of anatomy (lobes, eloquent regions) |
| `results/`, `outputs/` | Small result files (tracked); large run files (not tracked) |
| `paper/` | The article, its supplement and the extended report |
| `tests/` | About 3,800 tests, CPU only |

| Question | File |
|---|---|
| What was run and what came out | [`experiments.md`](docs/research_docs/experiments.md), numbered notes |
| What may be claimed | [`claims_and_evidence.md`](docs/research_docs/claims_and_evidence.md) |
| What was fixed before the data were seen | [`preregistrations/`](docs/research_docs/preregistrations/), [`protocols/`](docs/research_docs/protocols/) |
| What the model can and cannot do | [`model_card.md`](docs/research_docs/model_card.md) |
| What is planned | [`MasterPlan.md`](docs/research/MasterPlan.md) §B5 |
| Mistakes that cost time, with evidence | [`lessons.md`](docs/research_docs/lessons.md) |
| Rules for working in this repository | [`CLAUDE.md`](CLAUDE.md) |

---

## Data and credits

No patient images are in this repository, and trained weights are not released.

- **BraTS 2021** (1,251 patients; split 875 / 187 / 189, frozen), **BraTS 2023 SSA** (60) and **PED** (99): see each challenge's
  terms and citations.
- **BraTS-Africa** (34 held-out patients), **UCSF-PDGM** (235) and **MU-Glioma-Post** (203 treated patients): The Cancer Imaging
  Archive.
- **SRI24 atlas**: Rohlfing et al., *Human Brain Mapping* 31(5):798–819, 2010 (CC BY-SA), downloaded at run time. Its region names
  follow Tzourio-Mazoyer et al., *NeuroImage* 15(1):273–289, 2002.
- **Skull removal**: HD-BET, Isensee et al., *Human Brain Mapping* 40(17):4952–4964, 2019.
- **nnU-Net**: Isensee et al., *Nature Methods* 18:203–211, 2021.

An AI assistant (Claude, Anthropic) wrote most of the code, analyses and text, working with the author, who is responsible for the
content.
