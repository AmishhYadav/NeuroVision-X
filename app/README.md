# NeuroVision-X demo

A viewer for the segmentation results this project produces. Pick a case, scrub
through the volume, and see where the model is right, where it is wrong, and
where it is unsure.

It does two jobs. `/app` browses **precomputed** test cases (the output of
`scripts/evaluate.py`), instantly. `/clinical` takes a raw DICOM study as a
`.zip`, runs the whole pipeline on it (about 3 minutes on the M4) and
either shows a result with a report or refuses with a reason. Nothing here is
part of the training path.

## Run it

```bash
app/start.sh        # then open http://localhost:8000
```

One command, one address. It rebuilds the pages when their source changed and
starts the backend from `.venv-clinical` with the deployed `neurovision`
model, its reports and the stored studies (`outputs/clinical_jobs`). No
environment variables are needed. `PORT=8080 app/start.sh` picks another port.

**To try an upload**, use the ready-made studies in `data/test_uploads/`
(its `README.md` says what each one should do). Rebuild them with
`.venv-clinical/bin/python scripts/make_test_uploads.py`; they come from
RSNA-MICCAI data and must stay on this computer.

For frontend work with hot reload, run two processes instead:

```bash
.venv-clinical/bin/uvicorn app.backend.main:app --reload   # http://127.0.0.1:8000
cd app/frontend && npm run dev                             # http://localhost:5173, proxies /api
```

## Tests

```bash
pytest tests/test_app_api.py         # API, on synthetic cases (part of the main suite)
cd app/frontend && npm test          # slicing + compositing + error classification
npm run test:e2e                     # drives the real app in headless Chrome
```

`npm test` is pure and fast (~100 ms, no browser). It pins the things that stay
plausible when they are wrong: the plane-to-screen geometry, the exact overlay
blend arithmetic, the entropy alpha ramp, and the rule that a fixed colour scale
is never rescaled per case.

`npm run test:e2e` needs the tool running (either way above). It asserts on rendered pixels
rather than on elements existing — a viewport that draws pure black passes every
DOM assertion — and it checks the overlay against `/api/profile`, so "no colour
here" is only a pass when that slice genuinely contains no tumour. **Run it
before showing the demo.**

## Pointing it at different results

Every path comes from the environment, with repo-relative defaults. Nothing is
hardcoded to one machine.

| Variable | Default | What it selects |
|---|---|---|
| `NVX_PREP_DIR` | `data/preprocessed/brats` | Preprocessed cases (`image.npy`, `label.npy`, `meta.json`) |
| `NVX_EXPERIMENT` | `neurovision` | Name shown in the header. Also picks the default `NVX_EVAL_DIR`, `NVX_CHECKPOINT` and `NVX_REPORT_DIR` together (`baseline_unet3d` is the other built-in row; any other name uses `outputs/<name>/eval_test`, `outputs/<name>/checkpoints/best.pt`, `outputs/report_<name>/reports`) |
| `NVX_EVAL_DIR` | `outputs/neurovision/eval_test` | Which evaluation run to display (default follows `NVX_EXPERIMENT`) |
| `NVX_REPORT_DIR` | `outputs/report_neurovision/reports` | Report JSONs. Must have been generated from the same masks as `NVX_EVAL_DIR`, or the report route refuses (HTTP 500) and `has_report` is false (default follows `NVX_EXPERIMENT`) |
| `NVX_MAX_CASES` | `200` | Upper bound on the case list |
| `NVX_CHECKPOINT` | `outputs/neurovision/checkpoints/best.pt` | Reserved for live inference |
| `NVX_CLINICAL_CHECKPOINT` | `outputs/neurovision/checkpoints/best.pt` | The clinical pipeline's segmentation checkpoint (see below) — always `neurovision`, independent of `NVX_CHECKPOINT`/`NVX_EXPERIMENT` |
| `NVX_CLINICAL_OVERLAP` | `0.5` | Sliding-window overlap for clinical jobs, at least 0 and below 1. The cohort evaluations, the gate's thresholds and the conformal fit were computed at 0.5, so change it only to experiment. `NVX_DEMO_OVERLAP` affects the demo viewer only |
| `NVX_JOB_DIR` | `outputs/clinical_jobs` | Where an uploaded study is unpacked, preprocessed, and cached |
| `NVX_CORS_ORIGINS` | — | Extra allowed origins, comma-separated |
| `NVX_ALLOWED_HOSTS` | — | Extra host names the server answers to, comma-separated. By default only `localhost` and `127.0.0.1`. **There are no user accounts: do not put this tool on a network without a login in front of it.** |

```bash
NVX_EVAL_DIR=outputs/eval_val_baseline_unet3d uvicorn app.backend.main:app
```

`GET /api/health` reports every resolved path and what it can actually see, so
a misconfigured setup explains itself rather than showing an empty list.

## The clinical upload

`POST /api/clinical/upload` takes a raw hospital DICOM study as a `.zip` (any
folder layout, form field `dicom_zip`) and three optional answers:

- `patient_age_years`: used only when the DICOM files carry no age, which is
  usual for anonymised studies. With no age at all the gate cannot do better
  than CAUTION. A known age under 18 is refused straight after the files are read.
- `prior_treatment`: `none`, `yes` or `unknown` (the default). The model has only
  seen scans from before surgery, so `yes` is refused and `unknown` cannot do
  better than CAUTION. The page asks and has no preselected answer.
- `diagnosis`: `glioma` (known or suspected), `other` or `unknown` (the default).
  The model has only learned gliomas, so `other` is refused and `unknown` cannot do
  better than CAUTION. The page asks this too, with no preselected answer.

A zip that holds two patients or two examinations is refused: four sequences from
different people would still give a mask that looks normal.

Steps: DICOM ingest → input QC → co-registration, atlas registration and
skull-stripping → input QC again → segmentation → two safety signals (the QC
model's predicted Dice, the conformal band) → the refusal gate → Grad-CAM,
DICOM-SEG and report. It always segments with the **`neurovision`** checkpoint
(`NVX_CLINICAL_CHECKPOINT`), whatever `NVX_EXPERIMENT` the viewer shows; why
that model and not nnU-Net: `docs/research_docs/protocols/model_choice_protocol.md`.
It needs **`.venv-clinical`** (`docs/research_docs/reproducibility.md`). After
the first run on a machine it needs no internet: the atlas is read from the
pinned local copy.

| Route | |
|---|---|
| `POST /api/clinical/upload` | 202, queues the job |
| `GET /api/clinical/jobs` / `GET /api/clinical/jobs/{id}` | List / poll one job. `state` is one of `queued`/`running`/`done`/`refused`/`failed` — **`refused` is a normal, successful outcome** (the input QC gate or the refusal gate correctly said no, with a reason in `error` and full detail in `ingest_result`/`input_qc_pre`/`input_qc_post`/`gatekeeper_decision`), never conflated with `failed` (something actually broke) |
| `DELETE /api/clinical/jobs/{id}` | Removes the job and everything it wrote to disk; 409 while it is running |
| `POST /api/clinical/jobs/{id}/export` | One zip with the report (JSON and Markdown), the DICOM segmentation, the volumes as a DICOM measurement report and a manifest. The verdict and the software version are inside each, so they do not get lost when the files leave the tool |
| `GET /api/clinical/jobs/{id}/dicom-sr` | The volumes as a DICOM Structured Report (template TID 1500) for a hospital's image archive |
| `GET /api/clinical/jobs/{id}/volume/{modality}` / `.../mask/prediction` | Only once `state=="done"` (409 otherwise, including a refused job) |

## What the display means

**Orientation.** BraTS volumes carry the affine `diag(-1, -1, 1)`, so axis 0
runs right→left, axis 1 anterior→posterior, axis 2 inferior→superior. Slices are
drawn with superior up on coronal and sagittal, anterior up on axial and left on
sagittal, and the patient's left on the right of the image (radiological
convention). The mapping lives in one place, `src/lib/slicing.ts` — the naive
"first remaining axis is rows" version passes every shape test and displays the
head lying on its side.

**Geometry.** Saved predictions are in original BraTS geometry (240×240×155)
while images and labels are cropped to the nonzero bounding box. The backend
re-crops predictions with the case's own bbox before serving. Verified rather
than assumed: the whole-tumour Dice recomputed from what the API serves matches
the value `scripts/evaluate.py` reported for the same case to four decimals.

**Metrics** shown in the right panel come from `scripts/evaluate.py` at overlap
0.5. HD95 is in millimetres. A region whose ground truth is empty is marked,
because under the `ignore_empty=False` convention its Dice is scored
empty-vs-empty rather than by real overlap.

**Nearest-neighbour rendering** is deliberate everywhere. A smooth upsample of a
voxel grid implies sub-voxel precision the data does not have.

**Predictive entropy** is the entropy of a *single deterministic pass*:
aleatoric and epistemic combined, with no separable epistemic term. Separating
them needs MC-dropout, which these saved artifacts do not contain. The API
states this in an `X-Uncertainty-Kind` header and the UI labels the layer from
it, so the two cannot drift apart. It is never presented as epistemic
uncertainty.

**Region colours match the paper figures** (`neurovision.visualization.qc`):
necrotic core `#56B4E9`, oedema `#009E73`, enhancing tumour `#D55E00`. The
disagreement mode uses `#F0E442` for false negatives and `#CC79A7` for false
positives — yellow is excluded from every paper figure on purpose, so it can
never be mistaken for a tissue class.

## Layout

```
app/
├── backend/          FastAPI. config.py (paths) · volumes.py (arrays -> bytes) · api.py (routes)
└── frontend/         Vite + React + TypeScript. See app/frontend/README.md
```

Tests for the API live at `tests/test_app_api.py` and run inside the normal
`pytest` suite on synthetic cases — never against real BraTS data.
