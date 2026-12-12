# UCSF-PDGM second lockbox — plan, access and timeline (2026-12-12)

The author chose on 2026-12-11 to add UCSF-PDGM. The protocol is the draft amendment
`preregistrations/preregistration_lockbox_amendment1_ucsf.md`. This file is the working plan; it registers
nothing.

## Access, as read on TCIA's collection page

Collection page `cancerimagingarchive.net/collection/ucsf-pdgm/` (DOI 10.7937/tcia.bdgf-8v37), read 2026-12-12:
version 5 (2025-05-30); 495 patients, 501 studies; images, annotations and clinical data under CC BY 4.0;
"Users must abide by the TCIA Data Usage Policy and Restrictions"; no separate sign-up or data use agreement
is listed. Images and annotations are one **142 GB** Aspera package ("Download requires IBM-Aspera-Connect
plugin"); the metadata CSV is 55 kB. Images are skull-stripped and "registered and resampled to the 3D space
defined by the T2/FLAIR image (1 mm isotropic resolution)".

A third-party Hugging Face repository, `MedOtter/UCSF-PDGM`, holds the structural subset (T1, T1c, T2, FLAIR,
tumour segmentation; labels 0/1/2/4; 495 folders; 6.24 GB; CC BY 4.0; "extracted from UCSF-PDGM Version 5
(TCIA)"); it lists no checksums and no uploader. Two other Hugging Face copies are 2D slices without FLAIR
and are not usable.

This cloud session cannot reach TCIA's servers (blocked here), and on 2026-12-10 TCIA was unreachable from the
author's Mac too. Downloads therefore run on the Mac or in a Kaggle notebook.

## The honest caveat

All 262 UCSF-PDGM scans that are BraTS 2021 Training cases are in our data, assigned by our random
split (184 train, 30 validation, 48 test; amendment §Cohort facts). UCSF is a training and calibration site. These are new patients with a different grade mix, not a new
site. It strengthens "unseen patients" and does not answer a referee's "no independent external site".

## Steps

| # | Step | Who | Where | Cost |
|---|---|---|---|---|
| 1 | Merge the PR with the draft amendment (the "written before download" record) | Amish | GitHub | 1 min |
| 2 | Choose the source: TCIA Aspera (needs the plugin and ~142 GB or per-file selection) or the Hugging Face copy (6 GB, third-party) | Amish | — | decision |
| 3 | Download; pool of 235 patients from the metadata; label check; overlap check | Claude | Kaggle notebook (CPU) or Mac | no GPU |
| 4 | Native-path bridge on 20 test-split UCSF patients | Claude | Kaggle T4 | ≈ 0.2 GPU-h |
| 5 | Fill §Cohort facts; Amish deposits the amendment on Zenodo (new version of the W3.1 record or a new record) | Claude, then Amish | Zenodo | 15 min for Amish |
| 6 | Logits for five models on ≈ 235 cases | Claude | Kaggle T4 | ≈ 3–3.5 GPU-h |
| 7 | QC, OOD, the one pass, sync, push | Mac session, Amish's yes before the pass | Mac | ≈ 1 h |
| 8 | Result section, note, claim, board; paper update | Claude | repo | 1–2 days |

GPU total ≈ 3–4 h of the 28 h weekly quota.

## Status, 2026-12-12

- Step 2: the author chose the Hugging Face copy.
- Steps 3–4 done on Kaggle at commit `e61a723`: `neurovision-w31b-ucsf-checks` (T4, 0.60 GPU-h) and
  `neurovision-w31b-ucsf-twins` (CPU, 0.34 h). Pool 235, label check 235/235, overlap check clean, no
  exclusions; bridge accepted (WT 0.0017, TC 0.0007, ET 0.0008). The UCSF copies of BraTS patients carry the
  same tumour volumes but are not voxel-aligned with our BraTS copies in 208 of 260 patients; an extra
  label-only duplicate screen was therefore uninformative and was not applied. Details in the amendment's
  §Cohort facts.
- Step 5: §Cohort facts filled and `configs/data/splits_lockbox_ucsf.yaml` added on PR #9. Next: the author
  merges PR #9 and deposits the amendment on Zenodo; the DOI goes on the header line, and "DRAFT" / "not
  registered" come off it. Step 1's "written before download" record is commit `4837519` on the same branch.
- Step 6 notebooks are drafted (`neurovision-w31b-ucsf-logits`, `-nnunet`) and refuse to run until the header
  carries a real DOI and no "DRAFT".

## Timeline against the JBHI target (15 Apr 2027)

- **By 15 Dec 2026:** steps 1–2.
- **15–20 Dec:** steps 3–5 (deposit is the gate).
- **20–31 Dec:** steps 6–7 (needs the Mac for step 7).
- **First week of Jan 2027:** step 8, so the paper carries both lockboxes before college restarts on 4 Jan.
- **Jan–Mar 2027:** author placeholders, a human read (Dr. Francis), optional analyses; submission well before
  15 Apr. About three months of slack remain if steps 1–7 slip by two weeks.
