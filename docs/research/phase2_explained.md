# Phase 2, explained

**For the author, to read before the explain-back sessions (W8).** Written 2026-12-31 by Claude. Plain words first, then where
the code is, how to run its test, and what to check by eye. Results and their limits live in the notes and claims named here;
this file only explains.

## 1. A volume with a range

**The problem.** The tool said "tumour core 44.2 mL". Nobody could tell whether the truth might be 20 or 100.

**The idea.** The model gives every voxel a probability. Count the voxels above 0.9 and you get a small, careful volume; count
those above 0.1 and you get a large, generous one. Where the two are far apart, the model does not know the size. Those two
volumes alone promise nothing, so we measure on patients with a known answer how much further the range must be stretched to
contain the truth in 9 of 10. That stretching number is the *conformal* part: one number, found by sorting errors.

**Why logarithms and "+ 0.5".** Being wrong by 5 mL matters for a 10 mL tumour and hardly for a 200 mL one, so errors are
compared as ratios, which logarithms turn into differences. Volumes can be 0, and the logarithm of 0 does not exist, so half a
millilitre is added first.

**What we found.** It keeps its promise where it was fitted and breaks elsewhere for tumour core and enhancing tumour (note
85, C48). Whole tumour can carry an honest range at a new hospital; tumour core cannot carry a useful one.

- Code: `src/neurovision/uncertainty/volume_interval.py`, analysis `scripts/volume_interval.py`.
- Test: `.venv/bin/python -m pytest tests/test_volume_interval.py`
- Check by eye: `results/volume_interval/coverage.csv`, rows `neurovision, WT, 0.9, band`: is `miscoverage` near 0.10?

## 2. The tool removed a skull that was not there

**What we saw.** The range above should have covered 9 of 10 studies that we started from DICOM files. It covered 6 of 10, and
almost always the tool had measured too *little*. In 24 of 90 studies a large part of the tumour lay outside the "brain mask", the
step that removes the skull before the model looks.

**What we first believed.** That our skull removal fails on hospital scans. We compared seven other ways of doing it.

**What was true.** The files are from a public challenge, and the challenge had removed the skull before publishing them. The
program that removes skulls was made for whole heads. Given a bare brain it takes off another layer, and tumour with it.

**What we do about it.** The tool can now recognise such a study (almost no signal outside the brain) and leave it alone. And we
found 116 patients of our own benchmark whose *whole heads* are public (UPenn-GBM), so the tool is now measured on those.

**The lesson.** Look at the untouched pictures before explaining a result. One glance would have saved three months.

- Code: `src/neurovision/data/brain_mask.py` (`signal_outside_ml`, `own_outline`); study `scripts/hospital_studies.py`, scoring
  `scripts/hospital_studies_score.py`; rules `docs/research_docs/protocols/hospital_studies_protocol.md`.
- Test: `.venv-clinical/bin/python -m pytest tests/test_brain_mask.py tests/test_hospital_studies.py`

## 3. Why the tool became so much lighter

A 3D convolution looks at 27 neighbours of every voxel. On Apple processors PyTorch first writes all 27 neighbours of all
voxels into memory and then multiplies. For a whole head that is more memory than this Mac has, so it moved data to disk and
back instead of computing. Cutting the image into slabs, each with one extra row on both sides, does the same sums a piece at a
time. The results are identical to the last bit.

| Step | Before | Now |
|---|---|---|
| One brain-extraction pass | about 4 minutes, swapping | 8 seconds, 3 GiB |
| Segmentation of one study | about 12 GiB | 82 seconds, 1.9 GiB |
| nnU-Net on this Mac | did not finish | 24 seconds, or 201 with mirroring |
| Lining up the four sequences | 121 seconds, one after the other | 61 seconds, three at a time |

A whole study now takes about three minutes from upload to report.

**Why three at a time and not three threads.** The registration program gives slightly different answers when it splits one job
over several threads, because the order of the additions changes. So each job keeps one thread, and three jobs run beside each
other. Every file is identical to the slow version, bit for bit.

- Code: `src/neurovision/inference/slab_conv.py` (about 100 lines, worth reading in full),
  `src/neurovision/data/parallel_registration.py`.
- Test: `.venv/bin/python -m pytest tests/test_slab_conv.py tests/test_parallel_registration.py`

## 4. Scans after treatment

**The problem.** Every model here learned from scans taken before surgery. After surgery there is a hole (the resection
cavity), scar tissue that lights up like tumour, and swelling from radiotherapy. Most follow-up happens on such scans.

**What was done.** 594 scans of 203 treated patients (University of Missouri, public) were prepared; patients, not scans, were
split into training, calibration and test, because two scans of one person look alike. Today's three models are scored on them,
and one nnU-Net is trained on scans from before *and* after treatment, with a fourth output for the cavity.

**What we found (note 87, C51).** All three models paint about half of the cavity as tumour core, because a hole filled with
fluid looks like dead tumour and no training case had one. The miss-rate limit broke in 49 of 50 cells. One patient in three
gets an unusable mask that the tool's own check lets through. Tumour remnants under 1 cm3 are mostly missed. So the tool now
asks at upload whether the patient has been treated, and refuses if the answer is yes, until the new model has shown it is
better.

**One patient, one vote.** Some patients have six visits, some one. Averaging over visits would let a few people decide the
result, so each patient's visits are averaged first.

- Code: `scripts/prepare_mu_glioma_post.py`, `scripts/after_treatment.py`; rules
  `docs/research_docs/protocols/after_treatment_protocol.md`.
- Test: `.venv/bin/python -m pytest tests/test_after_treatment.py tests/test_prepare_mu_glioma_post.py`

## 5. "Has it changed?"

Two scans, two volumes, and a difference. The difference is partly the tumour and partly the tool being inconsistent. If the
error on a patient's first scan is similar to the error on the second, the two cancel, and the *change* can be known better
than either volume. The page shows both scans, the change, and says "larger than the measurement error" only when a measured
error range allows it. It never says "progression": that word belongs to a doctor.

- Code: `src/neurovision/reporting/visit_change.py`, page `app/frontend/src/pages/clinical/compare/`.
- Test: `.venv/bin/python -m pytest tests/test_visit_change.py`; `cd app/frontend && npm test`

## 6. A warning that did not work

We hoped that a wide range would warn of a bad mask. It does not, compared with what we have (note 86, C50): 0 of 20
comparisons better, 3 worse. It is written down because a negative result that is hidden gets tried again.

The same table showed something we were not looking for. On adults from other hospitals, the model's average uncertainty
(entropy) catches as many bad masks as the tool's present rule and refuses 2 good ones instead of 48. That is tempting, and it
is also how people fool themselves: we saw it *after* looking. So it goes into the sealed test below as a question asked in
advance.

## 7. Can a hospital be helped without anybody drawing an outline?

**The idea.** Outlining a tumour costs an expert an hour; a scan without an outline costs nothing. If a new hospital's patients
look different, let the old patients who resemble them count more. That is called *weighting*, and it is proven to work if the
resemblance is known exactly.

**What happened (note 89, C53).** It repaired about half of the broken limits and broke others. The weights fell on one or two old
patients, so the limit rested on luck. In children's tumour core it could do nothing: there the *word* "core" means something else,
and no picture shows that.

**What helped more.** Promise 10%, but set the threshold for 5%. An engineer calls this a safety margin. On the hospitals already
read, the true miss rate for whole tumour and core was never more than about twice the promise (children's core and treated patients aside), so a margin of two
nearly always held, and its masks were better than those from refitting on a few local cases. We found this by looking, so the sealed
hospital below is asked about it in advance.

**How a hospital finds out that the word means something else (note 90, C54).** It outlines ten patients. Think of a game: start
with 1 rupee and bet, patient by patient, that the promise is broken. If the promise is kept the money does not grow, so reaching 10
rupees happens by luck in at most 1 of 10 hospitals. In children's core it was reached in 99 of 100 tries; where the promise held,
almost never. The onboarding kit now plays this game on a new hospital's cases (section 6 of its report).

- Code: `src/neurovision/uncertainty/e_value.py`, `src/neurovision/onboarding/label_check.py`; test
  `.venv/bin/python -m pytest tests/test_onboarding_label_check.py`
- Code: `scripts/unlabelled_site.py`; rules `docs/research_docs/protocols/unlabelled_site_protocol.md`.
- Test: `.venv/bin/python -m pytest tests/test_unlabelled_site.py`
- Check by eye: `results/unlabelled_site/posthoc_margin.csv`, `factor` 0.5: is `mean_miss_rate` at or below `alpha`?

## 8. Three things a reader of scans would have missed first

- **Left and right.** No image said which side is the patient's right. In radiology the patient's right is on the left of the
  screen, as if you stood at the foot of the bed. Every slice now carries R/L, A/P (front/back) or H/F (head/foot).
- **A tumour that disappeared.** Opening the 3D brain hid everything on one side of a fixed plane, the tumour included. On one
  real study 3.5 of 81.7 mL would have been left to see. Each part now moves with its own half of the brain.
- **Numbers a hospital can store.** The volumes used to exist only on our page. They now also leave as a DICOM measurement
  report, the format a hospital's picture archive keeps beside the images. It says "research only" and "not checked by a person".

- Code: `app/frontend/src/lib/slicing.ts`, `app/frontend/src/lib/twinGeometry.ts`, `src/neurovision/reporting/dicom_sr.py`.
- Test: `cd app/frontend && npm test`; `.venv-clinical/bin/python -m pytest tests/test_dicom_sr.py`
- Check by eye: open a study, compare the letters with "Dominant side" in the report.

## 9. The sealed hospital

One public cohort, from Warsaw, has not been looked at by any model or by us. Rules are written first, deposited publicly with a
date, and then everything frozen is run on it once. Nothing may be changed afterwards. **The deposit is a step only you can
take**, because it is your name and your account.

## 10. Asking a radiologist

Every number so far compares our outline with another outline. Nobody has asked the people who would use it. The reading kit does that, and you
only need to find two radiologists.

It is a folder. They open `index.html`, no installation, no internet. Each case starts with the bare scan: the doctor draws two lines through the tumour, the longest one and
the one across it, as they do every day. Only then the page shows the same scan twice, with outline A and outline B. One is ours, the other the reference, in random order.
Four clicks: how much would you correct A, how much B, which one would you rather work with, which one did the computer draw? At the end they send you one small file.

**Why the lines come first.** Once a doctor has seen an outline, their own measurement is no longer their own. And with two doctors we also learn how far two people are apart,
which is the fairest yardstick for the tool.

**Why blinded.** If a doctor knows which one is the computer's, they judge the computer and not the outline. The last question checks whether they could tell.

**Why it matters.** It answers the first thing every reviewer and every hospital will ask: "Has a doctor looked at it?" It also tests our warnings: do they
fall on the outlines that a doctor would throw away?

- Code: `src/neurovision/reader_kit/` (`build.py` writes the folder, `page.html` is the page, `score.py` counts), `scripts/reader_kit.py`.
- Test: `.venv/bin/python -m pytest tests/test_reader_kit.py`
- Your steps: read `docs/research/reader_study_protocol_draft.md`, fill in the `<...>`, deposit it, then give each reader the folder `kit/`. Never the file `key.csv`.

## 11. From a hospital's folder to two answers

A hospital that wants to know whether the tool works for them has a folder of old scans and a radiologist. Until now nothing connected the two with our
code. Two commands do.

1. `run` takes the folder. Every scan goes through the whole tool once. For each it notes: accepted, warned or refused, why, the volumes and their range. It writes four aligned
   images for the radiologist, without our result on them.
2. The radiologist outlines the tumours.
3. `compare` puts the outlines beside ours and answers two questions fixed in advance: is the true volume inside our range, and how often do we hand over a bad outline
   without a warning? Each answer is "yes", "no" or "not decided".

**Two traps it avoids.** The version of the tool is written down at the start; if it changes half way, the command stops, because then the numbers would describe two different
tools. And a tumour that our skull removal cut away counts as missed. Our image no longer shows it, so a careless comparison would not see the loss.

**Why "not decided" is an answer.** With 4 bad outlines in 100 we can say "under 10%". With 5 to 16 the truth could lie on either side, and the honest reply is that 100 scans were too few.

- Code: `src/neurovision/onboarding/audit.py`, `scripts/audit_studies.py`. Specification: `hospital_audit_commands_spec.md`.
- Test: `.venv/bin/python -m pytest tests/test_audit_studies.py`
- Your steps: none until a hospital says yes. Then `hospital_audit_protocol_draft.md`.

## 12. What can go wrong

`risk_file_draft.md` lists 18 ways in which the tool could harm somebody. For each: how often we saw it, what the tool does about it, and what is left. Regulators ask for such a
file, and a doctor will ask for it in other words. Writing it showed a gap: nobody had measured what the tool does with **another disease**. A hospital sees
more metastases (daughters of a cancer elsewhere) than gliomas, and on a scan the two can look alike. That is now being measured on 200 patients from Yale
(`other_disease_protocol.md`).

## 13. A scan that is brighter on one side

The receiving coils of a scanner do not hear every part of the head equally well, so one side of the picture can come out brighter. A person looks past it. A network reads
brightness, and this fault did the most harm of the five we tried: at its strongest the tool handed over 71 bad outlines among 189 without a word, instead of 8.

Three remedies are on trial, with the rule for choosing written first (`shading_protocol.md`):

- **Notice it.** A standard program (N4) estimates the smooth pattern of brightness. If the pattern is strong, the tool can warn.
- **Repair it.** Divide the picture by that pattern before the network sees it. The danger: clean pictures may get worse, because the network was trained without this step.
- **Train for it.** A model we trained long ago saw such faults on purpose during training. We now ask whether it holds up better.

- Code: `src/neurovision/data/shading.py`, `scripts/shading_fields.py`, `scripts/shading_effect.py`. Test: `.venv/bin/python -m pytest tests/test_shading.py tests/test_shading_effect.py`
- Check by eye: in the tool's settings `uneven_brightness.caution_above` stays empty until the study is read.

## 14. Two diameters

Ask a radiologist how large a tumour is and the answer is two numbers, such as "43 by 31 mm": the longest line through it on one image, and the longest line across that one. The rules for judging
treatment (RANO) are built on their product. Our tool prints a volume, and nobody can check a volume by eye. A line anybody can check with the ruler of their viewer.

The module measures both lines on an outline. It looks at every slice, takes the two voxels that are farthest apart, then the widest stretch at right angles, and keeps the slice where the product is
largest. A tumour counts as "measurable" when both lines reach 10 mm.

Four questions, fixed before the first diameter was computed (`two_diameters_protocol.md`): do we and the reference agree on "measurable", how many millimetres are we off, can an honest range stand beside
the pair, and which is steadier, the product or the volume?

**What came out.** We and the reference agree on "measurable" in 96 to 100 of 100 adults. In half of the adults both lines are off by less than 2 mm, but one in ten is off by 3 to 16 mm. A range that
keeps its promise in other hospitals is wide: 10 mm down and 14 mm up for the longer line. Product or volume: on one scan neither is better. So the tool will show the pair and the image it was drawn on.

**But a doctor does not use our rule.** In Bern a neuroradiologist wrote down both lines for patients after surgery, and those numbers are public, together with masks from two published programs. Drawn
on those masks, our lines were 5 and 8 mm away from the doctor's longer line. Two outlines can agree to a millimetre and the ruler still say something else. We also learned one rule from it: after
surgery there is a hole where the tumour was, and a line that jumps across the hole is worse than one that stays in the tumour. For treated patients the tool will therefore keep its lines inside.

- Code: `src/neurovision/anatomy/diameters.py`, `scripts/two_diameters.py`, `scripts/expert_ruler.py`. Test: `.venv/bin/python -m pytest tests/test_diameters.py tests/test_two_diameters.py tests/test_expert_ruler.py`
- Check by eye: take the cross of 21 by 11 voxels in `tests/test_diameters.py`, draw it on squared paper and measure it with a ruler.

## Words used above

- **Conformal**: a method that turns any model's output into a range or a threshold with a guarantee, using patients with known
  answers. The guarantee is an average over patients like those, not a promise for one.
- **Exchangeable**: the new patients could have been drawn from the same pot as the old ones. When a hospital, a scanner or a
  definition changes, this fails, and the guarantee with it. Showing where is the subject of the paper.
- **Holm correction**: with 20 comparisons, one looks "significant" by luck. Holm asks for stronger evidence the more
  comparisons are made.
- **Exploratory / registered**: registered means the rule was public before the data were seen. Exploratory means we looked
  first or could have. Both are honest if the label is right.
