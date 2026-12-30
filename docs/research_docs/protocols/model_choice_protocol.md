# Which model should the tool run? Selection rule, written before any ensemble was scored

**Written:** 2026-12-22. **Status:** EXPLORATORY (MasterPlan §B3 rule 4: labelled before it is run). Not a
registered analysis, not a paper endpoint. It decides one engineering question: which model the clinical
tool deploys.

## What was already known when this was written

- Both single models' per-case scores on every cohort (notes 47–79). nnU-Net leads on BraTS test, SSA and
  PED whole tumour.
- Read today, before this file: on UCSF-PDGM (W3.1b) nnU-Net scores *below* `neurovision` on TC (0.680 vs
  0.791) and ET (0.685 vs 0.819). The cause is patients whose reference has no tumour core: nnU-Net
  marks a core in 53 of 71 (median 4.7 cm³), `neurovision` in 24 of 71 (median 0.2 cm³).
- **No ensemble or combined mask of any kind has been scored on any cohort.**

## Candidates (fixed)

All from saved logits, no inference. Probabilities are sigmoids; the project's default post-processing
(threshold 0.5, components under 50 voxels removed, nesting enforced) is applied to every candidate.

| Name | Definition |
|---|---|
| NV | `neurovision` seed 42, the model deployed today |
| NN | nnU-Net (Gate A, mirroring on) |
| NV3 | mean probability of `neurovision` seed 42, seed 43, heavy-augmentation |
| ENS2 | mean probability of NV and NN, equal weights |
| ENS4 | mean of NV3 and NN, equal weights |
| VETO | NN's mask, with TC and ET cleared when NV's own mask has no TC |

No weight, threshold or component size is tuned.

## Cohorts

Used for the choice: BraTS test (189), UCSF-PDGM (235), SSA (60), SSA lockbox (34).
Reported, not used: BraTS val (187; checkpoints were selected on it) and PED (99; the tool refuses children).

## Rule

1. **Eligible** if mean Dice is no more than 0.01 below NV in every one of the 12 cells
   (4 cohorts × WT, TC, ET).
2. Among eligible candidates, take the highest score, where score = mean over the 4 cohorts of the mean
   Dice over WT, TC and ET.
3. Within 0.002 of the best, take the candidate that runs fewer networks.
4. If the winner cannot segment a study on the author's Mac (CPU) in 15 minutes or less, take the next one.

## What this cannot say

The lockbox cohorts were already read once for the registered analysis. Using them here to choose a model
means they are no longer untouched data **for the chosen model**. The registered lockbox results (C42, C43)
concern the three registered models and are not affected. If a combined model is deployed, its conformal
thresholds and gate cut-points must be refitted on val before the tool shows them: the existing ones
belong to NV.

## Result (2026-12-22, same day, after the rule above was committed as `2d18de6`)

**The rule keeps `neurovision` in the tool.** It is the only eligible candidate.

| Candidate | Score (mean of 4 cohorts) | Worst cell against NV | Eligible (≥ −0.01) |
|---|---|---|---|
| **NV** | 0.8539 | 0 | **yes** |
| NN | 0.8482 | −0.134 (UCSF ET) | no |
| NV3 | 0.8575 | −0.019 (UCSF TC) | no |
| ENS2 | 0.8579 | −0.086 (UCSF TC) | no |
| ENS4 | 0.8613 | −0.089 (UCSF TC) | no |
| VETO | **0.8674** | −0.017 (UCSF ET; paired CI [−0.043, +0.007]) | no |

- Without UCSF-PDGM the answer would have been different: nnU-Net leads `neurovision` in 8 of the other 9
  cells (all except SSA ET). The floor in step 1 decides, not the score.
- **VETO has the best score and fails the floor by 0.007.** It is the candidate to test next, but no
  untouched adult cohort is left to test it on. It is not adopted: relaxing the floor after seeing the
  number would make the rule worthless.
- Step 4 (CPU time) was not reached, so nnU-Net's time per study on the Mac is still unmeasured.
- The deployed conformal thresholds, SegQC model and gate cut-points stay valid because the model stays.

**Scoring check.** The first version of the scorer nested regions by intersection and filtered components
per channel; it disagreed with the stored per-case Dice and was discarded. The version used here calls the
project's own `remove_small_components` and `enforce_nesting`. Against the stored per-case files the largest
difference is 0.0009 (fp16 rounding of the logits).

Files: `results/model_choice/` (`rule.csv`, `summary.csv`, `per_case.csv`, `empty_reference_ucsf.csv`,
`false_core_summary.csv`; the scripts are stored beside them as `.txt`). Reading: note 80, claim C44.

**Added 2026-12-31: step 4, measured.** nnU-Net (Gate A, mirroring on) needs 201 s for one study on the author's Mac
(CPU, 6 threads, 3.7 GiB), and 24 s without mirroring, once its 3D convolutions are computed in slabs
(`src/neurovision/inference/slab_conv.py`); without them the 16 GB Mac only swaps. Run inside one Python process with
nnU-Net's own predictor it gives the Kaggle GPU result: largest probability difference 0.002, at most 3 voxels different
per region (BraTS2021_00060). `neurovision` needs 82 s, so VETO would take about five minutes and passes step 4 as well.
This changes nothing in the result above; it means the time limit will not decide the next comparison.
