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
