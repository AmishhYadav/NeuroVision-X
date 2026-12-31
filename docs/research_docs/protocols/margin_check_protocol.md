# What should a new hospital do with a few outlined cases: check, or refit? (EXPLORATORY)

**Written:** 2026-12-31 (IST), before its script exists and before any check on a few cases was computed.
**Label:** exploratory; every cohort here has been read before. Not deposited; the order rests on the public repository.

**Why.** Note 89 found that the ordinary threshold fitted at half the promised level ("the margin") keeps the promise in most cells of
a new hospital without any local data, and that it fails for paediatric tumour core, where the label means something else. The paper
now advises: use the margin, then "check it on a few outlined local cases". It does not say how many, nor what such a check can show.

**Already seen.** The full-cohort miss rate of the margin in every cell (`results/unlabelled_site/posthoc_margin.csv`), the refit with
k outlined cases on SSA and PED (note 74), and that the onboarding kit's rule never gave paediatric core a threshold from 10 cases on.
**Not seen:** any test on k cases at the margin's threshold.

## What a few cases can show at all (arithmetic, not a result)

A miss rate lies between 0 and 1. Suppose nothing at all is missed in k cases. A true mean of alpha can still produce that with
probability (1 - alpha)^k. To confirm "at most alpha" with 90% confidence therefore takes at least 45, 22 and 11 cases for alpha 0.05,
0.10 and 0.20, whatever the method. A large failure needs far fewer. So a few cases can refute a promise, not confirm it.

## Method

Three models, four hospitals (SSA 60, PED 99, BraTS-Africa held out 34, UCSF-PDGM 235), three regions, alpha 0.05, 0.10, 0.20. WT and
TC are the main regions. Saved curves only.

1. **Draws.** 1,000 random orders of each hospital's cases per region (seed 42), the same for all models and levels. The first k are
   the outlined ones, k = 3, 5, 10, 15, 20. All others are held out and are the only ones a result is read on.
2. **The margin:** the CRC threshold of the 187 BraTS validation cases at alpha / 2.
3. **The alarm.** With x_1 ... x_k the miss rates of the outlined cases at the margin's threshold:
   E = average over 21 equally spaced bets b from 0 to 1/alpha of the product over i of (1 + b (x_i - alpha)). Alarm if E >= 10.
   If the true mean is at most alpha, E is at most 1 on average, so a false alarm has probability at most 10% (Markov). The order of
   the cases does not matter.
4. **Three ways to act:**
   - **margin:** its threshold, no outline used;
   - **check:** the margin unless there is an alarm; after an alarm the CRC threshold of the k cases, and no promise if none exists;
   - **refit:** the CRC threshold of the k cases; no promise if none exists.

**Checks before anything is read:** the margin's miss rate on all cases must equal the published row; the refit's mean held-out miss
rate on SSA and PED must agree with note 74 within four Monte Carlo standard errors where both have at least 900 usable draws.

## Readings

Per cell, k and way: share of draws with a threshold; mean held-out miss rate over those draws; median over draws of the held-out
median Dice and volume ratio. A way **works** in a cell if at least 90% of draws have a threshold and the mean miss rate is at most
alpha (the rule of note 74). Per cell and k also the share of draws with an alarm.

Cells are grouped by the margin's full-cohort miss rate: **label changed** (PED TC), **holds** (at most alpha), **small failure** (above
alpha, not PED TC). Counts and expectations use WT and TC; ET is listed only. Where no margin exists, because a model misses more than
alpha / 2 at its lowest threshold, there is nothing to check: such a cell is marked and left out of every count, for all three ways.

## Expected

1. With 5 outlined cases the alarm sounds in at least 90% of draws in every PED TC cell that has a margin.
2. Where the margin holds, it sounds in at most 10% of draws, at every k (the theory says so).
3. Small failures stay unseen: fewer than 25% alarms with 20 cases.
4. The check works in at least as many WT and TC cells outside PED TC as the margin alone, at every k.
5. With 5 cases refit works in no cell at alpha 0.05 or 0.10 (no threshold can exist below 19 and 9 cases). With 20 cases its median
   Dice is lower than the check's in most WT and TC cells where both work.

A prediction that fails is reported as failed.

## What follows from it

If 1, 2 and 4 hold, the advice to a new site becomes: outline 5 cases to check the label, not 15 to 40 to refit, and collect 11, 22 or
45 only if the promise itself must be confirmed. It stays advice from cohorts already read; the sealed Warsaw cohort asks about the
margin (question A5), not about this check.

## Outputs

`outputs/margin_check/` mirrored to `results/margin_check/`: `alarms.csv`, `ways.csv`, `summary.json`.

## Result (2026-12-31, note 90, claim C54)

Script `e048d92`, committed before its run. The margin equals all 108 published cells; the refit agrees with note 74 in 49 comparable
pairs (largest difference 3.2 standard errors). A second program written from this file, with its own random draws, agrees in 176 cells.

| Outlined cases | 3 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| Alarm where the label changed, lowest to highest of 8 cells | 48 to 82% | 80 to 96% | 99 to 100% | 100% | 100% |
| False alarm where the margin holds, highest of 56 cells | 0.7% | 0.4% | 0.4% | 0.4% | 0.1% |
| Alarm at a small failure, highest of 4 cells | 1.0% | 0.9% | 0.6% | 0.5% | 0.4% |
| Works, of 60 cells: margin / check / refit | 56 / 56 / 0 | 56 / 56 / 13 | 56 / 56 / 23 | 56 / 56 / 32 | 56 / 56 / 39 |

Expectation 1 **failed**: with 5 cases the alarm reached 90% in 5 of the 8 cells, not in all; 10 cases are needed. Expectations 2, 3, 4
and 5 came true. The condition "1, 2 and 4" is therefore not met for 5 cases, and the advice says 10.

