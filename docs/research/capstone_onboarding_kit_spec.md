# Capstone spec — site onboarding kit (MasterPlan §B8)

**Status:** APPROVED by the author 2026-12-03 (k ≥ 10; report Markdown only). The §B8 decision (planned for 2027-02-01) is
taken early by the author on 2026-12-03: build the recommended option now, validate later.
**Nothing here enters the paper.** Capstone material only; the paper's claims stay in
`claims_and_evidence.md` as they are.

---

## 1. What it is, in one paragraph

A hospital ("site") that wants to use the segmentation model labels `k` of its own cases and runs one
command. The kit answers four questions with numbers, and writes them on one page:

1. **Does this site look like our training data?** (OOD flag rate, frozen OOD model.)
2. **Does the shipped miss-rate bound hold here?** (Frozen BraTS-val thresholds applied to the site's
   `k` cases: realised miss rate per region with its interval.)
3. **If not, can local recalibration restore it, and at what cost?** (CRC and RCPS thresholds refit on
   the site's cases, with an honest held-out estimate, the feasibility floor, the mask cost, and how
   many more labelled cases would tighten it.) When the floor shows that no threshold can reach α —
   the PED tumour-core case — the kit says so plainly: *recalibration cannot fix this; check whether
   your label definition matches BraTS*.
4. **What refusal gate should this site run?** (Risk-targeted gate refit on the site's cases if `k`
   allows it, else "not enough cases, keep the shipped gate, here is the `k` you would need".)

It reuses only code that already exists and is tested (W2.1, W2.3, W2.4, W3.5, P1.4). It adds no
model, no training and no new statistics.

## 2. Binding constraints (from `CLAUDE.md` and MasterPlan §B3)

- **CLI only.** `app/` is frozen (rule 5): the kit writes files; the tool does not load them.
- **No new dependency.** Python 3.11, the fixed stack. CPU-only analysis; inference via the existing
  `scripts/evaluate.py` (CPU on the Mac, `sw_batch_size=1`, `data.num_workers=0`).
- **No hardcoded paths;** Hydra config under `configs/onboarding/`. Device via `get_device()`.
- **Fit and evaluate never share cases** (rule 7): every "will this hold for your next patient"
  number is cross-fitted inside the site's `k` cases (repeated random splits, as `local_recalibration`
  already does). The thresholds the kit *recommends* are fitted on all `k`; their estimated
  performance always comes from the cross-fit, never from the same cases.
- **Lockbox untouched** until the W3.1 one pass is committed (§B3 rule 3); see §6.
- Each module below is one `py-implementer` invocation from a spec section, then review and
  verification by the main session itself. One module at a time. Never `code-critic`.
- Every module ships with CPU tests on tiny synthetic data (under a second each).

## 3. Inputs

| Input | Form |
|---|---|
| Site cases | BraTS-preprocessed layout (`<case>/image.npy`, `label.npy`, `meta.json`, as `scripts/preprocess.py` writes); `k ≥ 10` labelled cases. The DICOM front end is out of scope for v1 (stated in the report) |
| Model | Config key `model`: `neurovision` (default, the deployed checkpoint) or `nnunet_gatea`. Logits come from `scripts/evaluate.py save_logits=true` for `neurovision`; for nnU-Net, from a predict session (W2.6 format) supplied as a directory |
| Frozen references (read-only) | `results/conformal_v2{,_nnunet}/fits.csv`, `results/risk_gate/fits.csv`, `outputs/ood/model.json` + `thresholds.json`, BraTS-val curves for the comparison column |
| Settings | `alphas: [0.05, 0.10, 0.20]`, `delta: 0.1`, `betas: [0.05, 0.10]`, `regions: [WT, TC, ET]`, `n_splits: 1000`, `seed: 42`, `annotation_minutes_per_case` from the W3.5 protocol's cited source |

## 4. Modules (one `py-implementer` invocation each, in this order)

**M1 `src/neurovision/onboarding/site_cohort.py` — load and validate.** Discover cases; check each has
image, label and logits for the chosen model; label values in the BraTS set, non-empty WT; same case
set across inputs (error on mismatch, never a silent inner join); `k < 10` → refuse with a message.
Builds the loss curves on the extended grid by calling the existing curve extractor (`scripts/conformal.py`
via `conformal_v2`), never re-implementing it. Output: a `SiteCohort` dataclass (case ids, curves per
region, per-case Dice, ENT signal).

**M2 `src/neurovision/onboarding/shift_check.py` — questions 1 and 2.**
(a) OOD: extract features with `neurovision.analysis.ood.extract_features`, score with the frozen
`model.json`, flag with the frozen cuts; report the CAUTION-or-worse rate against the expected 10% on
BraTS val, with an exact binomial interval. (b) Frozen bound: for each region × α, the frozen
BraTS-val CRC and RCPS threshold applied to the site's `k` cases → realised miss rate, bootstrap CI,
verdict by the W2.1 V2 rule (violated / holds / inconclusive). Pure functions over `SiteCohort`.

**M3 `src/neurovision/onboarding/recalibrate.py` — question 3.** Per region × α × guarantee:
(a) the threshold fitted on all `k` (`fit_threshold_crc` / `fit_threshold_rcps`) — the recommendation;
(b) the feasibility floor (smallest achievable adjusted risk; `local_recalibration.min_feasible_k`
and the structural floor) — if α is below the floor at any `k`, verdict **UNRESTORABLE** with the
label-definition sentence; (c) honest estimate: `n_splits` random half-splits of the site's cases,
fit on one half, read the other (reuse `neurovision.analysis.local_recalibration.draw_split` /
`evaluate_split` / `summarise`) → mean held-out risk, MCSE, restoration class by the existing
`classify_restoration`; (d) mask cost (`mask_quality`: precision, Dice, volume ratio vs the 0.5 mask);
(e) "more cases": the smallest `k` at which the W3.5 tables say the cell was restored, quoted as
guidance from the reference cohorts, plus annotation hours via `annotation_minutes_per_case`.

**M4 `src/neurovision/onboarding/site_gate.py` — question 4.** Fit the Learn-then-Test gate on the
site (ENT signal; `neurovision.analysis.risk_gate.fit_ltt`) for each β; cross-fit its coverage and
selective risk with the same split scheme; if infeasible or `k` too small, return
"keep the shipped gate" plus the `k` needed (from the binomial: smallest `n_accepted` whose
Clopper–Pearson upper bound can fall below β with zero failures). ENS-PD only if three members'
logits are supplied (optional; off by default).

**M5 `src/neurovision/onboarding/site_report.py` — the one page.** From the M2–M4 results: a
Markdown page (`site_report.md`) and a machine-readable bundle (`site_thresholds.json`: thresholds to
install, gate λ, provenance, git SHA, hashes of every frozen file read). Fixed section order:
verdict summary (one line per question), the shift check, the bound table, recalibration with cost,
gate, limitations (fixed text: `k` small → intervals wide; cross-fit is not prospective validation;
DICOM front end not covered; not for clinical use). Every number printed from the result objects,
none typed.

**Added 2026-12-31 (kit v5): `src/neurovision/onboarding/label_check.py` — question 6.** Can the site start with the BraTS threshold
fitted at half the promised miss rate, without a local fit? An evidence test on all outlined cases (note 90, C54) raises the alarm
where the promise is broken; the kit's mask-quality rule rejects thresholds that inflate the mask. Section 6 of the report,
`label_check.csv`. Checked on the saved curves of SSA, PED and both lockboxes: miss rates equal the published ones, and ten random
cases give the published alarm shares.

**M6 `scripts/onboard_site.py` + `configs/onboarding/default.yaml` — the one command.** Hydra driver:
M1 → M2 → M3 → M4 → M5, output to `outputs/onboarding/<site_name>/`; refuses a non-empty output dir
unless `overwrite=true`. `--dry-run` prints the plan and the inputs found. Inference is a documented
preceding step (the runbook pattern of `docs/research_docs/lockbox_runbook.md`), not hidden inside.

## 5. Validation (exploratory, capstone only)

- **Bridge (before anything else):** run the kit with `site = SSA` (k = 60) and `site = PED` (k = 99).
  The frozen-bound table must equal the published `results/conformal_v2*/realised.csv` cells (point
  estimates exactly; CIs within bootstrap-order noise, as the lockbox bridge); the OOD flag rate must
  equal `outputs/ood` for those cohorts; the recalibration held-out risk at matching `k` must agree with
  `results/local_recalibration*` / W3.5 within Monte Carlo error. PED TC must come out UNRESTORABLE.
- **Bridge result (2026-12-03, `results/onboarding_bridge/{ssa,ped}/`, kit at `b58b1b7` + message fix):
  PASS.** Frozen-bound tables equal `results/conformal_v2/realised.csv` for `neurovision` on SSA and
  PED in all 18+18 cells (threshold, miss rate, Dice exact; CI ends within 0.0023, bootstrap draw
  order; verdicts identical). OOD scores and flags identical on 60/60 and 99/99 cases (flag rates
  0.60/0.15 SSA, as `outputs/ood/flag_rates.csv`). PED TC UNRESTORABLE at every α with floor
  R_min = 0.356, the paper's PED TC floor. Also UNRESTORABLE: SSA ET at α ≤ 0.10 (R_min 0.113) and PED
  ET at every α (0.296) — model miss floors, so the message was reworded to name both causes (label
  definition, or tissue the model cannot see). Gate: "keep the shipped gate" at both β on both
  cohorts. Run time ≈ 1–1.5 min per site on the Mac (M1 curve extraction dominates).
- **Simulated small sites:** random subsets of SSA and PED at k ∈ {10, 20, 40} (100 draws each):
  how often the kit's recommendation, read on the cases *not* given to it, keeps its promise. This is
  the capstone's main table.
- **Simulated small sites result (2026-12-03, EXPLORATORY; `results/onboarding_sim/`, driver
  `scripts/simulate_onboarding.py`, `neurovision`, 100 draws per k, ~2 min CPU):**
  - **PED TC (label-definition change): never given a threshold.** UNRESTORABLE in 94–100 of 100
    draws at every k and α, NEEDS_MORE_CASES in the rest.
  - **Where restorable, CRC keeps its promise:** mean held-out miss ≤ α in every feasible WT/TC CRC
    cell except SSA TC α 0.05 at k 40 (0.062 ± 0.005, 44 feasible draws).
  - **False "fixable" in truly unrestorable cells, 3–6% of draws:** SSA ET α 0.10 (k 20, 40) and PED ET
    α 0.20 (k 10, 20). Every one of those thresholds missed more than α on held-out cases.
  - **False "unrestorable" at small k:** up to 28% of draws (SSA TC α 0.05, k 10), because the sample
    floor of a few cases can exceed α by chance. Costs a site extra labelling, not a broken promise.
    Candidate v2 fix: say UNRESTORABLE only when a lower confidence bound on the floor exceeds α.
  - **RCPS check is unfair at small held-out n:** SSA k 40 leaves 20 held-out cases, so their mean
    exceeds α often even when the population risk does not (SSA ET α 0.20 and TC α 0.10 "fail" at
    0.25 / 0.20 > δ). PED k 40 (59 held-out) kept every RCPS promise. Also, success is judged only over
    draws the kit accepted, a selection that flatters the calibration set (winner's curse).
  - **Frozen shift check agrees with the full-cohort verdict:** 70–75% at k 10, 81–87% at k 20,
    88–92% at k 40.
- **Kit v2 verdict rule (2026-12-03, `VERDICT_RULE = "v2-floor-ci"`; designed AFTER seeing the v1
  simulation, so SSA/PED no longer test it independently — the lockbox does):** a two-sided WSR
  confidence interval on the floor; UNRESTORABLE only if its lower end > α, FEASIBLE only if the fit
  works and its upper end ≤ α, otherwise NEEDS_MORE_CASES. Re-run (`results/onboarding_sim_v2/`):
  false "fixable" 18 → 0 draws, false "unrestorable" 134 → 0, PED TC still never given a threshold
  (UNRESTORABLE 1262/1800, rest NEEDS_MORE_CASES). Cost: FEASIBLE share in restorable cells 0.27 /
  0.52 / 0.77 → 0.00 / 0.31 / 0.60 at k 10 / 20 / 40. New problem: screening on the same cases used to
  calibrate selects lucky calibration sets, so CRC can break its promise after acceptance — SSA ET
  α 0.20 at k 20: held-out miss 0.241 ± 0.008 on the 22 accepted draws (v1 on all 82: 0.177). RCPS on
  the same 22 draws held (0.156). Judging: cells with < 30 held-out cases not judged; 11 of 12 judged
  cells kept their promise. Bridge (`results/onboarding/bridge_*_v2/`): PED unchanged; SSA 3 cells to
  NEEDS_MORE_CASES (TC α 0.05 CRC; ET α 0.10 both); frozen-bound tables identical.
- **Kit v3: install RCPS, show CRC for reference (2026-12-03, `configs/onboarding/default.yaml`
  `install_guarantee: rcps`).** Why: a site gets one draw of cases, so it needs a per-site
  (high-probability) promise; CRC's is an average over many recalibrations, and the v2 floor screen
  selects lucky calibration sets for CRC. RCPS is unaffected by the screen: its own feasibility check
  equals the floor's upper bound (`min_achievable == floor_hi` on every bridge row), so it remains one
  valid procedure with P(install a threshold whose miss rate > α) ≤ δ per attempt.
  `site_thresholds.json` exposes a threshold only on FEASIBLE RCPS rows (`install: true`); the report
  says which rows to install and shows the floor range. Re-run (`results/onboarding_sim_v3/`,
  `results/onboarding/bridge_*_v3/`): every RCPS cell with ≥ 30 held-out cases kept its promise —
  broken in 0–3% of attempts against δ = 10% (6 cells: SSA k 20 WT/TC/ET α 0.20; PED k 20 WT α 0.20,
  k 40 WT α 0.10/0.20). The five SSA k 40 cells (only 20 held-out cases) read 6–12%, not judged:
  a 20-case mean is too noisy to read a 10% promise. Unrestorable cells given a threshold: 0 of 1800
  draws on PED. At k 10 RCPS never installs (the floor's upper bound cannot fall below α with 10
  cases): a 10-case site is told to label more. Bridge: SSA installs 6 of 9 RCPS cells, PED 3 (WT
  only); frozen-bound tables unchanged.
  - **Site gate never certifiable at k ≤ 40:** always "keep the shipped gate". Expected: zero-failure
    Learn-then-Test needs about 45 accepted cases at β 0.05.
- **Kit v4: no threshold that ruins the mask, and the volume range is checked (2026-12-31, EXPLORATORY; runs
  `results/onboarding/{bridge_ped,bridge_ssa,lockbox_ssa35,lockbox_ucsf}_v4/` at `7d56868` or later).** Why: a bound on
  MISSED tumour can be met by drawing nearly everything. v3 recommended whole tumour at α 0.05 on PED with a mask 4.3
  times too large (Dice 0.37). Now a FEASIBLE RCPS row is installed only if the mask's median Dice is at least 0.70 and
  its median volume 0.75 to 1.25 times the reference; the report names what it held back and why, and shows the over-draw rate.
  - **Effect:** held back 2 of 3 rows on PED, 2 of 6 on SSA, 3 of 5 on the BraTS-Africa lockbox, 1 of 7 on UCSF-PDGM. What is
    left has a median Dice of 0.85 to 0.95 and a volume of 0.84 to 1.17 times the reference.
  - **Volume range (new section 5):** the shipped 90% range covered 80, 41 and 77 of 99 children (WT, TC, ET): VIOLATED, and
    the kit says "use the local range" for WT and "print no range" for the other two. On the three adult cohorts it is kept,
    but **they are part of its fit**, so that is no evidence for it. PED is the only cohort here outside the fit; its counts
    equal those of the separate analysis (note 85).
  - **Unchanged:** every threshold, verdict, gate and shift number of v3 on PED (CSV files byte-identical, or equal but for
    the new column).
  - **Limits:** the mask condition is read on the same k cases as the threshold, and the RCPS promise was not derived with
    that filter. The local range is a refitted "band"; the volume study measured the simpler symmetric form for local cases.
    The small-site simulation still counts every FEASIBLE row as installed.
- **Lockbox as a simulated site:** only after the W3.1 one pass is committed, with the kit's code
  frozen at a tag before the run. Labelled exploratory; it adds nothing to the W3.1 confirmatory result.
  **Done 2026-12-22 (note 82).** Runs end to end in 35 s and finds the tumour-core violation. To fix in the
  capstone: (1) "install" must also require a usable mask, since two of the five recommended thresholds
  drop median Dice to about 0.6; (2) print the median volume ratio in the shipped-bound table, not the mean.

## 6. Out of scope (v1)

DICOM front end; new models; retraining or fine-tuning; any `app/` screen; prospective validation;
automatic installation of thresholds into the tool.

## 7. Cost

6 modules ≈ 6 `py-implementer` rounds; bridge ≈ 1 h CPU (curves from saved logits; SSA/PED logits on
disk, zero inference); simulated-site table ≈ 2 h CPU. No GPU.

## 8. Author decisions on approval

1. Approve this spec (or edit it).
2. `k` minimum = 10? (Below 10, CRC at α = 0.10 is infeasible by construction: (n·0 + 1)/(n + 1) > 0.10
   for n < 9.)
3. Report format: Markdown only, or also a static HTML page?
