"""M4 of the site onboarding kit: should this site use its own refusal gate?

Background for a reader new to selective prediction. The refusal gate looks at one number per
case (here ENT, the mean entropy of the predicted tumour; higher = the model is less sure). A case
is ACCEPTED when its ENT is at or below a threshold `lam`, and REFUSED otherwise. A mask is
"unusable" when Dice < 0.7 for the whole tumour or the tumour core. The goal is that among the
accepted cases the unusable fraction (the "selective risk") stays <= `beta`.

Learn-then-Test (LTT, `neurovision.analysis.risk_gate.fit_ltt`) picks `lam` so that this holds
with probability >= 1 - delta. With few labelled cases LTT often cannot certify any threshold
("infeasible"); then the site should keep the shipped gate (fitted on BraTS validation).

Nothing is re-implemented: fitting, applying and intervals all come from `risk_gate`; the
unusable label comes from `scripts/risk_gate.py::unusable_labels`.

Public API:
    site_gate(cohort, ...) -> DataFrame, one row per beta.
    site_gate_cases(cohort, dice_bar) -> DataFrame (case_id, ENT, unusable) for the report.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from neurovision.analysis.risk_gate import (
    apply_gate,
    binomial_pvalue,
    clopper_pearson,
    fit_ltt,
)
from neurovision.onboarding.site_cohort import SiteCohort, _load_script

logger = logging.getLogger(__name__)

_MAX_K_NEEDED = 100_000  # safety stop for the search loop (beta/delta absurdly small)


def _unusable(cohort: SiteCohort, dice_bar: float) -> np.ndarray:
    """Bool `(k,)` array in `cohort.case_ids` order: True where the mask is unusable.

    Uses the protocol's own labeller (dice_WT < bar or dice_TC < bar; NaN counts as unusable).
    """
    risk_script = _load_script("risk_gate")
    labels = risk_script.unusable_labels(cohort.dice, dice_bar)
    return labels.loc[list(cohort.case_ids)].to_numpy(dtype=bool)


def site_gate_cases(cohort: SiteCohort, dice_bar: float = 0.7) -> pd.DataFrame:
    """Per-case gate inputs, for the report.

    Args:
        cohort: The validated site cohort.
        dice_bar: A mask is unusable if WT or TC Dice is below this.

    Returns:
        DataFrame with columns `case_id`, `ENT` (+inf = always refused) and `unusable` (bool),
        one row per case in `cohort.case_ids` order.
    """
    return pd.DataFrame(
        {
            "case_id": list(cohort.case_ids),
            "ENT": cohort.ent.loc[list(cohort.case_ids)].to_numpy(dtype=float),
            "unusable": _unusable(cohort, dice_bar),
        }
    )


def k_needed_zero_failures(beta: float, delta: float) -> int:
    """Smallest number of accepted cases n whose zero-failure bound certifies risk <= beta.

    With 0 unusable among n accepted, the one-sided Clopper-Pearson upper bound at confidence
    1 - delta is 1 - delta**(1/n); it is <= beta exactly when P(Binomial(n, beta) <= 0) =
    (1 - beta)**n <= delta, which is LTT's p-value, so `binomial_pvalue` is used directly.
    """
    for n in range(1, _MAX_K_NEEDED + 1):
        if binomial_pvalue(0, n, beta) <= delta:
            return n
    raise ValueError(f"no n <= {_MAX_K_NEEDED} certifies beta={beta}, delta={delta}")


def _shipped_lambda(shipped_fits_csv: Path, pipeline: str, beta: float) -> tuple[bool, float]:
    """Reads the shipped gate (feasible, lam) for one pipeline and beta from `fits.csv`."""
    fits = pd.read_csv(shipped_fits_csv)
    rows = fits[(fits["pipeline"] == pipeline) & np.isclose(fits["beta"].astype(float), beta)]
    if len(rows) != 1:
        raise ValueError(
            f"{shipped_fits_csv}: expected exactly one row for pipeline={pipeline!r}, "
            f"beta={beta}, found {len(rows)}."
        )
    feasible = str(rows["feasible"].iloc[0]).lower() == "true"
    return feasible, float(rows["lam"].iloc[0])


def site_gate(
    cohort: SiteCohort,
    *,
    betas: Sequence[float] = (0.05, 0.10),
    delta: float = 0.1,
    dice_bar: float = 0.7,
    n_splits: int = 1000,
    calib_frac: float = 0.5,
    seed: int = 42,
    shipped_fits_csv: Path | None = None,
    pipeline: str = "NV-ENT",
) -> pd.DataFrame:
    """Fits, cross-checks and compares a site-specific refusal gate, one row per beta.

    Columns (prefix `site_` = fitted on all k cases; `cv_` = random-split estimate;
    `shipped_` = the shipped BraTS gate applied verbatim to this site):
        beta, k, k_unusable_all,
        site_feasible, site_lam, site_coverage, site_n_accepted, site_k_unusable,
        site_calib_risk (risk on the cases it was fitted on: optimistic, not a guarantee),
        cv_frac_feasible, cv_coverage, cv_risk, cv_frac_risk_ok,
        shipped_lam, shipped_coverage, shipped_risk, shipped_cp_lo, shipped_cp_hi,
        shipped_verdict, recommendation, k_needed.

    Cross-fit: `n_splits` random splits; the gate is fitted on `calib_frac` of the cases and the
    frozen lambda is applied to the rest. `cv_coverage` / `cv_risk` are means over splits whose
    fit was feasible (an infeasible split has no gate to apply); `cv_risk` also skips splits that
    accepted nothing. `cv_frac_risk_ok` = share of those scored splits with held-out risk <=
    beta. The same random splits are reused for every beta. This is a retrospective estimate,
    not prospective validation.

    Recommendation: "use site gate" iff the all-k fit is feasible and `cv_risk` <= beta, else
    "keep the shipped gate".

    `k_needed` (rough guide): the smallest accepted-case count whose zero-failure
    Clopper-Pearson bound is <= beta at confidence 1 - delta (`k_needed_zero_failures`), divided
    by the site's acceptance fraction and rounded up. Acceptance fraction = site_n_accepted / k
    if the site fit is feasible, else the share accepted by the smallest candidate gate (the
    first LTT step, target coverage 0.5). Even a perfect gate needs that many accepted cases,
    so real needs are larger; NaN if the fraction is 0.

    Args:
        cohort: Validated site cohort (`ent`, `dice`).
        betas: Selective-risk targets.
        delta: LTT failure probability (0.1, as in the shipped fits).
        dice_bar: Unusable if WT or TC Dice < this.
        n_splits: Number of random calibration/held-out splits.
        calib_frac: Fraction of cases used to fit in each split.
        seed: Seed for the single `default_rng`.
        shipped_fits_csv: `results/risk_gate/fits.csv`; skip the shipped-gate columns if None.
        pipeline: Row of the shipped fits to use ("NV-ENT", "NN-ENT").

    Returns:
        One-row-per-beta DataFrame as described above.
    """
    cases = site_gate_cases(cohort, dice_bar)
    scores = cases["ENT"].to_numpy(dtype=float)  # +inf stays +inf: always above every lambda
    unusable = cases["unusable"].to_numpy(dtype=bool)
    k = len(cases)
    n_calib = int(round(calib_frac * k))
    if not (1 <= n_calib < k):
        raise ValueError(f"calib_frac={calib_frac} leaves an empty split for k={k}.")

    # One generator, splits drawn once so every beta is judged on the same splits.
    rng = np.random.default_rng(seed)
    splits = [rng.permutation(k) for _ in range(n_splits)]

    rows: list[dict[str, float | int | bool | str]] = []
    for beta in betas:
        # (a) fit on all k cases, called the way scripts/risk_gate.py calls it.
        fit = fit_ltt(scores, unusable, beta, delta)

        # (b) cross-fit: fit on part of the cases, test the frozen lambda on the rest.
        n_feasible = 0
        coverages: list[float] = []
        risks: list[float] = []
        for perm in splits:
            cal, held = perm[:n_calib], perm[n_calib:]
            split_fit = fit_ltt(scores[cal], unusable[cal], beta, delta)
            if not split_fit.feasible:
                continue
            n_feasible += 1
            app = apply_gate(scores[held], unusable[held], split_fit.lam, beta)
            coverages.append(app.coverage)
            if app.n_accepted > 0:
                risks.append(app.selective_risk)
        cv_risk = float(np.mean(risks)) if risks else math.nan
        row: dict[str, float | int | bool | str] = {
            "beta": beta,
            "k": k,
            "k_unusable_all": int(unusable.sum()),
            "site_feasible": fit.feasible,
            "site_lam": fit.lam,
            "site_coverage": fit.n_accepted / k if fit.feasible else math.nan,
            "site_n_accepted": fit.n_accepted,
            "site_k_unusable": fit.k_unusable,
            "site_calib_risk": fit.calib_selective_risk,
            "cv_frac_feasible": n_feasible / n_splits if n_splits else math.nan,
            "cv_coverage": float(np.mean(coverages)) if coverages else math.nan,
            "cv_risk": cv_risk,
            "cv_frac_risk_ok": (float(np.mean(np.array(risks) <= beta)) if risks else math.nan),
        }

        # (c) shipped gate, lambda applied verbatim to every site case.
        shipped = {
            "shipped_lam": math.nan,
            "shipped_coverage": math.nan,
            "shipped_risk": math.nan,
            "shipped_cp_lo": math.nan,
            "shipped_cp_hi": math.nan,
            "shipped_verdict": "not_requested",
        }
        if shipped_fits_csv is not None:
            ship_feasible, ship_lam = _shipped_lambda(Path(shipped_fits_csv), pipeline, beta)
            if not ship_feasible:
                shipped["shipped_verdict"] = "gate_infeasible"
            else:
                app = apply_gate(scores, unusable, ship_lam, beta)
                lo, hi = clopper_pearson(app.k_unusable_accepted, app.n_accepted)
                shipped.update(
                    shipped_lam=ship_lam,
                    shipped_coverage=app.coverage,
                    shipped_risk=app.selective_risk,
                    shipped_cp_lo=lo,
                    shipped_cp_hi=hi,
                    shipped_verdict=app.verdict,
                )
        row.update(shipped)

        # (d) recommendation and the rough label count needed.
        use_site = fit.feasible and cv_risk <= beta  # NaN comparison is False -> keep shipped
        row["recommendation"] = "use site gate" if use_site else "keep the shipped gate"
        accept_frac = (
            fit.n_accepted / k
            if fit.feasible
            else (fit.steps[0].n_accepted / k if fit.steps else 0)
        )
        row["k_needed"] = (
            math.ceil(k_needed_zero_failures(beta, delta) / accept_frac)
            if accept_frac > 0
            else math.nan
        )
        rows.append(row)
        logger.info("site gate beta=%.2f: %s", beta, row["recommendation"])
    return pd.DataFrame(rows)
