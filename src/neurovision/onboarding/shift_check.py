"""M2 of the site onboarding kit: is this site shifted, and does the frozen bound still hold?

Two questions, both answered with FROZEN BraTS-val artefacts. Nothing is fitted on the site's
data here (fitting is M3's job), so the answers cannot be flattered by the site's own labels.

(a) `ood_check`: scores every site case with the frozen OOD model and cuts, then compares the
    CAUTION-or-worse and REFUSE rates with what BraTS val gave by construction (10% and 2%).
(b) `frozen_bound_check`: applies the frozen BraTS-val conformal threshold to the site's cases and
    reports the realised miss rate, bootstrap CI, mask quality and verdict, using the same
    functions as `scripts/lockbox_apply.py` (conformal_v2's `evaluate_cell` / `cell_verdict`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.analysis.ood import OODModel, extract_features, flag, ood_scores
from neurovision.analysis.risk_gate import clopper_pearson
from neurovision.inference.gatekeeper import Decision
from neurovision.onboarding.site_cohort import SiteCohort, _load_script

logger = logging.getLogger(__name__)

# conformal_v2 provides threshold_lookup, evaluate_cell and cell_verdict (loaded by path because
# scripts/ is not a package, exactly as scripts/lockbox_apply.py does).
_V2 = _load_script("conformal_v2")

# conformal_v2.cell_verdict applies the "shifted cohort" rule (VIOLATED / holds / inconclusive
# from the bootstrap CI) to every cohort name except the literal "test". A site is never "test".
_VERDICT_COHORT = "site"
_COHORT_NAME = "site"
# Identical to results/conformal_v2/realised.csv.
_REALISED_COLUMNS = [
    "model",
    "cohort",
    "region",
    "alpha",
    "guarantee",
    "empty",
    "grid",
    "threshold",
    "verdict",
    "mean_miss_rate",
    "n",
    "n_excluded_empty",
    "ci_lo",
    "ci_hi",
    "precision_mean",
    "precision_median",
    "precision_n_nan",
    "dice_mean",
    "dice_median",
    "dice_n_nan",
    "volume_ratio_mean",
    "volume_ratio_median",
    "volume_ratio_n_nan",
]


@dataclass(frozen=True, eq=False)
class OODCheck:
    """Result of `ood_check`.

    Attributes:
        table: One row per case: `case_id`, `ood_score`, `flag` (a `Decision` value string).
        summary: `n`; for each of `caution` and `refuse`: `<name>_rate` (CAUTION-or-worse /
            REFUSE rate), `<name>_ci_lo`, `<name>_ci_hi` (exact Clopper-Pearson),
            `<name>_expected`, `<name>_verdict`; plus `caution_cut`, `refuse_cut`,
            `model_sha256` and `thresholds_sha256`.
    """

    table: pd.DataFrame
    summary: dict[str, Any]


def _sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rate_verdict(lo: float, hi: float, expected: float) -> str:
    """Compares an observed-rate interval with the rate BraTS val gave.

    Returns:
        "higher than BraTS val" if the whole interval is above `expected`; "consistent" if the
        interval contains it; "lower" otherwise (the whole interval is below).
    """
    if lo > expected:
        return "higher than BraTS val"
    if lo <= expected <= hi:
        return "consistent"
    return "lower"


def ood_check(
    site_dir_prep: Path,
    case_ids: Sequence[str],
    model_json: Path,
    thresholds_json: Path,
    *,
    expected_caution_rate: float = 0.10,
    expected_refuse_rate: float = 0.02,
    conf: float = 0.95,
) -> OODCheck:
    """Scores a site's cases with the frozen OOD model and compares flag rates with BraTS val.

    Nothing is fitted: the model and the CAUTION/REFUSE cut points are read from disk as frozen.
    On BraTS val the cuts flag 10% (CAUTION or worse) and 2% (REFUSE) by construction, so a site
    whose rate is clearly higher looks different from BraTS val to the input statistics.

    Args:
        site_dir_prep: Directory holding `<case_id>/image.npy`, each `(C, D, H, W)`.
        case_ids: Cases to score, in the order the table should list them.
        model_json: Frozen `OODModel.to_dict()` JSON (`outputs/ood/model.json`).
        thresholds_json: Frozen cuts JSON with `caution_cut` and `refuse_cut`.
        expected_caution_rate: CAUTION-or-worse rate on BraTS val.
        expected_refuse_rate: REFUSE rate on BraTS val.
        conf: Confidence level of the exact Clopper-Pearson intervals.

    Returns:
        An `OODCheck`.

    Raises:
        ValueError: `case_ids` is empty.
    """
    if len(case_ids) == 0:
        raise ValueError("ood_check: case_ids is empty.")
    model = OODModel.from_dict(json.loads(Path(model_json).read_text()))
    cuts = json.loads(Path(thresholds_json).read_text())
    caution_cut, refuse_cut = float(cuts["caution_cut"]), float(cuts["refuse_cut"])

    # One case at a time, memory-mapped: a site cohort of full volumes would not fit in RAM.
    rows = []
    for case_id in case_ids:
        image = np.load(Path(site_dir_prep) / case_id / "image.npy", mmap_mode="r")
        rows.append(extract_features(np.asarray(image)))
    scores = ood_scores(model, pd.DataFrame(rows))
    flags = flag(scores, caution_cut, refuse_cut)

    table = pd.DataFrame(
        {"case_id": list(case_ids), "ood_score": scores, "flag": [str(f) for f in flags]}
    )
    n = len(table)
    # "CAUTION or worse" means anything that is not PROCEED.
    n_caution = int((table["flag"] != Decision.PROCEED.value).sum())
    n_refuse = int((table["flag"] == Decision.REFUSE.value).sum())

    summary: dict[str, Any] = {"n": n}
    for name, count, expected in (
        ("caution", n_caution, expected_caution_rate),
        ("refuse", n_refuse, expected_refuse_rate),
    ):
        lo, hi = clopper_pearson(count, n, conf)
        summary[f"{name}_rate"] = count / n
        summary[f"{name}_ci_lo"] = lo
        summary[f"{name}_ci_hi"] = hi
        summary[f"{name}_expected"] = expected
        summary[f"{name}_verdict"] = _rate_verdict(lo, hi, expected)
    summary["caution_cut"] = caution_cut
    summary["refuse_cut"] = refuse_cut
    summary["model_sha256"] = _sha256_file(Path(model_json))
    summary["thresholds_sha256"] = _sha256_file(Path(thresholds_json))
    logger.info(
        "ood_check: n=%d, caution-or-worse %.3f (%s), refuse %.3f (%s).",
        n,
        summary["caution_rate"],
        summary["caution_verdict"],
        summary["refuse_rate"],
        summary["refuse_verdict"],
    )
    return OODCheck(table=table, summary=summary)


def frozen_bound_check(
    cohort: SiteCohort,
    fits_csv: Path,
    *,
    alphas: Sequence[float],
    guarantees: Sequence[str] = ("crc", "rcps"),
    n_boot: int = 10000,
    seed: int = 42,
) -> pd.DataFrame:
    """Applies the frozen BraTS-val conformal thresholds to a site's cases. Nothing is fitted.

    Args:
        cohort: The validated site cohort (`neurovision.onboarding.site_cohort`).
        fits_csv: Frozen `fits.csv` (`results/conformal_v2/fits.csv`, or the nnU-Net one).
            Only its `extended`-grid rows for `cohort.model` are used.
        alphas: Risk levels to report; each must exist in the frozen fits.
        guarantees: Which thresholds to apply, any of "crc", "rcps".
        n_boot: Bootstrap resamples for the miss-rate CI.
        seed: Seed of the one bootstrap generator, advanced across rows in table order.

    Returns:
        One row per region x alpha x guarantee, columns identical to
        `results/conformal_v2/realised.csv` (`cohort` is "site"). A cell whose frozen fit was
        infeasible has `verdict == "infeasible"` and no numbers: there is no threshold to apply.

    Raises:
        ValueError: A requested cell has no row in the frozen fits for `cohort.model`.
    """
    fits = pd.read_csv(fits_csv)
    fits = fits[(fits["model"] == cohort.model) & (fits["grid"] == "extended")]
    lookup = _V2.threshold_lookup(fits)
    # The empty-reference convention is frozen with each fit and applied verbatim.
    meta = {
        (r.model, r.region, float(r.alpha), r.guarantee): (str(r.empty), str(r.grid))
        for r in fits.itertuples(index=False)
    }
    generator = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for region, curves in cohort.curves.items():
        for alpha in alphas:
            for guarantee in guarantees:
                key = (cohort.model, region, float(alpha), guarantee)
                if key not in lookup:
                    raise ValueError(f"frozen fits {fits_csv} have no extended-grid row for {key}.")
                empty, grid = meta[key]
                tau = lookup[key]
                base = {
                    "model": cohort.model,
                    "cohort": _COHORT_NAME,
                    "region": region,
                    "alpha": float(alpha),
                    "guarantee": guarantee,
                    "empty": empty,
                    "grid": grid,
                }
                if tau is None:
                    rows.append({**base, "threshold": float("nan"), "verdict": "infeasible"})
                    continue
                res = _V2.evaluate_cell(
                    curves, tau, empty=empty, n_boot=n_boot, generator=generator
                )
                verdict = _V2.cell_verdict(
                    _VERDICT_COHORT,
                    res["mean_miss_rate"],
                    res["ci_lo"],
                    res["ci_hi"],
                    float(alpha),
                )
                rows.append({**base, "threshold": tau, **res, "verdict": verdict})
    return pd.DataFrame(rows, columns=_REALISED_COLUMNS)
