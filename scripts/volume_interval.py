"""Hydra entry point: a tumour volume with an interval, and what counts as a change (exploratory).

The model reports a volume. This script asks whether that number can carry an interval that
contains the expert's volume as often as promised, where the promise breaks, and how far one
patient's volume moves when only the image changes.

No inference: it reads saved volume tables and per-case curves (plus, optionally, the saved
real-DICOM masks). Before anything is written it checks that the volume tables and the curves
describe the same patients with the same reference voxels, and that the volume tables replayed
the published Dice.

Protocol: docs/research_docs/protocols/volume_interval_protocol.md (binding; read it first).

Run:  python scripts/volume_interval.py
Then: python scripts/sync_results.py   (mirrors outputs/volume_interval/ into results/)
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty.conformal import load_curves_npz
from neurovision.uncertainty.volume_interval import (
    OFFSET_CM3,
    TOLERANCE_CM3,
    BandFit,
    RatioFit,
    band_errors,
    band_interval,
    band_limits,
    band_quantile,
    clopper_pearson,
    covered,
    fit_band,
    fit_ratio,
    log_volume,
    ratio_errors,
    ratio_interval,
    ratio_limits,
    ratio_quantiles,
    widest_band,
    widest_ratio,
    width_factor,
)
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_PROTOCOL = "docs/research_docs/protocols/volume_interval_protocol.md"

_METHODS = ("ratio", "band")
_FALLBACK_METHOD = "ratio"
_VERDICT_IN_FIT = "in fit"
_REFERENCE_MATCH_TOL = 1e-6  # reference volume x 1000 must be this close to a whole voxel count
_VOXELS_PER_CM3 = 1000.0  # every cohort has 1 mm3 voxels
_NARROW_WIDTH = 1.40  # width factor reported as "narrow" (the RANO progression ratio)
_PROGRESSION_RATIO = 1.40  # RANO 2.0 volume cut-offs, used here only as a yardstick
_RESPONSE_RATIO = 0.35
_MIN_CLEAN_CM3 = 0.5  # ratios are read only where the first volume is at least this big
_PURPOSE_LOCAL = 20  # stream tag of the F4 draws; other scripts use 0-13
_MASK_NAME = "atlas_space_mask.nii.gz"
_ARMS = ("deployed", "override")
# Class map of the saved masks: 1 = necrotic core, 2 = oedema, 3 = enhancing tumour.
_REGION_CLASSES = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}


def _load_script(name: str) -> Any:
    """Loads `scripts/<name>.py` by path (scripts/ is not a package); reuses a loaded copy."""
    key = f"{name}_script"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _REPO_ROOT / "scripts" / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError(f"volume_interval: cannot import scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


_cd = _load_script("conformal_calibration_draw")  # paths, git sha
_ts = _load_script("conformal_two_sided")  # ladder file finder, file hashes
_v2 = _load_script("conformal_v2")  # re-split permutations

_resolve = _cd._resolve
_rel = _cd._rel
git_sha = _cd.git_sha


# ---------------------------------------------------------------------------
# Loading and the hard check
# ---------------------------------------------------------------------------


@dataclass
class CohortData:
    """Volumes (cm3) of one model on one cohort, cases sorted by id.

    Attributes:
        case_ids: Case ids, sorted.
        ref: `{region: (n,)}` reference volumes.
        pred: `{region: (n,)}` volumes of the mask the tool reports.
        small: `{region: (n,)}` raw-mask volumes at the HIGH threshold (empty if not available).
        large: `{region: (n,)}` raw-mask volumes at the LOW threshold (empty if not available).
    """

    case_ids: list[str]
    ref: dict[str, np.ndarray]
    pred: dict[str, np.ndarray]
    small: dict[str, np.ndarray]
    large: dict[str, np.ndarray]


def threshold_index(grid: np.ndarray, value: float) -> int:
    """Position of `value` in the threshold grid (tolerance 1e-9).

    Raises:
        ValueError: The grid does not contain it.
    """
    hits = np.flatnonzero(np.abs(np.asarray(grid) - value) <= 1e-9)
    if hits.size != 1:
        raise ValueError(f"threshold grid does not contain {value}")
    return int(hits[0])


def _sorted_curves(path: Path, regions: list[str]) -> dict[str, list[Any]]:
    """`load_curves_npz` with cases sorted by id; raises on a repeated id."""
    curves = load_curves_npz(path, regions)
    out: dict[str, list[Any]] = {}
    for region in regions:
        items = sorted(curves[region], key=lambda c: c.case_id)
        ids = [c.case_id for c in items]
        if not items or len(set(ids)) != len(ids):
            raise ValueError(f"{path}: region {region} is empty or repeats a case id")
        out[region] = items
    return out


def _mask_volumes(items: list[Any], threshold: float) -> np.ndarray:
    """Raw-mask volume (cm3) of every case at one threshold."""
    t = threshold_index(np.asarray(items[0].thresholds), threshold)
    return np.array([c.mask_voxels[t] for c in items], dtype=np.float64) / _VOXELS_PER_CM3


def load_cohort(
    volumes_path: Path,
    curves_path: Path,
    regions: list[str],
    thr_small: float,
    thr_large: float,
    dice_tol: float,
) -> CohortData:
    """Reads one volume table and its curves and checks that they describe the same data.

    Args:
        volumes_path: `per_case_volumes.csv` (deployed and reference volumes, mL = cm3).
        curves_path: The matching `curves.npz`.
        regions: Region names.
        thr_small: Probability threshold of the small mask.
        thr_large: Probability threshold of the large mask.
        dice_tol: Largest allowed difference between replayed and published Dice.

    Raises:
        ValueError: Case ids differ, a reference volume does not equal the curve's voxel count,
            the replayed Dice was off, or a threshold is not on the grid.
    """
    columns = ["case_id", "dice_check_max_abs_diff"]
    columns += [f"vol_{kind}_{r}_ml" for kind in ("pred", "ref") for r in regions]
    table = pd.read_csv(volumes_path, usecols=columns, dtype={"case_id": str})
    table = table.sort_values("case_id", kind="stable")
    ids = table["case_id"].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError(f"{volumes_path}: repeated case id")
    # "not <=" also catches NaN.
    if not bool((table["dice_check_max_abs_diff"] <= dice_tol).all()):
        raise ValueError(f"{volumes_path}: replayed Dice differs from the published per-case Dice")

    curves = _sorted_curves(curves_path, regions)
    ref: dict[str, np.ndarray] = {}
    pred: dict[str, np.ndarray] = {}
    small: dict[str, np.ndarray] = {}
    large: dict[str, np.ndarray] = {}
    for region in regions:
        items = curves[region]
        curve_ids = [c.case_id for c in items]
        if curve_ids != ids:  # both sorted, so this compares them as sets
            diff = sorted(set(curve_ids) ^ set(ids))[:5]
            raise ValueError(f"{volumes_path} and {curves_path}: case ids differ, e.g. {diff}")
        ref[region] = table[f"vol_ref_{region}_ml"].to_numpy(dtype=np.float64)
        pred[region] = table[f"vol_pred_{region}_ml"].to_numpy(dtype=np.float64)
        voxels = ref[region] * _VOXELS_PER_CM3
        gt = np.array([c.gt_voxels for c in items], dtype=np.int64)
        off_grid = ~(np.abs(voxels - np.round(voxels)) < _REFERENCE_MATCH_TOL)
        wrong = off_grid | (np.round(voxels) != gt)
        if wrong.any():
            i = int(np.flatnonzero(wrong)[0])
            raise ValueError(
                f"{volumes_path}: {ids[i]} {region} reference is {voxels[i]} voxels, "
                f"the curves say {gt[i]}"
            )
        small[region] = _mask_volumes(items, thr_small)
        large[region] = _mask_volumes(items, thr_large)
    return CohortData(case_ids=ids, ref=ref, pred=pred, small=small, large=large)


def check_case_sets(data: dict[str, dict[str, CohortData]]) -> None:
    """Every model scored the same patients, and no patient sits in two cohorts.

    A patient in both the calibration set and a target would make the coverage look better
    than it is.

    Args:
        data: `{model: {cohort: CohortData}}`.

    Raises:
        ValueError: Either condition fails.
    """
    first = next(iter(data.values()))
    for model, cohorts in data.items():
        for name, cohort in cohorts.items():
            if cohort.case_ids != first[name].case_ids:
                raise ValueError(f"{model}/{name}: case ids differ from the first model's")
    seen: dict[str, str] = {}
    for name, cohort in first.items():
        for case_id in cohort.case_ids:
            if case_id in seen:
                raise ValueError(f"case {case_id} is in both {seen[case_id]} and {name}")
            seen[case_id] = name


def pool_cohorts(cohorts: list[CohortData]) -> CohortData:
    """Concatenates cohorts and sorts by case id (so the pool does not depend on their order)."""
    ids = [i for c in cohorts for i in c.case_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("pooled cohorts share a case id")
    order = np.argsort(np.asarray(ids), kind="stable")

    def join(field: str) -> dict[str, np.ndarray]:
        parts = [getattr(c, field) for c in cohorts]
        return {r: np.concatenate([p[r] for p in parts])[order] for r in parts[0]}

    return CohortData(
        case_ids=[ids[i] for i in order],
        ref=join("ref"),
        pred=join("pred"),
        small=join("small"),
        large=join("large"),
    )


# ---------------------------------------------------------------------------
# Fitting and scoring
# ---------------------------------------------------------------------------


def fit_method(data: CohortData, region: str, level: float, method: str) -> RatioFit | BandFit:
    """Fits one interval method on one calibration cohort."""
    if method == "ratio":
        return fit_ratio(data.pred[region], data.ref[region], level)
    return fit_band(data.small[region], data.large[region], data.ref[region], level)


def intervals(data: CohortData, region: str, fit: RatioFit | BandFit) -> tuple[Any, Any]:
    """`(lower, upper)` in cm3 for every case of a cohort."""
    if isinstance(fit, RatioFit):
        return ratio_interval(data.pred[region], fit)
    return band_interval(data.small[region], data.large[region], fit)


def split_scores(
    data: CohortData,
    region: str,
    level: float,
    method: str,
    perms: np.ndarray,
    n_fit: int,
    symmetric: bool = False,
) -> dict[str, np.ndarray]:
    """Fits on the first `n_fit` cases of each permutation and scores the rest, all at once.

    Args:
        data: The cohort being split.
        region: Region name.
        level: Promised coverage.
        method: "ratio" or "band".
        perms: `(H, n)`, one permutation of the case indices per row.
        n_fit: Number of calibration cases per split.
        symmetric: "ratio" only; see `ratio_quantiles`.

    Returns:
        Three arrays of shape `(H,)`: `coverage` (share of held-out cases covered),
        `median_width` (median width factor of the held-out cases) and `finite` (bool: every
        held-out interval has a finite top).
    """
    fit_idx, eval_idx = perms[:, :n_fit], perms[:, n_fit:]  # (H, n_fit), (H, n - n_fit)
    ref = data.ref[region]
    if method == "ratio":
        errors = ratio_errors(data.pred[region], ref)
        q_lo, q_hi = ratio_quantiles(errors[fit_idx], level, symmetric)  # (H,), (H,)
        lower, upper = ratio_limits(data.pred[region][eval_idx], q_lo[:, None], q_hi[:, None])
    else:
        small, large = data.small[region], data.large[region]
        q = band_quantile(band_errors(small, large, ref)[fit_idx], level)  # (H,)
        lower, upper = band_limits(small[eval_idx], large[eval_idx], q[:, None])
    return {
        "coverage": covered(lower, upper, ref[eval_idx]).mean(axis=1),
        "median_width": np.median(width_factor(lower, upper), axis=1),
        "finite": np.isfinite(upper).all(axis=1),
    }


def summarise_splits(scores: dict[str, np.ndarray]) -> dict[str, float]:
    """Mean coverage over the splits, its Monte Carlo standard error, and the mean width."""
    coverage = scores["coverage"]
    return {
        "mean_coverage": float(coverage.mean()),
        "mcse": float(coverage.std(ddof=1) / np.sqrt(coverage.size)),
        "mean_median_width_factor": float(scores["median_width"].mean()),
    }


def passes_level(mean_coverage: float, mcse: float, level: float) -> bool:
    """The protocol's in-distribution check: coverage is not below the level beyond noise."""
    return bool(mean_coverage >= level - 2.0 * mcse)


def choose_method(
    val: CohortData, regions: list[str], level: float, n_resplits: int, seed: int
) -> dict[str, Any]:
    """Picks "ratio" or "band" from validation alone.

    The narrower method (smaller mean over regions of the median width factor) wins, among those
    that pass the coverage check in EVERY region.

    Returns:
        `chosen`, `qualified`, `fell_back` (no method qualified) and the numbers per method.
    """
    n = len(val.case_ids)
    perms = _v2.make_perms(n, n_resplits, seed)
    per_method: dict[str, Any] = {}
    for method in _METHODS:
        by_region = {}
        for region in regions:
            stats = summarise_splits(split_scores(val, region, level, method, perms, n // 2))
            stats["passes"] = passes_level(stats["mean_coverage"], stats["mcse"], level)
            by_region[region] = stats
        per_method[method] = {
            "mean_width_factor": float(
                np.mean([s["mean_median_width_factor"] for s in by_region.values()])
            ),
            "passes_all_regions": all(s["passes"] for s in by_region.values()),
            "regions": by_region,
        }
    qualified = [m for m in _METHODS if per_method[m]["passes_all_regions"]]
    fell_back = not qualified
    chosen = (
        _FALLBACK_METHOD
        if fell_back
        else min(qualified, key=lambda m: per_method[m]["mean_width_factor"])
    )
    if fell_back:
        logger.warning("neither method passes in every region; falling back to %s", chosen)
    return {
        "level": level,
        "n_cases": n,
        "chosen": chosen,
        "qualified": qualified,
        "fell_back": fell_back,
        "per_method": per_method,
    }


def verdict(cp_lo: float, cp_hi: float, allowed: float) -> str:
    """VIOLATED / HOLDS / INCONCLUSIVE from the miscoverage interval and the allowed share."""
    if cp_lo > allowed:
        return "VIOLATED"
    if cp_hi <= allowed:
        return "HOLDS"
    return "INCONCLUSIVE"


def _quantile(values: np.ndarray, q: float) -> float:
    """`np.quantile`, but all-infinite input gives inf instead of NaN (inf - inf)."""
    if np.isinf(values).all():
        return float("inf")
    return float(np.quantile(values, q))


def coverage_row(
    data: CohortData,
    region: str,
    level: float,
    method: str,
    fit_name: str,
    fit: RatioFit | BandFit,
    in_fit: bool = False,
) -> dict[str, Any]:
    """Scores one fitted interval on one cohort (all columns of `coverage.csv` but the labels).

    `in_fit` says that the cohort helped to fit this interval. Its coverage would then flatter the
    interval, so it is left empty and only the width is reported.
    """
    lower, upper = intervals(data, region, fit)
    ref = data.ref[region]
    width = width_factor(lower, upper)
    nan = float("nan")
    row: dict[str, Any] = {
        "region": region,
        "level": level,
        "method": method,
        "fit": fit_name,
        "n": len(data.case_ids),
        "n_missed": None,
        "miscoverage": nan,
        "cp_lo": nan,
        "cp_hi": nan,
        "verdict": _VERDICT_IN_FIT,
        "n_ref_above": None,
        "n_ref_below": None,
        "median_width_factor": _quantile(width, 0.5),
        "p90_width_factor": _quantile(width, 0.9),
        "share_width_below_1_4": float((width < _NARROW_WIDTH).mean()),
        "q_lo": fit.q_lo if isinstance(fit, RatioFit) else nan,
        "q_hi": fit.q_hi if isinstance(fit, RatioFit) else nan,
        "q": fit.q if isinstance(fit, BandFit) else nan,
    }
    if in_fit:
        return row
    above = int((ref > upper + TOLERANCE_CM3).sum())  # tumour under-measured
    below = int((ref < lower - TOLERANCE_CM3).sum())  # tumour over-measured
    n_missed, n = above + below, len(data.case_ids)
    cp_lo, cp_hi = clopper_pearson(n_missed, n)
    row.update(
        {
            "n_missed": n_missed,
            "miscoverage": n_missed / n,
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            # Rounded so that "1 - 0.9" is exactly 0.1.
            "verdict": verdict(cp_lo, cp_hi, round(1.0 - level, 9)),
            "n_ref_above": above,
            "n_ref_below": below,
        }
    )
    return row


def build_fits(
    cohorts: dict[str, CohortData],
    sources: dict[str, list[str]],
    leave_one_out: dict[str, list[str]],
    calibration: str,
    region: str,
    level: float,
    method: str,
) -> dict[str, Any]:
    """F1, F2 (per target) and F3 for one model, region, level and method.

    Args:
        cohorts: `{cohort: CohortData}` of one model.
        sources: `{source: [cohorts]}`.
        leave_one_out: `{target cohort: [sources fitted for it]}`.
        calibration: The one cohort of F1.
        region: Region name.
        level: Promised coverage.
        method: "ratio" or "band".

    Returns:
        `{"F1": fit, "F2": {target: fit}, "F3": fit, "sources": {source: fit}}`.

    Raises:
        ValueError: A target is among the cohorts of one of its own F2 sources.
    """
    combine = widest_ratio if method == "ratio" else widest_band
    per_source = {
        name: fit_method(pool_cohorts([cohorts[c] for c in members]), region, level, method)
        for name, members in sources.items()
    }
    f2 = {}
    for target, names in leave_one_out.items():
        if any(target in sources[s] for s in names):
            raise ValueError(f"leave_one_out: {target} is inside one of its own sources {names}")
        f2[target] = combine([per_source[s] for s in names])
    return {
        "F1": fit_method(cohorts[calibration], region, level, method),
        "F2": f2,
        "F3": combine(list(per_source.values())),
        "sources": per_source,
    }


def local_rows(
    model: str,
    cohort: str,
    data: CohortData,
    regions: list[str],
    levels: list[float],
    ks: list[int],
    n_draws: int,
    min_held_out: int,
    seed: int,
) -> list[dict[str, Any]]:
    """F4: calibrate on `k` random local patients, score the rest, many times over."""
    n = len(data.case_ids)
    rows: list[dict[str, Any]] = []
    for k in ks:
        if n - k < min_held_out:
            continue
        # One stream per (cohort, k): every model, region and level is compared on the same
        # draws, and adding a cohort or a k does not change the others.
        key = [seed, _PURPOSE_LOCAL, zlib.crc32(cohort.encode()), k]
        rng = np.random.default_rng(np.random.SeedSequence(key))
        perms = rng.permuted(np.tile(np.arange(n), (n_draws, 1)), axis=1)
        for region in regions:
            for level in levels:
                scores = split_scores(data, region, level, "ratio", perms, k, symmetric=True)
                rows.append(
                    {
                        "model": model,
                        "cohort": cohort,
                        "region": region,
                        "level": level,
                        "k": k,
                        "n_held_out": n - k,
                        "n_draws": n_draws,
                        **summarise_splits(scores),
                        "share_finite": float(scores["finite"].mean()),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# One patient, two images
# ---------------------------------------------------------------------------


def two_image_row(vol_a: np.ndarray, vol_b: np.ndarray) -> dict[str, Any]:
    """How far the volume moved between two images of the same patients.

    Args:
        vol_a: Volume on the first (clean / processed) image, cm3, shape `(n,)`.
        vol_b: Volume on the second image, same order.

    Returns:
        Spread of `d = l(V_b) - l(V_a)`, the no-change limit (95th percentile of `|d|`, also as
        a factor) and the share of patients that would cross a RANO volume cut-off.
    """
    d = log_volume(vol_b) - log_volume(vol_a)
    limit = float(np.quantile(np.abs(d), 0.95))
    clean = np.asarray(vol_a) >= _MIN_CLEAN_CM3
    ratio = np.asarray(vol_b)[clean] / np.asarray(vol_a)[clean]
    n_clean = int(clean.sum())
    nan = float("nan")
    return {
        "n": int(d.size),
        "median": float(np.median(d)),
        "p2_5": float(np.quantile(d, 0.025)),
        "p97_5": float(np.quantile(d, 0.975)),
        "limit95": limit,
        "limit95_factor": float(np.exp(limit)),
        "n_clean_ge_0_5": n_clean,
        "share_ratio_ge_1_40": (
            float((ratio >= _PROGRESSION_RATIO - 1e-9).mean()) if n_clean else nan
        ),
        "share_ratio_le_0_35": float((ratio <= _RESPONSE_RATIO + 1e-9).mean()) if n_clean else nan,
    }


def load_point_volumes(
    path: Path, regions: list[str], threshold: float
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Case ids and raw-mask volumes (cm3) at one threshold, from a ladder `curves.npz`."""
    curves = _sorted_curves(path, regions)
    ids = [c.case_id for c in curves[regions[0]]]
    for region in regions:
        if [c.case_id for c in curves[region]] != ids:
            raise ValueError(f"{path}: regions list different cases")
    return ids, {r: _mask_volumes(curves[r], threshold) for r in regions}


def ladder_rows(
    cfg: DictConfig, model: str, regions: list[str]
) -> tuple[list[dict[str, Any]], list[str], list[Path]]:
    """Corrupted against clean, for every corruption kind and severity of one model.

    Returns:
        `(rows, skipped "model/kind" names, files read)`.
    """
    found, skipped, clean_path = _ts._ladder_files(cfg, model)
    threshold = float(cfg.point_threshold)
    clean_ids, clean = load_point_volumes(clean_path, regions, threshold)
    rows: list[dict[str, Any]] = []
    for (kind, severity), path in found.items():
        ids, corrupted = load_point_volumes(path, regions, threshold)
        if ids != clean_ids:
            raise ValueError(f"{path}: case ids differ from the clean ladder file")
        for region in regions:
            rows.append(
                {
                    "model": model,
                    "region": region,
                    "kind": kind,
                    "level": severity,
                    **two_image_row(clean[region], corrupted[region]),
                }
            )
    return rows, skipped, [clean_path, *found.values()]


# ---------------------------------------------------------------------------
# Real DICOM
# ---------------------------------------------------------------------------


def mask_region_volumes(path: Path, regions: list[str]) -> dict[str, float]:
    """Volumes (cm3) of a saved class-map mask (0 background, 1 NCR, 2 ED, 3 ET).

    Raises:
        ValueError: The voxels are not 1 mm, or the file holds another class value.
    """
    image = nib.load(str(path))
    zooms = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    if not np.allclose(zooms, 1.0, atol=1e-3):
        raise ValueError(f"{path}: voxel size {zooms.tolist()} is not 1 mm")
    mask = np.asanyarray(image.dataobj)
    if not np.isin(mask, (0, 1, 2, 3)).all():
        raise ValueError(f"{path}: class values other than 0..3")
    return {r: float(np.isin(mask, _REGION_CLASSES[r]).sum()) / _VOXELS_PER_CM3 for r in regions}


def load_real_dicom(
    per_case_path: Path, cases_dir: Path, reference: CohortData, regions: list[str]
) -> tuple[pd.DataFrame, list[Path]]:
    """Reads each study's mask volumes and pairs them with the reference volume.

    A study has exactly one saved mask: the deployed run's, or (when the deployed run refused on
    slice thickness) the override run's. Rigid registration does not change a volume, so the
    mask's volume is directly comparable with the reference.

    Args:
        per_case_path: `real_dicom_v2/per_case.csv`.
        cases_dir: Holds `<case_id>/<deployed|override>/atlas_space_mask.nii.gz`.
        reference: The cohort these patients belong to (BraTS test).
        regions: Region names.

    Returns:
        `(table, mask files read)`; one row per study.

    Raises:
        ValueError: A study has no mask or two, its arm contradicts `override_status`, it is
            listed twice, or it is not in the reference cohort.
    """
    studies = pd.read_csv(per_case_path, dtype={"case_id": str}).sort_values("case_id")
    if studies["case_id"].duplicated().any():
        raise ValueError(f"{per_case_path}: a case id appears twice")
    position = {case_id: i for i, case_id in enumerate(reference.case_ids)}
    rows: list[dict[str, Any]] = []
    masks: list[Path] = []
    for study in studies.itertuples():
        case_id = str(study.case_id)
        paths = {arm: cases_dir / case_id / arm / _MASK_NAME for arm in _ARMS}
        present = [arm for arm in _ARMS if paths[arm].is_file()]
        if len(present) != 1:
            raise ValueError(f"{case_id}: expected one saved mask, found {present}")
        arm = present[0]
        if (arm == "override") != pd.notna(study.override_status):
            raise ValueError(f"{case_id}: a {arm} mask contradicts override_status")
        if case_id not in position:
            raise ValueError(f"{case_id}: not in the reference cohort")
        volumes = mask_region_volumes(paths[arm], regions)
        masks.append(paths[arm])
        row: dict[str, Any] = {"case_id": case_id, "arm": arm}
        for region in regions:
            truth = float(reference.ref[region][position[case_id]])
            row[f"vol_pred_{region}_ml"] = volumes[region]
            row[f"vol_ref_{region}_ml"] = truth
            row[f"error_{region}_ml"] = volumes[region] - truth
            row[f"log_error_{region}"] = float(ratio_errors(volumes[region], truth))
        rows.append(row)
    return pd.DataFrame(rows), masks


def dicom_arms(table: pd.DataFrame, regions: list[str]) -> dict[str, CohortData]:
    """`{"deployed" | "override" | "all": CohortData}` of the real-DICOM studies (non-empty only).

    Only the deployed-mask volume and the reference exist, so only "ratio" can be applied.
    """
    out: dict[str, CohortData] = {}
    for arm in (*_ARMS, "all"):
        part = table if arm == "all" else table[table["arm"] == arm]
        if part.empty:
            continue
        out[arm] = CohortData(
            case_ids=part["case_id"].tolist(),
            ref={r: part[f"vol_ref_{r}_ml"].to_numpy(dtype=np.float64) for r in regions},
            pred={r: part[f"vol_pred_{r}_ml"].to_numpy(dtype=np.float64) for r in regions},
            small={},
            large={},
        )
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Strict-JSON version of nested results: infinity as "inf", NaN as null."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return float(value)
    return value


def _verdict_counts(coverage: pd.DataFrame, level: float) -> dict[str, Any]:
    """`{fit: {method: {cohort: {verdict: number of model-region cells}}}}` at one level."""
    out: dict[str, Any] = {}
    part = coverage[np.isclose(coverage["level"], level)]
    sizes = part.groupby(["fit", "method", "cohort", "verdict"]).size()
    for (fit, method, cohort, name), count in sizes.items():
        out.setdefault(fit, {}).setdefault(method, {}).setdefault(cohort, {})[name] = int(count)
    return out


def _level_key(level: float) -> str:
    return f"{level:.2f}"


def run(cfg: DictConfig) -> list[Path]:
    """Runs the analysis and writes the outputs.

    Returns:
        Paths written: `resplits.csv`, `coverage.csv`, `local.csv`, `two_images.csv`,
        `real_dicom.csv` (only if enabled), `fits.json`, `summary.json`.

    Raises:
        FileExistsError: `out_dir` is not empty and `overwrite` is false.
        ValueError: The hard check fails (see `load_cohort`, `check_case_sets`).
        FileNotFoundError: An input file is missing.
    """
    t0 = time.perf_counter()
    out_dir = _resolve(cfg.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not bool(cfg.overwrite):
        raise FileExistsError(f"{out_dir} is not empty; pass overwrite=true to replace it")

    regions = [str(r) for r in cfg.regions]
    levels = [float(v) for v in cfg.levels]
    main_level, seed = float(cfg.main_level), int(cfg.seed)
    tool_model, calibration = str(cfg.tool_model), str(cfg.calibration_cohort)
    thr_small = float(cfg.band_thresholds.small_mask)
    thr_large = float(cfg.band_thresholds.large_mask)
    sources = {str(k): [str(c) for c in v] for k, v in cfg.sources.items()}
    leave_one_out = {str(k): [str(s) for s in v] for k, v in cfg.leave_one_out.items()}
    inputs: list[Path] = []

    # --- load and HARD CHECK, before anything is written ----------------------------------
    data: dict[str, dict[str, CohortData]] = {}
    for model, cohorts in cfg.models.items():
        data[str(model)] = {}
        for cohort, paths in cohorts.items():
            volumes, curves = _resolve(paths.volumes), _resolve(paths.curves)
            inputs += [volumes, curves]
            data[str(model)][str(cohort)] = load_cohort(
                volumes, curves, regions, thr_small, thr_large, float(cfg.dice_check_tol)
            )
    check_case_sets(data)
    checks = [
        "case ids of each volume table and its curves agree",
        "reference volume x 1000 equals the curves' reference voxels",
        "replayed Dice in each volume table is within dice_check_tol of the published Dice",
        "every model has the same cases per cohort",
        "no case is in two cohorts",
    ]
    logger.info("hard check passed")

    # --- in-distribution re-splits and the method choice -----------------------------------
    resplit_rows: list[dict[str, Any]] = []
    for model, cohorts in data.items():
        pool = pool_cohorts([cohorts[str(c)] for c in cfg.resplit_pool])
        n = len(pool.case_ids)
        perms = _v2.make_perms(n, int(cfg.n_resplits), seed)
        for region in regions:
            for level in levels:
                for method in _METHODS:
                    stats = summarise_splits(
                        split_scores(pool, region, level, method, perms, n // 2)
                    )
                    resplit_rows.append(
                        {
                            "model": model,
                            "region": region,
                            "level": level,
                            "method": method,
                            "n_fit": n // 2,
                            "n_eval": n - n // 2,
                            "passes": passes_level(stats["mean_coverage"], stats["mcse"], level),
                            **stats,
                        }
                    )
        logger.info("resplits: %s (pool %d)", model, n)
    method_choice = choose_method(
        data[tool_model][calibration], regions, main_level, int(cfg.n_resplits), seed
    )

    # --- F1, F2, F3 on every cohort ---------------------------------------------------------
    coverage_rows: list[dict[str, Any]] = []
    all_fits: dict[tuple[str, str, float, str], dict[str, Any]] = {}
    # F3 uses every source. Only cohorts outside all sources (test, paediatric, real DICOM) can
    # say how well it covers.
    source_cohorts = {c for members in sources.values() for c in members}
    for model, cohorts in data.items():
        for region in regions:
            for level in levels:
                for method in _METHODS:
                    fits = build_fits(
                        cohorts, sources, leave_one_out, calibration, region, level, method
                    )
                    all_fits[(model, region, level, method)] = fits
                    for cohort, cohort_data in cohorts.items():
                        chosen = []
                        if cohort != calibration:  # F1 was fitted on it
                            chosen.append(("F1", fits["F1"]))
                        if cohort in fits["F2"]:
                            chosen.append(("F2", fits["F2"][cohort]))
                        chosen.append(("F3", fits["F3"]))
                        for fit_name, fit in chosen:
                            coverage_rows.append(
                                {
                                    "model": model,
                                    "cohort": cohort,
                                    **coverage_row(
                                        cohort_data,
                                        region,
                                        level,
                                        method,
                                        fit_name,
                                        fit,
                                        in_fit=fit_name == "F3" and cohort in source_cohorts,
                                    ),
                                }
                            )
        logger.info("coverage: %s", model)

    # --- F4: local calibration ---------------------------------------------------------------
    local: list[dict[str, Any]] = []
    for model, cohorts in data.items():
        for cohort in cfg.local.cohorts:
            local += local_rows(
                model,
                str(cohort),
                cohorts[str(cohort)],
                regions,
                levels,
                [int(k) for k in cfg.local.k],
                int(cfg.local.n_draws),
                int(cfg.local.min_held_out),
                seed,
            )
        logger.info("local calibration: %s", model)

    # --- one patient, two images: the severity ladder ----------------------------------------
    two_images: list[dict[str, Any]] = []
    ladder_skipped: list[str] = []
    for model in data:
        rows, skipped, files = ladder_rows(cfg, model, regions)
        two_images += rows
        ladder_skipped += skipped
        inputs += files
        logger.info("ladder: %s", model)

    # --- real DICOM (optional: the masks are not tracked) --------------------------------------
    dicom_table: pd.DataFrame | None = None
    if bool(cfg.real_dicom.enabled):
        per_case = _resolve(cfg.real_dicom.per_case)
        reference = data[tool_model][str(cfg.real_dicom.reference_cohort)]
        dicom_table, masks = load_real_dicom(
            per_case, _resolve(cfg.real_dicom.cases_dir), reference, regions
        )
        inputs += [per_case, *masks]
        processed = {case_id: i for i, case_id in enumerate(reference.case_ids)}
        for arm, arm_data in dicom_arms(dicom_table, regions).items():
            for region in regions:
                for level in levels:
                    fits = all_fits[(tool_model, region, level, "ratio")]
                    for fit_name in ("F1", "F3"):
                        coverage_rows.append(
                            {
                                "model": tool_model,
                                "cohort": f"real_dicom_{arm}",
                                **coverage_row(
                                    arm_data, region, level, "ratio", fit_name, fits[fit_name]
                                ),
                            }
                        )
                # First image: the BraTS-processed one (same patient, same deployed chain).
                order = [processed[i] for i in arm_data.case_ids]
                two_images.append(
                    {
                        "model": tool_model,
                        "region": region,
                        "kind": f"route_{arm}",
                        "level": None,
                        **two_image_row(reference.pred[region][order], arm_data.pred[region]),
                    }
                )
        logger.info("real DICOM: %d studies", len(dicom_table))

    # --- write ----------------------------------------------------------------------------------
    ensure_dir(out_dir)
    coverage = pd.DataFrame(coverage_rows)
    # Whole-number columns that are empty for F3: keep them integers in the CSV.
    for column in ("n_missed", "n_ref_above", "n_ref_below"):
        coverage[column] = coverage[column].astype("Int64")
    two = pd.DataFrame(two_images)
    two["level"] = two["level"].astype("Int64")  # empty for the route arms
    tables = {
        "resplits.csv": pd.DataFrame(resplit_rows),
        "coverage.csv": coverage,
        "local.csv": pd.DataFrame(local),
        "two_images.csv": two,
    }
    if dicom_table is not None:
        tables["real_dicom.csv"] = dicom_table
    else:
        (out_dir / "real_dicom.csv").unlink(missing_ok=True)  # no stale file from an earlier run
    written: list[Path] = []
    for name, table in tables.items():
        path = out_dir / name
        table.to_csv(path, index=False)
        written.append(path)

    sha = git_sha()
    tool_cohorts = data[tool_model]
    fits_json: dict[str, Any] = {
        "model": tool_model,
        "label": "exploratory",
        "protocol": _PROTOCOL,
        "git_sha": sha,
        "offset_cm3": OFFSET_CM3,
        "thresholds": {"small_mask": thr_small, "large_mask": thr_large},
        "method_chosen": method_choice["chosen"],
        "sources": {
            name: {"cohorts": members, "n": sum(len(tool_cohorts[c].case_ids) for c in members)}
            for name, members in sources.items()
        },
        "fits": {},
    }
    for region in regions:
        for level in levels:
            for method in _METHODS:
                fits = all_fits[(tool_model, region, level, method)]
                entry = {"F1": fits["F1"].to_dict(), "F3": fits["F3"].to_dict()}
                entry.update({f"source_{s}": fit.to_dict() for s, fit in fits["sources"].items()})
                by_region = fits_json["fits"].setdefault(region, {})
                by_region.setdefault(_level_key(level), {})[method] = entry
    fits_path = out_dir / "fits.json"
    write_json(fits_json, fits_path)
    written.append(fits_path)

    summary_path = out_dir / "summary.json"
    write_json(
        _json_safe(
            {
                "protocol": _PROTOCOL,
                "label": "exploratory",
                "git_sha": sha,
                "checks_passed": checks,
                "method_choice": method_choice,
                "verdict_counts_level": main_level,
                "verdict_counts": _verdict_counts(coverage, main_level),
                "ladder_skipped": ladder_skipped,
                "real_dicom_enabled": bool(cfg.real_dicom.enabled),
                "config": OmegaConf.to_container(cfg, resolve=True),
                "wall_time_s": round(time.perf_counter() - t0, 1),
                "inputs_sha256": {_rel(p): _ts._sha256(p) for p in sorted(set(inputs))},
            }
        ),
        summary_path,
    )
    written.append(summary_path)
    return written


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/volume_interval")
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/volume_interval.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for path in run(cfg):
        logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
