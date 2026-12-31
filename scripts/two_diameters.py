"""The two diameters of RANO 2.0, model against reference (EXPLORATORY).

Stage `measure` replays every saved mask (no model runs) and measures the two largest diameters at
right angles on the model's mask and on the reference outline. Stage `read` turns those tables into:
how often the two agree on "measurable", how far off the diameters are, whether an error range
printed beside them keeps its promise, and whether the product or the volume is more often off.

Stage `images` (Amendment 1) compares two masks of the same patient, from the scan as it is and from
the scan with an image fault, and asks how often the product or the volume seems to have grown.

Protocol: docs/research_docs/protocols/two_diameters_protocol.md.

Run:  python scripts/two_diameters.py            (measure and read)
      python scripts/two_diameters.py stage=read
      python scripts/two_diameters.py stage=images    (needs the run of build_diameters.py)
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import _resolve  # noqa: E402
from scripts.conformal_v2 import make_perms  # noqa: E402
from scripts.volume_endpoint import _atomic_csv, _replayed_mask  # noqa: E402
from scripts.warsaw_apply import _plain, _share_row, mcnemar_p  # noqa: E402

from neurovision.analysis.replay import (  # noqa: E402
    _load_label_and_spacing,
    _resolve_postprocess_cfg,
    available_logit_cases,
    load_case_logits,
)
from neurovision.analysis.statistics import load_per_case  # noqa: E402
from neurovision.anatomy.burden import region_mask  # noqa: E402
from neurovision.anatomy.diameters import leaves_lesion, measure_region  # noqa: E402
from neurovision.inference.postprocess import regions_to_classes  # noqa: E402
from neurovision.metrics.segmentation import classes_to_regions, dice_score  # noqa: E402
from neurovision.uncertainty.volume_interval import (  # noqa: E402
    RatioFit,
    clopper_pearson,
    ratio_quantiles,
    widest_ratio,
)
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.utils.provenance import file_sha256, git_revision  # noqa: E402

logger = logging.getLogger(__name__)

PROTOCOL = "docs/research_docs/protocols/two_diameters_protocol.md"
DIAMETERS = ("long", "perpendicular")
SCALES = ("mm", "proportional")
FITS = ("F1", "F2", "F3")
_OFFSET_MM = {"mm": 0.0, "proportional": 1.0}
_TOLERANCE = 1e-9  # a value exactly on a range end or a cut-off is inside it
_THRESHOLD = 0.5
_STAY_IN = {"ET": "TC", "WT": "WT"}  # the region a line should not leave
_LOG_EVERY = 25


# ---------------------------------------------------------------------------
# Stage "measure"
# ---------------------------------------------------------------------------


def _ends_text(ends: tuple[tuple[int, int, int], ...]) -> str:
    """The two end voxels of a diameter as `"i j k;i j k"`."""
    return ";".join(" ".join(str(v) for v in voxel) for voxel in ends)


def _rows(
    case_id: str,
    classes: np.ndarray,
    spacing: Sequence[float],
    regions: Sequence[str],
    stay_inside: bool,
) -> list[dict[str, Any]]:
    """One table row per region of one class map `(D, H, W)`; zeros when there is nothing.

    With `stay_inside` (Amendment 2) a row also says whether the pair of the other rule, which
    looks only at the ends, leaves the tumour (`ends_leave`; None when there is no pair).
    """
    rows = []
    for region in regions:
        measured = measure_region(classes, region, spacing, slice_axis=2, stay_inside=stay_inside)
        x = measured.largest
        extra = {}
        if stay_inside:
            ends = measure_region(classes, region, spacing, slice_axis=2).largest
            tumour = region_mask(classes, _STAY_IN[region])
            extra["ends_leave"] = leaves_lesion(ends, tumour) if ends else None
        rows.append(
            {
                "case_id": case_id,
                "region": region,
                "long_mm": x.long_mm if x else 0.0,
                "perpendicular_mm": x.perpendicular_mm if x else 0.0,
                "product_mm2": x.product_mm2 if x else 0.0,
                "slice_index": x.slice_index if x else -1,
                "first_to_last_mm": x.first_to_last_mm if x else 0.0,
                "measurable": measured.measurable,
                "n_measurable": measured.n_measurable,
                "spd_mm2": measured.sum_of_products_mm2,
                "long_ends": _ends_text(x.long_ends) if x else "",
                "perpendicular_ends": _ends_text(x.perpendicular_ends) if x else "",
                **extra,
            }
        )
    return rows


def _load_case(data_dir: Path, case_id: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    """The reference label `(D, H, W)` and spacing of one case, with the geometry checked."""
    loaded = _load_label_and_spacing(data_dir, case_id)
    if loaded is None:
        raise ValueError(f"no label for case {case_id} under {data_dir}")
    label, spacing = loaded
    affine = np.asarray(read_json(data_dir / case_id / "meta.json")["affine"])
    codes = nib.aff2axcodes(affine)
    if codes[2] not in ("S", "I"):  # the slices we measure on must be axial
        raise ValueError(f"{data_dir / case_id}: third axis is not foot-to-head ({codes})")
    # The volume check and the midpoint distances both count one voxel as one millimetre.
    if not np.allclose(spacing, 1.0):
        raise ValueError(f"{data_dir / case_id}: spacing {spacing} is not 1 mm")
    return label, spacing


def _volume_path(cfg: DictConfig, model: str, cohort: str) -> Path:
    return _resolve(cfg.volume_table.format(model=model, cohort=cohort))


def _volume_table(cfg: DictConfig, model: str, cohort: str) -> pd.DataFrame:
    table = pd.read_csv(_volume_path(cfg, model, cohort), dtype={"case_id": str})
    return table.set_index("case_id")


def _cases(cfg: DictConfig, cohort: str) -> list[str]:
    """The patients of a cohort (val and test share a folder, so a table has to name them)."""
    return sorted(_volume_table(cfg, cfg.tool_model, cohort).index)


def _is_complete(path: Path, cases: Sequence[str], regions: Sequence[str]) -> bool:
    """Whether a measured table holds exactly one row per case and region."""
    if not path.is_file():
        return False
    table = pd.read_csv(path, dtype={"case_id": str})
    wanted = {(c, r) for c in cases for r in regions}
    return len(table) == len(wanted) and set(zip(table["case_id"], table["region"])) == wanted


def _check_case(
    where: str,
    mask: torch.Tensor,
    classes: np.ndarray,
    label: np.ndarray,
    published: pd.Series,
    volumes: pd.Series,
    tol: float,
) -> None:
    """Refuses a replayed mask that is not the published one.

    Args:
        where: Model, cohort and case, for the message.
        mask: Replayed regions `(1, 3, D, H, W)`, channels ET, TC, WT.
        classes: The same mask as a class map `(D, H, W)`.
        label: Reference class map `(D, H, W)`.
        published: This case's row of `per_case_metrics.csv`.
        volumes: This case's row of the volume table.
        tol: Largest allowed Dice difference.
    """
    dice = dice_score(mask, classes_to_regions(torch.as_tensor(label)))[0].tolist()
    for value, region in zip(dice, ("ET", "TC", "WT")):
        # Written as "not <=" so that NaN counts as different.
        if not abs(value - float(published[f"dice_{region}"])) <= tol:
            raise ValueError(
                f"{where}: replayed Dice of {region} is {value}, published "
                f"{published[f'dice_{region}']}"
            )
    for region in ("ET", "WT"):
        for side, class_map, column in (("replayed", classes, "pred"), ("reference", label, "ref")):
            voxels = int(region_mask(class_map, region).sum())
            expected = float(volumes[f"vol_{column}_{region}_ml"]) * 1000.0  # 1 mm^3 voxels
            if not abs(voxels - expected) <= 0.5:
                raise ValueError(
                    f"{where}: the {side} {region} has {voxels} voxels, the volume table says "
                    f"{expected:g}"
                )


def _measure_reference(cfg: DictConfig, cohort: str, cases: list[str]) -> None:
    path = _resolve(cfg.out_dir) / "measured" / "reference" / f"{cohort}.csv"
    if _is_complete(path, cases, cfg.regions):
        logger.info("reference %s: finished, skipping", cohort)
        return
    data_dir = _resolve(cfg.cohorts[cohort])
    rows = []
    for i, case_id in enumerate(cases, start=1):
        label, spacing = _load_case(data_dir, case_id)
        rows += _rows(case_id, label, spacing, cfg.regions, cfg.stay_inside)
        if i % _LOG_EVERY == 0:
            logger.info("reference %s: %d/%d cases", cohort, i, len(cases))
    _atomic_csv(pd.DataFrame(rows), path)


def _measure_model(cfg: DictConfig, model: str, cohort: str, cases: list[str]) -> None:
    out = _resolve(cfg.out_dir)
    path = out / "measured" / model / f"{cohort}.csv"
    eval_dir = _resolve(cfg.models[model][cohort])
    volumes = _volume_table(cfg, model, cohort)
    if not set(available_logit_cases(eval_dir)) == set(volumes.index) == set(cases):
        raise ValueError(
            f"{model} {cohort}: the saved logits, the volume table and the reference cases "
            "do not name the same patients"
        )
    if _is_complete(path, cases, cfg.regions):
        logger.info("%s %s: finished, skipping", model, cohort)
        return

    published = load_per_case(eval_dir / "per_case_metrics.csv")
    data_dir = _resolve(cfg.cohorts[cohort])
    pp_cfg = _resolve_postprocess_cfg(None)  # the deployed post-processing
    recount = cfg.masks_for_recount
    keep: set[str] = set()
    if recount is not None and model == recount.model and cohort in recount.cohorts:
        keep = set(cases[: recount.cases])

    rows = []
    for i, case_id in enumerate(cases, start=1):
        where = f"{model} {cohort} {case_id}"
        if case_id not in published.index:
            raise ValueError(f"{where}: not in per_case_metrics.csv")
        label, spacing = _load_case(data_dir, case_id)
        mask = _replayed_mask(load_case_logits(eval_dir, case_id), _THRESHOLD, pp_cfg)
        classes = regions_to_classes(mask[0]).numpy()  # (D, H, W), values 0..3
        _check_case(
            where,
            mask,
            classes,
            label,
            published.loc[case_id],
            volumes.loc[case_id],
            float(cfg.dice_check_tol),
        )
        rows += _rows(case_id, classes, spacing, cfg.regions, cfg.stay_inside)
        if case_id in keep:
            folder = ensure_dir(out / "masks" / model / cohort)
            np.savez_compressed(folder / f"{case_id}.npz", classes=classes.astype(np.uint8))
        if i % _LOG_EVERY == 0:
            logger.info("%s %s: %d/%d cases", model, cohort, i, len(cases))
    _atomic_csv(pd.DataFrame(rows), path)


def measure(cfg: DictConfig) -> None:
    """Measures every reference outline and every model's mask; finished tables are kept."""
    for cohort in cfg.cohorts:
        cases = _cases(cfg, cohort)
        _measure_reference(cfg, cohort, cases)
        for model in cfg.models:
            _measure_model(cfg, model, cohort, cases)


# ---------------------------------------------------------------------------
# Ranges
# ---------------------------------------------------------------------------


def to_scale(diameter: np.ndarray, scale: str) -> np.ndarray:
    """A diameter on the error scale: itself (`mm`) or `ln(d + 1)` (`proportional`)."""
    d = np.asarray(diameter, dtype=float)
    return d if scale == "mm" else np.log(d + _OFFSET_MM[scale])


def ranges(
    pred: np.ndarray, q_lo: np.ndarray | float, q_hi: np.ndarray | float, scale: str
) -> tuple[np.ndarray, np.ndarray]:
    """`(lower, upper)` in mm around the model's diameters; the lower end is cut at 0."""
    centre = to_scale(pred, scale)
    lower, upper = centre + q_lo, centre + q_hi
    if scale != "mm":  # back from the logarithm
        lower, upper = np.exp(lower) - _OFFSET_MM[scale], np.exp(upper) - _OFFSET_MM[scale]
    return np.maximum(lower, 0.0), upper


def score(
    pred: np.ndarray,
    ref: np.ndarray,
    q_lo: np.ndarray | float,
    q_hi: np.ndarray | float,
    scale: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each patient: reference above the range, reference below it, and the width in mm."""
    lower, upper = ranges(pred, q_lo, q_hi, scale)
    return ref > upper + _TOLERANCE, ref < lower - _TOLERANCE, upper - lower


def choose_scale(
    patients: dict[str, tuple[np.ndarray, np.ndarray]], level: float, n_resplits: int, seed: int
) -> dict[str, Any]:
    """Picks the error scale on the calibration cohort by random halvings.

    Args:
        patients: `{diameter: (model mm, reference mm)}`, the same patients for both.
        level: Promised coverage.
        n_resplits: Number of random halvings.
        seed: Seed of the halvings.

    Returns:
        `scale`, `fell_back` and the numbers behind the choice. A scale qualifies when both
        diameters keep the coverage; the narrower qualified one wins (`mm` if none does).
    """
    n = len(next(iter(patients.values()))[0])
    if n < 2:
        raise ValueError(f"choosing a scale needs at least 2 patients, got {n}")
    perms = make_perms(n, n_resplits, seed)  # (splits, n)
    fit, rest = perms[:, : n // 2], perms[:, n // 2 :]
    numbers: dict[str, dict[str, dict[str, float]]] = {}
    widths, qualified = {}, []
    for scale in SCALES:
        numbers[scale] = {}
        for diameter, (pred, ref) in patients.items():
            errors = to_scale(ref, scale) - to_scale(pred, scale)
            q_lo, q_hi = ratio_quantiles(errors[fit], level)  # one pair per split
            above, below, width = score(
                pred[rest], ref[rest], q_lo[:, None], q_hi[:, None], scale
            )  # each (splits, cases)
            coverage = 1.0 - (above | below).mean(axis=1)
            numbers[scale][diameter] = {
                "mean_coverage": float(coverage.mean()),
                "mcse": float(coverage.std(ddof=1) / np.sqrt(n_resplits)),
                "mean_median_width_mm": float(np.median(width, axis=1).mean()),
            }
        stats = numbers[scale].values()
        widths[scale] = float(np.mean([s["mean_median_width_mm"] for s in stats]))
        if all(s["mean_coverage"] >= level - 2 * s["mcse"] - 1e-12 for s in stats):
            qualified.append(scale)
    return {
        "scale": min(qualified, key=widths.get) if qualified else "mm",
        "fell_back": not qualified,
        "level": level,
        "n_patients": n,
        "n_resplits": n_resplits,
        "seed": seed,
        "numbers": numbers,
    }


def _source_groups(cfg: DictConfig, fit: str, cohort: str) -> list[list[str]]:
    """The groups of cohorts that are each fitted alone for one fit and target."""
    if fit == "F1":
        return [[cfg.calibration_cohort]]
    names = cfg.leave_one_out[cohort] if fit == "F2" else cfg.sources.keys()
    return [list(cfg.sources[name]) for name in names]


def fit_widest(
    patients: dict[str, tuple[np.ndarray, np.ndarray]],
    groups: Sequence[Sequence[str]],
    level: float,
    scale: str,
) -> RatioFit:
    """Fits each group (its cohorts pooled) and keeps the widest side of each."""
    fits = []
    for group in groups:
        pred = np.concatenate([patients[c][0] for c in group])
        ref = np.concatenate([patients[c][1] for c in group])
        q_lo, q_hi = ratio_quantiles(to_scale(ref, scale) - to_scale(pred, scale), level)
        fits.append(RatioFit(q_lo=float(q_lo), q_hi=float(q_hi), level=level, n=pred.size))
    return widest_ratio(fits)


def coverage_rows(
    patients: dict[str, tuple[np.ndarray, np.ndarray]], cfg: DictConfig, level: float, scale: str
) -> list[dict[str, Any]]:
    """How often each fit's range misses the reference, per cohort.

    Args:
        patients: `{cohort: (model mm, reference mm)}` of the patients in whom the model draws a
            measurable lesion, for one model, region and diameter.
        cfg: The run's config (sources, leave_one_out, calibration_cohort).
        level: Promised coverage.
        scale: `mm` or `proportional`.

    Returns:
        One row per fit and cohort. A cohort that is part of its own fit has verdict `in fit`
        and no miss counts.

    Raises:
        ValueError: An F2 target is a member of one of its own sources.
    """
    allowed = round(1.0 - level, 9)
    rows = []
    for fit_name in FITS:
        for cohort, (pred, ref) in patients.items():
            if fit_name == "F2" and cohort not in cfg.leave_one_out:
                continue  # F2 is defined only for the listed targets
            groups = _source_groups(cfg, fit_name, cohort)
            in_fit = any(cohort in group for group in groups)
            if in_fit and fit_name == "F2":
                raise ValueError(f"leave_one_out: {cohort} is a member of one of its own sources")
            fit = fit_widest(patients, groups, level, scale)
            above, below, width = score(pred, ref, fit.q_lo, fit.q_hi, scale)
            n = pred.size
            missed, share, low, high, verdict = None, None, None, None, "in fit"
            if not in_fit:
                missed, verdict = int((above | below).sum()), "INCONCLUSIVE"
                if n:
                    share = missed / n
                    low, high = clopper_pearson(missed, n)
                    if low > allowed:
                        verdict = "VIOLATED"
                    elif high <= allowed:
                        verdict = "HOLDS"
            rows.append(
                {
                    "fit": fit_name,
                    "cohort": cohort,
                    "n": n,
                    "n_missed": missed,
                    "miss_share": share,
                    "cp_lo": low,
                    "cp_hi": high,
                    "verdict": verdict,
                    "n_ref_above": None if in_fit else int(above.sum()),
                    "n_ref_below": None if in_fit else int(below.sum()),
                    "median_width_mm": float(np.median(width)) if n else None,
                    "q_lo": fit.q_lo,
                    "q_hi": fit.q_hi,
                    "n_fit": fit.n,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Agreement, product against volume, decisions
# ---------------------------------------------------------------------------


def _midpoints(ends: pd.Series) -> np.ndarray:
    """Midpoints `(n, 3)` of the diameters written as `"i j k;i j k"`."""
    pairs = [[[int(v) for v in end.split()] for end in text.split(";")] for text in ends]
    return np.asarray(pairs, dtype=float).reshape(-1, 2, 3).mean(axis=1)


def agreement_row(pair: pd.DataFrame, within_mm: float) -> dict[str, Any]:
    """Model against reference for one model, cohort and region.

    Args:
        pair: One row per patient with the measured columns suffixed `_model` and `_ref`.
        within_mm: Largest error that counts as close.

    Returns:
        Counts of "measurable", the share of patients on whom both agree, the diameter errors
        (model minus reference) where both are measurable, and `elsewhere`: how many of those
        have their long diameters far apart, which means a different lesion or slice.
    """
    model = pair["measurable_model"].to_numpy(dtype=bool)
    ref = pair["measurable_ref"].to_numpy(dtype=bool)
    both = model & ref
    row: dict[str, Any] = {
        "n": len(pair),
        "both": int(both.sum()),
        "model_only": int((model & ~ref).sum()),
        "reference_only": int((~model & ref).sum()),
        "neither": int((~model & ~ref).sum()),
        **_share_row("agree_", int((model == ref).sum()), len(pair)),
    }
    chosen = pair[both]
    for d in DIAMETERS:
        error = (chosen[f"{d}_mm_model"] - chosen[f"{d}_mm_ref"]).to_numpy(dtype=float)
        absolute, some = np.abs(error), error.size > 0
        close = (absolute <= within_mm + _TOLERANCE).mean() if some else np.nan
        row |= {
            f"{d}_median_abs_error_mm": np.median(absolute) if some else np.nan,
            f"{d}_p90_abs_error_mm": np.percentile(absolute, 90) if some else np.nan,
            f"{d}_median_error_mm": np.median(error) if some else np.nan,
            f"{d}_share_within_{within_mm:g}mm": close,
        }
    apart = np.linalg.norm(
        _midpoints(chosen["long_ends_model"]) - _midpoints(chosen["long_ends_ref"]), axis=1
    )
    row["elsewhere"] = int((apart > 0.5 * chosen["long_mm_ref"].to_numpy(dtype=float)).sum())
    return row


def product_volume_row(
    spd_model: np.ndarray,
    spd_ref: np.ndarray,
    vol_model: np.ndarray,
    vol_ref: np.ndarray,
    product_cutoff: float,
    volume_cutoff: float,
) -> dict[str, Any]:
    """Which of the two is more often off by more than RANO's progression cut-off.

    Args:
        spd_model: Model's sum of products per patient, `(n,)`.
        spd_ref: Reference's, `(n,)`; positive (the patient has a measurable lesion).
        vol_model: Model's enhancing volume, `(n,)`.
        vol_ref: Reference's, `(n,)`; positive.
        product_cutoff: A product ratio outside `[1 / c, c]` is off.
        volume_cutoff: The same for the volume ratio.

    Returns:
        Counts and shares of "off", the discordant pairs with the exact McNemar p, and how many
        are off by being too large (`high`) or too small (`low`).
    """
    n = len(spd_ref)
    off, sides = {}, {}
    for name, ratio, cut in (
        ("product", np.asarray(spd_model) / np.asarray(spd_ref), product_cutoff),
        ("volume", np.asarray(vol_model) / np.asarray(vol_ref), volume_cutoff),
    ):
        high, low = ratio > cut + _TOLERANCE, ratio < 1.0 / cut - _TOLERANCE
        off[name] = high | low
        sides |= {f"{name}_high": int(high.sum()), f"{name}_low": int(low.sum())}
    counts = {name: int(value.sum()) for name, value in off.items()}
    return {
        "n": n,
        "product_off": counts["product"],
        "volume_off": counts["volume"],
        **_share_row("product_", counts["product"], n),
        **_share_row("volume_", counts["volume"], n),
        "only_product": int((off["product"] & ~off["volume"]).sum()),
        "only_volume": int((off["volume"] & ~off["product"]).sum()),
        "mcnemar_p": mcnemar_p(off["product"], off["volume"]),
        **sides,
    }


def decide(
    agreement: pd.DataFrame, coverage: pd.DataFrame, product: pd.DataFrame, cfg: DictConfig
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """What goes into the tool (the protocol's rules) and whether each expectation was met."""
    models = list(cfg.models)
    adults = list(cfg.adult_cohorts)
    main = agreement[agreement["region"] == cfg.main_region].set_index(["model", "cohort"])
    cells = coverage[
        (coverage["region"] == cfg.main_region)
        & np.isclose(coverage["level"], cfg.main_level)
        & coverage["chosen"]
    ].set_index(["model", "fit", "cohort", "diameter"])["verdict"]
    off = product.set_index(["model", "cohort"])

    errors = {
        d: {c: main.at[(cfg.tool_model, c), f"{d}_median_abs_error_mm"] for c in adults}
        for d in DIAMETERS
    }
    limit = float(cfg.tool_rule.max_median_error_mm)
    ranged = {
        d: {c: cells[(cfg.tool_model, "F2", c, d)] for c in adults} for d in DIAMETERS
    }  # F2: every source but the target's own
    decision = {
        "show_pair": {
            "met": all(v <= limit for per in errors.values() for v in per.values()),
            "max_median_error_mm": limit,
            "value": errors,
        },
        "print_range": {
            "met": all(v != "VIOLATED" for per in ranged.values() for v in per.values()),
            "value": ranged,
        },
    }

    agree = main.at[(cfg.tool_model, "test"), "agree_share"]
    f1 = {
        m: {c: {d: cells[(m, "F1", c, d)] for d in DIAMETERS} for c in ("ssa", "ped")}
        for m in models
    }
    outside = ("ssa", "ped", "lockbox_ssa35", "lockbox_ucsf")
    violated = {
        fit: sum(
            cells[(m, fit, c, d)] == "VIOLATED" for m in models for c in outside for d in DIAMETERS
        )
        for fit in ("F1", "F2")
    }
    counts = {m: {k: off.at[(m, "test"), k] for k in ("product_off", "volume_off")} for m in models}
    checks = [
        (
            "On BraTS test `neurovision` and the reference agree on "
            '"measurable" in at least 95% of patients.',
            agree >= 0.95,
            agree,
        ),
        (
            "The median error of the long diameter is at most 2 mm on BraTS test and at most "
            "4 mm in every other adult cohort (`neurovision`).",
            all(v <= (2.0 if c == "test" else 4.0) for c, v in errors["long"].items()),
            errors["long"],
        ),
        (
            "F1 is VIOLATED for at least one diameter in SSA and in PED, for every model.",
            all("VIOLATED" in f1[m][c].values() for m in models for c in ("ssa", "ped")),
            f1,
        ),
        (
            "F2 is VIOLATED in fewer of the cells outside BraTS than F1.",
            violated["F2"] < violated["F1"],
            violated,
        ),
        (
            "On BraTS test the product is off in more patients than the volume, for every model.",
            all(c["product_off"] > c["volume_off"] for c in counts.values()),
            counts,
        ),
    ]
    expectations = [
        {"number": i, "text": text, "met": bool(met), "value": value}
        for i, (text, met, value) in enumerate(checks, start=1)
    ]
    return decision, expectations


def compare_rules(inside: pd.DataFrame, ends: pd.DataFrame, per_case: pd.DataFrame) -> pd.DataFrame:
    """Both ways of drawing the lines side by side (Amendment 2).

    Args:
        inside: Agreement table with lines that stay inside the tumour.
        ends: The same for lines of which only the ends count.
        per_case: All measured rows of the run with the lines inside, with `source` (a model or
            `reference`), `cohort` and `ends_leave`.

    Returns:
        One row per model, cohort and region: the median errors under both rules, and in how many
        patients with a pair a line of the ends-only rule leaves the tumour, in the model's mask
        and in the reference.
    """
    key = ["model", "cohort", "region"]
    drawn = per_case[per_case["long_mm"] > 0].copy()
    drawn["ends_leave"] = drawn["ends_leave"].astype(bool)
    left = drawn.groupby(["source", "cohort", "region"])["ends_leave"].agg(["size", "sum"])
    other = ends.set_index(key)
    rows = []
    for _, new in inside.iterrows():
        model, cohort, region = (new[k] for k in key)
        row: dict[str, Any] = {"model": model, "cohort": cohort, "region": region}
        for d in DIAMETERS:
            column = f"{d}_median_abs_error_mm"
            row[f"{d}_ends_mm"] = other.at[(model, cohort, region), column]
            row[f"{d}_inside_mm"] = new[column]
        for name, source in (("model", model), ("reference", "reference")):
            n, k = (int(v) for v in left.loc[(source, cohort, region)])
            row |= {f"{name}_n": n, f"{name}_leave": k, **_share_row(f"{name}_leave_", k, n)}
        rows.append(row)
    return pd.DataFrame(rows)


def rule_expectations(rules: pd.DataFrame, pair_shown: bool, cfg: DictConfig) -> list[dict]:
    """Expectations 8 to 10 of Amendment 2, for the tool's model and the main region."""
    main = rules[(rules["model"] == cfg.tool_model) & (rules["region"] == cfg.main_region)]
    main = main.set_index("cohort")
    test = {name: main.at["test", f"{name}_leave_share"] for name in ("model", "reference")}
    gaps = {
        d: {c: main.at[c, f"{d}_inside_mm"] - main.at[c, f"{d}_ends_mm"] for c in cfg.adult_cohorts}
        for d in DIAMETERS
    }
    limit = float(cfg.max_rule_gap_mm)
    checks = [
        (8, "The limit of the tool rule is met with lines that stay inside.", pair_shown, None),
        (
            9,
            "On BraTS test a line of the ends-only rule leaves the tumour core in at least one "
            "patient of five, in the reference as in the model.",
            all(share >= 0.2 for share in test.values()),
            test,
        ),
        (
            10,
            f"In every adult cohort the median errors of the two rules differ by less than "
            f"{limit} mm.",
            all(abs(gap) < limit for per in gaps.values() for gap in per.values()),
            gaps,
        ),
    ]
    return [{"number": i, "text": t, "met": bool(m), "value": v} for i, t, m, v in checks]


# ---------------------------------------------------------------------------
# Stage "read"
# ---------------------------------------------------------------------------


def read(cfg: DictConfig) -> dict[str, Any]:
    """Turns the measured tables into the result files; `summary.json` is written last.

    Raises:
        ValueError: `summary.json` exists and `overwrite` is false, or a table does not hold
            the cohort's patients.
    """
    out = _resolve(cfg.out_dir)
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} already has a summary.json; set overwrite=true")

    hashes: dict[str, str] = {}
    long_tables: list[pd.DataFrame] = []
    pairs: dict[tuple[str, str], pd.DataFrame] = {}
    volumes: dict[tuple[str, str], pd.DataFrame] = {}
    for cohort in cfg.cohorts:
        cases = _cases(cfg, cohort)
        tables = {}
        for source in ["reference", *cfg.models]:
            path = out / "measured" / source / f"{cohort}.csv"
            if not _is_complete(path, cases, cfg.regions):
                raise ValueError(f"{source} {cohort}: {path} is missing or incomplete")
            hashes[path.relative_to(out).as_posix()] = file_sha256(path)
            tables[source] = pd.read_csv(path, dtype={"case_id": str})
            long_tables.append(tables[source].assign(source=source, cohort=cohort))
        for model in cfg.models:
            key = (model, cohort)
            volumes[key] = _volume_table(cfg, model, cohort)
            if set(volumes[key].index) != set(cases):
                raise ValueError(f"{model} {cohort}: the volume table names other patients")
            name = cfg.volume_table.format(model=model, cohort=cohort)
            hashes[name] = file_sha256(_volume_path(cfg, model, cohort))
            pairs[key] = tables[model].merge(
                tables["reference"], on=["case_id", "region"], suffixes=("_model", "_ref")
            )

    def printed(model: str, region: str, diameter: str) -> dict[str, tuple]:
        """Per cohort: the patients in whom the MODEL draws a measurable lesion."""
        out_by_cohort = {}
        for cohort in cfg.cohorts:
            pair = pairs[(model, cohort)]
            rows = pair[(pair["region"] == region) & pair["measurable_model"]]
            out_by_cohort[cohort] = (
                rows[f"{diameter}_mm_model"].to_numpy(dtype=float),
                rows[f"{diameter}_mm_ref"].to_numpy(dtype=float),  # 0 if the reference has none
            )
        return out_by_cohort

    # The scale is chosen before anything is scored, on the calibration cohort alone.
    choice = choose_scale(
        {d: printed(cfg.tool_model, cfg.main_region, d)[cfg.calibration_cohort] for d in DIAMETERS},
        float(cfg.main_level),
        int(cfg.n_resplits),
        int(cfg.seed),
    )
    logger.info("chosen scale: %s (fell back: %s)", choice["scale"], choice["fell_back"])

    agreement, product, coverage = [], [], []
    for (model, cohort), pair in pairs.items():
        for region in cfg.regions:
            row = agreement_row(pair[pair["region"] == region], float(cfg.within_mm))
            agreement.append({"model": model, "cohort": cohort, "region": region, **row})
        et = pair[(pair["region"] == "ET") & pair["measurable_ref"]]
        volume = volumes[(model, cohort)].loc[et["case_id"]]
        row = product_volume_row(
            et["spd_mm2_model"].to_numpy(dtype=float),
            et["spd_mm2_ref"].to_numpy(dtype=float),
            volume["vol_pred_ET_ml"].to_numpy(dtype=float),
            volume["vol_ref_ET_ml"].to_numpy(dtype=float),
            float(cfg.product_cutoff),
            float(cfg.volume_cutoff),
        )
        product.append({"model": model, "cohort": cohort, **row})

    for model in cfg.models:
        for region in cfg.regions:
            for diameter in DIAMETERS:
                patients = printed(model, region, diameter)
                for level in cfg.levels:
                    for scale in SCALES:
                        head = {
                            "model": model,
                            "region": region,
                            "diameter": diameter,
                            "level": level,
                            "scale": scale,
                        }
                        coverage += [
                            {**head, **row, "chosen": scale == choice["scale"]}
                            for row in coverage_rows(patients, cfg, level, scale)
                        ]

    # The range the tool would carry: all adult sources, widest side (F3).
    fits: dict[str, Any] = {}
    for region in cfg.regions:
        for diameter in DIAMETERS:
            patients = printed(cfg.tool_model, region, diameter)
            groups = _source_groups(cfg, "F3", cfg.calibration_cohort)
            fits.setdefault(region, {})[diameter] = {
                str(level): fit_widest(patients, groups, level, choice["scale"]).to_dict()
                for level in cfg.levels
            }

    agreement_table, product_table = pd.DataFrame(agreement), pd.DataFrame(product)
    coverage_table = pd.DataFrame(coverage)
    # Int64 keeps counts as whole numbers although "in fit" rows leave them empty.
    counts = ["n_missed", "n_ref_above", "n_ref_below"]
    coverage_table[counts] = coverage_table[counts].astype("Int64")
    decision, expectations = decide(agreement_table, coverage_table, product_table, cfg)

    ensure_dir(out)
    _atomic_csv(agreement_table, out / "agreement.csv")
    _atomic_csv(coverage_table, out / "coverage.csv")
    _atomic_csv(product_table, out / "product_or_volume.csv")
    write_json(
        {
            "label": "exploratory",
            "tool_model": cfg.tool_model,
            "stay_inside": bool(cfg.stay_inside),
            "fit": "F3",
            "scale": choice["scale"],
            "offset_mm": _OFFSET_MM[choice["scale"]],
            "sources": {name: list(members) for name, members in cfg.sources.items()},
            "fits": fits,
        },
        out / "fits.json",
    )
    per_case = pd.concat(long_tables, ignore_index=True)
    first = ["source", "cohort"]
    _atomic_csv(
        per_case[first + [c for c in per_case.columns if c not in first]], out / "per_case.csv"
    )
    code, modified = git_revision(REPO_ROOT)
    summary = _plain(
        {
            "protocol": PROTOCOL,
            "label": "exploratory",
            "code": code,
            "code_modified": modified,
            "stay_inside": bool(cfg.stay_inside),
            "scale_choice": choice,
            "inputs_sha256": hashes,
            "decision": decision,
            "expectations": expectations,
        }
    )
    if cfg.compare_with:
        other = pd.read_csv(_resolve(cfg.compare_with) / "agreement.csv")
        rules = compare_rules(agreement_table, other, per_case)
        _atomic_csv(rules, out / "rules.csv")
        # Expectations 1 to 5 were written for the other rule; here they are only described.
        summary["part_1_statements_under_this_rule"] = summary.pop("expectations")
        summary["expectations"] = _plain(
            rule_expectations(rules, decision["show_pair"]["met"], cfg)
        )
    write_json(summary, out / "summary.json")
    return summary


# ---------------------------------------------------------------------------
# Stage "images": the same patient, another image (Amendment 1)
# ---------------------------------------------------------------------------


def _measure_condition(
    shard: Path, published: Path, tol: float, stay_inside: bool = False
) -> pd.DataFrame:
    """SPD and enhancing volume of every mask of one ladder condition, indexed by patient.

    Args:
        shard: Folder of `scripts/severity_ladder.py` with `per_case.csv` and `masks/`.
        published: The same condition of the published ladder run.
        tol: Largest allowed mean Dice difference per region.
        stay_inside: Whether the lines must stay inside the tumour.

    Raises:
        ValueError: Other patients than published, or a Dice that does not come out again.
    """
    new, old = (
        pd.read_csv(folder / "per_case.csv", dtype={"case_id": str}).set_index("case_id")
        for folder in (shard, published)
    )
    if set(new.index) != set(old.index):
        raise ValueError(f"{shard}: other patients than in {published}")
    for region in ("ET", "TC", "WT"):
        apart = float((new[f"dice_{region}"] - old[f"dice_{region}"]).abs().mean())
        if not apart <= tol:
            raise ValueError(
                f"{shard}: Dice of {region} is {apart:.4f} away from the published run"
            )
    rows = []
    for case_id in new.index:
        with np.load(shard / "masks" / f"{case_id}.npz") as saved:
            classes = saved["shown"]  # (D, H, W), the deployed mask; 1 mm voxels, axial last
        measured = measure_region(classes, "ET", (1.0, 1.0, 1.0), stay_inside=stay_inside)
        rows.append(
            {
                "case_id": case_id,
                "spd_mm2": measured.sum_of_products_mm2,
                "measurable": measured.measurable,
                "vol_et_ml": float(region_mask(classes, "ET").sum()) / 1000.0,
            }
        )
    return pd.DataFrame(rows).set_index("case_id")


def image_change_row(
    clean: pd.DataFrame, changed: pd.DataFrame, product_cutoff: float, volume_cutoff: float
) -> dict[str, Any]:
    """How often a fault of the image alone looks like growth.

    Args:
        clean: `spd_mm2`, `measurable`, `vol_et_ml` per patient on the scan as it is.
        changed: The same on the scan with the fault.
        product_cutoff: SPD ratio from which RANO speaks of progression.
        volume_cutoff: The same for the volume ratio.
    """
    kept = clean.index[clean["measurable"]]
    product = (changed["spd_mm2"].loc[kept] / clean["spd_mm2"].loc[kept]).to_numpy(dtype=float)
    volume = (changed["vol_et_ml"].loc[kept] / clean["vol_et_ml"].loc[kept]).to_numpy(dtype=float)
    grown = {
        "product": product >= product_cutoff - _TOLERANCE,
        "volume": volume >= volume_cutoff - _TOLERANCE,
    }
    row: dict[str, Any] = {"n": len(kept)}
    for name, ratio in (("product", product), ("volume", volume)):
        low, high = np.percentile(ratio, [2.5, 97.5])
        row |= {
            f"{name}_moved": int(grown[name].sum()),
            **_share_row(f"{name}_", int(grown[name].sum()), len(kept)),
            f"{name}_ratio_median": float(np.median(ratio)),
            f"{name}_ratio_p2_5": float(low),
            f"{name}_ratio_p97_5": float(high),
        }
    return row | {
        "only_product": int((grown["product"] & ~grown["volume"]).sum()),
        "only_volume": int((grown["volume"] & ~grown["product"]).sum()),
        "mcnemar_p": mcnemar_p(grown["product"], grown["volume"]),
        "lesion_lost": int((~changed["measurable"].loc[kept]).sum()),
    }


def read_images(cfg: DictConfig) -> dict[str, Any]:
    """Reads the masks of Amendment 1 and writes `image_change*.csv` and `image_change.json`."""
    block, out = cfg.image_change, ensure_dir(_resolve(cfg.out_dir))
    root, published, tol = _resolve(block.dir), _resolve(block.published), float(block.dice_tol)
    inside = bool(cfg.stay_inside)
    clean = _measure_condition(root / "none/level0", published / "none/level0", tol, inside)
    tables, rows = [clean.assign(kind="none")], []
    for kind in block.kinds:
        name = Path(kind) / f"level{block.level}"
        changed = _measure_condition(root / name, published / name, tol, inside)
        tables.append(changed.assign(kind=kind))
        row = image_change_row(clean, changed, float(cfg.product_cutoff), float(cfg.volume_cutoff))
        rows.append({"kind": kind, "level": int(block.level), **row})
    table = pd.DataFrame(rows)
    by_kind = table.set_index("kind")
    thick, bias = by_kind.loc["thick_slice"], by_kind.loc["bias"]
    expectations = [
        {
            "number": 6,
            "text": "With 7 mm slices the product moves in fewer patients than the volume.",
            "met": bool(thick["product_moved"] < thick["volume_moved"]),
        },
        {
            "number": 7,
            "text": "Under the bias field the product moves in at least as many patients as the "
            "volume.",
            "met": bool(bias["product_moved"] >= bias["volume_moved"]),
        },
    ]
    code, modified = git_revision(REPO_ROOT)
    summary = _plain(
        {
            "protocol": PROTOCOL,
            "label": "exploratory",
            "code": code,
            "code_modified": modified,
            "model": cfg.tool_model,
            "to_name_in_the_tool": {
                which: table.loc[table[f"{which}_share"] > float(block.name_above), "kind"].tolist()
                for which in ("product", "volume")
            },
            "expectations": expectations,
        }
    )
    _atomic_csv(pd.concat(tables).reset_index(), out / "image_change_per_case.csv")
    _atomic_csv(table, out / "image_change.csv")
    write_json(summary, out / "image_change.json")
    return summary


def run(cfg: DictConfig) -> None:
    """Runs the stages named by `cfg.stage`."""
    if cfg.stage not in ("measure", "read", "all", "images"):
        raise ValueError(f"stage must be measure, read, all or images, got '{cfg.stage}'")
    if cfg.stage == "images":
        read_images(cfg)
    if cfg.stage in ("measure", "all"):
        measure(cfg)
    if cfg.stage in ("read", "all"):
        read(cfg)


@hydra.main(
    version_base="1.3",
    config_path=str(REPO_ROOT / "configs"),
    config_name="analysis/two_diameters",
)
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/two_diameters.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
