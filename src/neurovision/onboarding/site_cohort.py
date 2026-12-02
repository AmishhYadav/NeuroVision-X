"""M1 of the site onboarding kit: load and validate one site's labelled cohort.

A "site" is a hospital that has run the model on `k` of its own cases and labelled them. This
module checks that the inputs are complete and consistent, then builds the three things the later
kit modules need: per-region loss curves (for conformal thresholds), per-case Dice, and the
entropy (ENT) signal the refusal gate uses.

Nothing is re-implemented here: curves come from `scripts/conformal.extract_curves` (reached via
`scripts/conformal_v2.py`, exactly as `scripts/lockbox_apply.py` does), and ENT comes from
`neurovision.analysis.detection.case_entropy_scalars`.

On-disk inputs:
  <site_dir_prep>/<case>/image.npy, label.npy, meta.json   BraTS-preprocessed layout; `label.npy`
                                                           is the project's remapped class map
                                                           with values in {0, 1, 2, 3}
  <eval_dir>/logits/<case>.npy       fp16 logits `(C, D, H, W)`, C = 3, channel order (ET, TC, WT)
  <eval_dir>/per_case_metrics.csv    `case_id`, `dice_WT`, `dice_TC`, `dice_ET`, ...
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neurovision.analysis import detection
from neurovision.analysis.replay import available_logit_cases, load_case_logits
from neurovision.analysis.statistics import load_per_case
from neurovision.uncertainty.conformal import EXTENDED_THRESHOLDS, CaseLossCurve

logger = logging.getLogger(__name__)

# scripts/ is not a package, so it is located relative to this file (repo_root/scripts), the same
# way the other script-reusing code does. This is not a data path.
_SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
_VALID_LABELS = frozenset({0, 1, 2, 3})  # background, necrotic core, edema, enhancing tumour
_EMPTY_RULES = ("zero", "exclude")
_PREP_FILES = ("image.npy", "label.npy", "meta.json")
_SHOWN = 5  # how many offending ids an error message lists


def _load_script(name: str) -> Any:
    """Loads `scripts/<name>.py` as module `<name>_script`, reusing an already-loaded copy."""
    module_name = f"{name}_script"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS_DIR / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError(f"site_cohort: cannot import scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    # Registered BEFORE it runs: dataclasses and Hydra look the module up by name mid-execution.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True, eq=False)
class SiteCohort:
    """One site's validated cohort. Every per-case container is aligned to `case_ids`.

    Attributes:
        model: Model key the logits belong to (e.g. "neurovision").
        case_ids: Sorted case ids; all `k` cases, none dropped.
        curves: region -> loss curves, one per case, in `case_ids` order. Cases whose reference
            is empty for that region are KEPT in the list (conformal_v2's convention): they
            carry `empty_gt == True`, and the `empty` rule is applied later by
            `CaseLossCurve.miss_rate_with(empty)` (NaN row under "exclude", zero row under
            "zero"). So list position i always means `case_ids[i]`.
        dice: Per-case Dice, index `case_id`, columns `dice_WT`, `dice_TC`, `dice_ET`.
        ent: Per-case mean foreground entropy (the gate's `ENT` signal), index `case_id`. A case
            with no predicted foreground has undefined entropy and gets +inf, i.e. it is above
            every cut-point and always refused (the risk gate's rule).
        n_excluded_empty: region -> number of cases dropped from that region's risk because the
            reference is empty and the rule is "exclude" (always 0 for a "zero" region).
        sha256_inputs: `per_case_metrics.csv` -> SHA-256 hex; `logits_n_files` and
            `logits_total_bytes` -> decimal strings (logits are too large to hash each).
    """

    model: str
    case_ids: tuple[str, ...]
    curves: dict[str, list[CaseLossCurve]]
    dice: pd.DataFrame
    ent: pd.Series
    n_excluded_empty: dict[str, int]
    sha256_inputs: dict[str, str]


def _sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fmt(ids: Sequence[str]) -> str:
    """Short, sorted preview of offending ids for an error message."""
    ids = sorted(ids)
    more = f" (+{len(ids) - _SHOWN} more)" if len(ids) > _SHOWN else ""
    return f"{ids[:_SHOWN]}{more}"


def _prep_case_dirs(site_dir_prep: Path) -> list[str]:
    """Names of case sub-directories of the preprocessed site directory (hidden ones ignored)."""
    if not site_dir_prep.is_dir():
        raise ValueError(f"site_dir_prep {site_dir_prep} is not a directory.")
    return sorted(
        p.name for p in site_dir_prep.iterdir() if p.is_dir() and not p.name.startswith(".")
    )


def _check_case_sets(
    site_dir_prep: Path, eval_dir: Path, logit_ids: list[str], metric_ids: list[str]
) -> list[str]:
    """Requires logits, preprocessed cases and metrics rows to cover exactly the same cases.

    A silent inner join would quietly drop cases and bias every later number, so every
    disagreement is an error that names the ids.

    Returns:
        The sorted shared case ids.
    """
    if not logit_ids:
        raise ValueError(f"no logits found under {eval_dir / 'logits'}.")
    prep_ids = _prep_case_dirs(site_dir_prep)

    # Logits that cannot be scored: no label / meta (image.npy is also required by the layout).
    incomplete = [
        c for c in logit_ids if not all((site_dir_prep / c / f).is_file() for f in _PREP_FILES)
    ]
    if incomplete:
        raise ValueError(
            f"{len(incomplete)} case(s) have logits but are missing image.npy, label.npy or "
            f"meta.json under {site_dir_prep}: {_fmt(incomplete)}."
        )
    no_logits = sorted(set(prep_ids) - set(logit_ids))
    if no_logits:
        raise ValueError(
            f"{len(no_logits)} preprocessed/labelled case(s) have no logits under "
            f"{eval_dir / 'logits'}: {_fmt(no_logits)}. Run inference on them or remove them."
        )
    only_logits = set(logit_ids) - set(metric_ids)
    only_metrics = set(metric_ids) - set(logit_ids)
    if only_logits or only_metrics:
        raise ValueError(
            "per_case_metrics.csv and logits/ cover different cases: "
            f"{len(only_logits)} with logits but no metrics row {_fmt(list(only_logits))}; "
            f"{len(only_metrics)} with a metrics row but no logits {_fmt(list(only_metrics))}."
        )
    return sorted(logit_ids)


def _check_labels(site_dir_prep: Path, case_ids: Sequence[str]) -> None:
    """Every label is in {0,1,2,3} and has a non-empty whole tumour (any label > 0)."""
    bad_values: list[str] = []
    empty_wt: list[str] = []
    for case_id in case_ids:
        label = np.load(site_dir_prep / case_id / "label.npy")  # integer class map (D, H, W)
        if not set(np.unique(label).tolist()) <= _VALID_LABELS:
            bad_values.append(case_id)
        elif not (label > 0).any():
            empty_wt.append(case_id)
    if bad_values:
        raise ValueError(
            f"label.npy has values outside {{0,1,2,3}} in {len(bad_values)} case(s): "
            f"{_fmt(bad_values)}. Labels must be the project's remapped class map "
            "(raw BraTS label 4 becomes 3)."
        )
    if empty_wt:
        raise ValueError(
            f"empty whole-tumour reference in {len(empty_wt)} case(s): {_fmt(empty_wt)}. "
            "The kit needs labelled tumour cases."
        )


def load_site_cohort(
    site_dir_prep: Path,
    eval_dir: Path,
    *,
    model: str,
    regions: Sequence[str] = ("WT", "TC", "ET"),
    empty: Mapping[str, str] | None = None,
    min_k: int = 10,
    curves_cache_dir: Path,
    postprocess_cfg: Mapping[str, Any] | None = None,
) -> SiteCohort:
    """Loads, validates and summarises one site's labelled cohort.

    Args:
        site_dir_prep: Preprocessed site cases, `<case>/{image.npy,label.npy,meta.json}`.
        eval_dir: Directory with `logits/` (fp16, `(3, D, H, W)`, channels ET, TC, WT) and
            `per_case_metrics.csv`, as written by `scripts/evaluate.py save_logits=true`.
        model: Model key, used for labelling and to separate curve caches.
        regions: Regions to build curves for.
        empty: region -> "zero" | "exclude": how an empty reference is scored. Defaults to
            `{"ET": "zero", "TC": "exclude", "WT": "exclude"}` (the conformal v2 convention).
        min_k: Smallest acceptable number of cases.
        curves_cache_dir: Where curves are cached (a `<model>` sub-directory is used).
        postprocess_cfg: Accepted for API stability but NOT used: curves are built on the raw
            sigmoid thresholds and ENT on the raw logits, neither of which is post-processed.

    Returns:
        A `SiteCohort`.

    Raises:
        ValueError: A case-set mismatch, invalid labels, empty whole-tumour reference, missing
            metrics columns, a bad `empty` rule, or fewer than `min_k` cases.
    """
    del postprocess_cfg  # see docstring
    site_dir_prep, eval_dir = Path(site_dir_prep), Path(eval_dir)
    empty_rules = dict({"ET": "zero", "TC": "exclude", "WT": "exclude"} if empty is None else empty)
    regions = list(regions)
    for region in regions:
        if empty_rules.get(region) not in _EMPTY_RULES:
            raise ValueError(
                f"empty rule for region {region!r} must be one of {_EMPTY_RULES}, "
                f"got {empty_rules.get(region)!r}."
            )

    metrics_path = eval_dir / "per_case_metrics.csv"
    if not metrics_path.is_file():
        raise ValueError(f"no per_case_metrics.csv at {metrics_path}.")
    metrics = load_per_case(metrics_path)
    metrics.index = metrics.index.astype(str)
    if metrics.index.has_duplicates:
        dupes = list(metrics.index[metrics.index.duplicated()])
        raise ValueError(f"per_case_metrics.csv has duplicate case ids: {_fmt(dupes)}.")

    logit_ids = available_logit_cases(eval_dir)
    case_ids = _check_case_sets(site_dir_prep, eval_dir, logit_ids, list(metrics.index))
    _check_labels(site_dir_prep, case_ids)

    k = len(case_ids)
    if k < min_k:
        raise ValueError(
            f"k={k} < {min_k}: CRC at alpha 0.10 is infeasible below 9 cases; " "label more cases."
        )

    dice_cols = [f"dice_{r}" for r in ("WT", "TC", "ET")]
    absent = [c for c in dice_cols if c not in metrics.columns]
    if absent:
        raise ValueError(f"per_case_metrics.csv lacks column(s) {absent}.")
    dice = metrics.loc[case_ids, dice_cols].astype(float)

    # Curves: the existing extractor, extended grid (fp16 logits are cast to float32 inside it).
    # Its cache key does not include the case list, so the result is re-checked below.
    conformal_v2 = _load_script("conformal_v2")
    by_region = conformal_v2.extract_curves(
        eval_dir,
        site_dir_prep,
        Path(curves_cache_dir) / model,
        regions=regions,
        thresholds=EXTENDED_THRESHOLDS,
    )
    curves: dict[str, list[CaseLossCurve]] = {}
    for region in regions:
        ordered = sorted(by_region[region], key=lambda c: c.case_id)
        if [c.case_id for c in ordered] != case_ids:
            raise ValueError(
                f"cached/extracted curves for {region} cover different cases than the logits "
                f"({len(ordered)} vs {k}); delete {Path(curves_cache_dir) / model} and rerun."
            )
        curves[region] = ordered
    n_excluded = {
        r: sum(c.empty_gt for c in curves[r]) if empty_rules[r] == "exclude" else 0 for r in regions
    }

    # ENT: the same scalar the risk gate used (NV-ENT / NN-ENT), one case in memory at a time.
    ent_values = {}
    for case_id in case_ids:
        logits = load_case_logits(eval_dir, case_id)  # float32 (3, D, H, W)
        value = float(detection.case_entropy_scalars(logits)["ent_mean_fg_mean"])
        ent_values[case_id] = np.inf if np.isnan(value) else value  # NaN -> +inf (always refuse)
    ent = pd.Series(ent_values, name="ENT", dtype=float).loc[case_ids]
    ent.index.name = "case_id"

    logit_files = [eval_dir / "logits" / f"{c}.npy" for c in case_ids]
    sha256_inputs = {
        "per_case_metrics.csv": _sha256_file(metrics_path),
        "logits_n_files": str(len(logit_files)),
        "logits_total_bytes": str(sum(p.stat().st_size for p in logit_files)),
    }
    logger.info("site cohort %s: k=%d, excluded-empty %s", model, k, n_excluded)
    return SiteCohort(
        model=model,
        case_ids=tuple(case_ids),
        curves=curves,
        dice=dice,
        ent=ent,
        n_excluded_empty=n_excluded,
        sha256_inputs=sha256_inputs,
    )
