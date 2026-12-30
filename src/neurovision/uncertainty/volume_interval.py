"""An interval around a tumour volume, built by split conformal prediction.

A segmentation model reports a volume `V`; the expert outline says `G`. On a set of patients
where both are known (the calibration set) we measure how wrong `V` was, and take a high
quantile of those errors. Adding that quantile to a new patient's `V` gives an interval that
contains `G` with at least the chosen probability -- averaged over patients who are
exchangeable with the calibration set (same hospital mix, scanners and labelling rules), and
with no promise beyond that.

All volumes are in cm3. Errors are measured on the scale `l(v) = ln(v + 0.5)`: a difference on
this scale is roughly a percentage for a large tumour and roughly an absolute amount for a tiny
one, and an empty mask or a missing region (v = 0) stays a finite number.

Two ways to build the interval:

  * "ratio": one correction for everyone, `l(V) + [q_lo, q_hi]`.
  * "band": a width per patient. The mask at a high probability threshold is small and the mask
    at a low threshold is large; their volumes are the starting limits `L` and `U`, and one
    number `q` widens (or narrows) both.

Numpy only, so the clinical tool can import it. (`scipy` is imported inside
`clopper_pearson`, which the tool does not need.)

Protocol: docs/research_docs/protocols/volume_interval_protocol.md.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

OFFSET_CM3 = 0.5  # added before the logarithm; about a sphere 1 cm across
TOLERANCE_CM3 = 1e-9  # an interval end that equals the reference volume counts as covering it
# A rank such as (n + 1) * 0.05 should be a whole number but floating point can give
# 0.9999999999999998 or 19.000000000000004. Rounding first stops floor/ceil jumping a whole rank.
_ROUND_DECIMALS = 9


# ---------------------------------------------------------------------------
# The volume scale
# ---------------------------------------------------------------------------


def log_volume(volume: np.ndarray | float) -> np.ndarray:
    """`ln(v + 0.5)` for volumes in cm3.

    Raises:
        ValueError: A volume is negative or NaN.
    """
    v = np.asarray(volume, dtype=np.float64)
    if np.isnan(v).any() or (v < 0).any():
        raise ValueError("volumes must be non-negative numbers (no NaN)")
    return np.log(v + OFFSET_CM3)


def volume_from_log(x: np.ndarray | float) -> np.ndarray:
    """Inverse of `log_volume`, cut at 0 (a volume cannot be negative). `inf` stays `inf`."""
    return np.maximum(np.exp(np.asarray(x, dtype=np.float64)) - OFFSET_CM3, 0.0)


# ---------------------------------------------------------------------------
# Ranks
# ---------------------------------------------------------------------------


def _check_level(level: float) -> float:
    """Returns the allowed miss probability `a = 1 - level`."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between 0 and 1, got {level}")
    return 1.0 - level


def _floor_rank(x: float) -> int:
    return math.floor(round(x, _ROUND_DECIMALS))


def _ceil_rank(x: float) -> int:
    return math.ceil(round(x, _ROUND_DECIMALS))


def _kth_smallest(ordered: np.ndarray, rank: int) -> np.ndarray:
    """The `rank`-th smallest (1-based) along the last axis of an already sorted array.

    A rank below 1 means "no calibration value is small enough" (-inf); a rank above n means
    "no value is large enough" (+inf). That side of the interval is then left open.
    """
    n = ordered.shape[-1]
    if rank < 1:
        return np.full(ordered.shape[:-1], -np.inf)
    if rank > n:
        return np.full(ordered.shape[:-1], np.inf)
    return ordered[..., rank - 1]


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


def _number_to_json(value: float) -> float | str:
    """A float for JSON; infinities as the strings "inf" / "-inf" (strict JSON has no infinity)."""
    if math.isnan(value):
        raise ValueError("a fitted quantile is NaN")
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


def _number_from_json(value: float | str) -> float:
    out = float(value)  # float("inf") and float("-inf") parse
    if math.isnan(out):
        raise ValueError("a fitted quantile is NaN")
    return out


@dataclass(frozen=True)
class RatioFit:
    """One correction for everyone: the interval is `l(V) + [q_lo, q_hi]`.

    Attributes:
        q_lo: Lower error quantile on the log scale (usually negative); may be -inf.
        q_hi: Upper error quantile; may be +inf.
        level: Promised coverage, e.g. 0.9.
        n: Number of calibration patients.
    """

    q_lo: float
    q_hi: float
    level: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary."""
        return {
            "q_lo": _number_to_json(self.q_lo),
            "q_hi": _number_to_json(self.q_hi),
            "level": self.level,
            "n": self.n,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RatioFit:
        """Inverse of `to_dict`."""
        return cls(
            q_lo=_number_from_json(data["q_lo"]),
            q_hi=_number_from_json(data["q_hi"]),
            level=float(data["level"]),
            n=int(data["n"]),
        )


@dataclass(frozen=True)
class BandFit:
    """A width per patient: the interval is `[L - q, U + q]` on the log scale.

    Attributes:
        q: Error quantile; negative means the band was wider than needed; may be +inf.
        level: Promised coverage.
        n: Number of calibration patients.
    """

    q: float
    level: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary."""
        return {"q": _number_to_json(self.q), "level": self.level, "n": self.n}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BandFit:
        """Inverse of `to_dict`."""
        return cls(q=_number_from_json(data["q"]), level=float(data["level"]), n=int(data["n"]))


# ---------------------------------------------------------------------------
# "ratio"
# ---------------------------------------------------------------------------


def ratio_errors(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """`e = l(G) - l(V)` per patient; positive means the model under-measured."""
    return log_volume(ref) - log_volume(pred)


def ratio_quantiles(
    errors: np.ndarray, level: float, symmetric: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """`(q_lo, q_hi)` of calibration errors, along the last axis.

    Works on one calibration set, shape `(n,)`, or on many at once, shape `(H, n)` (used for the
    repeated random splits).

    Args:
        errors: Output of `ratio_errors`.
        level: Promised coverage.
        symmetric: If True, one quantile of `|e|` gives `[-q, q]`. It needs fewer patients
            (the two-sided form needs 19 at level 0.90 before both sides are finite).

    Returns:
        Two arrays of shape `errors.shape[:-1]`.
    """
    a = _check_level(level)
    e = np.asarray(errors, dtype=np.float64)
    n = e.shape[-1]
    # The "+ 1" counts the new patient as one more draw from the same population.
    if symmetric:
        q = _kth_smallest(np.sort(np.abs(e), axis=-1), _ceil_rank((n + 1) * (1.0 - a)))
        return -q, q
    ordered = np.sort(e, axis=-1)
    q_lo = _kth_smallest(ordered, _floor_rank((n + 1) * a / 2.0))
    q_hi = _kth_smallest(ordered, _ceil_rank((n + 1) * (1.0 - a / 2.0)))
    return q_lo, q_hi


def fit_ratio(pred: np.ndarray, ref: np.ndarray, level: float, symmetric: bool = False) -> RatioFit:
    """Fits the "ratio" interval on calibration patients.

    Args:
        pred: Predicted volumes in cm3, shape `(n,)`.
        ref: Reference volumes in cm3, shape `(n,)`.
        level: Promised coverage.
        symmetric: See `ratio_quantiles`.
    """
    errors = ratio_errors(pred, ref)
    q_lo, q_hi = ratio_quantiles(errors, level, symmetric)
    return RatioFit(q_lo=float(q_lo), q_hi=float(q_hi), level=level, n=int(errors.size))


def ratio_limits(
    pred: np.ndarray, q_lo: np.ndarray | float, q_hi: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """`(lower, upper)` in cm3 for given quantiles; `q_lo` / `q_hi` may broadcast against `pred`."""
    centre = log_volume(pred)
    return volume_from_log(centre + q_lo), volume_from_log(centre + q_hi)


def ratio_interval(pred: np.ndarray, fit: RatioFit) -> tuple[np.ndarray, np.ndarray]:
    """The interval for new patients.

    Args:
        pred: Predicted volumes in cm3.
        fit: A `RatioFit`.

    Returns:
        `(lower, upper)` in cm3; `upper` may be inf.
    """
    return ratio_limits(pred, fit.q_lo, fit.q_hi)


# ---------------------------------------------------------------------------
# "band"
# ---------------------------------------------------------------------------


def band_errors(vol_small: np.ndarray, vol_large: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """`e = max(L - l(G), l(G) - U)` per patient.

    Positive: the reference fell outside the band by that much. Negative: it was inside, with
    that much room to spare.

    Args:
        vol_small: Volume of the small mask (high probability threshold), cm3.
        vol_large: Volume of the large mask (low threshold), cm3.
        ref: Reference volume, cm3.
    """
    g = log_volume(ref)
    return np.maximum(log_volume(vol_small) - g, g - log_volume(vol_large))


def band_quantile(errors: np.ndarray, level: float) -> np.ndarray:
    """The `ceil((n+1) level)`-th smallest band error along the last axis (inf if out of range)."""
    a = _check_level(level)
    ordered = np.sort(np.asarray(errors, dtype=np.float64), axis=-1)
    return _kth_smallest(ordered, _ceil_rank((ordered.shape[-1] + 1) * (1.0 - a)))


def fit_band(
    vol_small: np.ndarray, vol_large: np.ndarray, ref: np.ndarray, level: float
) -> BandFit:
    """Fits the "band" interval on calibration patients (arguments as in `band_errors`)."""
    errors = band_errors(vol_small, vol_large, ref)
    return BandFit(q=float(band_quantile(errors, level)), level=level, n=int(errors.size))


def band_limits(
    vol_small: np.ndarray, vol_large: np.ndarray, q: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """`(lower, upper)` in cm3 for a given `q`; `q` may broadcast against the volumes.

    A negative `q` narrows the band. If it narrows a thin band so far that the two ends cross,
    both ends are set to the middle of the band (the mean of `L` and `U` on the log scale), so
    the result is a single point rather than a reversed interval.
    """
    low = log_volume(vol_small)
    high = log_volume(vol_large)
    lower = low - q
    upper = high + q
    crossed = lower > upper
    middle = (low + high) / 2.0
    lower = np.where(crossed, middle, lower)
    upper = np.where(crossed, middle, upper)
    return volume_from_log(lower), volume_from_log(upper)


def band_interval(
    vol_small: np.ndarray, vol_large: np.ndarray, fit: BandFit
) -> tuple[np.ndarray, np.ndarray]:
    """The interval for new patients: `(lower, upper)` in cm3 (see `band_limits`)."""
    return band_limits(vol_small, vol_large, fit.q)


# ---------------------------------------------------------------------------
# Combining sources, and repeated visits
# ---------------------------------------------------------------------------


def _common_level(fits: Sequence[RatioFit] | Sequence[BandFit]) -> float:
    if not fits:
        raise ValueError("no fits to combine")
    levels = {f.level for f in fits}
    if len(levels) != 1:
        raise ValueError(f"fits have different levels: {sorted(levels)}")
    return levels.pop()


def widest_ratio(fits: Sequence[RatioFit]) -> RatioFit:
    """The widest side of each fit: lowest `q_lo`, highest `q_hi`.

    `n` of the result is the total number of calibration patients across the fits. It records
    how much data went in; the ranks were computed per source, not on the total.
    """
    level = _common_level(fits)
    return RatioFit(
        q_lo=min(f.q_lo for f in fits),
        q_hi=max(f.q_hi for f in fits),
        level=level,
        n=sum(f.n for f in fits),
    )


def widest_band(fits: Sequence[BandFit]) -> BandFit:
    """The largest `q` of the fits; `n` is the total number of patients (as in `widest_ratio`)."""
    level = _common_level(fits)
    return BandFit(q=max(f.q for f in fits), level=level, n=sum(f.n for f in fits))


def weighted_ratio_fit(
    pred: np.ndarray, ref: np.ndarray, groups: np.ndarray, level: float
) -> RatioFit:
    """ "ratio" fit for data with several visits per patient (see `weighted_error_fit`).

    Args:
        pred: Predicted volumes in cm3, shape `(N,)`, one per visit.
        ref: Reference volumes, shape `(N,)`.
        groups: Patient id of each visit, shape `(N,)`.
        level: Promised coverage.
    """
    return weighted_error_fit(ratio_errors(pred, ref), groups, level)


def weighted_error_fit(errors: np.ndarray, groups: np.ndarray, level: float) -> RatioFit:
    """Two-sided limits of calibration errors when patients have several visits.

    Every patient weighs the same. Visits of one patient are not independent, so a patient with
    ten scans must not count ten times. With `K` patients, each of the `n_k` visits of patient
    `k` gets weight `1 / ((K + 1) n_k)`. The remaining `1 / (K + 1)` stands for the new patient
    and is placed at +inf (and at -inf for the lower side). With one visit per patient this
    equals `fit_ratio`.

    The errors may be those of single volumes (`ratio_errors`) or of the change between two
    visits (reference change minus predicted change, both on the log scale).

    Args:
        errors: One error per visit (or per pair of visits), shape `(N,)`.
        groups: Patient id of each entry, shape `(N,)`.
        level: Promised coverage.

    Returns:
        A `RatioFit` whose `n` is the number of PATIENTS.
    """
    a = _check_level(level)
    errors = np.asarray(errors, dtype=np.float64)
    ids = np.asarray(groups)
    if ids.shape != errors.shape:
        raise ValueError(f"groups has shape {ids.shape}, volumes have {errors.shape}")
    _, inverse, visits = np.unique(ids, return_inverse=True, return_counts=True)
    k = visits.size
    # Weights in units of "one patient" (each patient adds up to 1), i.e. times (K + 1).
    weights = 1.0 / visits[inverse]
    need = round((k + 1) * (1.0 - a / 2.0), _ROUND_DECIMALS)

    def upper(values: np.ndarray) -> float:
        order = np.argsort(values, kind="stable")
        cumulative = np.round(np.cumsum(weights[order]), _ROUND_DECIMALS)
        hit = int(np.searchsorted(cumulative, need, side="left"))  # first value reaching `need`
        return float(values[order][hit]) if hit < values.size else float("inf")

    # The lower side is the same rule applied to the errors with their sign flipped.
    return RatioFit(q_lo=-upper(-errors), q_hi=upper(errors), level=level, n=int(k))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def covered(lower: np.ndarray, upper: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Boolean: the reference volume lies in `[lower, upper]` (ends included, cm3)."""
    g = np.asarray(ref, dtype=np.float64)
    return (g >= np.asarray(lower) - TOLERANCE_CM3) & (g <= np.asarray(upper) + TOLERANCE_CM3)


def width_factor(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """`(upper + 0.5) / (lower + 0.5)`: 1 is a point, 2 means the top is twice the bottom."""
    return (np.asarray(upper, dtype=np.float64) + OFFSET_CM3) / (
        np.asarray(lower, dtype=np.float64) + OFFSET_CM3
    )


def clopper_pearson(k: int, n: int, ci: float = 0.95) -> tuple[float, float]:
    """Exact confidence interval for a proportion, `k` events in `n` trials.

    Args:
        k: Number of events (here: patients whose reference fell outside the interval).
        n: Number of patients.
        ci: Confidence level.

    Returns:
        `(low, high)`; `low` is 0 when `k == 0`, `high` is 1 when `k == n`.
    """
    from scipy.stats import beta  # local import: the clinical tool never needs this function

    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need n > 0 and 0 <= k <= n, got k={k}, n={n}")
    tail = (1.0 - ci) / 2.0
    low = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return low, high
