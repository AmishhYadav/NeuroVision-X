"""Tests for neurovision.onboarding.recalibrate on tiny synthetic cohorts (CPU, no files)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurovision.analysis.local_recalibration import min_feasible_k
from neurovision.onboarding.recalibrate import UNRESTORABLE_MESSAGE, VERDICT_RULE, recalibrate_site
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.uncertainty.conformal import CaseLossCurve

GRID = (0.1, 0.3, 0.5, 0.7, 0.9)
MASK = (300, 250, 200, 150, 100)  # bigger mask at lower threshold; ground truth is 100 voxels
FN_STEPS = (0, 1, 2, 4, 8)  # false-negative voxels per unit of "case badness" at each threshold
KW = dict(n_splits=20, seed=1)


def _curve(case_id: str, fn: tuple[int, ...], gt: int = 100, region: str = "WT") -> CaseLossCurve:
    return CaseLossCurve(case_id, region, gt, GRID, fn, MASK)


def _cohort(curves_by_region: dict[str, list[CaseLossCurve]], model: str = "m") -> SiteCohort:
    ids = tuple(c.case_id for c in next(iter(curves_by_region.values())))
    return SiteCohort(
        model=model,
        case_ids=ids,
        curves=curves_by_region,
        dice=pd.DataFrame(index=list(ids)),
        ent=pd.Series(0.0, index=list(ids)),
        n_excluded_empty={r: 0 for r in curves_by_region},
        sha256_inputs={},
    )


def _graded(n: int, region: str = "WT") -> list[CaseLossCurve]:
    """Case i misses `i % 10 * step` voxels, so the mean miss rate is [0, .045, .09, .18, .36]."""
    return [
        _curve(f"c{i:02d}", tuple(s * (i % 10) for s in FN_STEPS), region=region) for i in range(n)
    ]


def _row(df: pd.DataFrame, region: str, alpha: float, guarantee: str) -> pd.Series:
    sel = df[(df.region == region) & np.isclose(df.alpha, alpha) & (df.guarantee == guarantee)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_crc_recommendation_matches_hand_computation():
    # n = 10, R(tau) = [0, .045, .09, .18, .36]; adjusted (10 R + 1)/11 = [.091, .132, .173, ..]
    cohort = _cohort({"WT": _graded(10)})
    df = recalibrate_site(
        cohort, alphas=(0.10, 0.20), guarantees=("crc",), empty={"WT": "exclude"}, **KW
    )
    tight = _row(df, "WT", 0.10, "crc")
    assert tight.feasible and tight.threshold == 0.1  # only the lowest threshold passes
    assert tight.calibrated_risk == pytest.approx(0.0)
    assert tight.min_achievable == pytest.approx(1 / 11)
    loose = _row(df, "WT", 0.20, "crc")
    assert loose.threshold == 0.5  # (10 * .09 + 1) / 11 = .1727 <= .2 < .2545 at 0.7
    assert loose.calibrated_risk == pytest.approx(0.09)
    # v2: the fit is feasible, but 10 cases cannot rule out a floor above 0.20 (floor_hi ~ 0.26).
    assert loose.verdict == "NEEDS_MORE_CASES"


def test_too_few_cases_needs_more_cases_with_right_k():
    cohort = _cohort({"WT": _graded(10)})
    df = recalibrate_site(
        cohort, alphas=(0.05,), guarantees=("crc",), empty={"WT": "exclude"}, **KW
    )
    row = _row(df, "WT", 0.05, "crc")
    assert not row.feasible
    assert row.verdict == "NEEDS_MORE_CASES"
    assert row.k_needed == 19  # (1 - .05) / (.05 - 0) = 19: 1 / (k + 1) <= .05 needs k >= 19
    assert row.structural_floor_k == 19
    # The same arithmetic as the library's own rule where it applies (exclude).
    assert row.k_needed == min_feasible_k(cohort.curves["WT"], 0.05, k_max=1000)
    assert "cannot tell" in row.message
    # With enough cases to pin the floor below alpha too (100 cases: floor_hi ~ 0.024), feasible.
    big = recalibrate_site(
        _cohort({"WT": _graded(100)}),
        alphas=(0.05,),
        guarantees=("crc",),
        empty={"WT": "exclude"},
        **KW,
    )
    assert _row(big, "WT", 0.05, "crc").verdict == "FEASIBLE"


def _high_floor(n_bad: int, n: int) -> list[CaseLossCurve]:
    """`n_bad` cases miss half their tissue even at the lowest threshold; the rest miss nothing."""
    return [_curve(f"c{i:02d}", (50,) * 5 if i < n_bad else (0,) * 5) for i in range(n)]


def test_clearly_high_floor_many_cases_is_unrestorable():
    # 12 of 40 cases miss half: R_min = 0.15, and the lower bound is well above 0.05.
    df = recalibrate_site(
        _cohort({"WT": _high_floor(12, 40)}), alphas=(0.05, 0.20), empty={"WT": "exclude"}, **KW
    )
    for guarantee in ("crc", "rcps"):
        row = _row(df, "WT", 0.05, guarantee)
        assert row.verdict == "UNRESTORABLE"
        assert row.floor_lo > 0.05
        assert row.message == UNRESTORABLE_MESSAGE
        assert math.isnan(row.k_needed) and not row.feasible
    # At alpha 0.20 the floor (0.15) is below alpha, so it is not UNRESTORABLE.
    assert _row(df, "WT", 0.20, "crc").verdict != "UNRESTORABLE"


def test_point_floor_above_alpha_but_lower_bound_not_is_needs_more_cases():
    # One of 8 cases misses half: R_min = 0.0625 >= 0.05, but 8 cases cannot be sure (floor_lo = 0).
    df = recalibrate_site(
        _cohort({"WT": _high_floor(1, 8)}), alphas=(0.05,), empty={"WT": "exclude"}, **KW
    )
    for guarantee in ("crc", "rcps"):
        row = _row(df, "WT", 0.05, guarantee)
        assert row.r_min >= 0.05 and row.floor_lo <= 0.05
        assert row.verdict == "NEEDS_MORE_CASES"  # v1 said UNRESTORABLE here
        assert math.isnan(row.k_needed)  # R_min >= alpha: the arithmetic is undefined
        assert "cannot tell" in row.message


def test_point_floor_below_alpha_but_upper_bound_above_is_not_feasible():
    # All-zero floor on 10 cases: R_min = 0 < 0.20, fit is feasible, but floor_hi ~ 0.26 > 0.20.
    df = recalibrate_site(
        _cohort({"WT": _graded(10)}), alphas=(0.20,), empty={"WT": "exclude"}, **KW
    )
    for guarantee in ("crc", "rcps"):
        row = _row(df, "WT", 0.20, guarantee)
        assert row.r_min < 0.20 < row.floor_hi
        assert row.verdict == "NEEDS_MORE_CASES"  # v1 said FEASIBLE for CRC


def test_clearly_low_floor_is_feasible_with_unchanged_threshold():
    df = recalibrate_site(
        _cohort({"WT": _graded(100)}),
        alphas=(0.10,),
        guarantees=("crc",),
        empty={"WT": "exclude"},
        **KW,
    )
    row = _row(df, "WT", 0.10, "crc")
    assert row.verdict == "FEASIBLE" and row.floor_hi <= 0.10
    # Same threshold the plain CRC fit picks (lowest grid point passes only: see hand test).
    from neurovision.uncertainty.conformal import fit_threshold_crc

    assert row.threshold == fit_threshold_crc(_graded(100), 0.10, empty="exclude").threshold


def test_floor_interval_brackets_point_floor_and_is_deterministic():
    cohort = _cohort({"WT": _high_floor(3, 30)})
    kwargs = dict(alphas=(0.05, 0.2), empty={"WT": "exclude"}, **KW)
    a = recalibrate_site(cohort, **kwargs)
    b = recalibrate_site(cohort, **kwargs)
    pd.testing.assert_frame_equal(a, b)
    assert (a.floor_lo <= a.r_min).all() and (a.r_min <= a.floor_hi).all()
    assert (a.verdict_rule == VERDICT_RULE).all()
    # delta_floor is honoured: a looser level gives a tighter interval.
    loose = recalibrate_site(cohort, delta_floor=0.4, **kwargs)
    assert (loose.floor_hi <= a.floor_hi).all() and (loose.floor_lo >= a.floor_lo).all()


def test_heldout_estimate_is_deterministic_and_never_shares_cases():
    cohort = _cohort({"WT": _graded(20)})
    kwargs = dict(alphas=(0.2,), guarantees=("crc",), empty={"WT": "exclude"}, n_splits=30)
    a = recalibrate_site(cohort, seed=7, **kwargs)
    b = recalibrate_site(cohort, seed=7, **kwargs)
    c = recalibrate_site(cohort, seed=8, **kwargs)
    pd.testing.assert_frame_equal(a, b)
    assert a.heldout_risk.iloc[0] != c.heldout_risk.iloc[0]
    row = a.iloc[0]
    assert row.k_calibration == 10 and row.n_splits == 30 and 0.0 <= row.feasible_rate <= 1.0
    assert row.restoration_class in {"RESTORED", "BORDERLINE", "NOT_RESTORED", "INFEASIBLE"}


def test_rcps_is_more_conservative_than_crc():
    cohort = _cohort({"WT": _graded(40)})
    df = recalibrate_site(
        cohort, alphas=(0.20,), delta=0.1, empty={"WT": "exclude"}, n_splits=5, seed=1
    )
    crc, rcps = _row(df, "WT", 0.20, "crc"), _row(df, "WT", 0.20, "rcps")
    assert crc.feasible and rcps.feasible
    assert rcps.threshold <= crc.threshold
    assert rcps.ucb >= rcps.calibrated_risk  # the upper bound sits above the mean risk


def test_empty_zero_vs_exclude_for_et():
    curves = [_curve(f"c{i}", tuple(s * (i % 5) for s in FN_STEPS), region="ET") for i in range(8)]
    curves += [_curve("e0", (0,) * 5, gt=0, region="ET"), _curve("e1", (0,) * 5, gt=0, region="ET")]
    cohort = _cohort({"ET": curves})
    kwargs = dict(alphas=(0.2,), guarantees=("crc",), **KW)
    zero = _row(recalibrate_site(cohort, empty={"ET": "zero"}, **kwargs), "ET", 0.2, "crc")
    excl = _row(recalibrate_site(cohort, empty={"ET": "exclude"}, **kwargs), "ET", 0.2, "crc")
    assert zero.n_used == 10 and excl.n_used == 8
    # Empty cases count as zero loss under "zero", which dilutes the mean miss (8 real cases:
    # R = [0, .02, .04, .08, .16] x ... so the risk at every threshold is 0.8x lower) and the
    # fit can therefore afford a higher (tighter) threshold than under "exclude".
    assert zero.threshold > excl.threshold
    assert excl.calibrated_risk == pytest.approx(0.065)  # mean of i%5 over 0..7 = 1.625 * 4%


def test_mask_cost_and_reference_guidance(tmp_path: Path):
    table = pd.DataFrame(
        {
            "model": ["m", "m", "m", "other"],
            "cohort": ["ssa", "ped", "ped", "ssa"],
            "region": ["WT", "WT", "WT", "WT"],
            "alpha": [0.2, 0.2, 0.2, 0.2],
            "method": ["crc", "crc", "rcps", "crc"],
            "k_needed": [25.0, 94.0, 50.0, 7.0],
            "restorable": [True, True, True, True],
        }
    )
    path = tmp_path / "k_needed.csv"
    table.to_csv(path, index=False)
    df = recalibrate_site(
        _cohort({"WT": _graded(10)}),
        alphas=(0.2,),
        guarantees=("crc",),
        empty={"WT": "exclude"},
        w35_table=path,
        annotation_minutes_per_case=30.0,
        **KW,
    )
    row = df.iloc[0]
    # Threshold 0.5: mask 200 voxels on 100 true; misses average 9 voxels (R = .09).
    assert row.volume_ratio_median == pytest.approx(2.0)
    assert row.precision_median == pytest.approx(
        np.median([(100 - 2 * (i % 10)) / 200 for i in range(10)])
    )
    assert row["inflation_vs_0.5_median"] == pytest.approx(1.0)  # recommended threshold is 0.5
    assert (row.reference_k_min, row.reference_k_max) == (25.0, 94.0)  # crc, model "m" only
    assert row.reference_cohorts == "ssa: 25, ped: 94"
    assert row.reference_hours_max == pytest.approx(94 * 30 / 60)
    assert math.isnan(row.hours_k_needed)  # feasible, so no k_needed
    # Without the table or the constant those columns are NaN, not guessed.
    plain = recalibrate_site(
        _cohort({"WT": _graded(10)}),
        alphas=(0.2,),
        guarantees=("crc",),
        empty={"WT": "exclude"},
        **KW,
    ).iloc[0]
    assert math.isnan(plain.reference_k_min) and plain.reference_cohorts == ""


def test_bad_arguments():
    cohort = _cohort({"WT": _graded(10)})
    with pytest.raises(ValueError, match="guarantees"):
        recalibrate_site(cohort, guarantees=("x",), empty={"WT": "exclude"})
    with pytest.raises(ValueError, match="empty rule"):
        recalibrate_site(cohort, empty={})


def test_overdraw_mean_by_hand_including_an_empty_mask():
    # At the lowest threshold: case a draws 300 voxels, 100 of them right (over-draw 2/3); case b
    # draws nothing (over-draw 0); ten more draw exactly the reference (0).
    exact = [CaseLossCurve(f"x{i}", "WT", 100, GRID, (0,) * 5, (100,) * 5) for i in range(10)]
    curves = [
        CaseLossCurve("a", "WT", 100, GRID, (0,) * 5, (300,) * 5),
        CaseLossCurve("b", "WT", 0, GRID, (0,) * 5, (0,) * 5),
        *exact,
    ]
    df = recalibrate_site(
        _cohort({"WT": curves}), alphas=(0.20,), guarantees=("crc",), empty={"WT": "exclude"}, **KW
    )
    assert df.iloc[0].overdraw_mean == pytest.approx((2 / 3) / 12)


def test_overdraw_mean_is_nan_without_a_threshold():
    df = recalibrate_site(
        _cohort({"WT": _high_floor(12, 40)}), alphas=(0.05,), empty={"WT": "exclude"}, **KW
    )
    assert df.threshold.isna().all() and df.overdraw_mean.isna().all()
