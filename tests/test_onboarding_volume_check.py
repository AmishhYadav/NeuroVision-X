"""Tests for neurovision.onboarding.volume_check on tiny hand-built curves (CPU).

Every case uses a voxel of 1000 mm3, so a voxel count IS the volume in cm3. With q = 0 the shipped
range of a case is exactly [small mask, large mask].
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.onboarding.volume_check import KEEP, NO_RANGE, USE_LOCAL, volume_check
from neurovision.uncertainty.conformal import CaseLossCurve
from neurovision.uncertainty.volume_interval import clopper_pearson

GRID = (0.1, 0.5, 0.9)


def _cohort(cases: list[tuple[int, int, int]], grid: tuple[float, ...] = GRID) -> SiteCohort:
    """One region (WT). Each case is `(reference, small mask, large mask)` in voxels."""
    curves = [
        CaseLossCurve(f"c{i:02d}", "WT", ref, grid, (0,) * len(grid), (large, small, small))
        for i, (ref, small, large) in enumerate(cases)
    ]
    ids = tuple(c.case_id for c in curves)
    return SiteCohort(
        model="neurovision",
        case_ids=ids,
        curves={"WT": curves},
        dice=pd.DataFrame(index=list(ids)),
        ent=pd.Series(0.0, index=list(ids)),
        n_excluded_empty={"WT": 0},
        sha256_inputs={},
    )


def _fits(tmp_path: Path, q: float = 0.0) -> Path:
    data = {
        "model": "neurovision",
        "thresholds": {"small_mask": 0.9, "large_mask": 0.1},
        "fits": {"WT": {"0.90": {"band": {"F3": {"q": q, "level": 0.9, "n": 100}}}}},
    }
    path = tmp_path / "fits.json"
    path.write_text(json.dumps(data))
    return path


def _run(tmp_path: Path, cases: list[tuple[int, int, int]], **kw) -> pd.Series:
    cohort = _cohort(cases)
    voxel = {c: 1000.0 for c in cohort.case_ids}
    kw.setdefault("n_splits", 20)
    table = volume_check(cohort, voxel, _fits(tmp_path), **kw)
    assert list(table["region"]) == ["WT"]
    return table.iloc[0]


def test_coverage_is_counted_by_hand(tmp_path: Path) -> None:
    # Range [10, 20] for every case: 15 inside, 10 and 20 on the ends (covered), 25 above (tool
    # measured too little), 5 and 0 below (too much). A missing region is kept as reference 0.
    cases = [(r, 10, 20) for r in (15, 10, 20, 25, 5, 0)] + [(15, 10, 20)] * 6
    row = _run(tmp_path, cases)
    assert (row.k, row.shipped_covered) == (12, 9)
    assert row.shipped_share == pytest.approx(0.75)
    assert (row.n_reference_above, row.n_reference_below) == (1, 2)
    assert (row.shipped_ci_lo, row.shipped_ci_hi) == pytest.approx(clopper_pearson(9, 12))
    assert row.shipped_factor == pytest.approx(20.5 / 10.5)
    # 3 missed of 12: the exact lower limit is 0.055, not above 0.10.
    assert row.shipped_verdict == "INCONCLUSIVE" and row.advice == KEEP


def test_holds_needs_enough_cases_and_no_miss(tmp_path: Path) -> None:
    # 0 misses: the upper limit is 1 - 0.025^(1/n), which is 0.0975 at n = 36.
    row = _run(tmp_path, [(15, 10, 20)] * 36)
    assert row.shipped_verdict == "HOLDS" and row.advice == KEEP


def test_voxel_volume_scales_the_volumes(tmp_path: Path) -> None:
    # 1 mm3 voxels: 20000 voxels are 20 cm3, so the factor is the same as with 1 cm3 voxels.
    cohort = _cohort([(15000, 10000, 20000)] * 10)
    voxel = {c: 1.0 for c in cohort.case_ids}
    row = volume_check(cohort, voxel, _fits(tmp_path), n_splits=5).iloc[0]
    assert row.shipped_factor == pytest.approx(20.5 / 10.5) and row.shipped_covered == 10


def test_violated_with_a_narrow_local_range_uses_the_local_one(tmp_path: Path) -> None:
    # Every reference is 24 against a shipped range [10, 20]: 0 of 12 covered.
    row = _run(tmp_path, [(24, 10, 20)] * 20, n_splits=20)
    assert (row.shipped_covered, row.n_reference_above, row.shipped_verdict) == (0, 20, "VIOLATED")
    # Band error of each case: ln(24.5) - ln(20.5). The local q is that value, and it widens both
    # ends: the factor is 20.5 / 10.5 * (24.5 / 20.5)^2 = 2.79.
    assert row.local_q == pytest.approx(math.log(24.5 / 20.5))
    assert row.local_factor == pytest.approx(20.5 / 10.5 * (24.5 / 20.5) ** 2)
    assert row.local_feasible and row.advice == USE_LOCAL


def test_a_local_range_nobody_saw_work_is_not_advised(tmp_path: Path) -> None:
    # k = 12: the half fit has 6 cases, rank ceil(7 * 0.9) = 7 > 6, so it is infinite. Its open
    # range would cover everything, so no held-out share is reported, and the range is not advised.
    row = _run(tmp_path, [(24, 10, 20)] * 12, n_splits=20)
    assert row.local_feasible and row.local_factor < 3.0
    assert math.isnan(row.local_heldout_share) and math.isnan(row.local_heldout_mcse)
    assert row.advice == NO_RANGE


def test_heldout_share_with_enough_cases(tmp_path: Path) -> None:
    # 20 identical cases: every half fit (10 cases, rank 10) covers every held-out case.
    row = _run(tmp_path, [(24, 10, 20)] * 20)
    assert row.local_heldout_share == pytest.approx(1.0)
    assert row.local_heldout_mcse == pytest.approx(0.0)


def test_wide_local_range_prints_no_range(tmp_path: Path) -> None:
    row = _run(tmp_path, [(100, 10, 20)] * 20)
    assert row.shipped_verdict == "VIOLATED" and row.local_factor > 3.0
    assert row.advice == NO_RANGE
    # The limit is a setting: with a huge one the same local range is accepted.
    assert _run(tmp_path, [(100, 10, 20)] * 20, max_factor=100.0).advice == USE_LOCAL


def test_too_few_cases_for_a_local_fit(tmp_path: Path) -> None:
    # 8 cases at level 0.90: rank ceil(9 * 0.9) = 9 > 8.
    row = _run(tmp_path, [(30, 10, 20)] * 8)
    assert row.shipped_verdict == "VIOLATED" and not row.local_feasible
    assert math.isnan(row.local_q) and math.isnan(row.local_factor)
    assert math.isnan(row.local_heldout_share)
    assert row.advice == NO_RANGE


def test_missing_threshold_is_named(tmp_path: Path) -> None:
    cohort = _cohort([(15, 10, 20)] * 4, grid=(0.1, 0.5, 0.8))
    voxel = {c: 1000.0 for c in cohort.case_ids}
    with pytest.raises(ValueError, match="threshold 0.9"):
        volume_check(cohort, voxel, _fits(tmp_path))


def test_bad_inputs_raise(tmp_path: Path) -> None:
    cohort = _cohort([(15, 10, 20)] * 4)
    voxel = {c: 1000.0 for c in cohort.case_ids}
    with pytest.raises(ValueError, match="voxel volume"):
        volume_check(cohort, {}, _fits(tmp_path))
    with pytest.raises(ValueError, match="level 0.95"):
        volume_check(cohort, voxel, _fits(tmp_path), level=0.95)


def test_heldout_share_below_one_and_repeatable(tmp_path: Path) -> None:
    # References 15..34: a half fit takes the largest of its 10 errors (rank ceil(11 * 0.9) = 10),
    # so it misses the held-out cases above its own maximum.
    cases = [(r, 10, 20) for r in range(15, 35)]
    a, b = _run(tmp_path, cases, n_splits=200), _run(tmp_path, cases, n_splits=200)
    assert 0.8 < a.local_heldout_share < 1.0 and a.local_heldout_mcse > 0
    assert a.local_heldout_share == b.local_heldout_share
