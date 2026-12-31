"""Tests for neurovision.onboarding.label_check on tiny hand-built curves (CPU)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from neurovision.onboarding.label_check import (
    ALARM,
    BAD_MASK,
    NO_ALARM,
    NO_THRESHOLD,
    NOT_TESTED,
    label_check,
)
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.uncertainty.conformal import CaseLossCurve

GRID = (0.1, 0.5)


def _cohort(region: str, missed: list[int], reference: int = 100, mask: int = 120) -> SiteCohort:
    """`missed` voxels of `reference` at threshold 0.1; the mask there has `mask` voxels."""
    curves = [
        CaseLossCurve(f"c{i:02d}", region, reference, GRID, (m, reference), (mask, 0))
        for i, m in enumerate(missed)
    ]
    ids = tuple(c.case_id for c in curves)
    return SiteCohort(
        model="neurovision",
        case_ids=ids,
        curves={region: curves},
        dice=pd.DataFrame(index=list(ids)),
        ent=pd.Series(0.0, index=list(ids)),
        n_excluded_empty={region: 0},
        sha256_inputs={},
    )


@pytest.fixture
def margins(tmp_path: Path) -> Path:
    path = tmp_path / "alarms.csv"
    # Two cohorts repeat the same threshold, as in the real table; ET has none.
    path.write_text(
        "model,cohort,region,alpha,k,margin_threshold\n"
        "neurovision,ssa,TC,0.1,10,0.1\nneurovision,ped,TC,0.1,10,0.1\n"
        "neurovision,ssa,ET,0.1,10,\n"
    )
    return path


def _row(margins: Path, cohort: SiteCohort, empty: str = "exclude") -> pd.Series:
    region = next(iter(cohort.curves))
    return label_check(cohort, margins, alphas=[0.1], empty={region: empty}).iloc[0]


def test_a_site_that_keeps_the_promise_gives_no_alarm(margins: Path) -> None:
    row = _row(margins, _cohort("TC", [5] * 10))
    assert row["advice"] == NO_ALARM
    assert row["mean_miss_rate"] == pytest.approx(0.05)
    assert row["e_value"] < 1.0
    # 95 of 100 reference voxels hit by a mask of 120: Dice 2*95/220, volume ratio 1.2.
    assert row["dice_median"] == pytest.approx(190 / 220)
    assert row["volume_ratio_median"] == pytest.approx(1.2)


def test_a_low_miss_rate_bought_with_a_huge_mask_is_not_advised(margins: Path) -> None:
    assert _row(margins, _cohort("TC", [5] * 10, mask=126))["advice"] == BAD_MASK
    assert _row(margins, _cohort("TC", [5] * 10, mask=125))["advice"] == NO_ALARM


def test_a_changed_label_sounds_the_alarm(margins: Path) -> None:
    row = _row(margins, _cohort("TC", [70] * 10))
    assert row["advice"] == ALARM and row["e_value"] >= 10.0
    # One case can never reach 10 at alpha 0.1: at most 1 + (1/0.1) * 0.9 = 10, averaged over bets.
    assert _row(margins, _cohort("TC", [100]))["e_value"] < 10.0


def test_cells_that_cannot_be_tested(margins: Path) -> None:
    assert _row(margins, _cohort("ET", [5] * 3))["advice"] == NO_THRESHOLD
    empty = _cohort("TC", [0] * 3, reference=0)
    assert (_row(margins, empty)["advice"], _row(margins, empty)["k"]) == (NOT_TESTED, 0)
    # Scored as "nothing missed" the cases count, but they still say nothing about the region.
    row = _row(margins, empty, empty="zero")
    assert (row["k"], row["advice"]) == (3, NOT_TESTED)


def test_wrong_tables_are_refused(margins: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no row for"):
        label_check(_cohort("TC", [5]), margins, alphas=[0.3], empty={"TC": "exclude"})
    other = tmp_path / "other.csv"
    other.write_text("model,region,alpha,margin_threshold\nneurovision,TC,0.1,0.3\n")
    with pytest.raises(ValueError, match="not on the grid"):
        label_check(_cohort("TC", [5]), other, alphas=[0.1], empty={"TC": "exclude"})
    other.write_text("model,region,alpha,margin_threshold\nnnunet_gatea,TC,0.1,0.1\n")
    with pytest.raises(ValueError, match="no cautious thresholds"):
        label_check(_cohort("TC", [5]), other, alphas=[0.1], empty={"TC": "exclude"})
