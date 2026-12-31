"""Tests for scripts/small_core.py: hand-counted patients."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.script_loader import load_script

mod = load_script("small_core")


def test_counts_by_hand() -> None:
    # drawn cm3, reference cm3, Dice, had the gate said anything
    patients = [
        (0.0, 0.0, 1.0, False),  # nothing drawn: in neither group
        (0.0, 3.0, 0.0, False),  # nothing drawn, but there is one
        (0.3, 0.0, 0.0, False),  # small, false, no warning
        (0.4, 0.0, 0.0, True),  # small, false, warned
        (1.0, 1.2, 0.8, False),  # exactly the limit: small, real
        (0.9, 5.0, 0.3, False),  # small, real, poor
        (7.0, 0.0, 0.0, False),  # larger, false, no warning
        (30.0, 31.0, 0.9, False),
    ]
    table = pd.DataFrame(patients, columns=["drawn", "reference", "dice_TC", "warned"])
    table["pred_vox_TC"] = table["drawn"] * 1000
    table["ref_vox_TC"] = table["reference"] * 1000
    row = mod.count_rows(table, "TC", 1.0)
    assert (row["n"], row["n_without"]) == (8, 4)
    assert (row["n_nothing"], row["nothing_missed"]) == (2, 1)
    assert (row["n_small"], row["small_false"], row["small_poor"]) == (4, 2, 3)
    assert row["small_false_share"] == pytest.approx(0.5)
    assert row["small_false_ci_lo"] < 0.5 < row["small_false_ci_hi"]
    assert (row["n_larger"], row["larger_false"], row["larger_poor"]) == (2, 1, 1)
    assert (row["small_false_unwarned"], row["larger_false_unwarned"]) == (1, 1)


def test_a_group_without_patients_has_no_share() -> None:
    table = pd.DataFrame(
        {"pred_vox_ET": [0], "ref_vox_ET": [0], "dice_ET": [1.0], "warned": [False]}
    )
    row = mod.count_rows(table, "ET", 1.0)
    assert (row["n_small"], row["small_false_share"], row["small_false_ci_lo"]) == (0, None, None)
