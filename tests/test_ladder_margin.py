"""Tests for scripts/ladder_margin.py: one hand-computed condition."""

from __future__ import annotations

import pandas as pd
import pytest
from omegaconf import OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve
from tests.script_loader import load_script

mod = load_script("ladder_margin")

GRID = (0.05, 0.1, 0.5)
IDS = ["a", "b", "c", "d"]
CFG = OmegaConf.create(
    {"alphas": [0.05, 0.1], "empty": {"WT": "exclude"}, "n_boot": 200, "seed": 42}
)


def _fits(thresholds: dict[float, float | None]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "region": "WT",
                "alpha": alpha,
                "guarantee": "crc",
                "empty": "exclude",
                "threshold": value,
                "feasible": value is not None,
            }
            for alpha, value in thresholds.items()
        ]
    )


def _table() -> pd.DataFrame:
    # 100 reference voxels; at the three thresholds 6, 8 and 30 are missed, 200, 150 and 90 drawn.
    curves = {"WT": [CaseLossCurve(i, "WT", 100, GRID, (6, 8, 30), (200, 150, 90)) for i in IDS]}
    data = mod.Scored(pd.DataFrame({"patient": IDS}, index=IDS), curves)
    return mod.cells(data, _fits({0.05: 0.1, 0.1: 0.5}), _fits({0.05: None, 0.1: 0.1}), CFG)


def test_repair_is_read_from_the_mean_at_half_the_level() -> None:
    row = _table().set_index("alpha").loc[0.1]
    assert (row["miss_mean"], row["verdict"]) == (pytest.approx(0.30), "VIOLATED")
    assert (row["miss_mean_half"], row["verdict_half"]) == (pytest.approx(0.08), "HOLDS")
    assert (row["volume_ratio"], row["volume_ratio_half"]) == (0.9, 1.5)
    assert row["repaired"] and not row["newly_violated"]


def test_no_threshold_at_half_the_level_repairs_nothing() -> None:
    row = _table().set_index("alpha").loc[0.05]
    assert (row["verdict"], row["verdict_half"]) == ("VIOLATED", "infeasible")
    assert not row["repaired"] and not row["newly_violated"]


def test_published_cells_must_come_out_again() -> None:
    table = _table().assign(model="m", kind="bias", level=4)
    published = pd.DataFrame(
        {
            "quantity": "realised_risk",
            "method": "crc_v2",
            "model": "m",
            "kind": "bias",
            "level_index": 4,
            "region": "WT",
            "alpha": [0.05, 0.1],
            "value": [0.08, 0.30],
        }
    )
    assert mod.check_published(table, published) == 2
    with pytest.raises(ValueError, match="not reproduced"):
        mod.check_published(table, published.assign(value=[0.08, 0.31]))
    with pytest.raises(ValueError, match="published"):
        mod.check_published(table, published.iloc[:1])
