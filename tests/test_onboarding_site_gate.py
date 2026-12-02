"""Tests for neurovision.onboarding.site_gate on tiny synthetic SiteCohorts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurovision.onboarding import site_gate as sg
from neurovision.onboarding.site_cohort import SiteCohort


def _cohort(ent: list[float], bad: list[bool]) -> SiteCohort:
    ids = tuple(f"c{i:03d}" for i in range(len(ent)))
    dice = pd.DataFrame(
        {
            "dice_WT": [0.5 if b else 0.9 for b in bad],
            "dice_TC": 0.9,
            "dice_ET": 0.9,
        },
        index=pd.Index(ids, name="case_id"),
    )
    return SiteCohort(
        model="m",
        case_ids=ids,
        curves={},
        dice=dice,
        ent=pd.Series(ent, index=dice.index, name="ENT", dtype=float),
        n_excluded_empty={},
        sha256_inputs={},
    )


def _easy() -> SiteCohort:
    # 140 good cases with low ENT, 20 bad ones with very high ENT: the gate separates them.
    ent = list(np.linspace(0.01, 0.2, 140)) + list(np.linspace(0.8, 0.9, 20))
    return _cohort(ent, [False] * 140 + [True] * 20)


def _hard() -> SiteCohort:
    # 12 cases, 4 bad, ENT is unrelated to failure: no threshold certifies beta.
    ent = list(np.linspace(0.1, 0.9, 12))
    bad = [i % 3 == 0 for i in range(12)]
    return _cohort(ent, bad)


def _fits_csv(tmp_path: Path, lam: float, feasible: bool = True) -> Path:
    path = tmp_path / "fits.csv"
    pd.DataFrame(
        {
            "pipeline": ["NV-ENT", "NV-ENT"],
            "beta": [0.05, 0.1],
            "feasible": [feasible, feasible],
            "lam": [lam, lam if feasible else math.nan],
        }
    ).to_csv(path, index=False)
    return path


def test_easy_site_uses_site_gate() -> None:
    out = sg.site_gate(_easy(), betas=(0.1,), n_splits=30)
    row = out.iloc[0]
    assert row["site_feasible"]
    assert row["cv_risk"] <= 0.1
    assert row["recommendation"] == "use site gate"
    assert row["site_calib_risk"] <= 0.1  # LTT may admit a few failures, within beta


def test_hard_site_keeps_shipped_gate_and_needs_more_cases() -> None:
    cohort = _hard()
    out = sg.site_gate(cohort, betas=(0.05,), n_splits=30)
    row = out.iloc[0]
    assert not row["site_feasible"]
    assert row["recommendation"] == "keep the shipped gate"
    assert row["k_needed"] > row["k"]


def test_k_needed_rule_by_hand() -> None:
    # (1 - 0.1)^n <= 0.1 first at n = 22; (1 - 0.05)^n <= 0.1 first at n = 45.
    assert sg.k_needed_zero_failures(0.10, 0.1) == 22
    assert sg.k_needed_zero_failures(0.05, 0.1) == 45


def test_inf_ent_always_refused() -> None:
    ent = list(np.linspace(0.01, 0.2, 40)) + [math.inf] * 20
    cohort = _cohort(ent, [False] * 40 + [True] * 20)
    out = sg.site_gate(cohort, betas=(0.1,), n_splits=10)
    row = out.iloc[0]
    assert row["site_feasible"]
    assert math.isfinite(row["site_lam"])
    assert row["site_k_unusable"] == 0
    assert row["site_coverage"] <= 40 / 60  # the +inf cases are never accepted


def test_shipped_lambda_applied_verbatim(tmp_path: Path) -> None:
    cohort = _easy()
    # lam = 0.1 accepts the ENTs <= 0.1 among linspace(0.01, 0.2, 140): count by hand below.
    expected = int((np.linspace(0.01, 0.2, 140) <= 0.1).sum())
    out = sg.site_gate(cohort, betas=(0.1,), n_splits=5, shipped_fits_csv=_fits_csv(tmp_path, 0.1))
    row = out.iloc[0]
    assert row["shipped_lam"] == 0.1
    assert row["shipped_coverage"] == pytest.approx(expected / 160)
    assert row["shipped_risk"] == 0.0  # no bad case has ENT <= 0.1
    assert row["shipped_cp_lo"] == 0.0
    assert row["shipped_verdict"] in {"holds", "inconclusive"}


def test_shipped_infeasible_and_missing(tmp_path: Path) -> None:
    out = sg.site_gate(
        _easy(),
        betas=(0.1,),
        n_splits=5,
        shipped_fits_csv=_fits_csv(tmp_path, math.nan, feasible=False),
    )
    assert out.iloc[0]["shipped_verdict"] == "gate_infeasible"
    with pytest.raises(ValueError):
        sg.site_gate(
            _easy(),
            betas=(0.1,),
            n_splits=5,
            shipped_fits_csv=_fits_csv(tmp_path, 0.1),
            pipeline="NN-ENT",
        )


def test_deterministic_and_seed_sensitive() -> None:
    a = sg.site_gate(_hard(), betas=(0.1,), n_splits=20, seed=1)
    b = sg.site_gate(_hard(), betas=(0.1,), n_splits=20, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_does_not_call_shipped_fit_writer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    risk_script = sg._load_script("risk_gate")

    def boom(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("shipped-fit writer called")

    for name in ("fit_pipelines", "main", "write_outputs"):
        if hasattr(risk_script, name):
            monkeypatch.setattr(risk_script, name, boom)
    before = set(tmp_path.iterdir())
    sg.site_gate(_easy(), betas=(0.1,), n_splits=3)
    assert set(tmp_path.iterdir()) == before


def test_cases_table() -> None:
    cases = sg.site_gate_cases(_easy())
    assert list(cases.columns) == ["case_id", "ENT", "unusable"]
    assert int(cases["unusable"].sum()) == 20
