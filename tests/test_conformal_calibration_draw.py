"""Tests for scripts/conformal_calibration_draw.py. Synthetic curves only, CPU, no real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve, fit_threshold_crc
from tests.script_loader import load_script

cd = load_script("conformal_calibration_draw")

N_GRID = 73  # the extended grid size the script insists on
GRID = np.linspace(0.01, 0.99, N_GRID)


def _random_curves(rng: np.random.Generator, n: int, region: str = "WT") -> list[CaseLossCurve]:
    """n cases whose miss rate rises with the threshold (monotone, as real curves are)."""
    curves = []
    for i in range(n):
        gt = 100
        speed = rng.uniform(0.2, 1.5)
        fn = np.minimum(gt, np.round(gt * speed * np.linspace(0, 1, N_GRID) ** 2)).astype(int)
        mask = (gt - fn + 10).astype(int)
        curves.append(
            CaseLossCurve(f"c{i:03d}", region, gt, tuple(GRID), tuple(fn.tolist()), tuple(mask))
        )
    return curves


# ---------------------------------------------------------------------------
# Maths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_crc_index_matches_fit_threshold_crc(seed: int) -> None:
    rng = np.random.default_rng(seed)
    curves = _random_curves(rng, 25)
    losses = np.stack([c.miss_rate() for c in curves])
    alphas = [0.05, 0.1, 0.2, 0.5]
    idx = cd.crc_index(losses.mean(axis=0)[None, :], len(curves), alphas)[0]
    for a, alpha in enumerate(alphas):
        fit = fit_threshold_crc(curves, alpha, empty="exclude")
        if fit.threshold is None:
            assert idx[a] == -1
        else:
            assert GRID[idx[a]] == fit.threshold


def test_crc_index_infeasible_case_is_present() -> None:
    """With n = 10 the adjusted risk is at least 1/11 = 0.09, so alpha 0.05 is never feasible."""
    rng = np.random.default_rng(0)
    losses = np.stack([c.miss_rate() for c in _random_curves(rng, 10)])
    idx = cd.crc_index(losses.mean(axis=0)[None, :], 10, [0.05, 0.5])
    assert idx[0, 0] == -1
    assert idx[0, 1] >= 0


def test_boot_mean_risk_equals_naive_loop() -> None:
    rng = np.random.default_rng(0)
    losses = rng.uniform(size=(12, 7))
    indices = rng.integers(0, 12, size=(5, 12))
    expected = np.stack([losses[row].mean(axis=0) for row in indices])
    np.testing.assert_allclose(cd.boot_mean_risk(losses, indices), expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Verdict paths (hand-computed)
# ---------------------------------------------------------------------------

# Two thresholds. Calibration loss is 0 at the first and 1 at the second, so with n = 40 the
# adjusted risk is 1/41 then 1: at alpha 0.2 the CRC threshold is index 0.
GRID2 = np.array([0.1, 0.5])


def _cell(
    cohort: str = "ssa",
    cal_first_col: float = 0.0,
    boot_first_col: np.ndarray | None = None,
    coh_first_col: float = 0.5,
) -> dict:
    n, m, b = 40, 30, 20
    cal = np.column_stack([np.full(n, cal_first_col), np.ones(n)])
    coh = np.column_stack([np.full(m, coh_first_col), np.ones(m)])
    cal_boot = boot_mean_risk_const(cal) if boot_first_col is None else boot_first_col
    rows = cd.cohort_cell_rows(
        model="m",
        cohort=cohort,
        region="WT",
        alphas=[0.2],
        grid=GRID2,
        cal_losses=cal,
        cal_mean_boot=cal_boot,
        coh_losses=coh,
        coh_mean_boot=np.tile(coh.mean(axis=0), (b, 1)),
        ci_level=0.95,
        reference_cohorts=["test"],
        min_feasible_fraction=0.95,
    )
    assert len(rows) == 1
    return rows[0]


def boot_mean_risk_const(cal: np.ndarray) -> np.ndarray:
    """20 resamples that all have the full-set mean (every resample is feasible)."""
    return np.tile(cal.mean(axis=0), (20, 1))


def test_clear_violation_stays_violated() -> None:
    row = _cell()
    assert row["threshold_full"] == 0.1
    assert row["risk_full"] == 0.5  # cohort misses half of the tumour at the fitted threshold
    assert row["feasible_fraction"] == 1.0
    assert row["joint_lo"] == 0.5 and row["cal_share_above_alpha"] == 1.0
    assert row["joint_verdict"] == "VIOLATED"
    assert row["cohort_only_verdict"] == "VIOLATED"


def test_holds_when_risk_is_below_alpha() -> None:
    assert _cell(coh_first_col=0.05)["joint_verdict"] == "holds"


def test_low_feasible_fraction_is_not_readable() -> None:
    # Half of the resamples have first-column risk 0.9: adjusted risk > 0.2, so infeasible.
    boot = np.tile([0.0, 1.0], (20, 1))
    boot[:10, 0] = 0.9
    row = _cell(boot_first_col=boot)
    assert row["feasible_fraction"] == 0.5
    assert row["joint_verdict"] == "not_readable"


def test_infeasible_full_fit() -> None:
    row = _cell(cal_first_col=1.0)  # adjusted risk is 1 everywhere
    assert row["joint_verdict"] == "infeasible"
    assert np.isnan(row["threshold_full"]) and np.isnan(row["joint_lo"])
    assert "feasible_fraction" in row


def test_reference_cohort_gets_no_verdict() -> None:
    assert _cell(cohort="test")["joint_verdict"] == "reference"


# ---------------------------------------------------------------------------
# Files: empty-reference convention, end to end
# ---------------------------------------------------------------------------


def _write_npz(path: Path, per_region: dict[str, list[CaseLossCurve]]) -> None:
    """Writes the `curves.npz` layout `load_curves_npz` reads."""
    data: dict[str, np.ndarray] = {"thresholds": GRID}
    for region, curves in per_region.items():
        data[f"{region}__case_ids"] = np.array([c.case_id for c in curves])
        data[f"{region}__gt_voxels"] = np.array([c.gt_voxels for c in curves], dtype=np.int64)
        data[f"{region}__fn_voxels"] = np.array([c.fn_voxels for c in curves], dtype=np.int64)
        data[f"{region}__mask_voxels"] = np.array([c.mask_voxels for c in curves], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def _with_empty(curves: list[CaseLossCurve], region: str, which: list[int]) -> list[CaseLossCurve]:
    """Replaces the listed cases by empty-reference cases (no tumour voxels)."""
    zeros = (0,) * N_GRID
    out = list(curves)
    for i in which:
        out[i] = CaseLossCurve(curves[i].case_id, region, 0, tuple(GRID), zeros, zeros)
    return out


def test_empty_reference_excluded_for_tc_zero_for_et(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    et = _with_empty(_random_curves(rng, 10, "ET"), "ET", [2, 5])
    tc = _with_empty(_random_curves(rng, 10, "TC"), "TC", [2, 5])
    _write_npz(tmp_path / "a.npz", {"ET": et, "TC": tc})
    out = cd.load_losses(tmp_path / "a.npz", ["ET", "TC"], {"ET": "zero", "TC": "exclude"})
    et_ids, et_losses, _ = out["ET"]
    tc_ids, tc_losses, _ = out["TC"]
    assert len(et_ids) == 10 and np.all(et_losses[[2, 5]] == 0.0)  # counted as loss 0
    assert len(tc_ids) == 8 and "c002" not in tc_ids and "c005" not in tc_ids  # dropped
    assert tc_losses.shape == (8, N_GRID) and not np.isnan(tc_losses).any()


def test_wrong_grid_raises(tmp_path: Path) -> None:
    np.savez(
        tmp_path / "small.npz",
        thresholds=np.array([0.1, 0.5]),
        WT__case_ids=np.array(["a"]),
        WT__gt_voxels=np.array([10]),
        WT__fn_voxels=np.array([[0, 5]]),
        WT__mask_voxels=np.array([[10, 5]]),
    )
    with pytest.raises(ValueError, match="extended"):
        cd.load_losses(tmp_path / "small.npz", ["WT"], {"WT": "exclude"})


def _build_run(tmp_path: Path, tweak_threshold: bool = False, drop_row: bool = False):
    """Synthetic 2-model setup plus a published CSV computed with `fit_threshold_crc`."""
    rng = np.random.default_rng(7)
    alphas = [0.2]
    models: dict = {}
    published_rows = []
    cohort_names = ["test", "ssa"]
    shared = {  # case ids are shared across models; the curves themselves differ
        "cal": _random_curves(rng, 40, "WT"),
        "test": _random_curves(rng, 30, "WT"),
        "ssa": _random_curves(rng, 25, "WT"),
    }
    for mi, model in enumerate(["m1", "m2"]):
        # Model 2 misses more (different curves, same case ids).
        def vary(curves: list[CaseLossCurve]) -> list[CaseLossCurve]:
            if mi == 0:
                return curves
            return [
                CaseLossCurve(
                    c.case_id,
                    c.region,
                    c.gt_voxels,
                    c.thresholds,
                    tuple(min(c.gt_voxels, int(v * 1.3)) for v in c.fn_voxels),
                    c.mask_voxels,
                )
                for c in curves
            ]

        cal_path = tmp_path / model / "cal.npz"
        _write_npz(cal_path, {"WT": vary(shared["cal"])})
        cohorts = {}
        for name in cohort_names:
            p = tmp_path / model / f"{name}.npz"
            _write_npz(p, {"WT": vary(shared[name])})
            cohorts[name] = str(p)
            fit = fit_threshold_crc(vary(shared["cal"]), alphas[0], empty="exclude")
            thr = fit.threshold
            risk = (
                float(np.mean([c.miss_rate()[list(GRID).index(thr)] for c in vary(shared[name])]))
                if thr is not None
                else float("nan")
            )
            published_rows.append(
                {
                    "model": model,
                    "cohort": name,
                    "region": "WT",
                    "alpha": alphas[0],
                    "guarantee": "crc",
                    "grid": "extended",
                    "threshold": thr if thr is None else thr + (1e-3 if tweak_threshold else 0.0),
                    "verdict": "holds",
                    "mean_miss_rate": risk,
                    "ci_lo": 0.0,
                    "ci_hi": 1.0,
                }
            )
        models[model] = {"calibration": str(cal_path), "cohorts": cohorts}
    # An rcps row and a v1-grid row that must be ignored by the join.
    published_rows.append({**published_rows[0], "guarantee": "rcps", "threshold": 0.123})
    published_rows.append({**published_rows[0], "grid": "v1", "threshold": 0.456})
    if drop_row:
        published_rows = [
            r for r in published_rows if not (r["model"] == "m2" and r["cohort"] == "ssa")
        ]
    pub_path = tmp_path / "published.csv"
    pd.DataFrame(published_rows).to_csv(pub_path, index=False)
    return OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "n_boot": 60,
            "seed": 42,
            "alphas": alphas,
            "ci_level": 0.95,
            "min_feasible_fraction": 0.95,
            "regions": ["WT"],
            "empty": {"WT": "exclude"},
            "reference_cohorts": ["test"],
            "primary_regions": ["WT", "TC"],
            "models": models,
            "published": [str(pub_path)],
        }
    )


def test_run_writes_outputs_and_is_reproducible(tmp_path: Path) -> None:
    cfg = _build_run(tmp_path)
    paths = cd.run(cfg)
    assert {p.name for p in paths} == {"cells.csv", "transitions.csv", "summary.json"}
    assert all(p.exists() for p in paths)
    first = (tmp_path / "out" / "cells.csv").read_text()
    cells = pd.read_csv(tmp_path / "out" / "cells.csv")
    assert len(cells) == 4  # 2 models x 2 cohorts x 1 region x 1 alpha
    assert set(cells.loc[cells["cohort"] == "test", "joint_verdict"]) <= {
        "reference",
        "not_readable",
        "infeasible",
    }
    cd.run(cfg)
    assert (tmp_path / "out" / "cells.csv").read_text() == first


def test_mismatch_with_published_threshold_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="differs from published"):
        cd.run(_build_run(tmp_path, tweak_threshold=True))


def test_missing_published_row_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no published"):
        cd.run(_build_run(tmp_path, drop_row=True))


def test_transition_counts_exclude_reference_cohort_whatever_its_verdict() -> None:
    cells = pd.DataFrame(
        {
            "cohort": ["test", "test", "test", "ssa"],
            "region": ["ET", "WT", "TC", "WT"],
            "published_verdict": ["infeasible", "holds", "holds", "VIOLATED"],
            "joint_verdict": ["infeasible", "not_readable", "reference", "VIOLATED"],
        }
    )
    out = cd.transition_counts(cells, ["WT", "TC"], ["test"])
    assert out["n_cells"].sum() == 1  # only the ssa cell
    assert list(out["group"]) == ["primary"]
