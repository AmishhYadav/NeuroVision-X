"""Tests for neurovision.onboarding.simulate. Tiny synthetic cohorts, CPU, no real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurovision.onboarding import simulate as sim
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.uncertainty.conformal import CaseLossCurve, fit_threshold_crc

GRID = (0.1, 0.3, 0.5)
EMPTY = {"WT": "exclude", "ET": "zero"}


def _curve(case_id: str, region: str, gt: int, fn: tuple[int, ...]) -> CaseLossCurve:
    return CaseLossCurve(case_id, region, gt, GRID, fn, (gt, gt, gt))


def _cohort(n: int = 12) -> SiteCohort:
    ids = tuple(f"c{i:02d}" for i in range(n))
    # WT: miss rate (of 10 voxels) is 0 at tau 0.1, i%4 / 10 at 0.3, 0.9 at 0.5.
    wt = [_curve(c, "WT", 10, (0, i % 4, 9)) for i, c in enumerate(ids)]
    # ET: case 0 has an empty reference (0 voxels); the rest miss 1 voxel at tau 0.1.
    et = [
        _curve(c, "ET", 0 if i == 0 else 10, (0 if i == 0 else 1, 2, 9)) for i, c in enumerate(ids)
    ]
    dice = pd.DataFrame(
        {"dice_WT": 0.9, "dice_TC": 0.9, "dice_ET": 0.9}, index=pd.Index(ids, name="case_id")
    )
    dice.loc[ids[::3], "dice_WT"] = 0.5  # every third case is unusable
    ent = pd.Series(np.linspace(0.1, 0.9, n), index=dice.index, name="ENT")
    return SiteCohort(
        model="m",
        case_ids=ids,
        curves={"WT": wt, "ET": et},
        dice=dice,
        ent=ent,
        n_excluded_empty={"WT": 0, "ET": 0},
        sha256_inputs={"per_case_metrics.csv": "abc"},
    )


def _fits(path: Path) -> Path:
    rows = []
    for region in ("WT", "ET"):
        for guarantee in ("crc", "rcps"):
            rows.append(
                dict(
                    model="m",
                    region=region,
                    alpha=0.2,
                    guarantee=guarantee,
                    empty=EMPTY[region],
                    grid="extended",
                    feasible=True,
                    threshold=0.3,
                )
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _run(tmp_path: Path, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    return sim.simulate_site(
        _cohort(),
        ks=[4, 6],
        n_draws=3,
        alphas=[0.2],
        guarantees=["crc", "rcps"],
        regions=["WT", "ET"],
        empty=EMPTY,
        delta=0.1,
        betas=[0.1],
        dice_bar=0.7,
        n_splits_inner=2,
        calib_frac=0.5,
        seed=seed,
        frozen_fits_csv=_fits(tmp_path / "fits.csv"),
        n_boot=20,
    )


def test_subset_alignment_and_errors() -> None:
    cohort = _cohort()
    sub = sim.subset_cohort(cohort, ["c07", "c00", "c03"])
    assert sub.case_ids == ("c00", "c03", "c07")
    for region in ("WT", "ET"):
        assert [c.case_id for c in sub.curves[region]] == list(sub.case_ids)
    assert list(sub.dice.index) == list(sub.case_ids)
    assert list(sub.ent.index) == list(sub.case_ids)
    assert sub.ent["c07"] == cohort.ent["c07"]
    assert "subset" in " ".join(sub.sha256_inputs)
    assert sub.sha256_inputs["per_case_metrics.csv"] == "abc"
    with pytest.raises(ValueError, match="duplicate"):
        sim.subset_cohort(cohort, ["c00", "c00"])
    with pytest.raises(ValueError, match="unknown"):
        sim.subset_cohort(cohort, ["c00", "nope"])


def test_subset_recounts_excluded_empty() -> None:
    cohort = _cohort()
    wt = list(cohort.curves["WT"])
    wt[0] = _curve("c00", "WT", 0, (0, 0, 0))  # one empty WT reference under "exclude"
    full = SiteCohort(**{**cohort.__dict__, "curves": {**cohort.curves, "WT": wt}})
    full = SiteCohort(**{**full.__dict__, "n_excluded_empty": {"WT": 1, "ET": 0}})
    assert sim.subset_cohort(full, ["c00", "c01"]).n_excluded_empty == {"WT": 1, "ET": 0}
    assert sim.subset_cohort(full, ["c01", "c02"]).n_excluded_empty == {"WT": 0, "ET": 0}


def test_draw_given_disjoint_and_complete() -> None:
    ids = [f"c{i:02d}" for i in range(12)]
    given, held = sim.draw_given(ids, 5, np.random.default_rng(0))
    assert len(given) == 5 and len(held) == 7
    assert not set(given) & set(held)
    assert sorted(given + held) == ids
    assert given == sorted(given) and held == sorted(held)
    with pytest.raises(ValueError):
        sim.draw_given(ids, 12, np.random.default_rng(0))


def test_heldout_miss_hand_computed() -> None:
    curves = [
        _curve("a", "ET", 10, (0, 2, 9)),  # miss 0.2 at tau 0.3
        _curve("b", "ET", 10, (0, 4, 9)),  # miss 0.4
        _curve("c", "ET", 0, (0, 0, 0)),  # empty reference
    ]
    assert sim.heldout_miss(curves, 0.3, "exclude") == pytest.approx(0.3)  # (0.2 + 0.4) / 2
    assert sim.heldout_miss(curves, 0.3, "zero") == pytest.approx(0.2)  # (0.2 + 0.4 + 0) / 3
    assert np.isnan(sim.heldout_miss(curves, None, "zero"))
    assert np.isnan(sim.heldout_miss(curves, float("nan"), "zero"))
    assert np.isnan(sim.heldout_miss(curves[2:], 0.3, "exclude"))  # nothing scorable
    with pytest.raises(ValueError, match="grid"):
        sim.heldout_miss(curves, 0.7, "zero")


def test_full_cohort_truth_floor() -> None:
    cohort = _cohort()
    truth = sim.full_cohort_truth(cohort, alphas=[0.05, 0.2], regions=["WT", "ET"], empty=EMPTY)
    et = truth[truth.region == "ET"].set_index("alpha")
    # ET at tau 0.1: 11 non-empty cases miss 0.1, case 0 counts 0 -> 1.1 / 12.
    assert et.loc[0.2, "r_min"] == pytest.approx(1.1 / 12)
    assert bool(et.loc[0.05, "truly_unrestorable"]) is True
    assert bool(et.loc[0.2, "truly_unrestorable"]) is False
    wt = truth[truth.region == "WT"]
    assert (wt["r_min"] == 0).all() and not wt["truly_unrestorable"].any()
    # Agrees with the conformal fitter's own risk-curve floor (what recalibrate_site uses).
    fit = fit_threshold_crc(cohort.curves["ET"], 0.2, empty="zero")
    assert et.loc[0.2, "r_min"] == pytest.approx(fit.risk_curve[0])


def test_k_too_large_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="smaller than the cohort"):
        sim.simulate_site(
            _cohort(),
            ks=[12],
            n_draws=1,
            alphas=[0.2],
            guarantees=["crc"],
            regions=["WT"],
            empty=EMPTY,
            delta=0.1,
            betas=[0.1],
            dice_bar=0.7,
            n_splits_inner=1,
            calib_frac=0.5,
            seed=0,
            frozen_fits_csv=tmp_path / "unused.csv",
        )


def test_simulate_site_shape_and_determinism(tmp_path: Path) -> None:
    per_a, gate_a = _run(tmp_path, seed=1)
    per_b, gate_b = _run(tmp_path, seed=1)
    pd.testing.assert_frame_equal(per_a, per_b)
    pd.testing.assert_frame_equal(gate_a, gate_b)
    assert len(per_a) == 2 * 3 * 2 * 1 * 2  # k x draw x region x alpha x guarantee
    assert len(gate_a) == 2 * 3 * 1
    assert {"kit_verdict", "frozen_verdict_k", "frozen_verdict_full", "heldout_n"} <= set(
        per_a.columns
    )
    # Held-out set is the complement of the given set, so its size is n - k (WT has no empties).
    wt = per_a[per_a.region == "WT"]
    assert (wt["heldout_n"] == 12 - wt["k"]).all()
    # A different seed draws different subsets.
    per_c, _ = _run(tmp_path, seed=2)
    assert not per_a.equals(per_c)


def _per_draw(rows: list[tuple]) -> pd.DataFrame:
    cols = ["kit_verdict", "kit_threshold", "heldout_miss", "truly_unrestorable"]
    df = pd.DataFrame(rows, columns=cols)
    df["k"], df["region"], df["alpha"] = 10, "WT", 0.2
    df["heldout_n"] = 59
    df["frozen_verdict_k"] = ["holds", "VIOLATED"] + ["holds"] * (len(df) - 2)
    df["frozen_verdict_full"] = "holds"
    return df


def test_summarise_promise_kept_crc_and_rcps() -> None:
    rows = [
        ("FEASIBLE", 0.3, 0.10, False),
        ("FEASIBLE", 0.3, 0.30, False),  # exceeds alpha
        ("FEASIBLE", 0.3, 0.05, False),
        ("NEEDS_MORE_CASES", np.nan, np.nan, False),
    ]
    crc = _per_draw(rows).assign(guarantee="crc")
    rcps = _per_draw(rows).assign(guarantee="rcps")
    out = sim.summarise(pd.concat([crc, rcps]), delta=0.1).set_index("guarantee")
    assert out.loc["crc", "n_draws"] == 4 and out.loc["crc", "n_recommended"] == 3
    assert out.loc["crc", "mean_heldout_miss"] == pytest.approx(0.15)
    assert out.loc["crc", "promise_kept"]  # 0.15 <= 0.2
    assert out.loc["crc", "p_heldout_exceeds_alpha"] == pytest.approx(1 / 3)
    assert not out.loc["rcps", "promise_kept"]  # 1/3 > delta = 0.1
    assert out.loc["crc", "n_NEEDS_MORE_CASES"] == 1
    assert out.loc["crc", "frozen_agreement"] == pytest.approx(0.75)
    assert out.loc["crc", "mcse_heldout_miss"] == pytest.approx(
        np.std([0.1, 0.3, 0.05], ddof=1) / 3**0.5
    )


def test_summarise_unrestorable_bookkeeping_and_no_recommendation() -> None:
    rows = [
        ("UNRESTORABLE", np.nan, np.nan, True),
        ("FEASIBLE", 0.1, 0.5, True),  # truly unrestorable yet a threshold was recommended
    ]
    out = sim.summarise(_per_draw(rows).assign(guarantee="crc"), delta=0.1).iloc[0]
    assert (out["unrestorable_said"], out["unrestorable_correct"], out["unrestorable_missed"]) == (
        1,
        1,
        1,
    )
    none = sim.summarise(
        _per_draw([("UNRESTORABLE", np.nan, np.nan, True)] * 2).assign(guarantee="rcps"), 0.1
    ).iloc[0]
    assert none["n_recommended"] == 0 and np.isnan(none["promise_kept"])


def test_summarise_judged_threshold_and_share_broken() -> None:
    rows = [
        ("FEASIBLE", 0.3, 0.10, False),  # accepted, kept
        ("FEASIBLE", 0.3, 0.30, False),  # accepted, broken
        ("NEEDS_MORE_CASES", np.nan, np.nan, False),  # refused
        ("UNRESTORABLE", np.nan, np.nan, False),  # refused
    ]
    small = _per_draw(rows).assign(guarantee="crc", heldout_n=20)
    big = _per_draw(rows).assign(guarantee="rcps", heldout_n=59)
    out = sim.summarise(pd.concat([small, big]), delta=0.1, min_heldout_n=30)
    out = out.set_index("guarantee")
    assert np.isnan(out.loc["crc", "promise_kept"]) and not out.loc["crc", "judged"]
    assert out.loc["crc", "not_judged_reason"] == "held-out n < 30"
    assert out.loc["crc", "heldout_n_min"] == 20
    assert out.loc["rcps", "judged"] and out.loc["rcps", "not_judged_reason"] == ""
    assert out.loc["rcps", "promise_kept"] == False  # noqa: E712  (1/2 > delta)
    # 1 broken draw out of 4 attempts, refusals included in the denominator
    assert out.loc["crc", "share_broken_promise"] == pytest.approx(0.25)
    assert out.loc["rcps", "share_broken_promise"] == pytest.approx(0.25)


def test_summarise_gate() -> None:
    g = pd.DataFrame(
        {
            "k": 10,
            "beta": 0.1,
            "kit_decision": ["use site gate", "keep the shipped gate", "keep the shipped gate"],
            "site_feasible": [True, True, False],
            "heldout_selective_risk": [0.05, 0.2, np.nan],
            "heldout_coverage": [0.8, 0.6, np.nan],
        }
    )
    out = sim.summarise_gate(g).iloc[0]
    assert out["share_keep_shipped"] == pytest.approx(2 / 3)
    assert out["n_fitted"] == 2
    assert out["mean_heldout_risk"] == pytest.approx(0.125)
    assert out["share_risk_le_beta"] == pytest.approx(0.5)
    assert out["mean_coverage"] == pytest.approx(0.7)
