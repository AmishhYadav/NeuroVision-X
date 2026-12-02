"""Tests for neurovision.onboarding.shift_check. Tiny synthetic data, CPU, no fitting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurovision.analysis import ood
from neurovision.analysis.ood import FEATURE_NAMES
from neurovision.analysis.risk_gate import clopper_pearson
from neurovision.onboarding import shift_check
from neurovision.onboarding.shift_check import frozen_bound_check, ood_check
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.uncertainty.conformal import CaseLossCurve

GRID = (0.1, 0.3, 0.5)


def _curve(case_id: str, region: str, gt: int, fn: tuple[int, ...]) -> CaseLossCurve:
    return CaseLossCurve(case_id, region, gt, GRID, fn, (gt, gt, gt))


def _cohort(model: str = "neurovision") -> SiteCohort:
    ids = ("a", "b", "c", "d")
    # WT miss rate at tau=0.3 is fn/10 = 0.0, 0.1, 0.2, 0.3 -> mean 0.15.
    wt = [_curve(c, "WT", 10, (0, f, 9)) for c, f in zip(ids, (0, 1, 2, 3))]
    et = [_curve(c, "ET", 10, (0, 0, 9)) for c in ids]
    return SiteCohort(
        model=model,
        case_ids=ids,
        curves={"WT": wt, "ET": et},
        dice=pd.DataFrame(index=list(ids)),
        ent=pd.Series(0.0, index=list(ids)),
        n_excluded_empty={"WT": 0, "ET": 0},
        sha256_inputs={},
    )


def _fits(path: Path) -> Path:
    base = dict(empty="zero", grid="extended", n_calibration=187, n_excluded_empty=0)
    rows = [
        dict(region="WT", alpha=0.1, guarantee="crc", feasible=True, threshold=0.3, **base),
        dict(region="WT", alpha=0.1, guarantee="rcps", feasible=True, threshold=0.1, **base),
        dict(region="ET", alpha=0.1, guarantee="crc", feasible=False, threshold=np.nan, **base),
        dict(region="ET", alpha=0.1, guarantee="rcps", feasible=False, threshold=np.nan, **base),
    ]
    df = pd.DataFrame(rows)
    df["model"] = "neurovision"
    df.to_csv(path, index=False)
    return path


def test_frozen_threshold_used_verbatim(tmp_path: Path) -> None:
    out = frozen_bound_check(
        _cohort(), _fits(tmp_path / "fits.csv"), alphas=[0.1], n_boot=50, seed=1
    )
    assert list(out.columns)[:3] == ["model", "cohort", "region"]
    assert (out["cohort"] == "site").all()
    row = out[(out.region == "WT") & (out.guarantee == "crc")].iloc[0]
    assert row["threshold"] == 0.3  # the frozen value, not refitted
    assert row["mean_miss_rate"] == pytest.approx(0.15)  # hand-checked: mean(0, .1, .2, .3)
    assert row["n"] == 4
    assert row["verdict"] in {"VIOLATED", "holds", "inconclusive"}
    # RCPS row uses its own frozen threshold 0.1 -> miss rate 0.
    rc = out[(out.region == "WT") & (out.guarantee == "rcps")].iloc[0]
    assert rc["mean_miss_rate"] == 0.0


def test_infeasible_fit_reported(tmp_path: Path) -> None:
    out = frozen_bound_check(_cohort(), _fits(tmp_path / "fits.csv"), alphas=[0.1], n_boot=20)
    et = out[out.region == "ET"]
    assert (et["verdict"] == "infeasible").all()
    assert et["threshold"].isna().all()


def test_missing_alpha_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no extended-grid row"):
        frozen_bound_check(_cohort(), _fits(tmp_path / "fits.csv"), alphas=[0.2], n_boot=20)


def _raise(*_a, **_k):
    raise AssertionError("a fit function was called")


def _no_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from neurovision.uncertainty import conformal

    for mod, name in (
        (conformal, "fit_threshold_crc"),
        (conformal, "fit_threshold_rcps"),
        (ood, "fit_ood_model"),
        (ood, "quantile_cuts"),
        (shift_check, "fit_threshold_crc"),
    ):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, _raise)


def _ood_files(tmp_path: Path, caution_cut: float, refuse_cut: float, n: int = 10):
    """Model with identity-like standardisation: score = sqrt(sum z^2) of the 46 features."""
    f = len(FEATURE_NAMES)
    model = {
        "feature_names": list(FEATURE_NAMES),
        "center": [0.0] * f,
        "scale": [1.0] * f,
        "precision": np.zeros((f, f)).tolist(),
        "shrinkage": 0.1,
        "n_fit": 100,
    }
    # Only log_brain_voxels counts, so a score is just log(brain voxels): same for every case.
    idx = FEATURE_NAMES.index("log_brain_voxels")
    model["precision"][idx][idx] = 1.0
    mpath = tmp_path / "model.json"
    mpath.write_text(json.dumps(model))
    tpath = tmp_path / "thresholds.json"
    tpath.write_text(json.dumps({"caution_cut": caution_cut, "refuse_cut": refuse_cut}))
    prep = tmp_path / "prep"
    rng = np.random.default_rng(0)
    ids = [f"c{i}" for i in range(n)]
    for cid in ids:
        (prep / cid).mkdir(parents=True)
        img = rng.normal(size=(4, 6, 6, 6)).astype(np.float16)
        np.save(prep / cid / "image.npy", img)
    return prep, ids, mpath, tpath


def test_ood_high_rate_and_no_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_fit(monkeypatch)
    # score = log(864) ~ 6.76, above both cuts -> every case REFUSE.
    prep, ids, m, t = _ood_files(tmp_path, 1.0, 2.0)
    res = ood_check(prep, ids, m, t)
    assert (res.table["flag"] == "refuse").all()
    s = res.summary
    assert s["n"] == 10 and s["caution_rate"] == 1.0 and s["refuse_rate"] == 1.0
    assert s["caution_verdict"] == "higher than BraTS val"
    assert s["refuse_verdict"] == "higher than BraTS val"
    assert (s["caution_ci_lo"], s["caution_ci_hi"]) == clopper_pearson(10, 10, 0.95)
    assert len(s["model_sha256"]) == 64 and len(s["thresholds_sha256"]) == 64


def test_ood_consistent_rate(tmp_path: Path) -> None:
    # Cuts above every score -> 0 flagged of 10: CI [0, 0.31] contains 0.10 and 0.02.
    prep, ids, m, t = _ood_files(tmp_path, 50.0, 60.0)
    res = ood_check(prep, ids, m, t)
    s = res.summary
    assert s["caution_rate"] == 0.0
    assert s["caution_verdict"] == "consistent"
    assert s["refuse_verdict"] == "consistent"
    assert (s["refuse_ci_lo"], s["refuse_ci_hi"]) == clopper_pearson(0, 10, 0.95)


def test_ood_lower_verdict(tmp_path: Path) -> None:
    # 0 flagged of 60 -> CI hi ~0.06 < 0.10: lower than expected for caution.
    prep, ids, m, t = _ood_files(tmp_path, 50.0, 60.0, n=60)
    s = ood_check(prep, ids, m, t, expected_caution_rate=0.5).summary
    assert s["caution_verdict"] == "lower"
