"""Tests for `neurovision.inference.gatekeeper`.

Milestone 4, Phase E, task E5 (the refusal gate). Everything here is synthetic --
`SimpleNamespace` stand-ins for config (the same pattern `tests/test_input_qc.py`
uses) and tiny hand-built `pandas.DataFrame`s -- never real patient or BraTS data,
and every test runs in well under a second on CPU.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neurovision.inference import gatekeeper
from neurovision.inference.gatekeeper import (
    Decision,
    GateDecision,
    GateSignals,
    SignalVerdict,
    Thresholds,
    calibrate_thresholds,
    judge_conformal_band,
    judge_diagnosis,
    judge_input_qc,
    judge_intended_use,
    judge_ood_score,
    judge_predicted_dice,
    judge_prior_treatment,
    judge_uneven_brightness,
    load_thresholds,
    run_gatekeeper,
)
from neurovision.inference.input_qc import (
    Finding,
    InputQCReport,
    Severity,
    check_spacing,
    describe_volume,
)

# Real configs/ directory, resolved relative to this file -- same pattern as
# tests/test_input_qc.py, so the "reachable at the composed path" test composes
# the PROJECT's actual config, not a hand-built stand-in.
_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_cfg(
    *,
    enabled_signals: list[str],
    regions: list[str],
    thresholds: object = None,
    intended_use: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """A minimal stand-in for the real config, exposing exactly `cfg.clinical.gatekeeper`.

    `intended_use` defaults to `None` -- absent entirely, the same shape a
    config predating P1.3 has -- and `run_gatekeeper` must not crash on that
    as long as `"intended_use"` is not in `enabled_signals` (see
    `test_intended_use_disabled_and_no_config_block_never_crashes`).
    """
    gk = SimpleNamespace(
        enabled_signals=list(enabled_signals),
        regions=list(regions),
        thresholds=thresholds,
        intended_use=intended_use,
    )
    return SimpleNamespace(clinical=SimpleNamespace(gatekeeper=gk))


def _report(severity: Severity, message: str = "finding message") -> InputQCReport:
    """A one-finding `InputQCReport` at the given severity."""
    finding = Finding(check="sequence_completeness", severity=severity, message=message, detail={})
    return InputQCReport(verdict=severity, findings=(finding,))


def _thresholds(regions: list[str]) -> Thresholds:
    """A simple, hand-computed `Thresholds` fixture, one cut-point pair per region."""
    return Thresholds(
        predicted_dice={r: (0.5, 0.7) for r in regions},
        conformal_band={r: (0.1, 0.3) for r in regions},
        ood_score=(0.1, 0.3),
        calibration_n=187,
        caution_quantile=0.10,
        refuse_quantile=0.02,
    )


# ---------------------------------------------------------------------------
# 1. Label-free by construction
# ---------------------------------------------------------------------------


def test_calibrate_thresholds_is_label_free() -> None:
    """No public callable in this module may take a ground-truth-shaped parameter.

    Mirrors `tests/test_input_qc.py::test_no_function_in_this_module_takes_a_label` --
    this project has already shipped a calibration mask defined from the label, and
    the fix that stuck was making it structurally impossible, not a code-review rule.
    """
    forbidden = {"label", "labels", "gt", "ground_truth", "y_true", "target", "true_dice"}
    checked = 0
    for name, obj in inspect.getmembers(gatekeeper, inspect.isfunction):
        if name.startswith("_") or obj.__module__ != gatekeeper.__name__:
            continue
        checked += 1
        params = set(inspect.signature(obj).parameters)
        offending = params & forbidden
        assert not offending, f"{name} takes forbidden parameter(s) {offending}"
    assert checked > 0


# ---------------------------------------------------------------------------
# 2. calibrate_thresholds arithmetic
# ---------------------------------------------------------------------------


def test_calibrate_thresholds_quantiles() -> None:
    """A known table gives the arithmetically expected cut points for all three signals.

    101 evenly spaced values `i / 100` for `i in 0..100` make `quantile(q)` land
    exactly on `q * 100 / 100 = q` under pandas' default linear interpolation
    (index = q * (n - 1) = q * 100, an integer for every quantile used here), so the
    expected cut points are just the quantiles themselves -- no numerical fudging.
    """
    base = np.arange(101) / 100.0  # 0.00, 0.01, ..., 1.00
    table = pd.DataFrame(
        {
            "predicted_dice_WT": base,
            "predicted_dice_TC": base + 5.0,  # shifted, to prove regions are independent
            "conformal_band_WT": base,
            "conformal_band_TC": base + 5.0,
            "ood_score": base,
        }
    )

    thresholds = calibrate_thresholds(
        table, regions=["WT", "TC"], caution_quantile=0.10, refuse_quantile=0.02
    )

    assert thresholds.predicted_dice["WT"] == pytest.approx((0.02, 0.10))
    assert thresholds.predicted_dice["TC"] == pytest.approx((5.02, 5.10))
    assert thresholds.conformal_band["WT"] == pytest.approx((0.90, 0.98))
    assert thresholds.conformal_band["TC"] == pytest.approx((5.90, 5.98))
    assert thresholds.ood_score == pytest.approx((0.90, 0.98))
    assert thresholds.calibration_n == 101
    assert thresholds.caution_quantile == pytest.approx(0.10)
    assert thresholds.refuse_quantile == pytest.approx(0.02)


def test_calibrate_thresholds_rejects_crossed_quantiles() -> None:
    table = pd.DataFrame(
        {"predicted_dice_WT": np.arange(20) / 20.0, "ood_score": np.arange(20) / 20.0}
    )
    with pytest.raises(ValueError, match="refuse_quantile"):
        calibrate_thresholds(table, regions=["WT"], caution_quantile=0.10, refuse_quantile=0.10)
    with pytest.raises(ValueError, match="refuse_quantile"):
        # Crossed the other way: refuse rarer than caution is required, not just unequal.
        calibrate_thresholds(table, regions=["WT"], caution_quantile=0.05, refuse_quantile=0.10)


def test_calibrate_thresholds_rejects_quantiles_out_of_range() -> None:
    table = pd.DataFrame(
        {"predicted_dice_WT": np.arange(20) / 20.0, "ood_score": np.arange(20) / 20.0}
    )
    with pytest.raises(ValueError, match="caution_quantile"):
        calibrate_thresholds(table, regions=["WT"], caution_quantile=1.5, refuse_quantile=0.02)
    with pytest.raises(ValueError, match="refuse_quantile"):
        calibrate_thresholds(table, regions=["WT"], caution_quantile=0.10, refuse_quantile=0.0)
    with pytest.raises(ValueError, match="refuse_quantile"):
        calibrate_thresholds(table, regions=["WT"], caution_quantile=0.10, refuse_quantile=-0.1)


def test_calibrate_thresholds_rejects_an_all_nan_column() -> None:
    table = pd.DataFrame(
        {
            "predicted_dice_WT": [float("nan")] * 10,
            "conformal_band_WT": np.arange(10) / 10.0,
            "ood_score": np.arange(10) / 10.0,
        }
    )
    with pytest.raises(ValueError, match="predicted_dice_WT"):
        calibrate_thresholds(table, regions=["WT"], caution_quantile=0.10, refuse_quantile=0.02)


def test_calibrate_thresholds_warns_on_a_tiny_calibration_set(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = pd.DataFrame(
        {
            "predicted_dice_WT": np.linspace(0.0, 1.0, 5),
            "conformal_band_WT": np.linspace(0.0, 1.0, 5),
            "ood_score": np.linspace(0.0, 1.0, 5),
        }
    )
    with caplog.at_level(logging.WARNING, logger="neurovision.inference.gatekeeper"):
        thresholds = calibrate_thresholds(
            table, regions=["WT"], caution_quantile=0.10, refuse_quantile=0.02
        )
    assert thresholds.calibration_n == 5
    assert any("calibration_n=5" in rec.message for rec in caplog.records)


def test_calibrate_thresholds_rejects_empty_regions() -> None:
    table = pd.DataFrame({"ood_score": np.arange(10) / 10.0})
    with pytest.raises(ValueError, match="regions"):
        calibrate_thresholds(table, regions=[], caution_quantile=0.10, refuse_quantile=0.02)


def test_calibrate_thresholds_rejects_a_missing_region_column() -> None:
    table = pd.DataFrame({"ood_score": np.arange(10) / 10.0})
    with pytest.raises(ValueError, match="predicted_dice_WT"):
        calibrate_thresholds(table, regions=["WT"], caution_quantile=0.10, refuse_quantile=0.02)


# ---------------------------------------------------------------------------
# 3. Directions -- the decisive test
# ---------------------------------------------------------------------------


def test_signal_directions_are_not_flipped() -> None:
    """For each numeric signal, a bad-side value REFUSEs and a good-side value PROCEEDs.

    Construction, so that flipping either comparison operator inside any ONE of
    `judge_predicted_dice`, `judge_conformal_band` or `judge_ood_score` breaks this
    test:

    - `predicted_dice` thresholds are `(refuse_below=0.5, caution_below=0.7)`.
      `0.3` is REFUSE because `0.3 < 0.5`; flip that `<` to `>` and `0.3` falls
      through to the CAUTION branch (`0.3 < 0.7`) instead, so the REFUSE assertion
      fails. `0.95` is PROCEED because it is below neither cut; flip the CAUTION
      branch's `<` to `>` and `0.95 > 0.7` fires, so the PROCEED assertion fails.
    - `conformal_band` and `ood_score` are the mirror image, thresholds
      `(caution_above=0.1, refuse_above=0.3)`. `0.5` is REFUSE because `0.5 > 0.3`;
      flip that `>` to `<` and it falls through to CAUTION instead. `0.02` is
      PROCEED because it is above neither cut; flip the CAUTION branch's `>` to
      `<` and `0.02 < 0.1` fires, so the PROCEED assertion fails.

    A direction swapped wholesale (e.g. `judge_conformal_band` accidentally using
    predicted_dice's low-is-bad logic) is also caught here: under that logic `0.5`
    (the conformal_band bad value) would be neither below `0.1` nor below `0.3`,
    so it would PROCEED instead of the REFUSE this test asserts.
    """
    pd_thresholds = {"WT": (0.5, 0.7)}
    pd_bad = judge_predicted_dice({"WT": 0.3}, pd_thresholds, ["WT"], enabled=True)
    pd_good = judge_predicted_dice({"WT": 0.95}, pd_thresholds, ["WT"], enabled=True)
    assert pd_bad.decision is Decision.REFUSE
    assert pd_good.decision is Decision.PROCEED

    cb_thresholds = {"WT": (0.1, 0.3)}
    cb_bad = judge_conformal_band({"WT": 0.5}, cb_thresholds, ["WT"], enabled=True)
    cb_good = judge_conformal_band({"WT": 0.02}, cb_thresholds, ["WT"], enabled=True)
    assert cb_bad.decision is Decision.REFUSE
    assert cb_good.decision is Decision.PROCEED

    ood_thresholds = (0.1, 0.3)
    ood_bad = judge_ood_score(0.5, ood_thresholds, enabled=True)
    ood_good = judge_ood_score(0.02, ood_thresholds, enabled=True)
    assert ood_bad.decision is Decision.REFUSE
    assert ood_good.decision is Decision.PROCEED


# ---------------------------------------------------------------------------
# 7-9, 11-12. judge_* edge cases
# ---------------------------------------------------------------------------


def test_enabled_signal_that_is_none_refuses() -> None:
    verdict = judge_predicted_dice(None, {"WT": (0.5, 0.7)}, ["WT"], enabled=True)
    assert verdict.decision is Decision.REFUSE
    assert verdict.available is False
    assert verdict.enabled is True

    assert (
        judge_conformal_band(None, {"WT": (0.1, 0.3)}, ["WT"], enabled=True).decision
        is Decision.REFUSE
    )
    assert judge_ood_score(None, (0.1, 0.3), enabled=True).decision is Decision.REFUSE
    assert judge_input_qc(None, enabled=True).decision is Decision.REFUSE


def test_disabled_signal_is_reported_not_omitted() -> None:
    cfg = _make_cfg(enabled_signals=["input_qc"], regions=["WT", "TC"])
    signals = GateSignals(
        input_qc=_report(Severity.OK),
        predicted_dice=None,
        conformal_band={"WT": 0.9, "TC": 0.9},  # would REFUSE if consulted
        ood_score=None,
    )
    decision = run_gatekeeper(cfg, signals, thresholds=_thresholds(["WT", "TC"]))

    assert decision.decision is Decision.PROCEED  # the disabled REFUSE-shaped data changes nothing
    by_signal = {v.signal: v for v in decision.verdicts}
    assert set(by_signal) == {
        "input_qc",
        "predicted_dice",
        "conformal_band",
        "ood_score",
        "uneven_brightness",
        "intended_use",
        "prior_treatment",
        "diagnosis",
    }
    cb = by_signal["conformal_band"]
    assert cb.enabled is False
    assert cb.decision is Decision.PROCEED
    assert cb.available is True  # data WAS supplied, just not consulted


def test_input_qc_is_enabled_even_when_the_config_omits_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _make_cfg(enabled_signals=[], regions=["WT"])  # omits input_qc entirely
    signals = GateSignals(input_qc=_report(Severity.REFUSE, "Missing required sequence(s): flair."))
    with caplog.at_level(logging.WARNING, logger="neurovision.inference.gatekeeper"):
        decision = run_gatekeeper(cfg, signals)

    by_signal = {v.signal: v for v in decision.verdicts}
    assert by_signal["input_qc"].enabled is True
    assert decision.decision is Decision.REFUSE
    assert any("input_qc" in rec.message for rec in caplog.records)


def test_missing_threshold_raises_rather_than_inventing_one() -> None:
    cfg = _make_cfg(enabled_signals=["input_qc", "predicted_dice"], regions=["WT"], thresholds=None)
    signals = GateSignals(input_qc=_report(Severity.OK), predicted_dice={"WT": 0.9})
    with pytest.raises(ValueError, match="predicted_dice"):
        run_gatekeeper(cfg, signals, thresholds=None)

    # Same trap at the judge_* level directly.
    with pytest.raises(ValueError, match="ood_score"):
        judge_ood_score(0.5, None, enabled=True)
    with pytest.raises(ValueError, match="TC"):
        judge_predicted_dice({"WT": 0.9, "TC": 0.9}, {"WT": (0.5, 0.7)}, ["WT", "TC"], enabled=True)


def test_nan_predicted_dice_refuses() -> None:
    """The silent-pass trap: NaN compared with `<` is `False` on both sides."""
    verdict = judge_predicted_dice({"WT": float("nan")}, {"WT": (0.5, 0.7)}, ["WT"], enabled=True)
    assert verdict.decision is Decision.REFUSE
    assert verdict.detail["per_region"]["WT"]["value"] is None


def test_missing_region_refuses_naming_it() -> None:
    verdict = judge_predicted_dice(
        {"TC": 0.95}, {"WT": (0.5, 0.7), "TC": (0.5, 0.7)}, ["WT", "TC"], enabled=True
    )
    assert verdict.decision is Decision.REFUSE
    assert "WT" in verdict.message
    assert "missing" in verdict.detail["per_region"]["WT"]["reason"]
    # TC itself was fine -- only WT should be blamed.
    assert verdict.detail["per_region"]["TC"]["decision"] == Decision.PROCEED.value


def test_judge_region_signal_rejects_empty_regions() -> None:
    with pytest.raises(ValueError, match="regions"):
        judge_predicted_dice({"WT": 0.9}, {"WT": (0.5, 0.7)}, [], enabled=True)
    with pytest.raises(ValueError, match="regions"):
        judge_conformal_band({"WT": 0.1}, {"WT": (0.1, 0.3)}, [], enabled=True)


# ---------------------------------------------------------------------------
# 13. Worst-of ordering
# ---------------------------------------------------------------------------


def test_decision_is_the_worst_severity() -> None:
    """The overall decision is the worst across signals, not whichever sorts last by name.

    `SIGNAL_NAMES` sorted alphabetically is `conformal_band, input_qc,
    intended_use, ood_score, predicted_dice` -- `predicted_dice` is
    alphabetically LAST (this case does not enable `intended_use`, so it
    stays PROCEED regardless). This case makes `predicted_dice` PROCEED (good)
    while `conformal_band` (alphabetically FIRST) REFUSEs, so an
    implementation that mistakenly took "whichever signal sorts last" as the
    overall verdict would report PROCEED instead of the correct REFUSE -- a
    string-ordering bug this test would catch even though, as
    `Decision`'s docstring notes, the three `Decision` *values* themselves do not
    happen to invert under plain string comparison.
    """
    cfg = _make_cfg(
        enabled_signals=["input_qc", "predicted_dice", "conformal_band", "ood_score"],
        regions=["WT"],
    )
    signals = GateSignals(
        input_qc=_report(Severity.OK),
        predicted_dice={"WT": 0.95},  # PROCEED
        conformal_band={"WT": 0.5},  # REFUSE (> 0.3)
        ood_score=0.2,  # PROCEED_WITH_CAUTION (> 0.1, <= 0.3)
    )
    decision = run_gatekeeper(cfg, signals, thresholds=_thresholds(["WT"]))
    assert decision.decision is Decision.REFUSE

    by_signal = {v.signal: v.decision for v in decision.verdicts}
    assert by_signal["predicted_dice"] is Decision.PROCEED
    assert by_signal["conformal_band"] is Decision.REFUSE
    assert by_signal["ood_score"] is Decision.PROCEED_WITH_CAUTION


# ---------------------------------------------------------------------------
# 14-15. input_qc mapping and refusal reasons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("severity", "expected"),
    [
        (Severity.OK, Decision.PROCEED),
        (Severity.WARN, Decision.PROCEED_WITH_CAUTION),
        (Severity.REFUSE, Decision.REFUSE),
    ],
)
def test_input_qc_severity_mapping(severity: Severity, expected: Decision) -> None:
    verdict = judge_input_qc(_report(severity), enabled=True)
    assert verdict.decision is expected


def test_refusal_reasons_survive_into_the_decision() -> None:
    cfg = _make_cfg(enabled_signals=["input_qc"], regions=["WT"])
    report = _report(Severity.REFUSE, "Missing required sequence(s): flair.")
    decision = run_gatekeeper(cfg, GateSignals(input_qc=report))
    assert decision.decision is Decision.REFUSE
    payload = json.dumps(decision.to_dict())
    assert "flair" in payload


# ---------------------------------------------------------------------------
# 16-17. JSON round trips
# ---------------------------------------------------------------------------


def test_to_dict_is_json_serialisable() -> None:
    verdict = SignalVerdict(
        signal="ood_score",
        decision=Decision.REFUSE,
        available=True,
        enabled=True,
        message="numpy-tainted",
        detail={
            "value": np.float32(1.5),
            "flag": np.bool_(True),
            "nested": {"arr": np.array([1, 2, 3])},
        },
    )
    decision = GateDecision(decision=Decision.REFUSE, verdicts=(verdict,))
    payload = json.dumps(decision.to_dict())  # must not raise
    restored = json.loads(payload)
    assert restored["decision"] == "refuse"
    assert restored["verdicts"][0]["detail"]["value"] == pytest.approx(1.5)
    assert restored["verdicts"][0]["detail"]["flag"] is True
    assert restored["verdicts"][0]["detail"]["nested"]["arr"] == [1, 2, 3]


def test_thresholds_round_trip() -> None:
    thresholds = _thresholds(["WT", "TC"])
    assert Thresholds.from_dict(thresholds.to_dict()) == thresholds
    # And the dict itself must be plain JSON -- no tuples, no numpy.
    json.dumps(thresholds.to_dict())


# ---------------------------------------------------------------------------
# 18. load_thresholds
# ---------------------------------------------------------------------------


def test_load_thresholds_none_and_path_and_mapping(tmp_path: Path) -> None:
    thresholds = _thresholds(["WT"])

    cfg_none = _make_cfg(enabled_signals=["input_qc"], regions=["WT"], thresholds=None)
    assert load_thresholds(cfg_none) is None

    cfg_mapping = _make_cfg(
        enabled_signals=["input_qc"], regions=["WT"], thresholds=thresholds.to_dict()
    )
    assert load_thresholds(cfg_mapping) == thresholds

    json_path = tmp_path / "thresholds.json"
    json_path.write_text(json.dumps(thresholds.to_dict()))
    cfg_path = _make_cfg(enabled_signals=["input_qc"], regions=["WT"], thresholds=str(json_path))
    assert load_thresholds(cfg_path) == thresholds

    missing_path = tmp_path / "does_not_exist.json"
    cfg_missing = _make_cfg(
        enabled_signals=["input_qc"], regions=["WT"], thresholds=str(missing_path)
    )
    with pytest.raises(FileNotFoundError, match=re_escape_path(missing_path)):
        load_thresholds(cfg_missing)


def re_escape_path(path: Path) -> str:
    """`re.escape` a path for use as a `pytest.raises(match=...)` pattern."""
    return re.escape(str(path))


# ---------------------------------------------------------------------------
# 20. judge_intended_use -- a SCOPING rule, not detection (P1.3, Milestone 5)
# ---------------------------------------------------------------------------


def test_judge_intended_use_disabled_is_proceed_but_reports_availability() -> None:
    """Disabled: PROCEED, `enabled=False`, but `available` still reflects the raw data."""
    verdict = judge_intended_use(65.0, min_age_years=18, missing_age="caution", enabled=False)
    assert verdict.decision is Decision.PROCEED
    assert verdict.enabled is False
    assert verdict.available is True
    assert "not consulted" in verdict.message

    verdict_missing = judge_intended_use(
        None, min_age_years=18, missing_age="caution", enabled=False
    )
    assert verdict_missing.available is False


def test_judge_intended_use_missing_age_caution() -> None:
    verdict = judge_intended_use(None, min_age_years=18, missing_age="caution", enabled=True)
    assert verdict.decision is Decision.PROCEED_WITH_CAUTION
    assert verdict.available is False
    assert verdict.enabled is True
    assert "No patient age was given" in verdict.message
    assert "needs caution" in verdict.message
    assert verdict.detail["age_years"] is None
    assert verdict.detail["missing_age_policy"] == "caution"


def test_judge_intended_use_missing_age_refuse() -> None:
    verdict = judge_intended_use(None, min_age_years=18, missing_age="refuse", enabled=True)
    assert verdict.decision is Decision.REFUSE
    assert verdict.available is False
    assert "is refused" in verdict.message


def test_judge_intended_use_bad_missing_age_policy_raises() -> None:
    with pytest.raises(ValueError, match="missing_age"):
        judge_intended_use(None, min_age_years=18, missing_age="ignore", enabled=True)


def test_judge_intended_use_nan_is_treated_as_missing() -> None:
    """NaN/inf age is folded into the same branch as `None` -- the silent-pass trap."""
    verdict_nan = judge_intended_use(
        float("nan"), min_age_years=18, missing_age="caution", enabled=True
    )
    assert verdict_nan.decision is Decision.PROCEED_WITH_CAUTION
    assert verdict_nan.available is False

    verdict_inf = judge_intended_use(
        float("inf"), min_age_years=18, missing_age="refuse", enabled=True
    )
    assert verdict_inf.decision is Decision.REFUSE
    assert verdict_inf.available is False


def test_judge_intended_use_child_refuses() -> None:
    verdict = judge_intended_use(10.0, min_age_years=18, missing_age="caution", enabled=True)
    assert verdict.decision is Decision.REFUSE
    assert verdict.available is True
    assert "10" in verdict.message
    assert "18" in verdict.message
    assert verdict.detail["age_years"] == pytest.approx(10.0)


def test_judge_intended_use_boundary_age_exactly_min_proceeds() -> None:
    """`age_years == min_age_years` PROCEEDs -- the cut is `<`, not `<=`."""
    verdict = judge_intended_use(18.0, min_age_years=18, missing_age="caution", enabled=True)
    assert verdict.decision is Decision.PROCEED


def test_judge_intended_use_adult_proceeds() -> None:
    verdict = judge_intended_use(65.0, min_age_years=18, missing_age="caution", enabled=True)
    assert verdict.decision is Decision.PROCEED
    assert verdict.available is True
    assert verdict.detail["age_years"] == pytest.approx(65.0)


# ---------------------------------------------------------------------------
# 21. intended_use wired through run_gatekeeper -- SCOPING, never detection
# ---------------------------------------------------------------------------


def _intended_use_block(
    *, min_age_years: float = 18, missing_age: str = "caution"
) -> SimpleNamespace:
    return SimpleNamespace(min_age_years=min_age_years, missing_age=missing_age)


def test_run_gatekeeper_intended_use_child_refuses_overall() -> None:
    cfg = _make_cfg(
        enabled_signals=["input_qc", "intended_use"],
        regions=["WT"],
        intended_use=_intended_use_block(),
    )
    signals = GateSignals(input_qc=_report(Severity.OK), patient_age_years=10.0)
    decision = run_gatekeeper(cfg, signals)

    assert decision.decision is Decision.REFUSE
    refusing_signals = {v.signal for v in decision.refusals()}
    assert refusing_signals == {"intended_use"}


def test_run_gatekeeper_intended_use_missing_age_is_caution_not_refuse() -> None:
    cfg = _make_cfg(
        enabled_signals=["input_qc", "intended_use"],
        regions=["WT"],
        intended_use=_intended_use_block(),
    )
    signals = GateSignals(input_qc=_report(Severity.OK), patient_age_years=None)
    decision = run_gatekeeper(cfg, signals)

    assert decision.decision is Decision.PROCEED_WITH_CAUTION


def test_run_gatekeeper_intended_use_disabled_never_changes_the_decision() -> None:
    """Disabled (the current default): a child's age is reported but changes nothing."""
    cfg = _make_cfg(enabled_signals=["input_qc"], regions=["WT"])  # intended_use not enabled
    signals = GateSignals(input_qc=_report(Severity.OK), patient_age_years=10.0)
    decision = run_gatekeeper(cfg, signals)

    assert decision.decision is Decision.PROCEED
    by_signal = {v.signal: v for v in decision.verdicts}
    assert by_signal["intended_use"].enabled is False
    assert by_signal["intended_use"].decision is Decision.PROCEED


def test_run_gatekeeper_intended_use_enabled_without_config_block_raises() -> None:
    """An enabled signal with no configured operating point is never given one made up."""
    cfg = _make_cfg(enabled_signals=["input_qc", "intended_use"], regions=["WT"], intended_use=None)
    signals = GateSignals(input_qc=_report(Severity.OK), patient_age_years=40.0)
    with pytest.raises(ValueError, match="intended_use"):
        run_gatekeeper(cfg, signals)


def test_run_gatekeeper_intended_use_missing_config_but_disabled_never_crashes() -> None:
    """A config predating P1.3, with no `intended_use` block at all, must not crash."""
    cfg = _make_cfg(enabled_signals=["input_qc"], regions=["WT"], intended_use=None)
    signals = GateSignals(input_qc=_report(Severity.OK))
    decision = run_gatekeeper(cfg, signals)
    assert decision.decision is Decision.PROCEED


# ---------------------------------------------------------------------------
# 22. Verdict count and order matches SIGNAL_NAMES
# ---------------------------------------------------------------------------


def test_verdict_count_and_order_matches_signal_names() -> None:
    cfg = _make_cfg(enabled_signals=["input_qc"], regions=["WT"])
    decision = run_gatekeeper(cfg, GateSignals(input_qc=_report(Severity.OK)))
    assert tuple(v.signal for v in decision.verdicts) == gatekeeper.SIGNAL_NAMES
    assert len(decision.verdicts) == len(gatekeeper.SIGNAL_NAMES) == 8


# ---------------------------------------------------------------------------
# 19. Real config, composed through Hydra
# ---------------------------------------------------------------------------


def test_config_block_is_reachable_at_the_composed_path() -> None:
    """The REAL project config, composed through Hydra, must expose the gatekeeper
    block at `cfg.clinical.gatekeeper` -- the exact path `run_gatekeeper` reads.

    Every assertion here is about the composed CONFIG STRUCTURE only -- it needs no
    file on disk, so it runs unconditionally, including on a fresh clone where
    `outputs/` (gitignored) does not exist yet. See
    `test_config_thresholds_produce_the_expected_decision` below for the part of
    this check that needs the real, calibrated thresholds file.
    """
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg = hydra.compose(config_name="config")

    assert "clinical" in cfg
    assert "gatekeeper" in cfg.clinical
    assert "gatekeeper" not in cfg  # NOT cfg.gatekeeper

    gk_cfg = cfg.clinical.gatekeeper
    expected_keys = {
        "enabled_signals",
        "regions",
        "caution_quantile",
        "refuse_quantile",
        "thresholds",
        "out_dir",
    }
    assert expected_keys <= set(gk_cfg.keys())


def test_config_thresholds_produce_the_expected_decision() -> None:
    """run_gatekeeper must actually work against the real composed config, not just
    expose the right keys -- see CLAUDE.md's driver-whose-tests-passed-against-a-
    hand-built-fixture trap.

    This needs the real calibrated thresholds file that
    `cfg.clinical.gatekeeper.thresholds` points at
    (`outputs/gatekeeper/thresholds.json` as of this writing). `outputs/` is
    gitignored (see `configs/clinical/default.yaml`'s comment on this block), so
    that file does not travel with a fresh clone -- SKIPPED when it is absent.
    Regenerate it with:

        python scripts/calibrate_gatekeeper.py model=segqc

    Gate C fired POSITIVE 2026-08-26, so the real config now enables predicted_dice
    and conformal_band too (not just input_qc) -- a signal that is enabled but
    unmeasured is a REFUSE by design (see `_judge_region_signal`), so a case that
    should PROCEED must supply values for every region on the safe side of the
    real, calibrated thresholds.json this config now points at
    (scripts/calibrate_gatekeeper.py, 2026-08-26).
    """
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg = hydra.compose(config_name="config")

    gk_cfg = cfg.clinical.gatekeeper
    # Resolve the thresholds path exactly the way `load_thresholds` does --
    # `Path(raw)`, relative to the process cwd -- rather than hardcoding it here.
    thresholds_path = Path(str(gk_cfg.thresholds))
    if not thresholds_path.exists():
        pytest.skip(
            f"calibrated thresholds file not found at {thresholds_path} -- outputs/ "
            "is gitignored, so it does not travel with a fresh clone; regenerate "
            "with `python scripts/calibrate_gatekeeper.py model=segqc`."
        )

    report = _report(Severity.OK)
    regions = list(gk_cfg.regions)
    decision = run_gatekeeper(
        cfg,
        GateSignals(
            input_qc=report,
            predicted_dice=dict.fromkeys(regions, 0.95),
            conformal_band=dict.fromkeys(regions, 0.5),
            # intended_use is enabled in the real config (2026-09-27); an adult age is
            # part of a clean study, since a missing age is a CAUTION by design.
            patient_age_years=40.0,
        ),
    )
    assert isinstance(decision, GateDecision)
    assert decision.decision is Decision.PROCEED


# ---------------------------------------------------------------------------
# Thick-slice studies (W6.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("caution", Decision.PROCEED_WITH_CAUTION), ("refuse", Decision.REFUSE)],
)
def test_thick_study_input_qc_judgement_follows_the_policy(policy: str, expected: Decision) -> None:
    qc_block = SimpleNamespace(
        spacing_min_mm=0.3,
        spacing_max_mm=3.0,
        anisotropy_warn_ratio=2.0,
        anisotropy_refuse_ratio=6.0,
        thick_slice_policy=policy,
        thick_slice_max_mm=6.6,
    )
    affine = np.diag([1.0, 1.0, 6.0, 1.0])  # 6 mm slices
    volume = describe_volume("flair", np.ones((4, 4, 4), dtype=np.float32), affine)
    findings = check_spacing({"flair": volume}, qc_block)
    severities = {finding.severity for finding in findings}
    verdict = Severity.REFUSE if Severity.REFUSE in severities else Severity.WARN
    report = InputQCReport(verdict=verdict, findings=findings)

    judged = gatekeeper.judge_input_qc(report, enabled=True)

    assert judged.decision is expected
    reasons = judged.detail["warning_reasons"] + judged.detail["refusal_reasons"]
    assert any(reason.startswith("spacing_range:") for reason in reasons)


# ---------------------------------------------------------------------------
# Earlier surgery or radiotherapy
# ---------------------------------------------------------------------------


def _prior(answer: str | None, **overrides: object) -> SignalVerdict:
    kwargs = {"if_yes": "refuse", "if_unknown": "caution", "enabled": True} | overrides
    return judge_prior_treatment(answer, **kwargs)


@pytest.mark.parametrize(
    ("answer", "decision", "available"),
    [
        ("none", Decision.PROCEED, True),
        ("yes", Decision.REFUSE, True),
        ("unknown", Decision.PROCEED_WITH_CAUTION, False),
        (None, Decision.PROCEED, False),  # never asked: saved research cases
    ],
)
def test_prior_treatment_judgement(answer: str | None, decision: Decision, available: bool) -> None:
    verdict = _prior(answer)
    assert (verdict.signal, verdict.decision, verdict.available) == (
        "prior_treatment",
        decision,
        available,
    )


def test_prior_treatment_messages() -> None:
    assert _prior("yes").message == (
        "This scan was marked as taken after surgery or radiotherapy. The model has only "
        "learned scans from before treatment, so its outline cannot be trusted here."
    )
    assert _prior("unknown").message == (
        "Nobody said whether this patient has already had surgery or radiotherapy. The "
        "model has only learned scans from before treatment."
    )
    assert "not asked" in _prior(None).message


def test_prior_treatment_policies_are_honoured_both_ways() -> None:
    assert _prior("yes", if_yes="caution").decision is Decision.PROCEED_WITH_CAUTION
    assert _prior("unknown", if_unknown="refuse").decision is Decision.REFUSE


@pytest.mark.parametrize("field", ["if_yes", "if_unknown"])
def test_prior_treatment_bad_policy_raises(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        _prior("none", **{field: "proceed"})


@pytest.mark.parametrize("answer", ["", "Yes", "no"])
def test_prior_treatment_unknown_answer_raises_even_when_disabled(answer: str) -> None:
    with pytest.raises(ValueError, match="answer"):
        _prior(answer)
    with pytest.raises(ValueError, match="answer"):
        _prior(answer, enabled=False)


def _prior_cfg(block: SimpleNamespace | None) -> SimpleNamespace:
    cfg = _make_cfg(enabled_signals=["input_qc", "prior_treatment"], regions=["WT"])
    cfg.clinical.gatekeeper.prior_treatment = block
    return cfg


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("yes", Decision.REFUSE),
        ("unknown", Decision.PROCEED_WITH_CAUTION),
        ("none", Decision.PROCEED),
        (None, Decision.PROCEED),
    ],
)
def test_run_gatekeeper_prior_treatment(answer: str | None, expected: Decision) -> None:
    cfg = _prior_cfg(SimpleNamespace(if_yes="refuse", if_unknown="caution"))
    signals = GateSignals(input_qc=_report(Severity.OK), prior_treatment=answer)
    assert run_gatekeeper(cfg, signals).decision is expected


def test_run_gatekeeper_prior_treatment_enabled_without_config_block_raises() -> None:
    signals = GateSignals(input_qc=_report(Severity.OK), prior_treatment="none")
    with pytest.raises(ValueError, match="prior_treatment"):
        run_gatekeeper(_prior_cfg(None), signals)


def test_real_config_asks_about_earlier_treatment() -> None:
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        gk_cfg = hydra.compose(config_name="config").clinical.gatekeeper

    assert "prior_treatment" in gk_cfg.enabled_signals
    assert gk_cfg.prior_treatment.if_yes == "refuse"
    assert gk_cfg.prior_treatment.if_unknown == "caution"


# ---------------------------------------------------------------------------
# The disease
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "decision", "available", "words"),
    [
        ("glioma", Decision.PROCEED, True, "marked as a glioma"),
        ("other", Decision.REFUSE, True, "another disease than a glioma"),
        ("unknown", Decision.PROCEED_WITH_CAUTION, False, "a metastasis, a lymphoma or an abscess"),
        (None, Decision.PROCEED, False, "not asked"),  # saved research cases
    ],
)
def test_diagnosis_judgement(
    answer: str | None, decision: Decision, available: bool, words: str
) -> None:
    verdict = judge_diagnosis(answer, if_other="refuse", if_unknown="caution", enabled=True)
    assert (verdict.signal, verdict.decision, verdict.available) == (
        "diagnosis",
        decision,
        available,
    )
    assert words in verdict.message


def test_diagnosis_policies_and_bad_input() -> None:
    accepted = judge_diagnosis("other", if_other="caution", if_unknown="caution", enabled=True)
    assert accepted.decision is Decision.PROCEED_WITH_CAUTION
    off = judge_diagnosis("other", if_other="refuse", if_unknown="caution", enabled=False)
    assert off.decision is Decision.PROCEED and off.enabled is False
    with pytest.raises(ValueError, match="if_other"):
        judge_diagnosis("glioma", if_other="proceed", if_unknown="caution", enabled=True)
    with pytest.raises(ValueError, match="answer"):
        judge_diagnosis("metastasis", if_other="refuse", if_unknown="caution", enabled=False)


@pytest.mark.parametrize(
    ("strength", "decision", "available"),
    [
        (0.28, Decision.PROCEED, True),  # at the limit
        (0.281, Decision.PROCEED_WITH_CAUTION, True),
        (99.0, Decision.PROCEED_WITH_CAUTION, True),  # never a refusal
        (None, Decision.PROCEED_WITH_CAUTION, False),
        (float("nan"), Decision.PROCEED_WITH_CAUTION, False),
    ],
)
def test_uneven_brightness_judgement(
    strength: float | None, decision: Decision, available: bool
) -> None:
    verdict = judge_uneven_brightness(strength, 0.28, enabled=True)
    assert (verdict.signal, verdict.decision, verdict.available) == (
        "uneven_brightness",
        decision,
        available,
    )
    off = judge_uneven_brightness(strength, 0.28, enabled=False)
    assert off.decision is Decision.PROCEED and off.enabled is False


def test_run_gatekeeper_never_invents_a_brightness_limit() -> None:
    cfg = _make_cfg(enabled_signals=["input_qc", "uneven_brightness"], regions=["WT"])
    signals = GateSignals(input_qc=_report(Severity.OK), brightness_strength=0.4)
    with pytest.raises(ValueError, match="uneven_brightness"):
        run_gatekeeper(cfg, signals)  # no block at all
    cfg.clinical.gatekeeper.uneven_brightness = SimpleNamespace(caution_above=None)
    with pytest.raises(ValueError, match="caution_above"):
        run_gatekeeper(cfg, signals)
    cfg.clinical.gatekeeper.uneven_brightness.caution_above = 0.28
    assert run_gatekeeper(cfg, signals).decision is Decision.PROCEED_WITH_CAUTION


def test_run_gatekeeper_asks_about_the_disease() -> None:
    cfg = _make_cfg(enabled_signals=["input_qc", "diagnosis"], regions=["WT"])
    signals = GateSignals(input_qc=_report(Severity.OK), diagnosis="other")
    with pytest.raises(ValueError, match="diagnosis"):
        run_gatekeeper(cfg, signals)  # no policy in the config: never invented
    cfg.clinical.gatekeeper.diagnosis = SimpleNamespace(if_other="refuse", if_unknown="caution")
    assert run_gatekeeper(cfg, signals).decision is Decision.REFUSE
    never_asked = GateSignals(input_qc=_report(Severity.OK))
    assert run_gatekeeper(cfg, never_asked).decision is Decision.PROCEED


def test_real_config_asks_about_the_disease() -> None:
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        gk_cfg = hydra.compose(config_name="config").clinical.gatekeeper
    assert "diagnosis" in gk_cfg.enabled_signals
    assert (gk_cfg.diagnosis.if_other, gk_cfg.diagnosis.if_unknown) == ("refuse", "caution")
