"""Tests for `neurovision.reporting.clinical_block`. Synthetic data only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from neurovision.reporting.clinical_block import (
    SMALL_REGION_CM3,
    SMALL_REGION_COUNTS,
    VolumeIntervals,
    build_clinical_block,
    gate_part,
    no_range_reason,
    segmentation_object_part,
    small_region_note,
    study_part,
    volume_intervals,
    volume_ranges,
    volumes_part,
)

_RESULTS = Path(__file__).resolve().parents[1] / "results"
_FITS_PATH = _RESULTS / "volume_interval/fits.json"

# One voxel is 1 cm3, so voxel counts read directly as cm3.
_VOXEL_MM3 = 1000.0


def _logits() -> np.ndarray:
    """Channels (ET, TC, WT). Voxels above 0.9 / above 0.1: ET 1/1, TC 1/2, WT 2/5."""
    logits = np.full((3, 1, 1, 8), -20.0, dtype=np.float16)
    for channel, (sure, unsure) in enumerate([(1, 0), (1, 1), (2, 3)]):
        logits[channel, 0, 0, :sure] = 5.0  # sigmoid 0.993
        logits[channel, 0, 0, sure : sure + unsure] = 0.0  # sigmoid 0.5
    return logits


def _fits(q: float | str = 0.0, small: float = 0.9) -> dict:
    band = {"F3": {"q": q, "level": 0.9, "n": 3}}
    return {
        "method_chosen": "band",
        "thresholds": {"small_mask": small, "large_mask": 0.1},
        "sources": {"a": {"n": 1}, "b": {"n": 2}},
        "fits": {region: {"0.90": {"band": band}} for region in ("WT", "TC", "ET")},
    }


def _ranges(q: float | str = 0.0, reported: dict | None = None, **kwargs: float) -> dict:
    reported = reported or {"WT": 3000.0, "TC": 1500.0, "ET": 1000.0}
    return volume_ranges(_logits(), reported, _VOXEL_MM3, _fits(q, **kwargs), 0.9, "F3")


def test_volume_ranges_with_q_zero_are_the_two_threshold_volumes() -> None:
    ranges = _ranges()
    assert ranges["WT"] == pytest.approx((2000.0, 5000.0))
    assert ranges["TC"] == pytest.approx((1000.0, 2000.0))
    assert ranges["ET"] == pytest.approx((1000.0, 1000.0))


def test_volume_ranges_widen_by_q_on_the_log_scale() -> None:
    # WT: L = 2 cm3, U = 5 cm3, q = ln 2. lower = (2 + 0.5) / 2 - 0.5 = 0.75 cm3,
    # upper = (5 + 0.5) * 2 - 0.5 = 10.5 cm3.
    assert _ranges(q=math.log(2.0))["WT"] == pytest.approx((750.0, 10500.0))


def test_volume_ranges_count_a_voxel_exactly_at_the_threshold() -> None:
    # logit 0 is probability 0.5 exactly: with the small threshold at 0.5, TC counts 2 voxels.
    ranges = _ranges(reported={"TC": 2000.0}, small=0.5)
    assert ranges["TC"] == pytest.approx((2000.0, 2000.0))


@pytest.mark.parametrize(
    "reported_wt, expected", [(100.0, (100.0, 5000.0)), (20000.0, (2000.0, 20000.0))]
)
def test_volume_ranges_always_contain_the_reported_volume(
    reported_wt: float, expected: tuple[float, float]
) -> None:
    assert _ranges(reported={"WT": reported_wt})["WT"] == pytest.approx(expected)


def test_volume_ranges_reject_an_open_end() -> None:
    with pytest.raises(ValueError, match="open end"):
        _ranges(q="inf")


def test_volume_ranges_reject_nan_logits() -> None:
    logits = _logits()
    logits[2, 0, 0, 7] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        volume_ranges(logits, {"WT": 0.0}, 1.0, _fits(), 0.9, "F3")


def test_volume_ranges_use_the_project_region_order() -> None:
    from neurovision.anatomy.burden import REGION_ORDER
    from neurovision.data.transforms import REGION_NAMES

    assert REGION_ORDER == REGION_NAMES == ("ET", "TC", "WT")


def test_volume_intervals_describe_the_fit() -> None:
    intervals = volume_intervals(_logits(), {"WT": 3000.0}, _VOXEL_MM3, _fits(), 0.9, "F3")
    assert (intervals.method, intervals.n_patients, intervals.sources) == ("band", 3, ("a", "b"))


def test_committed_fits_file_loads_with_the_configured_fit() -> None:
    fits = json.loads(_FITS_PATH.read_text())
    reported = {"WT": 0.0, "TC": 0.0, "ET": 0.0}
    empty = np.full((3, 2, 2, 2), -20.0, dtype=np.float16)
    intervals = volume_intervals(empty, reported, 1.0, fits, 0.9, "F3")
    assert intervals.n_patients == 516
    assert len(intervals.sources) == 3
    assert all(low == 0.0 and high > 0.0 for low, high in intervals.ranges.values())


@pytest.mark.parametrize(
    "enabled, treatment, diagnosis, age, expected",
    [
        (False, "yes", "other", None, "switched off"),
        (True, "yes", "other", None, "before treatment only"),
        (True, "unknown", "glioma", 50.0, "before treatment only"),
        (True, "none", "other", None, "fitted on gliomas only"),
        (True, "none", "unknown", 50.0, "fitted on gliomas only"),
        (True, "none", "glioma", None, "age is not known"),
        (True, "none", "glioma", 17.9, "fitted on adults."),
        (True, "none", "glioma", 18.0, None),
    ],
)
def test_no_range_reason_rules_in_order(
    enabled: bool, treatment: str, diagnosis: str, age: float | None, expected: str | None
) -> None:
    reason = no_range_reason(enabled, treatment, diagnosis, age, 18.0)
    if expected is None:
        assert reason is None
    else:
        assert expected in reason


def _verdict(signal: str, decision: str, enabled: bool = True) -> dict:
    return {"signal": signal, "decision": decision, "enabled": enabled, "message": f"{signal}!"}


@pytest.mark.parametrize("decision", [None, {}, {"verdicts": []}])
def test_gate_part_without_a_verdict_raises(decision: dict | None) -> None:
    with pytest.raises(ValueError, match="no gate decision"):
        gate_part(decision)


def test_gate_part_lists_enabled_non_proceed_signals_worst_first() -> None:
    gate = gate_part(
        {
            "decision": "refuse",
            "verdicts": [
                _verdict("input_qc", "proceed_with_caution"),
                _verdict("predicted_dice", "proceed"),
                _verdict("conformal_band", "refuse", enabled=False),
                _verdict("intended_use", "refuse"),
            ],
        }
    )
    assert [reason["signal"] for reason in gate["reasons"]] == ["intended_use", "input_qc"]
    assert gate["reasons"][0] == {
        "signal": "intended_use",
        "decision": "refuse",
        "message": "intended_use!",
    }


def _study(**overrides: object) -> dict:
    kwargs: dict = dict(
        patient_id="P1",
        study_date="2026-01-02",
        study_uid="1.2.3",
        dicom_age_years=None,
        entered_age_years=None,
        prior_treatment="none",
        series=[],
    )
    kwargs.update(overrides)
    return study_part(**kwargs)


def test_study_part_prefers_the_age_in_the_files() -> None:
    study = _study(dicom_age_years=40.0, entered_age_years=70.0)
    assert (study["age_years"], study["age_source"]) == (40.0, "dicom")


def test_study_part_never_invents_or_keeps_empty_strings() -> None:
    study = _study(
        patient_id="  ",
        study_uid="",
        study_date=None,
        series=[{"role": "t1", "description": "", "n_images": None}],
    )
    assert study["patient_id"] is None
    assert study["study_uid"] is None
    assert study["study_date"] is None
    assert (study["age_years"], study["age_source"]) == (None, None)
    assert study["series"] == [{"role": "t1", "description": None, "n_images": None}]


_VOLUMES = {"WT": 3000.0, "TC": 1500.0, "ET": 1000.0}


def _intervals(level: float = 0.9, sources: tuple = ("a", "b", "c")) -> VolumeIntervals:
    ranges = {region: (0.0, 9000.0) for region in _VOLUMES}
    return VolumeIntervals(ranges, level, "band", "F3", 516, sources)


def test_volumes_part_with_a_range_words_the_promise() -> None:
    part = volumes_part(_VOLUMES, _intervals(), None)
    assert list(part["regions"]) == ["WT", "TC", "ET"]
    assert part["regions"]["WT"] == {"mm3": 3000.0, "range_mm3": [0.0, 9000.0]}
    assert part["no_range_reason"] is None
    assert part["range"]["statement"] == (
        "In 9 of 10 patients like those used to set it, the volume outlined by experts lies "
        "in this range."
    )
    assert part["range"]["caveat"] == (
        "Set on adult scans before treatment from three sources. It is an average over "
        "patients, not a promise for this one, and it does not cover a scan the pipeline "
        "processed badly."
    )


def test_volumes_part_wording_follows_the_level_and_sources() -> None:
    described = volumes_part(_VOLUMES, _intervals(0.95, ("a",)), None)["range"]
    assert described["statement"].startswith("In 95 of 100 patients")
    assert "from one source." in described["caveat"]


def test_volumes_part_without_a_range() -> None:
    part = volumes_part(_VOLUMES, None, "switched off")
    assert part["range"] is None
    assert part["regions"]["ET"] == {"mm3": 1000.0, "range_mm3": None}


@pytest.mark.parametrize("intervals, reason", [(None, None), (_intervals(), "both")])
def test_volumes_part_needs_exactly_one_of_range_and_reason(
    intervals: VolumeIntervals | None, reason: str | None
) -> None:
    with pytest.raises(ValueError, match="either"):
        volumes_part(_VOLUMES, intervals, reason)


@pytest.mark.parametrize(
    ("core", "enhancing", "words"),
    [
        (0.0, 0.0, "drew no tumour core. In 8 of the 55 adults"),
        (310.0, 0.0, "tumour core drawn here is very small. In 17 of the 35 adults"),
        (1000.0, 900.0, "tumour core drawn here is very small"),  # exactly 1 cm3
        (5000.0, 0.0, "drew no enhancing tumour. In 10 of the 72 adults"),
        (5000.0, 1000.0, "enhancing tumour drawn here is very small. In 18 of the 48 adults"),
        (5000.0, 1001.0, None),
    ],
)
def test_small_region_note(core: float, enhancing: float, words: str | None) -> None:
    note = small_region_note({"WT": 9000.0, "TC": core, "ET": enhancing})
    assert note is None if words is None else words in note
    assert volumes_part(_VOLUMES, None, "switched off", note=note)["note"] == note


def test_small_region_counts_are_the_measured_ones() -> None:
    measured = json.loads((_RESULTS / "small_core/summary.json").read_text())
    assert measured["limit_cm3"] == SMALL_REGION_CM3
    for region, counts in SMALL_REGION_COUNTS.items():
        row = measured["all_adults"][f"neurovision_{region}"]
        assert {key: row[key] for key in counts} == counts


def test_segmentation_object_part_rejects_an_unknown_status() -> None:
    with pytest.raises(ValueError, match="status"):
        segmentation_object_part("maybe", None, None)


def test_build_clinical_block_key_order() -> None:
    block = build_clinical_block(software={}, volumes={}, study={}, segmentation_object={}, gate={})
    assert list(block) == ["study", "gate", "volumes", "segmentation_object", "software"]
