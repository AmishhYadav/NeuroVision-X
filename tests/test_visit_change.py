"""Tests for neurovision.reporting.visit_change. Hand-computed values, no real data."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from neurovision.reporting.clinical_block import (
    build_clinical_block,
    gate_part,
    segmentation_object_part,
    software_part,
    study_part,
    volumes_part,
)
from neurovision.reporting.visit_change import (
    IMAGE_ALONE_CAUTION,
    NotComparable,
    compare_visits,
    read_change_fits,
)

_NO_FITS = "Not measured."
_SHA = "a" * 64
_SAME_DAY = "Both scans are from the same day."


def _visit(
    job_id: str,
    day: str | None,
    wt: float = 9500.0,
    tc: float = 1500.0,
    et: float = 0.0,
    *,
    patient: str | None = "P-1",
    decision: str = "proceed",
    treatment: str = "yes",
    diagnosis: str = "glioma",
    **software: object,
) -> dict:
    """One study, its block built by the real producer so the key names cannot drift."""
    facts = {
        "code_revision": "abc",
        "code_modified": False,
        "model": "neurovision",
        "checkpoint_sha256": _SHA,
        "window_overlap": 0.5,
        "registration_seed": 1,
        "brain_extraction": "off",
        "libraries": {},
    } | software
    block = build_clinical_block(
        study=study_part(
            patient_id=patient,
            study_date=day,
            study_uid=None,
            dicom_age_years=50,
            entered_age_years=None,
            prior_treatment=treatment,
            diagnosis=diagnosis,
            series=[],
        ),
        gate=gate_part({"decision": decision}),
        volumes=volumes_part({"WT": wt, "TC": tc, "ET": et}, None, "No range."),
        segmentation_object=segmentation_object_part("not_written", "Not run.", None),
        software=software_part(**facts),
    )
    return {"job_id": job_id, "clinical": block}


def _fits(q_lo: float | str = -0.1, q_hi: float | str = 0.1, n: int = 20, **top: object) -> dict:
    fit = {"q_lo": q_lo, "q_hi": q_hi, "level": 0.9, "n": n}
    return {
        "scale": "ln(v + 0.5 cm3)",
        "level": 0.9,
        "prior_treatment": "yes",
        "model": "neurovision",
        "checkpoint_sha256": _SHA,
        "window_overlap": 0.5,
        "caveat": "One hospital.",
        "change": {region: dict(fit) for region in ("WT", "TC", "ET")},
    } | top


def _compare(first: dict, second: dict, fits: dict | None = None) -> dict:
    return compare_visits(first, second, fits, _NO_FITS)


def _own_cautions(out: dict) -> list[str]:
    """The cautions about this pair; the standing one about images comes last without a range."""
    cautions = list(out["cautions"])
    if out["error"] is None:
        assert cautions.pop() == IMAGE_ALONE_CAUTION
    assert IMAGE_ALONE_CAUTION not in cautions
    return cautions


def _pair() -> tuple[dict, dict]:
    """WT 9.5 -> 19.5 cm3 (factor 2), TC 1.5 -> 0.5 (factor 0.5), ET 0 -> 1.5 (factor 4)."""
    return (
        _visit("a", "2026-01-01", 9500.0, 1500.0, 0.0),
        _visit("b", "2026-03-02", 19500.0, 500.0, 1500.0),
    )


# --- Numbers -----------------------------------------------------------------


def test_volumes_change_and_dates_by_hand() -> None:
    out = _compare(*_pair())
    assert out["days_between"] == 60  # 30 rest of January + 28 February + 2
    assert out["earlier"] == {
        "job_id": "a",
        "patient_id": "P-1",
        "study_date": "2026-01-01",
        "decision": "proceed",
        "prior_treatment": "yes",
    }
    assert out["later"]["job_id"] == "b"
    wt, tc, et = (out["regions"][r] for r in ("WT", "TC", "ET"))
    assert (wt["earlier_mm3"], wt["later_mm3"], wt["change_mm3"]) == (9500.0, 19500.0, 10000.0)
    assert wt["change_percent"] == pytest.approx(100.0)
    assert (tc["change_mm3"], tc["change_percent"]) == (-1000.0, pytest.approx(-50.0))
    assert et["change_percent"] == pytest.approx(300.0)  # an empty earlier region stays finite
    assert (wt["range_percent"], wt["reading"]) == (None, None)
    assert (out["error"], out["no_error_reason"]) == (None, _NO_FITS)
    assert "half a millilitre" in out["scale_note"]
    assert _own_cautions(out) == []
    json.dumps(out, allow_nan=False)


def test_range_ends_and_readings_by_hand() -> None:
    fits = _fits(math.log(0.8), math.log(1.25))
    fits["change"]["ET"]["n"] = 12
    out = _compare(*_pair(), fits)
    wt, tc, et = (out["regions"][r] for r in ("WT", "TC", "ET"))
    assert wt["range_percent"] == pytest.approx([60.0, 150.0])  # 2 x 0.8 and 2 x 1.25
    assert tc["range_percent"] == pytest.approx([-60.0, -37.5])
    assert et["range_percent"] == pytest.approx([220.0, 400.0])
    assert [wt["reading"], tc["reading"], et["reading"]] == ["larger", "smaller", "larger"]
    assert out["no_error_reason"] is None
    assert out["error"] == {
        "level": 0.9,
        "n_patients": 12,
        "statement": (
            "In 9 of 10 patients like those used to set it, the change between the two "
            "reference outlines lies in this range."
        ),
        "caveat": "One hospital.",
    }


def test_range_across_zero_is_within_error() -> None:
    out = _compare(_visit("a", "2026-01-01"), _visit("b", "2026-02-01"), _fits())
    assert [r["reading"] for r in out["regions"].values()] == ["within_error"] * 3


@pytest.mark.parametrize(("q_lo", "q_hi"), [(0.0, 0.2), (-0.2, 0.0)])
def test_range_end_exactly_zero_is_within_error(q_lo: float, q_hi: float) -> None:
    out = _compare(_visit("a", "2026-01-01"), _visit("b", "2026-02-01"), _fits(q_lo, q_hi))
    assert out["regions"]["WT"]["reading"] == "within_error"
    assert 0.0 in out["regions"]["WT"]["range_percent"]


def test_order_of_the_arguments_does_not_matter() -> None:
    a, b = _pair()
    assert _compare(a, b, _fits()) == _compare(b, a, _fits())


def test_same_day_keeps_the_given_order() -> None:
    a, b = _visit("a", "2026-01-01"), _visit("b", "2026-01-01")
    out = _compare(b, a)
    assert (out["earlier"]["job_id"], out["later"]["job_id"], out["days_between"]) == ("b", "a", 0)
    assert _own_cautions(out) == [_SAME_DAY]


# --- Not comparable ----------------------------------------------------------


def test_one_examination_uploaded_twice_is_refused() -> None:
    first, second = _visit("a", "2026-01-01"), _visit("b", "2026-01-01")
    for visit in (first, second):
        visit["clinical"]["study"]["study_uid"] = "1.2.3"
    with pytest.raises(NotComparable, match="uploaded twice"):
        compare_visits(first, second, None, _NO_FITS)
    second["clinical"]["study"]["study_uid"] = "1.2.4"
    assert _own_cautions(compare_visits(first, second, None, _NO_FITS)) == [_SAME_DAY]


@pytest.mark.parametrize(
    ("first", "second", "words"),
    [
        (_visit("a", "2026-01-01"), _visit("a", "2026-02-01"), "same study"),
        (_visit("a", "2026-01-01", patient=None), _visit("b", "2026-02-01"), "no patient ID"),
        (_visit("a", "2026-01-01"), _visit("b", "2026-02-01", patient=" "), "no patient ID"),
        (_visit("a", "2026-01-01"), _visit("b", "2026-02-01", patient="P-2"), "different patient"),
        (_visit("a", None), _visit("b", "2026-02-01"), "no scan date"),
        (_visit("a", "2026-01-01"), _visit("b", None), "no scan date"),
    ],
)
def test_not_comparable(first: dict, second: dict, words: str) -> None:
    with pytest.raises(NotComparable, match=words):
        _compare(first, second)


@pytest.mark.parametrize("broken", [{}, {"regions": {}}, {"regions": {"WT": {"mm3": 1.0}}}])
def test_a_block_without_volumes_is_not_comparable(broken: dict) -> None:
    second = _visit("b", "2026-02-01")
    second["clinical"]["volumes"] = broken
    with pytest.raises(NotComparable, match="no volumes"):
        _compare(_visit("a", "2026-01-01"), second)


# --- No range ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("later", "fits", "words"),
    [
        ({"model": "other"}, {}, "different model"),
        ({"checkpoint_sha256": "b" * 64}, {}, "different model"),
        ({"checkpoint_sha256": None}, {}, "different model"),
        ({"window_overlap": 0.25}, {}, "window overlap"),
        ({"treatment": "unknown"}, {}, "after treatment"),
        ({"treatment": "none"}, {}, "after treatment"),
        ({}, {"prior_treatment": "none"}, "before treatment"),
        ({"diagnosis": "unknown"}, {}, "gliomas only"),
        ({}, {"checkpoint_sha256": None}, "model weights"),
        ({"checkpoint_sha256": None}, {"checkpoint_sha256": None}, "model weights"),
    ],
)
def test_reasons_for_no_range(later: dict, fits: dict, words: str) -> None:
    out = _compare(_visit("a", "2026-01-01"), _visit("b", "2026-02-01", **later), _fits(**fits))
    assert out["error"] is None
    assert words in out["no_error_reason"]
    assert all(r["range_percent"] is None and r["reading"] is None for r in out["regions"].values())


@pytest.mark.parametrize("side", ["q_lo", "q_hi"])
def test_an_open_end_drops_that_region_only(side: str) -> None:
    fits = _fits()
    fits["change"]["TC"] |= {side: "-inf" if side == "q_lo" else "inf", "n": 3}
    out = _compare(*_pair(), fits)
    assert out["regions"]["TC"]["range_percent"] is None
    assert out["regions"]["TC"]["reading"] is None
    assert out["regions"]["WT"]["reading"] == "larger"
    assert out["error"]["n_patients"] == 20  # TC's 3 patients set no range that is shown
    assert out["no_error_reason"] is None


def test_open_ends_everywhere_give_a_reason_not_an_error_block() -> None:
    out = _compare(*_pair(), _fits("-inf", "inf"))
    assert out["error"] is None
    assert "too few" in out["no_error_reason"]
    json.dumps(out, allow_nan=False)


# --- Cautions ----------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"checkpoint_sha256": "b" * 64},
        {"window_overlap": 0.25},
        {"brain_extraction": "HD-BET"},
        {"code_revision": "def"},
    ],
)
def test_different_software_is_cautioned(change: dict) -> None:
    out = _compare(_visit("a", "2026-01-01"), _visit("b", "2026-02-01", **change))
    assert len(_own_cautions(out)) == 1
    assert "different versions of the software" in _own_cautions(out)[0]


def test_every_caution_in_order_naming_both_scans() -> None:
    first = _visit("a", "2026-01-01", treatment="none", decision="proceed_with_caution")
    second = _visit(
        "b", "2026-01-01", decision="proceed_with_caution", code_revision="def", treatment="yes"
    )
    cautions = _own_cautions(_compare(first, second))
    assert [c.split()[0] for c in cautions] == ["Both", "The", "The", "One"]
    assert cautions[0] == _SAME_DAY
    assert "both scans" in cautions[2]


@pytest.mark.parametrize(("which", "job"), [("earlier", "a"), ("later", "b")])
def test_a_concern_names_the_scan(which: str, job: str) -> None:
    visits = [
        _visit(j, day, decision="proceed_with_caution" if j == job else "proceed")
        for j, day in (("a", "2026-01-01"), ("b", "2026-02-01"))
    ]
    (caution,) = _own_cautions(_compare(*visits))
    assert f"the {which} scan" in caution


def test_the_standing_notice_after_treatment_is_not_called_a_concern() -> None:
    notice = {"signal": "prior_treatment", "decision": "proceed_with_caution", "message": "Read."}
    visits = [
        _visit(job, day, decision="proceed_with_caution")
        for job, day in (("a", "2026-01-01"), ("b", "2026-02-01"))
    ]
    for visit in visits:
        visit["clinical"]["gate"]["reasons"] = [dict(notice)]
    cautions = _own_cautions(compare_visits(*visits, None, _NO_FITS))
    assert len(cautions) == 1 and cautions[0].startswith("No automatic check of the mask exists")

    # A second reason, or an answer nobody was sure of, is a concern as before.
    visits[1]["clinical"]["gate"]["reasons"].append({**notice, "signal": "input_qc"})
    cautions = _own_cautions(compare_visits(*visits, None, _NO_FITS))
    assert "raised a concern about the later scan" in cautions[0] and len(cautions) == 2
    unsure = _visit("c", "2026-03-01", decision="proceed_with_caution", treatment="unknown")
    unsure["clinical"]["gate"]["reasons"] = [dict(notice)]
    cautions = _own_cautions(compare_visits(visits[0], unsure, None, _NO_FITS))
    assert "raised a concern about the later scan" in cautions[0]


def test_unknown_treatment_is_not_called_before_or_after() -> None:
    out = _compare(_visit("a", "2026-01-01", treatment="unknown"), _visit("b", "2026-02-01"))
    assert _own_cautions(out) == []


# --- The fits file -----------------------------------------------------------


def test_the_analysis_scripts_extra_single_block_is_accepted() -> None:
    fits = read_change_fits(_fits(single={"WT": {}}))
    assert (fits["WT"].q_lo, fits["WT"].q_hi, fits["WT"].n) == (-0.1, 0.1, 20)


def _broken(path: tuple[str, ...], value: object = "delete") -> dict:
    fits = copy.deepcopy(_fits())
    target = fits
    for key in path[:-1]:
        target = target[key]
    if value == "delete":
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return fits


@pytest.mark.parametrize(
    "fits",
    [
        [],
        {},
        _broken(("caveat",)),
        _broken(("extra",), 1),
        _broken(("scale",), "mm3"),
        _broken(("level",), 1.0),
        _broken(("level",), "0.9"),
        _broken(("prior_treatment",), "unknown"),
        _broken(("model",), ""),
        _broken(("checkpoint_sha256",), 5),
        _broken(("window_overlap",), None),
        _broken(("change",), []),
        _broken(("change", "ET")),
        _broken(("change", "WT", "q_lo")),
        _broken(("change", "WT", "q_lo"), "inf"),
        _broken(("change", "WT", "q_hi"), "-inf"),
        _broken(("change", "WT", "q_hi"), float("nan")),
        _broken(("change", "WT", "q_hi"), 1e6),
        _broken(("change", "WT", "q_hi"), True),
        _broken(("change", "WT", "q_lo"), 0.5),
        _broken(("change", "WT", "n"), 0),
        _broken(("change", "WT", "n"), 2.5),
        _broken(("change", "WT", "level"), 0.8),
    ],
)
def test_a_malformed_fits_file_is_a_value_error(fits: object) -> None:
    with pytest.raises(ValueError, match="change fits"):
        _compare(*_pair(), fits)


def test_the_caution_about_images_quotes_the_measured_share() -> None:
    results = Path(__file__).resolve().parents[1] / "results/volume_interval/two_images.csv"
    table = pd.read_csv(results).set_index(["model", "region", "kind", "level"])
    share = table.loc[("neurovision", "ET", "thick_slice", 4.0), "share_ratio_ge_1_40"]
    assert round(5 * share) == 1 and abs(share - 0.2) < 0.005
    assert "7 mm" in IMAGE_ALONE_CAUTION and "1 of 5" in IMAGE_ALONE_CAUTION
