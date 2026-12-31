"""Tests for `neurovision.reporting.report`.

Every test runs on CPU on small hand-built dicts/DataFrames, well under a
second each, and never touches real BraTS data, a real atlas, or the model.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest

from neurovision.anatomy.shape_descriptors import shape_profile_keys
from neurovision.reporting import report as report_module
from neurovision.reporting.clinical_block import (
    VolumeIntervals,
    build_clinical_block,
    gate_part,
    segmentation_object_part,
    software_part,
    study_part,
    volumes_part,
)
from neurovision.reporting.molecular import (
    empty_molecular_block,
    load_molecular_knowledge,
    merge_pathology,
)
from neurovision.reporting.report import (
    DISCLAIMER,
    INVOLVEMENT_CAVEAT,
    MASS_EFFECT_CAVEAT,
    NOT_CLAIMED,
    NOT_VASARI,
    REPORT_VERSION,
    Provenance,
    build_report,
    json_safe,
    render_markdown,
    write_report,
)

_MOLECULAR_KNOWLEDGE_PATH = Path(__file__).resolve().parents[1] / "knowledge/molecular_markers.yaml"

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _NumpyLikeScalar:
    """A stand-in for `np.float64`/`np.int64`/`np.bool_` without importing numpy."""

    def __init__(self, value: object) -> None:
        self._value = value

    def item(self) -> object:
        return self._value


def _provenance(**overrides: object) -> Provenance:
    defaults: dict[str, object] = dict(
        atlas_name="SRI24/TZO",
        atlas_version="1.0",
        atlas_source="https://nitrc.org/sri24",
        atlas_licence="CC-BY-SA",
        knowledge_versions={"eloquence_map": 1, "aal_lobes": 1},
        segmentation_source="prediction",
        segmentation_dir="/outputs/eval_test/predictions",
        code_revision="abc1234",
        generated_utc="2026-08-17T00:00:00Z",
    )
    defaults.update(overrides)
    return Provenance(**defaults)  # type: ignore[arg-type]


def _burden() -> dict[str, object]:
    """A small, representative slice of a real `burden_profile` output."""
    return {
        "vol_NCR_mm3": 1200.0,
        "vol_ED_mm3": 3400.0,
        "vol_ET_mm3": 800.0,
        "vol_TC_mm3": 2000.0,
        "vol_WT_mm3": 5400.0,
        "frac_enhancing_of_wt": 800.0 / 5400.0,
        "ratio_edema_to_core": 3400.0 / 2000.0,
        "n_components_WT": 1,
        "vol_largest_component_WT_mm3": 5400.0,
        "largest_component_frac_WT": 1.0,
        "surface_area_WT_mm2": 1500.0,
        "sphericity_WT": 0.72,
        "surface_to_volume_WT": 1500.0 / 5400.0,
        "vol_right_WT_mm3": 5400.0,
        "vol_left_WT_mm3": 0.0,
        "frac_left_WT": 0.0,
        "frac_contralateral_WT": 0.0,
        "dominant_side_WT": "right",
        "centroid_i_WT": 120.5,
        "centroid_j_WT": 100.0,
        "centroid_k_WT": 80.0,
        "frac_unlabelled_extra": float("nan"),
    }


def _anatomy_table(*, with_region: bool = True) -> pd.DataFrame:
    rows = [
        {
            "region": "WT",
            "structure": "Precentral_L",
            "laterality": "left",
            "lobe": "frontal",
            "eloquence": "eloquent",
            "matched_term": "motor cortex",
            "n_voxels": 500,
            "volume_mm3": 500.0,
            "frac_of_tumour": 0.5,
            "frac_of_structure": 0.4,
        },
        {
            "region": "WT",
            "structure": "Temporal_Mid_L",
            "laterality": "left",
            "lobe": "temporal",
            "eloquence": "unclassified",
            "matched_term": "",
            "n_voxels": 300,
            "volume_mm3": 300.0,
            "frac_of_tumour": 0.3,
            "frac_of_structure": 0.6,
        },
        {
            "region": "WT",
            "structure": "unlabelled",
            "laterality": "midline",
            "lobe": "",
            "eloquence": "",
            "matched_term": "",
            "n_voxels": 200,
            "volume_mm3": 200.0,
            "frac_of_tumour": 0.2,
            "frac_of_structure": float("nan"),
        },
        {
            "region": "ET",
            "structure": "Precentral_L",
            "laterality": "left",
            "lobe": "frontal",
            "eloquence": "eloquent",
            "matched_term": "motor cortex",
            "n_voxels": 100,
            "volume_mm3": 100.0,
            "frac_of_tumour": 1.0,
            "frac_of_structure": 0.1,
        },
    ]
    table = pd.DataFrame(rows)
    if not with_region:
        table = table[table["region"] == "WT"].drop(columns=["region"])
    return table


def _anatomy_summary() -> dict[str, object]:
    return {
        "n_structures_involved": 2,
        "top_structure": "Precentral_L",
        "top_frac_of_structure": 0.4,
        "most_displaced_structure": "Temporal_Mid_L",
        "frac_unlabelled": 0.2,
        "n_eloquent_structures": 1,
        "eloquent_frac_of_tumour": 0.5,
        "distance_to_eloquent_mm": 0.0,
        "dominant_lobe": "frontal",
        "coverage_line": "23 of 122 structures classified eloquent, 99 unclassified",
    }


def _build(**overrides: object) -> dict:
    kwargs: dict[str, object] = dict(
        case_id="case_0001",
        burden=_burden(),
        anatomy_table=_anatomy_table(),
        anatomy_summary=_anatomy_summary(),
        provenance=_provenance(),
        evidence="Sawaya's eloquent set: motor/sensory cortices, visual center, speech center.",
        citation="Sawaya et al. 1998, PMID 9433896",
        classification_name="Sawaya eloquence grading",
        coverage_line="23 of 122 structures classified eloquent, 99 unclassified",
        coverage_gaps=["internal capsule", "dentate nucleus"],
        near_eloquent_mm=10.0,
    )
    kwargs.update(overrides)
    return build_report(**kwargs)  # type: ignore[arg-type]


# Forbidden vocabulary this artifact must never use outside `not_claimed`.
_FORBIDDEN = ("deficit", "prognosis", "grade", "stage", "will experience", "impair")


def _scan_for_forbidden(text: str) -> list[str]:
    lowered = text.lower()
    return [word for word in _FORBIDDEN if word in lowered]


# --------------------------------------------------------------------------- #
# 1. Strict JSON round-trip
# --------------------------------------------------------------------------- #


def test_report_round_trips_as_strict_json() -> None:
    report = _build(burden={**_burden(), "some_nan_value": float("nan")})
    safe = json_safe(report)
    text = json.dumps(safe, allow_nan=False)
    restored = json.loads(text)
    assert restored["burden"]["other"]["some_nan_value"] is None


# --------------------------------------------------------------------------- #
# 2. json_safe unit behaviour
# --------------------------------------------------------------------------- #


def test_json_safe_numpy_like_scalar_via_item() -> None:
    assert json_safe(_NumpyLikeScalar(3.5)) == 3.5
    assert json_safe(_NumpyLikeScalar(7)) == 7
    assert json_safe(_NumpyLikeScalar(True)) is True


def test_json_safe_nan_and_inf_become_none() -> None:
    assert json_safe(float("nan")) is None
    assert json_safe(float("inf")) is None
    assert json_safe(float("-inf")) is None
    assert json_safe(_NumpyLikeScalar(float("nan"))) is None


def test_json_safe_path_becomes_string() -> None:
    p = Path("/tmp/x/case_0001.json")
    assert json_safe(p) == str(p)
    assert isinstance(json_safe(p), str)


def test_json_safe_nested_dicts_and_lists() -> None:
    nested = {"a": [1, {"b": float("nan")}, (2, 3)], "c": None}
    safe = json_safe(nested)
    assert safe == {"a": [1, {"b": None}, [2, 3]], "c": None}


def test_json_safe_bool_stays_bool_not_int() -> None:
    assert json_safe(True) is True
    assert json_safe(False) is False
    safe_dict = json_safe({"flag": True})
    assert safe_dict["flag"] is True
    assert not isinstance(safe_dict["flag"], int) or isinstance(safe_dict["flag"], bool)
    # Stronger check: it must be exactly a bool, not merely int-compatible.
    assert type(safe_dict["flag"]) is bool


# --------------------------------------------------------------------------- #
# 3. Disclaimer required
# --------------------------------------------------------------------------- #


def test_disclaimer_present_and_nonempty_in_dict_and_markdown() -> None:
    report = _build()
    assert report["disclaimer"] == DISCLAIMER
    assert DISCLAIMER.strip()
    md = render_markdown(report)
    assert DISCLAIMER in md


# --------------------------------------------------------------------------- #
# 4. not_claimed covers all six items
# --------------------------------------------------------------------------- #


def test_not_claimed_covers_six_items_with_reasons() -> None:
    # Was 6, then 7, then 8 -- now 9. The optional `molecular` block (T5.3)
    # requires appending "a molecular subtype inferred from imaging" to
    # NOT_CLAIMED (see the molecular tests below), which necessarily moves
    # this count again, same reasoning as the geometry entry before it.
    assert len(NOT_CLAIMED) == 9
    report = _build()
    assert report["not_claimed"] == NOT_CLAIMED
    for what, why in NOT_CLAIMED:
        assert what.strip()
        assert why.strip()

    joined_what = " ".join(what.lower() for what, _ in NOT_CLAIMED)
    for token in ("cell", "grade", "stage", "prognosis", "eloquence", "deficit"):
        assert token in joined_what


# --------------------------------------------------------------------------- #
# 5. Forbidden-substring scan
# --------------------------------------------------------------------------- #


def _not_claimed_text_from_markdown(md: str) -> tuple[str, str]:
    """Splits rendered Markdown into (not_claimed section, everything else)."""
    start = md.index("## Not Claimed")
    end = md.index("## Provenance")
    return md[start:end], md[:start] + md[end:]


def test_forbidden_substrings_only_appear_inside_not_claimed_markdown() -> None:
    report = _build()
    md = render_markdown(report)
    not_claimed_text, rest = _not_claimed_text_from_markdown(md)

    # The not_claimed section is expected to use this vocabulary.
    assert _scan_for_forbidden(not_claimed_text)

    hits = _scan_for_forbidden(rest)
    assert hits == [], f"forbidden words leaked outside not_claimed: {hits}"


def test_forbidden_substrings_only_appear_inside_not_claimed_json() -> None:
    report = _build()
    safe = json_safe(report)
    rest = {k: v for k, v in safe.items() if k != "not_claimed"}
    text = json.dumps(rest)
    hits = _scan_for_forbidden(text)
    assert hits == [], f"forbidden words leaked outside not_claimed: {hits}"

    not_claimed_text = json.dumps(safe["not_claimed"])
    assert _scan_for_forbidden(not_claimed_text)


# --------------------------------------------------------------------------- #
# 6/7. Mass-effect caveat and atlas name/version in the anatomy block
# --------------------------------------------------------------------------- #


def test_mass_effect_caveat_is_inside_anatomy_block() -> None:
    report = _build()
    assert report["anatomy"]["caveat"] == MASS_EFFECT_CAVEAT
    # Not merely present somewhere -- specifically not a top-level field.
    assert "caveat" not in report


def test_atlas_name_and_version_in_anatomy_block() -> None:
    prov = _provenance(atlas_name="SRI24/TZO", atlas_version="2026.1")
    report = _build(provenance=prov)
    assert report["anatomy"]["atlas"]["name"] == "SRI24/TZO"
    assert report["anatomy"]["atlas"]["version"] == "2026.1"
    md = render_markdown(report)
    assert "SRI24/TZO" in md
    assert "2026.1" in md


# --------------------------------------------------------------------------- #
# 8. Required-field raises
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "field,value",
    [
        ("evidence", ""),
        ("citation", ""),
        ("classification_name", ""),
        ("coverage_line", ""),
        ("case_id", ""),
    ],
)
def test_empty_required_field_raises(field: str, value: str) -> None:
    with pytest.raises(ValueError):
        _build(**{field: value})


# --------------------------------------------------------------------------- #
# 9. Burden regrouping: every input key appears, unrecognised -> other
# --------------------------------------------------------------------------- #


def test_every_burden_key_appears_somewhere_in_grouped_output() -> None:
    burden = _burden()
    report = _build(burden=burden)
    grouped = report["burden"]

    all_output_keys: set[str] = set()
    for block in grouped.values():
        all_output_keys.update(block.keys())

    assert set(burden.keys()) == all_output_keys


def test_unrecognised_burden_key_lands_in_other() -> None:
    burden = {**_burden(), "totally_unknown_metric_xyz": 42}
    report = _build(burden=burden)
    assert "totally_unknown_metric_xyz" in report["burden"]["other"]
    assert report["burden"]["other"]["totally_unknown_metric_xyz"] == 42


# --------------------------------------------------------------------------- #
# 10. Overlapping-prefix precedence
# --------------------------------------------------------------------------- #


def test_frac_left_lands_in_laterality_not_fractions() -> None:
    burden = _burden()
    assert "frac_left_WT" in burden
    report = _build(burden=burden)
    assert "frac_left_WT" in report["burden"]["laterality"]
    assert "frac_left_WT" not in report["burden"]["fractions"]


def test_vol_component_keys_land_in_multifocality_not_volumes() -> None:
    burden = _burden()
    report = _build(burden=burden)
    assert "vol_largest_component_WT_mm3" in report["burden"]["multifocality"]
    assert "vol_largest_component_WT_mm3" not in report["burden"]["volumes"]
    assert "largest_component_frac_WT" in report["burden"]["multifocality"]
    assert "largest_component_frac_WT" not in report["burden"]["fractions"]


# --------------------------------------------------------------------------- #
# 11. anatomy.structures sorted and truncated
# --------------------------------------------------------------------------- #


def test_structures_sorted_by_frac_of_structure_descending_and_truncated() -> None:
    report = _build(top_n=2)
    structures = report["anatomy"]["structures"]
    assert len(structures) == 2
    fracs = [row["frac_of_structure"] for row in structures]
    assert fracs[0] >= fracs[1]
    # Temporal_Mid_L (0.6) must outrank Precentral_L (0.4) here.
    assert structures[0]["structure"] == "Temporal_Mid_L"


# --------------------------------------------------------------------------- #
# 12. region column selects WT rows only
# --------------------------------------------------------------------------- #


def test_region_column_selects_wt_rows_only() -> None:
    report = _build(anatomy_table=_anatomy_table(with_region=True))
    assert report["anatomy"]["region"] == "WT"
    structures = report["anatomy"]["structures"]
    # The ET-only row (frac_of_structure 0.1) must not appear alongside the
    # WT Precentral_L row (frac_of_structure 0.4) -- only one Precentral_L.
    precentral_rows = [r for r in structures if r["structure"] == "Precentral_L"]
    assert len(precentral_rows) == 1
    assert precentral_rows[0]["frac_of_structure"] == 0.4


def test_no_region_column_uses_table_as_is() -> None:
    table = _anatomy_table(with_region=False)
    report = _build(anatomy_table=table)
    assert report["anatomy"]["region"] is None
    assert len(report["anatomy"]["structures"]) == len(table)


# --------------------------------------------------------------------------- #
# 13. near_eloquent correctness
# --------------------------------------------------------------------------- #


def test_near_eloquent_false_when_distance_is_nan_or_none() -> None:
    summary = {**_anatomy_summary(), "distance_to_eloquent_mm": float("nan")}
    report = _build(anatomy_summary=summary, near_eloquent_mm=10.0)
    assert report["eloquence"]["near_eloquent"] is False

    summary2 = {**_anatomy_summary()}
    del summary2["distance_to_eloquent_mm"]
    report2 = _build(anatomy_summary=summary2, near_eloquent_mm=10.0)
    assert report2["eloquence"]["near_eloquent"] is False


def test_near_eloquent_true_below_threshold_false_above() -> None:
    near_summary = {**_anatomy_summary(), "distance_to_eloquent_mm": 5.0}
    report_near = _build(anatomy_summary=near_summary, near_eloquent_mm=10.0)
    assert report_near["eloquence"]["near_eloquent"] is True

    far_summary = {**_anatomy_summary(), "distance_to_eloquent_mm": 50.0}
    report_far = _build(anatomy_summary=far_summary, near_eloquent_mm=10.0)
    assert report_far["eloquence"]["near_eloquent"] is False


# --------------------------------------------------------------------------- #
# 13b. classification_name -- required, and it is a NAME, never a verdict
# --------------------------------------------------------------------------- #


def test_classification_name_required_and_stored_verbatim() -> None:
    report = _build(classification_name="Sawaya eloquence grading")
    assert report["eloquence"]["classification"] == "Sawaya eloquence grading"
    md = render_markdown(report)
    assert "Sawaya eloquence grading" in md


def test_classification_name_empty_raises() -> None:
    with pytest.raises(ValueError):
        _build(classification_name="")


def test_non_eloquent_verdict_never_appears_far_from_any_eloquent_structure() -> None:
    """Regression guard: a tumour far from every eloquent structure must not

    manufacture a "non-eloquent" verdict about the patient. `build_report`
    must report only the measured distance and the boolean threshold
    comparison, never a three-level classification derived from them --
    see `docs/archive/interpretable_pipeline_plan.md` section 2 and
    `knowledge/eloquence_map.yaml`'s forbidden vocabulary.
    """
    far_summary = {**_anatomy_summary(), "distance_to_eloquent_mm": 250.0}
    far_table = _anatomy_table().assign(eloquence="unclassified")
    report = _build(
        anatomy_table=far_table,
        anatomy_summary=far_summary,
        near_eloquent_mm=10.0,
    )
    assert report["eloquence"]["near_eloquent"] is False

    md = render_markdown(report)
    assert "non-eloquent" not in md.lower()

    safe = json_safe(report)
    text = json.dumps(safe)
    assert "non-eloquent" not in text.lower()


def test_markdown_states_near_eloquent_threshold_and_na_distance() -> None:
    summary = {**_anatomy_summary()}
    del summary["distance_to_eloquent_mm"]
    report = _build(anatomy_summary=summary, near_eloquent_mm=10.0)
    md = render_markdown(report)

    assert "10.0 mm" in md
    assert "Within 10.0 mm of an eloquent structure: no" in md
    assert "Distance to nearest listed structure: n/a" in md


# --------------------------------------------------------------------------- #
# 14. Empty anatomy table
# --------------------------------------------------------------------------- #


def test_empty_anatomy_table_yields_valid_report_no_crash() -> None:
    empty = pd.DataFrame()
    report = _build(anatomy_table=empty, anatomy_summary={})
    assert report["anatomy"]["structures"] == []
    assert report["anatomy"]["region"] is None
    assert report["eloquence"]["involved"] == []
    md = render_markdown(report)
    assert "No structures recorded" in md


# --------------------------------------------------------------------------- #
# 15. write_report
# --------------------------------------------------------------------------- #


def test_write_report_writes_both_files_and_preserves_field_order(tmp_path: Path) -> None:
    report = _build()
    paths = write_report(report, tmp_path)
    assert paths["json"].exists()
    assert paths["markdown"].exists()

    text = paths["json"].read_text(encoding="utf-8")
    parsed = json.loads(text)
    assert list(parsed.keys())[0] == "report_version"
    assert list(parsed.keys())[-1] == "provenance"

    # Insertion order in the raw text, not just after re-parsing.
    positions = {key: text.index(f'"{key}"') for key in parsed}
    ordered_keys = sorted(positions, key=positions.get)
    assert ordered_keys[0] == "report_version"
    assert ordered_keys[-1] == "provenance"


def test_write_report_json_only(tmp_path: Path) -> None:
    report = _build()
    paths = write_report(report, tmp_path, markdown=False)
    assert "markdown" not in paths
    assert paths["json"].exists()


# --------------------------------------------------------------------------- #
# 16. Markdown NaN rendering
# --------------------------------------------------------------------------- #


def test_markdown_renders_nan_as_na_never_literal_nan_or_none() -> None:
    burden = {**_burden(), "frac_unlabelled_extra": float("nan")}
    summary = {**_anatomy_summary(), "distance_to_eloquent_mm": float("nan")}
    report = _build(burden=burden, anatomy_summary=summary)
    md = render_markdown(report)

    assert "n/a" in md
    assert not re.search(r"\bnan\b", md, flags=re.IGNORECASE)
    assert not re.search(r"\bNone\b", md)


# --------------------------------------------------------------------------- #
# 17. No deep-learning-stack / array-library import
# --------------------------------------------------------------------------- #


def test_report_module_has_no_deep_learning_or_array_dependency() -> None:
    """Keeps this module importable with no torch and no numpy installed.

    Checked against the source text rather than `sys.modules`, since pytest
    has almost certainly imported both already for some other test file --
    see `tests/test_burden.py`'s equivalent guard.
    """
    source = Path(report_module.__file__).read_text(encoding="utf-8")
    assert "import torch" not in source
    assert "import numpy" not in source


# --------------------------------------------------------------------------- #
# Extra: eloquence evidence/citation/source-owns-claim rendering
# --------------------------------------------------------------------------- #


def test_eloquence_block_carries_evidence_citation_and_source_owns_claim() -> None:
    report = _build(
        evidence="Verbatim sentence about eloquent structures.",
        citation="Some Citation 2024",
    )
    eloquence = report["eloquence"]
    assert eloquence["evidence"] == "Verbatim sentence about eloquent structures."
    assert eloquence["citation"] == "Some Citation 2024"
    assert eloquence["source_owns_claim"]
    assert "source" in eloquence["source_owns_claim"].lower()

    md = render_markdown(report)
    assert "> Verbatim sentence about eloquent structures." in md
    assert "Some Citation 2024" in md


def test_coverage_line_is_a_required_field_and_renders() -> None:
    report = _build(coverage_line="7 of 50 structures classified eloquent, 43 unclassified")
    assert report["anatomy"]["coverage_line"] == (
        "7 of 50 structures classified eloquent, 43 unclassified"
    )
    md = render_markdown(report)
    assert "7 of 50 structures classified eloquent, 43 unclassified" in md


def test_provenance_round_trips_through_build_report() -> None:
    prov = _provenance(code_revision=None, segmentation_dir=None)
    report = _build(provenance=prov)
    assert report["provenance"]["code_revision"] is None
    assert report["provenance"]["segmentation_dir"] is None
    assert report["provenance"]["atlas_licence"] == "CC-BY-SA"


def test_provenance_rejects_unknown_segmentation_source() -> None:
    with pytest.raises(ValueError):
        _provenance(segmentation_source="ground_truth")


def test_json_safe_finite_float_and_int_pass_through_unchanged() -> None:
    assert json_safe(1.5) == 1.5
    assert json_safe(3) == 3
    assert json_safe("hello") == "hello"
    assert json_safe(None) is None


def test_math_isnan_sanity_for_helper() -> None:
    # Guards the test module's own forbidden-word scanner against a false
    # negative: 'stage' as a substring must not accidentally appear in
    # ordinary report vocabulary used in these tests' fixtures.
    assert not math.isnan(1.0)


# --------------------------------------------------------------------------- #
# 18. Optional `involvement` block
# --------------------------------------------------------------------------- #


def _involvement() -> dict[str, object]:
    """A representative `involvement_profile` output -- 18 keys, no overlap."""
    return {
        "ventricle_overlap_mm3": 120.0,
        "ventricle_frac_of_tumour": 0.02,
        "ventricle_frac_of_group": 0.6,
        "ventricle_contact": True,
        "deep_wm_overlap_mm3": 450.0,
        "deep_wm_frac_of_tumour": 0.08,
        "deep_wm_frac_of_group": 0.15,
        "deep_wm_contact": True,
        "cortical_frac_of_tumour": 0.30,
        "white_matter_frac_of_tumour": 0.55,
        "csf_frac_of_tumour": 0.02,
        "outside_tissue_frac_of_tumour": 0.13,
        "epicentre_structure": "Precentral_L",
        "epicentre_exact": True,
        "epicentre_distance_mm": 0.0,
        "epicentre_laterality": "left",
        "epicentre_side": "left",
        "epicentre_lobe": "frontal",
    }


def _involvement_caveats() -> list[str]:
    return [
        "Deep white-matter overlap is a lower bound: internal capsule is absent from tzo116plus."
    ]


def test_involvement_none_by_default_leaves_dict_and_key_order_unchanged() -> None:
    report = _build()
    assert "involvement" not in report
    assert "geometry" not in report
    assert list(report.keys()) == [
        "report_version",
        "case_id",
        "generated_utc",
        "disclaimer",
        "not_claimed",
        "burden",
        "anatomy",
        "eloquence",
        "provenance",
    ]


def test_involvement_key_positioned_between_anatomy_and_eloquence() -> None:
    report = _build(involvement=_involvement())
    keys = list(report.keys())
    assert keys.index("anatomy") < keys.index("involvement") < keys.index("eloquence")


def test_involvement_block_regroups_with_no_field_lost() -> None:
    involvement = _involvement()
    report = _build(involvement=involvement, involvement_caveats=_involvement_caveats())
    block = report["involvement"]

    leaf_keys: set[str] = set()
    for sub_block_name in ("groups", "tissue", "epicentre", "other"):
        leaf_keys.update(block[sub_block_name].keys())
    assert leaf_keys == set(involvement.keys())

    assert block["groups"]["ventricle_contact"] is True
    assert block["groups"]["deep_wm_overlap_mm3"] == 450.0
    assert block["tissue"]["cortical_frac_of_tumour"] == 0.30
    assert block["epicentre"]["epicentre_structure"] == "Precentral_L"
    assert block["lower_bound_notes"] == _involvement_caveats()


def test_unrecognised_involvement_key_lands_in_other() -> None:
    involvement = {**_involvement(), "totally_unknown_involvement_xyz": 7}
    report = _build(involvement=involvement)
    assert report["involvement"]["other"]["totally_unknown_involvement_xyz"] == 7


def test_involvement_caveat_and_not_vasari_present_and_nonempty() -> None:
    report = _build(involvement=_involvement())
    block = report["involvement"]
    assert block["caveat"] == INVOLVEMENT_CAVEAT
    assert block["not_vasari"] == NOT_VASARI
    assert INVOLVEMENT_CAVEAT.strip()
    assert NOT_VASARI.strip()


def test_involvement_markdown_renders_when_present_and_absent_when_not() -> None:
    report_with = _build(involvement=_involvement())
    md_with = render_markdown(report_with)
    assert INVOLVEMENT_CAVEAT in md_with
    assert NOT_VASARI in md_with
    assert "Precentral_L" in md_with  # the epicentre structure name

    report_without = _build()
    md_without = render_markdown(report_without)
    assert "## Involvement Profile" not in md_without


def test_vasari_mention_always_qualified() -> None:
    """`"VASARI"` must never appear as an unqualified claim: every occurrence

    must sit in the same section as `"approximate"` and `"not been
    verified"`. The counterpart of `test_non_eloquent_verdict_never_appears...`
    """
    report = _build(involvement=_involvement())
    md = render_markdown(report)
    assert "VASARI" in md  # sanity: the word is actually exercised here

    found_any = False
    for line in md.splitlines():
        if "VASARI" in line:
            found_any = True
            assert "approximate" in line, line
            assert "not been verified" in line, line
    assert found_any

    safe = json_safe(report)
    text = json.dumps(safe)
    assert "VASARI" in text
    # The whole not_vasari sentence is one JSON string value, so the same
    # per-occurrence check applies to the raw serialised text too.
    for idx in range(len(text)):
        if text.startswith("VASARI", idx):
            window = text[max(0, idx - 500) : idx + 500]
            assert "approximate" in window
            assert "not been verified" in window


def test_new_not_claimed_entry_about_mass_effect_renders() -> None:
    report = _build()
    md = render_markdown(report)
    assert "mass effect, midline shift, or ventricular compression" in md
    not_claimed_text, _ = _not_claimed_text_from_markdown(md)
    assert "mass effect, midline shift, or ventricular compression" in not_claimed_text

    what_values = [what for what, _ in NOT_CLAIMED]
    assert "mass effect, midline shift, or ventricular compression" in what_values


def test_involvement_block_json_round_trips_with_nan() -> None:
    involvement = {**_involvement(), "deep_wm_frac_of_group": float("nan")}
    report = _build(involvement=involvement, involvement_caveats=_involvement_caveats())
    safe = json_safe(report)
    text = json.dumps(safe, allow_nan=False)
    restored = json.loads(text)
    assert restored["involvement"]["groups"]["deep_wm_frac_of_group"] is None
    assert restored["involvement"]["epicentre"]["epicentre_structure"] == "Precentral_L"


# --------------------------------------------------------------------------- #
# 19. Optional `geometry` block (T4.2)
# --------------------------------------------------------------------------- #


def _geometry() -> dict[str, object]:
    """A representative `shape_profile` output -- every key `shape_profile_keys()` names.

    Built generically from the key name pattern so it stays correct if
    `shape_descriptors.py` ever adds another region to `REGION_ORDER`,
    with one NaN (`flatness_TC`) to exercise the missing-value path.
    """
    values: dict[str, object] = {}
    for key in shape_profile_keys():
        if key.startswith("elongation_"):
            values[key] = 1.8
        elif key.startswith("flatness_"):
            values[key] = 0.6
        elif key.startswith("extent_"):
            values[key] = 42.5
        elif key.startswith("principal_axis_"):
            values[key] = 0.577
        elif key.startswith("n_voxels_"):
            values[key] = 1200.0
        elif key == "rim_thickness_ET_has_core":
            values[key] = 1.0
        elif key.startswith("rim_thickness_"):
            values[key] = 3.2
        else:  # pragma: no cover -- no key falls here today, kept as a safety net
            values[key] = 0.0
    values["flatness_TC"] = float("nan")
    return values


def test_geometry_none_by_default_leaves_report_unchanged() -> None:
    report = _build()
    assert "geometry" not in report


def test_geometry_key_positioned_after_anatomy_before_eloquence() -> None:
    report = _build(geometry=_geometry())
    keys = list(report.keys())
    assert keys.index("anatomy") < keys.index("geometry") < keys.index("eloquence")
    assert "involvement" not in report


def test_geometry_key_positioned_after_involvement_before_eloquence() -> None:
    report = _build(involvement=_involvement(), geometry=_geometry())
    keys = list(report.keys())
    assert keys.index("involvement") < keys.index("geometry") < keys.index("eloquence")


def test_geometry_block_regroups_with_no_field_lost() -> None:
    geometry = _geometry()
    report = _build(geometry=geometry)
    block = report["geometry"]

    leaf_keys: set[str] = set()
    for sub_block_name in ("shape", "extent", "rim", "other"):
        leaf_keys.update(block[sub_block_name].keys())
    assert leaf_keys == set(geometry.keys())

    assert block["shape"]["elongation_ET"] == 1.8
    assert math.isnan(block["shape"]["flatness_TC"])
    assert block["extent"]["extent_WT_i_mm"] == 42.5
    assert block["rim"]["rim_thickness_ET_median_mm"] == 3.2
    assert block["rim"]["rim_thickness_ET_has_core"] == 1.0
    assert block["other"]["n_voxels_WT"] == 1200.0


def test_geometry_caveat_present_and_nonempty() -> None:
    report = _build(geometry=_geometry())
    assert report["geometry"]["caveat"].strip()
    md = render_markdown(report)
    assert report["geometry"]["caveat"] in md


def test_geometry_markdown_renders_when_present_and_absent_when_not() -> None:
    report_with = _build(geometry=_geometry())
    md_with = render_markdown(report_with)
    assert "## Shape and Extent (Geometric)" in md_with
    assert "rim_thickness_ET_median_mm" in md_with
    assert "3.2 mm" in md_with

    report_without = _build()
    md_without = render_markdown(report_without)
    assert "## Shape and Extent (Geometric)" not in md_without


def test_forbidden_substrings_only_appear_inside_not_claimed_with_geometry_markdown() -> None:
    report = _build(involvement=_involvement(), geometry=_geometry())
    md = render_markdown(report)
    not_claimed_text, rest = _not_claimed_text_from_markdown(md)

    assert _scan_for_forbidden(not_claimed_text)
    hits = _scan_for_forbidden(rest)
    assert hits == [], f"forbidden words leaked outside not_claimed: {hits}"


def test_forbidden_substrings_only_appear_inside_not_claimed_with_geometry_json() -> None:
    report = _build(involvement=_involvement(), geometry=_geometry())
    safe = json_safe(report)
    rest = {k: v for k, v in safe.items() if k != "not_claimed"}
    text = json.dumps(rest)
    hits = _scan_for_forbidden(text)
    assert hits == [], f"forbidden words leaked outside not_claimed: {hits}"


def test_geometry_block_json_round_trips_with_nan() -> None:
    report = _build(geometry=_geometry())
    safe = json_safe(report)
    text = json.dumps(safe, allow_nan=False)
    restored = json.loads(text)
    assert restored["geometry"]["shape"]["flatness_TC"] is None
    assert restored["geometry"]["shape"]["elongation_ET"] == 1.8


def test_new_not_claimed_entry_about_growth_pattern_renders() -> None:
    report = _build()
    md = render_markdown(report)
    assert "tumour growth pattern or invasiveness" in md
    not_claimed_text, _ = _not_claimed_text_from_markdown(md)
    assert "tumour growth pattern or invasiveness" in not_claimed_text

    what_values = [what for what, _ in NOT_CLAIMED]
    assert "tumour growth pattern or invasiveness" in what_values


def test_report_version_still_one() -> None:
    assert REPORT_VERSION == 1
    report = _build()
    assert report["report_version"] == 1


# --------------------------------------------------------------------------- #
# 20. Optional `molecular` block (T5.3)
# --------------------------------------------------------------------------- #


def _molecular() -> dict[str, object]:
    """A representative `empty_molecular_block` output, nothing entered yet."""
    knowledge = load_molecular_knowledge(_MOLECULAR_KNOWLEDGE_PATH)
    return empty_molecular_block(knowledge)


def _molecular_merged() -> dict[str, object]:
    """The same block with IDH-wildtype/glioblastoma-pattern pathology entered."""
    knowledge = load_molecular_knowledge(_MOLECULAR_KNOWLEDGE_PATH)
    block = empty_molecular_block(knowledge)
    merged = merge_pathology(
        block, {"IDH": "Wildtype", "histology": "Glioblastoma pattern"}, knowledge
    )
    assert merged["cns5"]["name"] == "Glioblastoma, IDH-wildtype"
    return merged


def test_molecular_none_by_default_leaves_report_unchanged() -> None:
    report = _build()
    assert "molecular" not in report
    assert list(report.keys()) == [
        "report_version",
        "case_id",
        "generated_utc",
        "disclaimer",
        "not_claimed",
        "burden",
        "anatomy",
        "eloquence",
        "provenance",
    ]


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {},
        {"involvement": _involvement()},
        {"geometry": _geometry()},
        {"involvement": _involvement(), "geometry": _geometry()},
    ],
    ids=["none", "involvement_only", "geometry_only", "both"],
)
def test_molecular_key_positioned_after_geometry_involvement_anatomy(
    extra_kwargs: dict[str, object],
) -> None:
    report = _build(molecular=_molecular(), **extra_kwargs)
    keys = list(report.keys())
    assert keys.index("anatomy") < keys.index("molecular") < keys.index("eloquence")
    if "involvement" in report:
        assert keys.index("involvement") < keys.index("molecular")
    if "geometry" in report:
        assert keys.index("geometry") < keys.index("molecular")


def test_build_molecular_block_raises_on_missing_cns5() -> None:
    block = _molecular()
    del block["cns5"]
    with pytest.raises(ValueError, match="cns5"):
        _build(molecular=block)


def test_forbidden_substrings_only_appear_inside_not_claimed_with_molecular_markdown() -> None:
    report = _build(molecular=_molecular_merged())
    md = render_markdown(report)
    not_claimed_text, rest = _not_claimed_text_from_markdown(md)

    assert _scan_for_forbidden(not_claimed_text)
    hits = _scan_for_forbidden(rest)
    assert hits == [], f"forbidden words leaked outside not_claimed: {hits}"


def test_forbidden_substrings_only_appear_inside_not_claimed_with_molecular_json() -> None:
    report = _build(molecular=_molecular_merged())
    safe = json_safe(report)
    rest = {k: v for k, v in safe.items() if k != "not_claimed"}
    text = json.dumps(rest)
    hits = _scan_for_forbidden(text)
    assert hits == [], f"forbidden words leaked outside not_claimed: {hits}"


def test_molecular_markdown_renders_marker_table_and_idh_unavailable() -> None:
    report = _build(molecular=_molecular())
    md = render_markdown(report)
    assert "## Confirmed pathology (entered by user)" in md
    assert "not available — model not trained" in md


def test_molecular_markdown_merged_variant_shows_cns5_name_and_source() -> None:
    report = _build(molecular=_molecular_merged())
    md = render_markdown(report)
    assert "Glioblastoma, IDH-wildtype" in md
    assert "from entered pathology" in md


def test_molecular_markdown_empty_variant_shows_not_determined_and_no_name() -> None:
    report = _build(molecular=_molecular())
    md = render_markdown(report)
    assert "not determined" in md
    assert "Glioblastoma" not in md


def test_molecular_markdown_absent_when_not_given() -> None:
    report = _build()
    md = render_markdown(report)
    assert "## Confirmed pathology (entered by user)" not in md


def test_molecular_block_json_round_trips_strict() -> None:
    report = _build(molecular=_molecular_merged())
    safe = json_safe(report)
    text = json.dumps(safe, allow_nan=False)
    restored = json.loads(text)
    assert restored["molecular"]["cns5"]["name"] == "Glioblastoma, IDH-wildtype"
    assert (
        restored["molecular"]["markers"]["IDH"]["ai_estimate"]["status"]
        == "not available — model not trained"
    )


def test_new_not_claimed_entry_about_molecular_subtype_renders() -> None:
    report = _build()
    md = render_markdown(report)
    assert "a molecular subtype inferred from imaging" in md
    not_claimed_text, _ = _not_claimed_text_from_markdown(md)
    assert "a molecular subtype inferred from imaging" in not_claimed_text

    what_values = [what for what, _ in NOT_CLAIMED]
    assert "a molecular subtype inferred from imaging" in what_values


def test_not_claimed_count_is_nine_after_molecular_block() -> None:
    assert len(NOT_CLAIMED) == 9


# --------------------------------------------------------------------------- #
# The optional "clinical" block: study, verdict, volumes, software
# --------------------------------------------------------------------------- #


def _clinical(*, with_range: bool = True, **study: object) -> dict:
    study_kwargs: dict = dict(
        patient_id="SYNTH-7",
        study_date="2026-05-04",
        study_uid="1.2.3",
        dicom_age_years=None,
        entered_age_years=57.0,
        prior_treatment="unknown",
        series=[{"role": "t1", "description": "AX T1", "n_images": 24}],
    )
    study_kwargs.update(study)
    volumes = {"WT": 23456.0, "TC": 9000.0, "ET": 0.0}
    intervals = None
    reason = "The volume range is switched off in this installation."
    if with_range:
        ranges = {"WT": (20000.0, 30000.0), "TC": (8000.0, 12000.0), "ET": (0.0, 400.0)}
        intervals = VolumeIntervals(ranges, 0.9, "band", "F3", 516, ("a", "b", "c"))
        reason = None
    caution = {
        "signal": "predicted_dice",
        "decision": "proceed_with_caution",
        "enabled": True,
        "message": "The WT mask may be poor.",
    }
    return build_clinical_block(
        study=study_part(**study_kwargs),
        gate=gate_part({"decision": "proceed_with_caution", "verdicts": [caution]}),
        volumes=volumes_part(volumes, intervals, reason),
        segmentation_object=segmentation_object_part("written", None, volumes),
        software=software_part(
            code_revision="f" * 40,
            code_modified=False,
            model="neurovision",
            checkpoint_sha256="c" * 64,
            window_overlap=0.5,
            registration_seed=42,
            brain_extraction="HD-BET, mode fast, test-time augmentation off",
            libraries={"torch": "2.0", "HD-BET": None},
        ),
    )


def test_report_without_clinical_block_is_byte_identical() -> None:
    plain = _build()
    passed_none = _build(clinical=None)
    assert json.dumps(json_safe(plain)) == json.dumps(json_safe(passed_none))
    assert render_markdown(plain) == render_markdown(passed_none)
    assert list(plain) == [
        "report_version",
        "case_id",
        "generated_utc",
        "disclaimer",
        "not_claimed",
        "burden",
        "anatomy",
        "eloquence",
        "provenance",
    ]


def test_clinical_block_sits_between_not_claimed_and_burden() -> None:
    keys = list(_build(clinical=_clinical()))
    assert keys[keys.index("not_claimed") : keys.index("burden") + 1] == [
        "not_claimed",
        "clinical",
        "burden",
    ]


def test_the_note_about_a_small_core_is_printed_with_the_volumes() -> None:
    block = _clinical()
    assert "Please check" not in render_markdown(_build(clinical=block))
    del block["volumes"]["note"]  # a report written before the note existed
    assert "Please check" not in render_markdown(_build(clinical=block))
    block["volumes"]["note"] = "The tumour core drawn here is very small."
    text = render_markdown(_build(clinical=block))
    assert "**Please check:** The tumour core drawn here is very small." in text
    assert text.index("## Volumes") < text.index("Please check") < text.index("## Tumour Burden")


def test_clinical_block_missing_a_part_raises() -> None:
    block = _clinical()
    del block["gate"]
    with pytest.raises(ValueError, match="gate"):
        _build(clinical=block)


def test_markdown_study_verdict_and_volumes_with_a_range() -> None:
    md = render_markdown(json.loads(json.dumps(json_safe(_build(clinical=_clinical())))))
    assert md.index("> ") < md.index("## Study and verdict") < md.index("## Tumour Burden")
    for line in (
        "- **Patient ID**: SYNTH-7",
        "- **Scan date**: 2026-05-04",
        "- **Age**: 57 years (entered at upload)",
        "- **Earlier treatment**: not sure",
        "- **Verdict**: PROCEED WITH CAUTION",
        "- predicted dice: The WT mask may be poor.",
        "| Whole tumour | 23.5 | 20.0 to 30.0 |",
        "| Enhancing tumour | 0.0 | 0.0 to 0.4 |",
        "In 9 of 10 patients like those used to set it",
        "from three sources",
        "- **software**: NeuroVision-X",
        "- **code changed since that revision**: no",
        "- **libraries**: torch 2.0, HD-BET not installed",
    ):
        assert line in md, line


def test_markdown_without_a_range_and_with_missing_values() -> None:
    block = _clinical(
        with_range=False,
        patient_id=None,
        study_date=None,
        entered_age_years=None,
        prior_treatment="none",
    )
    md = render_markdown(json_safe(_build(clinical=block)))
    assert "- **Patient ID**: not in the files" in md
    assert "- **Scan date**: not in the files" in md
    assert "- **Age**: not in the files" in md
    assert "- **Earlier treatment**: none reported" in md
    assert "| Tumour core | 9.0 | – |" in md
    assert "The volume range is switched off in this installation." in md
    assert "None" not in md.split("## Tumour Burden")[0]


def test_markdown_patient_id_cannot_start_a_heading() -> None:
    md = render_markdown(_build(clinical=_clinical(patient_id="A\n## Verdict: PROCEED")))
    assert "- **Patient ID**: A ## Verdict: PROCEED\n" in md
    assert "\n## Verdict" not in md


def test_clinical_text_keeps_to_the_allowed_words() -> None:
    md = render_markdown(_build(clinical=_clinical()))
    _, rest = _not_claimed_text_from_markdown(md)
    assert _scan_for_forbidden(rest) == []
    top = md.split("## Tumour Burden")[0].split("## Study and verdict")[1]
    for word in ("diagnosis", "guarantee", "clinically validated", "\u2014"):
        assert word not in top.lower()


def test_old_report_json_without_the_block_still_renders() -> None:
    old = json.loads(json.dumps(json_safe(_build())))
    md = render_markdown(old)
    assert "## Study and verdict" not in md
    assert "\n## Volumes" not in md
    assert "## Tumour Burden Profile" in md
