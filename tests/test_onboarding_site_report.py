"""Tests for neurovision.onboarding.site_report on tiny hand-built result tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from neurovision.onboarding.recalibrate import UNRESTORABLE_MESSAGE
from neurovision.onboarding.shift_check import OODCheck
from neurovision.onboarding.site_cohort import SiteCohort
from neurovision.onboarding.site_report import write_site_report

NAN = float("nan")


def _cohort() -> SiteCohort:
    ids = ("c0", "c1", "c2")
    return SiteCohort(
        model="m",
        case_ids=ids,
        curves={},
        dice=pd.DataFrame(index=pd.Index(ids, name="case_id")),
        ent=pd.Series(dtype=float),
        n_excluded_empty={},
        sha256_inputs={"per_case_metrics.csv": "ab" * 32, "logits_n_files": "3"},
    )


def _ood() -> OODCheck:
    summary = {"n": 3, "caution_cut": 1.0, "refuse_cut": 2.0, "model_sha256": "cd" * 32,
               "thresholds_sha256": "ef" * 32}  # fmt: skip
    for name, rate, exp in (("caution", 0.33, 0.10), ("refuse", 0.0, 0.02)):
        summary.update({f"{name}_rate": rate, f"{name}_ci_lo": 0.01, f"{name}_ci_hi": 0.9,
                        f"{name}_expected": exp, f"{name}_verdict": "consistent"})  # fmt: skip
    table = pd.DataFrame({"case_id": ["c0", "c1", "c2"], "ood_score": [0.1, 0.2, 0.3],
                          "flag": ["PROCEED"] * 3})  # fmt: skip
    return OODCheck(table=table, summary=summary)


def _frozen() -> pd.DataFrame:
    base = dict(model="m", cohort="site", empty="zero", grid="extended", n=3, ci_lo=0.13,
                ci_hi=0.22, dice_mean=0.8, volume_ratio_mean=1.1)  # fmt: skip
    return pd.DataFrame([
        {**base, "region": "TC", "alpha": 0.10, "guarantee": "crc", "threshold": 0.4,
         "mean_miss_rate": 0.17, "verdict": "VIOLATED"},
        {**base, "region": "ET", "alpha": 0.10, "guarantee": "crc", "threshold": NAN,
         "mean_miss_rate": NAN, "ci_lo": NAN, "ci_hi": NAN, "dice_mean": NAN,
         "volume_ratio_mean": NAN, "verdict": "infeasible"},
    ])  # fmt: skip


def _recal(
    verdict: str = "FEASIBLE", restoration: str = "RESTORED", guarantee: str = "rcps"
) -> pd.DataFrame:
    return pd.DataFrame([{
        "region": "TC", "alpha": 0.10, "guarantee": guarantee, "threshold": 0.3, "verdict": verdict,
        "k_needed": NAN, "heldout_risk": 0.09, "heldout_mcse": 0.01,
        "restoration_class": restoration, "dice_median": 0.8, "volume_ratio_median": 1.2,
        "hours_k_needed": NAN, "reference_k_min": NAN, "reference_k_max": NAN,
        "reference_hours_min": NAN, "reference_hours_max": NAN,
    }])  # fmt: skip


def _gate(recommendation: str = "use site gate") -> pd.DataFrame:
    return pd.DataFrame([{
        "beta": 0.10, "k": 3, "site_feasible": True, "site_lam": 0.5, "site_coverage": 0.7,
        "cv_coverage": 0.6, "cv_risk": 0.05, "shipped_lam": 0.9, "shipped_coverage": 0.8,
        "shipped_risk": 0.2, "shipped_cp_lo": 0.1, "shipped_cp_hi": 0.3,
        "shipped_verdict": "violated", "recommendation": recommendation, "k_needed": 120,
    }])  # fmt: skip


def _write(tmp_path: Path, **kw) -> dict[str, Path]:
    prov = {"git_sha": "abc123", "utc_time": "2026-12-03T00:00:00Z"}
    args = dict(site_name="S", cohort=_cohort(), ood=_ood(), frozen=_frozen(), recal=_recal(),
                gate=_gate(), provenance=prov)  # fmt: skip
    args.update(kw)
    return write_site_report(tmp_path, **args)


def test_sections_in_order(tmp_path):
    text = _write(tmp_path)["report"].read_text()
    heads = ["## Summary", "## 1. Shift check", "## 2. Shipped bound", "## 3. Recalibration",
             "## 4. Refusal gate", "## Limitations", "## Provenance"]  # fmt: skip
    positions = [text.index(h) for h in heads]
    assert positions == sorted(positions)
    assert "abc123" in text and "ab" * 32 in text and "cd" * 32 in text


def test_unrestorable_message_in_summary(tmp_path):
    text = _write(tmp_path, recal=_recal("UNRESTORABLE", "INFEASIBLE"))["report"].read_text()
    summary = text[text.index("## Summary") : text.index("## 1.")]
    assert UNRESTORABLE_MESSAGE in summary


def test_q2_names_violated_cell_with_numbers(tmp_path):
    text = _write(tmp_path)["report"].read_text()
    assert "violated for TC at α=0.10 (CRC; miss rate 0.17 [0.13, 0.22])" in text


def test_nan_is_dash_in_markdown_and_null_in_json(tmp_path):
    paths = _write(tmp_path)
    assert "—" in paths["report"].read_text()
    bundle = json.loads(paths["thresholds"].read_text())
    assert bundle["thresholds"][0]["threshold"] == 0.3
    # Shipped lambda is used when the shipped gate is recommended; make it NaN -> null.
    gate = _gate("keep the shipped gate").assign(shipped_lam=NAN)
    bundle = json.loads(_write(tmp_path, gate=gate, overwrite=True)["thresholds"].read_text())
    assert bundle["gates"][0]["lam"] is None


def test_json_lambda_follows_recommendation(tmp_path):
    bundle = json.loads(_write(tmp_path)["thresholds"].read_text())
    assert bundle["gates"][0]["lam"] == 0.5
    assert bundle["model"] == "m" and bundle["provenance"]["k"] == 3


def test_borderline_footnote_only_when_feasible_not_restored(tmp_path):
    text = _write(tmp_path, recal=_recal("FEASIBLE", "BORDERLINE"))["report"].read_text()
    assert "treat as borderline" in text
    clean = tmp_path / "clean"
    assert "treat as borderline" not in _write(clean)["report"].read_text()


def test_hours_columns_only_when_present(tmp_path):
    assert "Hours" not in _write(tmp_path)["report"].read_text()
    recal = _recal().assign(hours_k_needed=2.5)
    assert "Hours (k needed)" in _write(tmp_path, recal=recal, overwrite=True)["report"].read_text()


def test_refuses_overwrite(tmp_path):
    _write(tmp_path)
    with pytest.raises(FileExistsError):
        _write(tmp_path)
    _write(tmp_path, overwrite=True)


def test_csvs_written(tmp_path):
    paths = _write(tmp_path)
    for key in ("frozen_bound", "recalibration", "gate", "ood_cases"):
        assert paths[key].exists()


def test_json_threshold_null_unless_install_row(tmp_path):
    parts = [_recal("UNRESTORABLE", "INFEASIBLE"), _recal("NEEDS_MORE_CASES", "INFEASIBLE")]
    recal = pd.concat([*parts, _recal()], ignore_index=True)
    rows = json.loads(_write(tmp_path, recal=recal)["thresholds"].read_text())["thresholds"]
    for row in rows[:2]:
        assert row["threshold"] is None and row["install"] is False
        assert row["fitted_threshold_not_for_install"] == 0.3
    assert rows[2]["threshold"] == 0.3 and rows[2]["install"] is True


def test_crc_feasible_not_installable_but_rcps_is(tmp_path):
    recal = pd.concat([_recal(guarantee="crc"), _recal(guarantee="rcps")], ignore_index=True)
    rows = json.loads(_write(tmp_path, recal=recal)["thresholds"].read_text())["thresholds"]
    assert (rows[0]["install"], rows[0]["threshold"]) == (False, None)
    assert rows[0]["fitted_threshold_not_for_install"] == 0.3
    assert (rows[1]["install"], rows[1]["threshold"]) == (True, 0.3)


def test_install_guarantee_crc_flips_it(tmp_path):
    recal = pd.concat([_recal(guarantee="crc"), _recal(guarantee="rcps")], ignore_index=True)
    paths = _write(tmp_path, recal=recal, install_guarantee="crc")
    bundle = json.loads(paths["thresholds"].read_text())
    assert bundle["install_guarantee"] == "crc"
    assert [r["install"] for r in bundle["thresholds"]] == [True, False]
    text = paths["report"].read_text()
    assert "Install the CRC thresholds" in text
    assert "the installed thresholds are CRC" in text


def test_json_top_level_and_floor_columns(tmp_path):
    recal = _recal().assign(floor_lo=0.01, floor_hi=0.05, verdict_rule="v2-floor-ci")
    bundle = json.loads(_write(tmp_path, recal=recal)["thresholds"].read_text())
    assert bundle["install_guarantee"] == "rcps" and bundle["verdict_rule"] == "v2-floor-ci"
    assert (bundle["thresholds"][0]["floor_lo"], bundle["thresholds"][0]["floor_hi"]) == (
        0.01,
        0.05,
    )


def test_old_frame_without_floor_columns_still_renders(tmp_path):
    paths = _write(tmp_path)
    bundle = json.loads(paths["thresholds"].read_text())
    assert bundle["verdict_rule"] is None
    assert bundle["thresholds"][0]["floor_lo"] is None
    assert "| - |" in paths["report"].read_text()


def test_report_has_install_columns_sentence_and_limitation(tmp_path):
    recal = pd.concat([_recal(guarantee="crc"), _recal(guarantee="rcps")], ignore_index=True)
    recal = recal.assign(floor_lo=0.0123, floor_hi=0.0456)
    prov = {"git_sha": "abc", "utc_time": "t", "config": {"delta": 0.1}}
    text = _write(tmp_path, recal=recal, provenance=prov)["report"].read_text()
    assert "| Install |" in text and "| Floor range |" in text
    assert "0.012–0.046" in text
    assert "Install the RCPS thresholds marked FEASIBLE: 1 of 1 (TC/0.10)" in text
    assert "at most a 0.10-chance" in text
    assert "CRC thresholds are shown for reference only" in text
    # RCPS (install-guarantee) row is listed before the CRC row.
    table = text.split("## 3. Recalibration")[1].split("## 4.")[0]
    assert table.index("RCPS") < table.index("CRC")


def test_no_install_row_says_so(tmp_path):
    text = _write(tmp_path, recal=_recal("NEEDS_MORE_CASES", "INFEASIBLE"))["report"].read_text()
    assert "No threshold to install yet" in text and "k needed" in text


def test_invalid_install_guarantee_raises(tmp_path):
    with pytest.raises(ValueError):
        _write(tmp_path, install_guarantee="bogus")


def test_infinite_lambda_is_accept_all(tmp_path):
    paths = _write(tmp_path, gate=_gate().assign(site_lam=float("inf")))
    gate = json.loads(paths["thresholds"].read_text())["gates"][0]
    assert gate["lam"] is None and gate["accept_all"] is True
    assert "∞ (accepts all)" in paths["report"].read_text()
    other = json.loads(_write(tmp_path, overwrite=True)["thresholds"].read_text())["gates"][0]
    assert other["accept_all"] is False and other["lam"] == 0.5
