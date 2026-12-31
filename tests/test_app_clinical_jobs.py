"""Tests for `app.backend.clinical_jobs`, the raw-DICOM-study clinical job wiring.

Everything here is synthetic, small, and CPU-only: no real DICOM files, no
ANTs/HD-BET, no trained checkpoint, no network access. Follows
`tests/test_app_jobs.py`'s mocking style -- an isolated, tmp_path-backed job
store per test, and heavy/real work (DICOM ingest, clinical preprocessing,
segmentation) monkeypatched away wherever a test is not specifically about
that step.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import math
import os
import threading
import zipfile
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from app.backend import clinical_jobs, inference, volumes
from app.backend.config import Settings
from scipy.special import logit as inverse_expit

from neurovision.anatomy.atlas import Atlas, AtlasLabels, AtlasStructure
from neurovision.anatomy.burden import CaseGeometry
from neurovision.anatomy.shape_descriptors import shape_profile
from neurovision.data.clinical_preprocess import PreprocessResult
from neurovision.data.dicom_ingest import (
    ROLES,
    IngestResult,
    RoleAssignment,
    SeriesOutcome,
    StudyIdentity,
)
from neurovision.inference.gatekeeper import Decision, GateDecision, run_gatekeeper
from neurovision.inference.input_qc import (
    Finding,
    InputQCReport,
    Severity,
    VolumeInfo,
    run_input_qc,
)

# --- fixtures ----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_job_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Points NVX_JOB_DIR at a fresh tmp_path and clears the module's job dict.

    Mirrors `tests/test_app_jobs.py`'s identical fixture, applied to
    `clinical_jobs._CLINICAL_JOBS` instead of `jobs._JOBS` -- the two stores
    are independent dicts (see the module docstring), but both resolve
    their on-disk root through the SAME `NVX_JOB_DIR` env var via
    `jobs.job_root`.
    """
    monkeypatch.setenv("NVX_JOB_DIR", str(tmp_path / "jobs"))
    # Never the real checkpoint: a report hashes whatever this names.
    monkeypatch.setenv("NVX_CLINICAL_CHECKPOINT", str(tmp_path / "no_checkpoint.pt"))
    clinical_jobs._CLINICAL_JOBS.clear()
    yield
    clinical_jobs._CLINICAL_JOBS.clear()


def _settings(tmp_path: Path) -> Settings:
    """A `Settings` pointed at `tmp_path`, bypassing env vars / caching.

    Only `jobs.job_root(settings)` resolution matters for this module (see
    its module docstring); the rest of these fields are never read by
    anything under test here.
    """
    return Settings(
        prep_dir=tmp_path / "prep",
        eval_dir=tmp_path / "eval",
        checkpoint=tmp_path / "no_such_checkpoint.pt",
        experiment="baseline_unet3d",
        cache_dir=tmp_path / "cache",
        max_cases=10,
        demo_overlap=0.25,
        report_dir=tmp_path / "reports",
    )


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    """Builds a small in-memory zip archive from filename -> content bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buf.getvalue()


def _valid_study_zip() -> bytes:
    """A tiny, arbitrarily nested "DICOM study" zip -- content is a placeholder.

    Nothing in these tests calls `ingest_study` for real on this archive's
    contents (it is either not reached, or monkeypatched away), so the
    "DICOM" files are just placeholder bytes; only the archive's own
    structure (nesting, member names) is exercised by `create_clinical_job`.
    """
    return _zip_bytes(
        {
            "STUDY/SERIES1/IM001.dcm": b"placeholder dicom bytes 1",
            "STUDY/SERIES1/IM002.dcm": b"placeholder dicom bytes 2",
            "STUDY/SERIES2/IM001.dcm": b"placeholder dicom bytes 3",
        }
    )


# --- create_clinical_job: valid zip -------------------------------------------


def test_create_clinical_job_with_valid_zip_extracts_and_queues(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    assert job.state == "queued"
    assert job.job_id
    assert job.case_id == job.job_id
    assert job.progress == 0.0
    assert job.error is None
    assert clinical_jobs.get_clinical_job(job.job_id) is job

    raw_dicom_dir = clinical_jobs.jobs.job_root(settings) / job.job_id / "raw_dicom"
    extracted = sorted(p.relative_to(raw_dicom_dir).as_posix() for p in raw_dicom_dir.rglob("*"))
    assert extracted == [
        "STUDY",
        "STUDY/SERIES1",
        "STUDY/SERIES1/IM001.dcm",
        "STUDY/SERIES1/IM002.dcm",
        "STUDY/SERIES2",
        "STUDY/SERIES2/IM001.dcm",
    ]
    assert (raw_dicom_dir / "STUDY/SERIES1/IM001.dcm").read_bytes() == b"placeholder dicom bytes 1"


# --- create_clinical_job: rejections ------------------------------------------


def test_create_clinical_job_rejects_empty_payload(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="The file is empty"):
        clinical_jobs.create_clinical_job(settings, b"")


def test_create_clinical_job_rejects_oversized_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    payload = _valid_study_zip()
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_ZIP_BYTES", len(payload) - 1)
    with pytest.raises(ValueError, match=r"limit is \d+ MB"):
        clinical_jobs.create_clinical_job(settings, payload)


def test_create_clinical_job_size_limit_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    payload = _valid_study_zip()

    # Exactly at the limit: allowed.
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_ZIP_BYTES", len(payload))
    job = clinical_jobs.create_clinical_job(settings, payload)
    assert job.state == "queued"

    # One byte over: rejected.
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_ZIP_BYTES", len(payload) - 1)
    with pytest.raises(ValueError, match=r"limit is \d+ MB"):
        clinical_jobs.create_clinical_job(settings, payload)


def test_create_clinical_job_rejects_non_zip_payload(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match="This is not a .zip file"):
        clinical_jobs.create_clinical_job(settings, b"this is definitely not a zip archive")


def test_create_clinical_job_rejects_path_escaping_member_and_extracts_nothing(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    malicious = _zip_bytes(
        {
            "safe_first.dcm": b"this looks fine",
            "../../escape.dcm": b"zip-slip payload",
        }
    )

    with pytest.raises(ValueError, match=r"points outside the archive \(\.\./\.\./escape\.dcm\)"):
        clinical_jobs.create_clinical_job(settings, malicious)

    # Nothing was extracted -- not even the "safe" member that sorted before
    # the escaping one -- and no job was queued.
    assert clinical_jobs.list_clinical_jobs() == []
    job_root = clinical_jobs.jobs.job_root(settings)
    leaked = list(job_root.rglob("safe_first.dcm")) + list(job_root.rglob("escape.dcm"))
    assert leaked == []


# --- _live_conformal_band_width -----------------------------------------------


def _logits_with_region_probs(probs: list[float]) -> np.ndarray:
    """A `(1, D)`-shaped logits array (one region channel) with the given probabilities.

    `_live_conformal_band_width` only ever reads `logits[region_channel]`, so
    a single-channel, 1-D "volume" is enough to hand-compute the expected
    voxel counts.
    """
    arr = np.asarray(probs, dtype=np.float64)
    return np.expand_dims(inverse_expit(arr), axis=0)  # (1, D)


def test_live_conformal_band_width_matches_hand_computed_ratio() -> None:
    # Probabilities: 5 voxels, at the reference threshold (0.5) three are
    # above (0.9, 0.6, 0.51) and two are at/below (0.5, 0.1) -> ref_voxels=3.
    # At the fitted threshold (0.8), only one voxel (0.9) survives ->
    # fitted_voxels=1. Expected ratio: 1 / 3.
    logits = _logits_with_region_probs([0.9, 0.6, 0.51, 0.5, 0.1])
    ratio = clinical_jobs._live_conformal_band_width(
        logits, region_channel=0, fitted_threshold=0.8, reference_threshold=0.5
    )
    assert ratio == pytest.approx(1.0 / 3.0)


def test_live_conformal_band_width_empty_reference_mask_is_nan() -> None:
    # Every probability is below the reference threshold -> ref_voxels=0.
    logits = _logits_with_region_probs([0.1, 0.2, 0.05])
    ratio = clinical_jobs._live_conformal_band_width(
        logits, region_channel=0, fitted_threshold=0.05, reference_threshold=0.5
    )
    assert ratio != ratio  # NaN != NaN


# --- clinical_conformal_band_mask ---------------------------------------------


def _region_logits(probs: list[float], region_channel: int, num_channels: int = 3) -> np.ndarray:
    """A `(num_channels, 1, 1, len(probs))` logits array with `probs` on one channel.

    The other channels are left at 0 (prob 0.5) -- `clinical_conformal_band_mask`
    only ever reads `logits[region_channel]`, so their value never matters.
    """
    region = inverse_expit(np.asarray(probs, dtype=np.float64))
    logits = np.zeros((num_channels, 1, 1, len(probs)), dtype=np.float64)
    logits[region_channel, 0, 0, :] = region
    return logits


def test_clinical_conformal_band_mask_permissive_side_is_s_minus_p() -> None:
    # F5 (2026-09-18): fitted_threshold=0.3 <= reference_threshold=0.5, so
    # this is the PERMISSIVE side -- S (prob >= 0.3) is a superset of P
    # (prob > 0.5), and the "band" (128) voxels are exactly S \ P.
    #   0.90 -> in P and in S           -> 255 (intersection)
    #   0.60 -> in P and in S           -> 255
    #   0.30 -> NOT in P, in S (>=0.3)  -> 128 (S \ P)
    #   0.10 -> not in P, not in S      -> 0
    #   0.05 -> not in P, not in S      -> 0
    logits = _region_logits([0.90, 0.60, 0.30, 0.10, 0.05], region_channel=1)

    band = clinical_jobs.clinical_conformal_band_mask(
        logits, region_channel=1, fitted_threshold=0.3, reference_threshold=0.5
    )

    assert band.dtype == np.uint8
    assert band.shape == (1, 1, 5)
    np.testing.assert_array_equal(band[0, 0, :], np.array([255, 255, 128, 0, 0], dtype=np.uint8))


def test_clinical_conformal_band_mask_restrictive_side_is_p_minus_s() -> None:
    # F5 (2026-09-18): fitted_threshold=0.7 > reference_threshold=0.5 -- the
    # RESTRICTIVE side, the one the deployed alpha=0.10 fit actually uses for
    # both WT and TC. Now S (prob >= 0.7) is a SUBSET of P (prob > 0.5), and
    # the "band" (128) voxels are exactly P \ S.
    #   0.90 -> in P and in S            -> 255 (intersection)
    #   0.60 -> in P, NOT in S (<0.7)    -> 128 (P \ S)
    #   0.55 -> in P, NOT in S           -> 128 (P \ S)
    #   0.30 -> not in P, not in S       -> 0
    #   0.05 -> not in P, not in S       -> 0
    logits = _region_logits([0.90, 0.60, 0.55, 0.30, 0.05], region_channel=2)  # WT channel

    band = clinical_jobs.clinical_conformal_band_mask(
        logits, region_channel=2, fitted_threshold=0.7, reference_threshold=0.5
    )

    assert band.dtype == np.uint8
    assert band.shape == (1, 1, 5)
    np.testing.assert_array_equal(band[0, 0, :], np.array([255, 128, 128, 0, 0], dtype=np.uint8))


def test_clinical_conformal_band_mask_equal_threshold_has_no_band_voxels() -> None:
    # fitted_threshold == reference_threshold == 0.5: S (prob >= 0.5) and P
    # (prob > 0.5) differ only at exactly prob=0.5, so probabilities here
    # deliberately avoid landing on 0.5 -- every voxel falls cleanly on one
    # side, and P and S agree everywhere, leaving no 128 voxels at all.
    logits = _region_logits([0.9, 0.6, 0.4, 0.1], region_channel=0)  # ET channel

    band = clinical_jobs.clinical_conformal_band_mask(
        logits, region_channel=0, fitted_threshold=0.5, reference_threshold=0.5
    )

    assert band.dtype == np.uint8
    np.testing.assert_array_equal(band[0, 0, :], np.array([255, 255, 0, 0], dtype=np.uint8))


def test_conformal_band_side_permissive() -> None:
    assert clinical_jobs.conformal_band_side(0.3, reference_threshold=0.5) == "permissive"
    # Equal is treated as permissive (fitted <= reference).
    assert clinical_jobs.conformal_band_side(0.5, reference_threshold=0.5) == "permissive"


def test_conformal_band_side_restrictive() -> None:
    assert clinical_jobs.conformal_band_side(0.725, reference_threshold=0.5) == "restrictive"


# --- load_clinical_uncertainty ------------------------------------------------


def test_load_clinical_uncertainty_matches_entropy_from_logits(tmp_path: Path) -> None:
    settings = clinical_jobs.clinical_segmentation_settings(tmp_path / "prep", tmp_path / "cache")
    case_id = "case_x"
    logits = np.random.default_rng(0).normal(size=(3, 4, 5, 6)).astype(np.float32)
    logits_path = inference.cached_logits_path(settings, case_id)
    logits_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(logits_path, logits)

    data = volumes.load_clinical_uncertainty(case_id, settings)

    expected = (volumes.entropy_from_logits(logits) * 255.0).astype(np.uint8)
    actual = np.frombuffer(data, dtype=np.uint8).reshape(expected.shape)
    np.testing.assert_array_equal(actual, expected)


def test_load_clinical_uncertainty_raises_file_not_found_when_uncached(tmp_path: Path) -> None:
    settings = clinical_jobs.clinical_segmentation_settings(tmp_path / "prep", tmp_path / "cache")
    with pytest.raises(FileNotFoundError):
        volumes.load_clinical_uncertainty("no_such_case", settings)


# --- _load_conformal_fitted_thresholds ----------------------------------------


def _write_fit_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def test_load_conformal_fitted_thresholds_finds_alpha_0_1_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_path = tmp_path / "fit.json"
    _write_fit_json(
        fit_path,
        {
            "WT__alpha_0.1": {"region": "WT", "alpha": 0.1, "threshold": 0.42},
            "TC__alpha_0.1": {"region": "TC", "alpha": 0.1, "threshold": 0.37},
        },
    )
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    result = clinical_jobs._load_conformal_fitted_thresholds(["WT", "TC"], alpha=0.1, strict=True)
    assert result == {"WT": 0.42, "TC": 0.37}


def test_load_conformal_fitted_thresholds_missing_key_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_path = tmp_path / "fit.json"
    _write_fit_json(fit_path, {"WT__alpha_0.1": {"threshold": 0.42}})
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    with pytest.raises(ValueError, match="TC__alpha_0.1"):
        clinical_jobs._load_conformal_fitted_thresholds(["WT", "TC"], alpha=0.1, strict=True)


def test_load_conformal_fitted_thresholds_null_threshold_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit_path = tmp_path / "fit.json"
    _write_fit_json(fit_path, {"WT__alpha_0.1": {"threshold": None}})
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    with pytest.raises(ValueError, match="threshold=null"):
        clinical_jobs._load_conformal_fitted_thresholds(["WT"], alpha=0.1, strict=True)


def test_load_conformal_fitted_thresholds_missing_file_returns_empty_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    missing_path = tmp_path / "does_not_exist" / "fit.json"
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: missing_path)

    with caplog.at_level(logging.WARNING, logger=clinical_jobs.logger.name):
        result = clinical_jobs._load_conformal_fitted_thresholds(["WT"], alpha=0.1, strict=True)

    assert result == {}
    assert any("no fit.json" in record.message for record in caplog.records)


def test_load_conformal_fitted_thresholds_non_strict_missing_key_omits_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """strict=False: a missing region key is omitted, never raised."""
    fit_path = tmp_path / "fit.json"
    _write_fit_json(fit_path, {"WT__alpha_0.1": {"threshold": 0.42}})
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    with caplog.at_level(logging.WARNING, logger=clinical_jobs.logger.name):
        result = clinical_jobs._load_conformal_fitted_thresholds(
            ["WT", "TC"], alpha=0.1, strict=False
        )

    assert result == {"WT": 0.42}
    assert any(
        "TC__alpha_0.1" in record.message and "TC" in record.message for record in caplog.records
    )


def test_load_conformal_fitted_thresholds_non_strict_null_threshold_omits_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """strict=False: a null (infeasible-fit) threshold is omitted, never raised."""
    fit_path = tmp_path / "fit.json"
    _write_fit_json(
        fit_path,
        {
            "WT__alpha_0.1": {"threshold": None},
            "TC__alpha_0.1": {"threshold": 0.37},
        },
    )
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    with caplog.at_level(logging.WARNING, logger=clinical_jobs.logger.name):
        result = clinical_jobs._load_conformal_fitted_thresholds(
            ["WT", "TC"], alpha=0.1, strict=False
        )

    assert result == {"TC": 0.37}
    assert any("threshold=null" in record.message for record in caplog.records)


# --- _ingest_result_to_dict ----------------------------------------------------


def test_ingest_result_to_dict_round_trips_to_json() -> None:
    result = IngestResult(
        paths={"t1": Path("/tmp/whatever/t1.nii.gz"), "t1ce": Path("/tmp/whatever/t1ce.nii.gz")},
        assignments={
            "1.2.3": RoleAssignment(
                role="t1",
                score=5.0,
                reasons=("description token(s) ['t1'] indicate T1-weighted",),
                outcome=SeriesOutcome.ASSIGNED,
            ),
            "1.2.4": RoleAssignment(
                role=None,
                score=0.0,
                reasons=("image_type contains ['LOCALIZER']",),
                outcome=SeriesOutcome.REJECTED,
            ),
        },
        missing_roles=("t2", "flair"),
        rejected=(("1.2.4", "image_type contains ['LOCALIZER']"),),
        warnings=("some warning",),
    )

    payload = clinical_jobs._ingest_result_to_dict(result)

    # Must not raise -- every value is JSON-serialisable.
    encoded = json.dumps(payload)
    assert encoded

    assert payload["paths"]["t1"] == "/tmp/whatever/t1.nii.gz"
    assert payload["assignments"]["1.2.3"]["role"] == "t1"
    assert payload["assignments"]["1.2.3"]["outcome"] == "assigned"
    assert payload["assignments"]["1.2.4"]["outcome"] == "rejected"
    assert payload["missing_roles"] == ["t2", "flair"]
    assert payload["rejected"] == [
        {"series_uid": "1.2.4", "reason": "image_type contains ['LOCALIZER']"}
    ]
    assert payload["warnings"] == ["some warning"]


# --- refusal-vs-failure state distinction -------------------------------------


def test_run_clinical_job_with_no_assignable_series_is_refused_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    def _fake_ingest_study(cfg, study_dir, out_dir):
        return IngestResult(
            paths={},
            assignments={},
            missing_roles=("t1", "t1ce", "t2", "flair"),
            # One series was read but thrown out, so this is "no role could be
            # assigned", not "no DICOM images at all" (tested separately).
            rejected=(("1.2.3", "image_type contains ['LOCALIZER']"),),
            warnings=("no DICOM series matched any role",),
        )

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake_ingest_study)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "refused"
    assert result.state != "failed"
    assert result.error
    assert "t1" in result.error
    assert result.ingest_result is not None
    assert result.ingest_result["paths"] == {}


# --- Grad-CAM wiring: failure isolation ---------------------------------------


def _fake_ingest_study_all_roles(cfg, study_dir, out_dir):
    """A fake E1 that reports every role assigned -- reaches past the E1 refusal."""
    return IngestResult(
        paths={role: Path(f"/fake/{role}.nii.gz") for role in ROLES},
        assignments={},
        missing_roles=(),
        rejected=(),
        warnings=(),
    )


def _fake_load_volume_infos(paths):
    """A fake E3 volume loader -- its return value only matters to `run_input_qc`,
    which is also faked below, so a placeholder pair is enough."""
    return None, None


def _fake_run_input_qc(cfg, volumes, brain_mask=None, stage="post_registration"):
    """A fake E3 that always passes -- reaches past both input-QC refusal points."""
    return InputQCReport(verdict=Severity.OK, findings=())


def _fake_preprocess_clinical_study(cfg, inputs, out_dir=None):
    """A fake E2 that reports every role written -- reaches past the missing-role refusal."""
    return PreprocessResult(
        plan=None,
        outputs={role: Path(f"/fake/prep_{role}.nii.gz") for role in ROLES},
        brain_mask=Path("/fake/no_such_brain_mask.nii.gz"),
        stages_run=(),
        warnings=(),
    )


def _wire_full_pipeline_to_gatekeeper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, image_shape: tuple[int, int, int] = (8, 8, 8)
) -> None:
    """Fakes every clinical-job stage up to (and including) the gatekeeper decision.

    Everything here is a placeholder: this test is about the Grad-CAM wiring that
    runs AFTER the gatekeeper, not about E1/E2/E3/the gatekeeper's own logic (each
    already covered by their own test modules). The gatekeeper is forced to
    PROCEED regardless of the (fake, meaningless) signals computed along the way,
    so `run_clinical_job` reaches the new Grad-CAM block deterministically.
    """
    checkpoint = tmp_path / "clinical_checkpoint.pt"
    checkpoint.write_bytes(b"placeholder -- inference.segment_case is monkeypatched below")
    monkeypatch.setenv("NVX_CLINICAL_CHECKPOINT", str(checkpoint))

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake_ingest_study_all_roles)
    monkeypatch.setattr(clinical_jobs, "load_volume_infos", _fake_load_volume_infos)
    monkeypatch.setattr(clinical_jobs, "run_input_qc", _fake_run_input_qc)
    monkeypatch.setattr(clinical_jobs, "preprocess_clinical_study", _fake_preprocess_clinical_study)

    def _fake_preprocess_case(case, out_dir, **kwargs):
        case_dir = out_dir / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        np.save(case_dir / "image.npy", np.zeros((4, *image_shape), dtype=np.float16))

    monkeypatch.setattr(clinical_jobs, "preprocess_case", _fake_preprocess_case)

    def _fake_segment_case(settings, case_id, *, save_logits=False, progress=None):
        pred_path = inference.cached_prediction_path(settings, case_id)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(pred_path, np.zeros(image_shape, dtype=np.uint8))
        if save_logits:
            logits_path = inference.cached_logits_path(settings, case_id)
            logits_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(logits_path, np.zeros((3, *image_shape), dtype=np.float16))
        return pred_path

    monkeypatch.setattr(inference, "segment_case", _fake_segment_case)
    monkeypatch.setattr(clinical_jobs, "_load_qc_model_and_cfg", lambda qc_checkpoint: (None, None))
    monkeypatch.setattr(
        clinical_jobs, "_conformal_fit_path", lambda: tmp_path / "does_not_exist" / "fit.json"
    )
    monkeypatch.setattr(
        clinical_jobs,
        "run_gatekeeper",
        lambda cfg, signals: GateDecision(decision=Decision.PROCEED, verdicts=()),
    )


def test_run_clinical_job_gradcam_failure_isolated_other_region_still_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Grad-CAM failure for one region must not fail the job or skip the other region."""
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)

    calls: list[str] = []

    def _fake_explain_case(job_settings, case_id, region, **kwargs):
        calls.append(region)
        if region == "WT":
            raise RuntimeError("sentinel Grad-CAM failure for WT")
        return Path("/fake/gradcam_tc.npy")

    monkeypatch.setattr(inference, "explain_case", _fake_explain_case)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"
    # Both regions were genuinely attempted -- the WT failure did not also skip
    # TC, proving the two calls sit in their own, independent try/except blocks.
    assert set(calls) == {"WT", "TC"}


def test_run_clinical_job_null_conformal_threshold_does_not_fail_job_when_display_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """conformal_band is display-only in the real default config (not in
    `enabled_signals`), so a null fitted threshold must be swallowed (strict=False),
    not raised -- the job still reaches `done`.
    """
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)

    fit_path = tmp_path / "fit.json"
    _write_fit_json(
        fit_path,
        {
            "WT__alpha_0.1": {"threshold": None},
            "TC__alpha_0.1": {"threshold": None},
        },
    )
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)
    monkeypatch.setattr(
        inference, "explain_case", lambda job_settings, case_id, region, **kwargs: None
    )

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"


# --- thick-slice caution reaches the gatekeeper (W6.3) ------------------------


def _qc_finding(check: str, severity: Severity, **detail: object) -> Finding:
    return Finding(check=check, severity=severity, message=f"{check} {severity}", detail=detail)


def _qc_report_of(*findings: Finding) -> InputQCReport:
    severities = {finding.severity for finding in findings}
    verdict = next(s for s in (Severity.REFUSE, Severity.WARN, Severity.OK) if s in severities)
    return InputQCReport(verdict=verdict, findings=findings)


def test_gate_report_carries_only_the_thick_slice_findings() -> None:
    pre = _qc_report_of(
        _qc_finding("geometry_consistency", Severity.WARN, thick_roles=["t1"]),
        _qc_finding("spacing_range", Severity.WARN, thick_roles=["t2"]),
        _qc_finding("anisotropy", Severity.WARN, thick_roles=["t2"]),
    )
    post = _qc_report_of(
        _qc_finding("geometry_consistency", Severity.OK),
        _qc_finding("spacing_range", Severity.OK),
        _qc_finding("anisotropy", Severity.OK),
    )

    merged = clinical_jobs._gate_input_qc_report(pre, post)

    assert merged.verdict is Severity.WARN
    assert merged.findings == (post.findings[0], pre.findings[1], pre.findings[2])
    assert post.verdict is Severity.OK  # the inputs are not modified


@pytest.mark.parametrize(
    "pre_finding",
    [
        _qc_finding("anisotropy", Severity.WARN),  # ordinary 2x-6x warning
        _qc_finding("anisotropy", Severity.WARN, thick_roles=[]),
        _qc_finding("spacing_range", Severity.OK),
        _qc_finding("spacing_range", Severity.REFUSE, thick_roles=["t2"]),
        _qc_finding("skull_present", Severity.WARN),
    ],
)
def test_gate_report_is_the_post_report_when_nothing_is_thick(pre_finding: Finding) -> None:
    post = _qc_report_of(_qc_finding(pre_finding.check, Severity.OK))
    assert clinical_jobs._gate_input_qc_report(_qc_report_of(pre_finding), post) is post


def test_gate_report_never_lowers_a_post_refusal() -> None:
    pre = _qc_report_of(_qc_finding("spacing_range", Severity.WARN, thick_roles=["t2"]))
    post = _qc_report_of(_qc_finding("spacing_range", Severity.REFUSE))

    merged = clinical_jobs._gate_input_qc_report(pre, post)

    assert merged.verdict is Severity.REFUSE
    assert merged.findings == post.findings


def _volume_infos_with_spacing(spacing: tuple[float, float, float]) -> dict[str, VolumeInfo]:
    """Four healthy-looking `VolumeInfo`s on the expected grid, without any voxel array."""
    shape = (240, 240, 155)
    n_voxels = math.prod(shape)
    return {
        role: VolumeInfo(
            role=role,
            shape=shape,
            affine=np.diag([*spacing, 1.0]),
            spacing_mm=spacing,
            n_nonzero=n_voxels // 10,
            n_nonzero_in_mask=None,
            n_voxels=n_voxels,
            n_nonfinite=0,
            p005=1.0,
            p995=100.0,
            robust_scale=10.0,
        )
        for role in ROLES
    }


def _run_healthy_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    change: Callable[[Any], None] = lambda cfg: None,
) -> tuple[clinical_jobs.ClinicalJob, Path]:
    """An adult, untreated glioma with a good predicted Dice; real input QC and real gate.

    Args:
        tmp_path: The test's folder.
        monkeypatch: The test's patcher.
        spacing: Voxel size of the study before registration.
        change: Changes the composed config in place before the job reads it.

    Returns:
        The finished job and its `job.json`.
    """
    settings = _settings(tmp_path)
    # Both questions are answered: an unanswered one is a CAUTION of its own,
    # which would hide whether another rule fired.
    job = clinical_jobs.create_clinical_job(
        settings, _valid_study_zip(), prior_treatment="none", diagnosis="glioma"
    )
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    monkeypatch.setattr(clinical_jobs, "run_input_qc", run_input_qc)
    monkeypatch.setattr(clinical_jobs, "run_gatekeeper", run_gatekeeper)
    monkeypatch.setattr(
        clinical_jobs,
        "ingest_study",
        lambda cfg, study_dir, out_dir: dataclasses.replace(
            _fake_ingest_study_all_roles(cfg, study_dir, out_dir), patient_age_years=55.0
        ),
    )

    def _fake_loader(paths):
        # Before registration: the study's own grid. After it: the 1 mm atlas grid.
        registered = paths["t1"].name.startswith("prep_")
        return _volume_infos_with_spacing((1.0, 1.0, 1.0) if registered else spacing), None

    monkeypatch.setattr(clinical_jobs, "load_volume_infos", _fake_loader)
    monkeypatch.setattr(
        clinical_jobs, "_load_qc_model_and_cfg", lambda qc_checkpoint: (object(), None)
    )
    monkeypatch.setattr(
        clinical_jobs, "_live_predicted_dice", lambda *args: {"WT": 0.95, "TC": 0.95}
    )
    # The calibrated thresholds file is gitignored, so supply thresholds inline.
    compose = clinical_jobs._compose_clinical_cfg

    def _compose_with_thresholds():
        cfg = compose()
        cfg.clinical.gatekeeper.thresholds = {
            "predicted_dice": {"WT": [0.7, 0.8], "TC": [0.5, 0.6]},
            "conformal_band": {"WT": [0.99, 0.9], "TC": [0.99, 0.9]},
            "ood_score": [2.0, 1.0],
            "calibration_n": 187,
            "caution_quantile": 0.1,
            "refuse_quantile": 0.02,
        }
        change(cfg)
        return cfg

    monkeypatch.setattr(clinical_jobs, "_compose_clinical_cfg", _compose_with_thresholds)
    monkeypatch.setattr(inference, "explain_case", lambda *args, **kwargs: None)
    monkeypatch.setattr(clinical_jobs, "_export_dicom_seg", lambda *args: None)
    monkeypatch.setattr(clinical_jobs, "_generate_report", lambda *args: None)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)
    assert result.state == "done", result.error
    assert result.gatekeeper_decision is not None
    return result, clinical_jobs.jobs.job_root(settings) / job.job_id / "job.json"


@pytest.mark.parametrize(
    ("spacing", "expected_decision", "expected_check"),
    [
        ((1.0, 1.0, 1.0), "proceed", None),
        ((1.0, 1.0, 3.0), "proceed", None),  # ordinary anisotropy warning: unchanged
        ((1.0, 1.0, 6.0), "proceed_with_caution", "spacing_range"),
        ((0.4, 0.4, 3.0), "proceed_with_caution", "anisotropy"),  # refused before W6.3
    ],
)
def test_run_clinical_job_thick_study_ends_with_caution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spacing: tuple[float, float, float],
    expected_decision: str,
    expected_check: str | None,
) -> None:
    """A thick study is cautioned, with the reason, and never refused for it."""
    result, job_json = _run_healthy_study(tmp_path, monkeypatch, spacing)

    assert result.gatekeeper_decision["decision"] == expected_decision
    verdicts = {v["signal"]: v for v in result.gatekeeper_decision["verdicts"]}
    # input_qc is the only signal that may differ between these cases.
    for signal in ("predicted_dice", "intended_use"):
        assert verdicts[signal]["decision"] == "proceed"
    reasons = verdicts["input_qc"]["detail"]["warning_reasons"]
    if expected_check is None:
        assert reasons == []
    else:
        assert any(r.startswith(f"{expected_check}:") and "thick" in r for r in reasons)
        assert "thick" in verdicts["input_qc"]["message"]
    # The measured post-registration report is stored unaltered, and the reason is on disk.
    assert result.input_qc_post["verdict"] == "ok"
    stored = json.loads(job_json.read_text())["gatekeeper_decision"]
    assert stored == result.gatekeeper_decision


@pytest.mark.parametrize(
    ("strength", "decision", "words"),
    [
        (0.17, "proceed", "even enough"),
        (0.43, "proceed_with_caution", "strength 0.43, limit 0.28"),
        (None, "proceed_with_caution", "could not be measured"),  # the estimate failed
    ],
)
def test_uneven_brightness_cautions_and_never_refuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    strength: float | None,
    decision: str,
    words: str,
) -> None:
    def _estimate(image: np.ndarray) -> SimpleNamespace:
        assert image.ndim == 4  # all four sequences, not one
        if strength is None:
            raise RuntimeError("N4 failed")
        return SimpleNamespace(scan_strength=strength)

    def _switch_on(cfg: Any) -> None:
        gate = cfg.clinical.gatekeeper
        gate.enabled_signals = [*gate.enabled_signals, "uneven_brightness"]
        gate.uneven_brightness.caution_above = 0.28

    monkeypatch.setattr(clinical_jobs, "estimate_shading", _estimate)
    result, _ = _run_healthy_study(tmp_path, monkeypatch, change=_switch_on)

    assert result.gatekeeper_decision["decision"] == decision
    verdicts = {v["signal"]: v for v in result.gatekeeper_decision["verdicts"]}
    assert verdicts["uneven_brightness"]["decision"] == decision
    assert words in verdicts["uneven_brightness"]["message"]


# --- DICOM-SEG export (E6) wiring: _export_dicom_seg unit-level -------------


def _write_nifti(path: Path, shape: tuple[int, int, int], affine: np.ndarray | None = None) -> None:
    """Writes a small all-zero float32 NIfTI -- content never matters to these tests,
    only shape/affine, since every mask-carrying value is asserted separately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        nib.Nifti1Image(
            np.zeros(shape, dtype=np.float32), affine if affine is not None else np.eye(4)
        ),
        str(path),
    )


def _build_export_dicom_seg_fixture(
    tmp_path: Path, shape: tuple[int, int, int] = (4, 5, 6)
) -> dict[str, object]:
    """Builds everything `_export_dicom_seg` needs directly, with NO cropping
    (bbox == full shape) so `uncrop_to_original` is a pure identity and the
    chain can be checked precisely without a real crop/uncrop story.
    """
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job_dir = clinical_jobs.jobs.job_root(settings) / job.job_id

    job_prep_dir = job_dir / "prep"
    job_cache_dir = job_dir / "cache"
    clinical_settings = clinical_jobs.clinical_segmentation_settings(job_prep_dir, job_cache_dir)

    case_dir = job_prep_dir / job.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "cropped_shape": list(shape),
        "original_shape": list(shape),
        "bbox": [[0, shape[0]], [0, shape[1]], [0, shape[2]]],
        "spacing": [1.0, 1.0, 1.0],
    }
    (case_dir / "meta.json").write_text(json.dumps(meta))

    cropped_class_map = np.zeros(shape, dtype=np.uint8)
    cropped_class_map[1, 1, 1] = 3  # one ET voxel
    pred_path = inference.cached_prediction_path(clinical_settings, job.case_id)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pred_path, cropped_class_map)

    atlas_t1ce_path = tmp_path / "atlas_t1ce.nii.gz"
    _write_nifti(atlas_t1ce_path, shape)

    transformations_dir = tmp_path / "transformations"
    (transformations_dir / "t1ce").mkdir(parents=True, exist_ok=True)

    plan = SimpleNamespace(center_role="t1ce")
    preprocess_result = PreprocessResult(
        plan=plan,
        outputs={"t1ce": atlas_t1ce_path},
        brain_mask=tmp_path / "no_such_brain_mask.nii.gz",
        stages_run=(),
        warnings=(),
        transformations_dir=transformations_dir,
    )

    t1ce_native_path = tmp_path / "native_t1ce.nii.gz"
    _write_nifti(t1ce_native_path, shape)

    series_uid = "1.2.3.series.t1ce"
    ingest_result = IngestResult(
        paths={"t1ce": t1ce_native_path},
        assignments={
            series_uid: RoleAssignment(
                role="t1ce", score=5.0, reasons=(), outcome=SeriesOutcome.ASSIGNED
            )
        },
        missing_roles=(),
        rejected=(),
        warnings=(),
    )

    return {
        "job": job,
        "job_dir": job_dir,
        "clinical_settings": clinical_settings,
        "preprocess_result": preprocess_result,
        "ingest_result": ingest_result,
        "cropped_class_map": cropped_class_map,
        "series_uid": series_uid,
        "shape": shape,
    }


def test_class_map_to_regions_matches_hand_computed_values() -> None:
    class_map = np.array([[[0, 1, 2, 3]]], dtype=np.uint8)  # shape (1, 1, 4)
    regions = clinical_jobs._class_map_to_regions(class_map)
    assert regions.shape == (3, 1, 1, 4)
    et, tc, wt = regions[0, 0, 0], regions[1, 0, 0], regions[2, 0, 0]
    np.testing.assert_array_equal(et, [0, 0, 0, 1])
    np.testing.assert_array_equal(tc, [0, 1, 0, 1])
    np.testing.assert_array_equal(wt, [0, 1, 1, 1])


def test_series_uid_for_role_finds_assigned_uid_and_returns_none_when_absent() -> None:
    ingest_result = IngestResult(
        paths={},
        assignments={
            "uid-1": RoleAssignment(
                role="t1", score=1.0, reasons=(), outcome=SeriesOutcome.ASSIGNED
            ),
            "uid-2": RoleAssignment(
                role="t1ce", score=1.0, reasons=(), outcome=SeriesOutcome.ASSIGNED
            ),
        },
        missing_roles=(),
        rejected=(),
        warnings=(),
    )
    assert clinical_jobs._series_uid_for_role(ingest_result, "t1ce") == "uid-2"
    assert clinical_jobs._series_uid_for_role(ingest_result, "flair") is None


def _patch_frame_helpers(
    monkeypatch: pytest.MonkeyPatch, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> None:
    """Fakes the sort/sample/read-geometry helpers `_export_dicom_seg` now calls
    around `write_dicom_seg` (`neurovision.reporting.dicom_frames.
    sort_datasets_along_normal`/`mask_to_dicom_frames`,
    `neurovision.reporting.dicom_seg.read_source_geometry`), as no-ops:
    `sort_datasets_along_normal` returns its input unchanged, and
    `mask_to_dicom_frames` returns its `mask` argument unchanged. These tests
    are about `_export_dicom_seg`'s OWN wiring/ordering, not about real DICOM
    geometry, and use bare placeholder `source_datasets` (e.g. plain strings)
    that carry none of the attributes the real geometry helpers need --
    `tests/test_dicom_frames.py` is where those helpers' own geometry math is
    actually proven.
    """
    monkeypatch.setattr(
        "neurovision.reporting.dicom_frames.sort_datasets_along_normal",
        lambda source_datasets: list(source_datasets),
    )
    monkeypatch.setattr(
        "neurovision.reporting.dicom_frames.mask_to_dicom_frames",
        lambda mask, mask_affine, source_datasets, **kwargs: mask,
    )
    monkeypatch.setattr(
        "neurovision.reporting.dicom_seg.read_source_geometry",
        lambda source_datasets: ((len(source_datasets), 1, 1), spacing),
    )


def test_export_dicom_seg_chain_order_and_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    job = fixture["job"]
    job_dir = fixture["job_dir"]
    shape = fixture["shape"]

    # Step 1: uncrop_to_original on a full-extent bbox is a no-op, so the
    # ATLAS-SPACE class map handed to resample_mask_to_source must be
    # bit-identical to the cached (cropped) prediction.
    expected_atlas_mask = fixture["cropped_class_map"]

    # A native-space class map with DIFFERENT values than the atlas one, so
    # the test can tell whether write_dicom_seg's regions came from the
    # RESAMPLED map (correct) or the pre-resample atlas map (a step-ordering
    # bug: resampling a class map, then converting to regions, not the
    # reverse).
    native_class_map = np.zeros(shape, dtype=np.uint8)
    native_class_map[2, 2, 2] = 1  # necrotic core -- a different class/voxel than the atlas map

    resample_calls: list[dict] = []

    def _fake_resample_mask_to_source(
        mask, atlas_affine, transformations_dir, target_role, target_native_path, out_dir
    ):
        resample_calls.append(
            {
                "mask": np.array(mask),
                "atlas_affine": np.array(atlas_affine),
                "transformations_dir": Path(transformations_dir),
                "target_role": target_role,
                "target_native_path": Path(target_native_path),
                "out_dir": Path(out_dir),
            }
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(native_class_map, np.eye(4)), str(out_path))
        return out_path

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _fake_resample_mask_to_source
    )

    write_calls: list[dict] = []

    def _fake_write_dicom_seg(
        cfg, regions, source_datasets, out_path, mask_spacing_mm=None, **facts
    ):
        write_calls.append(
            {
                "cfg": cfg,
                "regions": np.array(regions),
                "source_datasets": source_datasets,
                "out_path": Path(out_path),
                "mask_spacing_mm": mask_spacing_mm,
            }
        )
        return Path(out_path)

    monkeypatch.setattr("neurovision.reporting.dicom_seg.write_dicom_seg", _fake_write_dicom_seg)

    collect_calls: list[dict] = []

    def _fake_collect_source_datasets(raw_dicom_dir, series_uid):
        collect_calls.append({"raw_dicom_dir": Path(raw_dicom_dir), "series_uid": series_uid})
        return ["dataset_a", "dataset_b"]

    monkeypatch.setattr(clinical_jobs, "_collect_source_datasets", _fake_collect_source_datasets)
    _patch_frame_helpers(monkeypatch, spacing=(2.0, 3.0, 4.0))

    sentinel_cfg = object()
    result = clinical_jobs._export_dicom_seg(
        job,
        fixture["preprocess_result"],
        fixture["ingest_result"],
        fixture["clinical_settings"],
        job_dir,
        sentinel_cfg,
    )

    assert result.path == job_dir / "dicom_seg" / f"{job.case_id}.dcm"
    assert result.reason is None
    # One necrotic-core voxel on a 1 mm grid: in WT and TC, not in ET.
    assert result.native_volumes_mm3 == {"WT": 1.0, "TC": 1.0, "ET": 0.0}

    # resample_mask_to_source got the FULL uncropped atlas-space CLASS MAP,
    # not region channels, before any region split.
    assert len(resample_calls) == 1
    call = resample_calls[0]
    np.testing.assert_array_equal(call["mask"], expected_atlas_mask)
    assert call["target_role"] == "t1ce"
    assert call["transformations_dir"] == fixture["preprocess_result"].transformations_dir
    assert call["target_native_path"] == fixture["ingest_result"].paths["t1ce"]
    assert call["out_dir"] == job_dir / "dicom_seg_work"

    # write_dicom_seg received regions derived from the RESAMPLED
    # (native-space) class map -- proving the region split happens AFTER
    # resampling, not before.
    assert len(write_calls) == 1
    write_call = write_calls[0]
    assert write_call["cfg"] is sentinel_cfg
    expected_regions = clinical_jobs._class_map_to_regions(native_class_map)
    np.testing.assert_array_equal(write_call["regions"], expected_regions)
    assert write_call["source_datasets"] == ["dataset_a", "dataset_b"]
    assert write_call["out_path"] == job_dir / "dicom_seg" / f"{job.case_id}.dcm"
    # ...and the source series' own spacing (read_source_geometry), not the
    # historical fixed atlas-space spacing.
    assert write_call["mask_spacing_mm"] == (2.0, 3.0, 4.0)

    # _collect_source_datasets was asked for the series_uid E1 assigned to
    # the center role, under this job's own raw_dicom directory.
    assert len(collect_calls) == 1
    assert collect_calls[0]["raw_dicom_dir"] == job_dir / "raw_dicom"
    assert collect_calls[0]["series_uid"] == fixture["series_uid"]


def test_export_dicom_seg_write_dicom_seg_refusal_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    shape = fixture["shape"]

    def _fake_resample_mask_to_source(
        mask, atlas_affine, transformations_dir, target_role, target_native_path, out_dir
    ):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4)), str(out_path))
        return out_path

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _fake_resample_mask_to_source
    )
    monkeypatch.setattr(
        clinical_jobs, "_collect_source_datasets", lambda raw_dicom_dir, series_uid: ["dataset_a"]
    )
    _patch_frame_helpers(monkeypatch)

    def _refusing_write_dicom_seg(
        cfg, regions, source_datasets, out_path, mask_spacing_mm=None, **facts
    ):
        raise ValueError("write_dicom_seg: refusing to write -- geometry mismatch")

    monkeypatch.setattr(
        "neurovision.reporting.dicom_seg.write_dicom_seg", _refusing_write_dicom_seg
    )

    result = clinical_jobs._export_dicom_seg(
        fixture["job"],
        fixture["preprocess_result"],
        fixture["ingest_result"],
        fixture["clinical_settings"],
        fixture["job_dir"],
        cfg=None,
    )

    assert result.path is None
    # The resampled mask is all zeros here, so the reason names that.
    assert result.reason == "No tumour was outlined, so there is nothing to export."
    assert not (fixture["job_dir"] / "dicom_seg" / f"{fixture['job'].case_id}.dcm").exists()


def test_export_dicom_seg_unexpected_exception_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)

    def _raising_resample(*args, **kwargs):
        raise RuntimeError("sentinel: resample blew up")

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _raising_resample
    )

    with pytest.raises(RuntimeError, match="sentinel"):
        clinical_jobs._export_dicom_seg(
            fixture["job"],
            fixture["preprocess_result"],
            fixture["ingest_result"],
            fixture["clinical_settings"],
            fixture["job_dir"],
            cfg=None,
        )


def test_export_dicom_seg_no_series_assigned_to_center_role_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    shape = fixture["shape"]

    # The series_uid check (step 3) runs AFTER uncrop/resample (steps 1-2),
    # so resample_mask_to_source is still reached and must be faked here --
    # this test is about the series_uid lookup, not about re-proving
    # resample_mask_to_source itself.
    def _fake_resample_mask_to_source(
        mask, atlas_affine, transformations_dir, target_role, target_native_path, out_dir
    ):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4)), str(out_path))
        return out_path

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _fake_resample_mask_to_source
    )

    empty_ingest_result = IngestResult(
        paths=fixture["ingest_result"].paths,
        assignments={},
        missing_roles=(),
        rejected=(),
        warnings=(),
    )

    result = clinical_jobs._export_dicom_seg(
        fixture["job"],
        fixture["preprocess_result"],
        empty_ingest_result,
        fixture["clinical_settings"],
        fixture["job_dir"],
        cfg=None,
    )

    assert result.path is None
    assert result.reason == "No series could be identified to attach the segmentation to."
    assert result.native_volumes_mm3 == {"WT": 0.0, "TC": 0.0, "ET": 0.0}


@pytest.mark.parametrize(
    ("datasets", "reason"),
    [
        ([], "The original DICOM files of that series were not found."),
        (
            [SimpleNamespace(NumberOfFrames=120)],
            "The scanner saved this series as one multi-frame file, which the segmentation "
            "export does not support yet.",
        ),
    ],
)
def test_export_dicom_seg_names_why_the_source_files_do_not_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, datasets: list, reason: str
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    shape = fixture["shape"]

    def _fake_resample_mask_to_source(
        mask, atlas_affine, transformations_dir, target_role, target_native_path, out_dir
    ):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4)), str(out_path))
        return out_path

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _fake_resample_mask_to_source
    )
    monkeypatch.setattr(
        clinical_jobs, "_collect_source_datasets", lambda raw_dicom_dir, series_uid: datasets
    )

    result = clinical_jobs._export_dicom_seg(
        fixture["job"],
        fixture["preprocess_result"],
        fixture["ingest_result"],
        fixture["clinical_settings"],
        fixture["job_dir"],
        cfg=None,
    )

    assert result.path is None
    assert result.reason == reason


# --- DICOM-SEG export (E6) wiring: run_clinical_job integration --------------


def _wire_dicom_seg_chain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, image_shape: tuple[int, int, int] = (8, 8, 8)
) -> str:
    """Extends `_wire_full_pipeline_to_gatekeeper` so `_export_dicom_seg`'s chain
    reaches all the way to `write_dicom_seg`: a real `meta.json`, a real
    atlas-space + native-space NIfTI for the center role, an E1 assignment
    naming a series_uid for it, and fakes for the two dependencies a caller of
    `write_dicom_seg` needs but does not itself own
    (`resample_mask_to_source`, `_collect_source_datasets`). Returns the
    series_uid used.
    """
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path, image_shape=image_shape)

    def _fake_preprocess_case_with_meta(case, out_dir, **kwargs):
        case_dir = out_dir / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        np.save(case_dir / "image.npy", np.zeros((4, *image_shape), dtype=np.float16))
        meta = {
            "cropped_shape": list(image_shape),
            "original_shape": list(image_shape),
            "bbox": [[0, image_shape[0]], [0, image_shape[1]], [0, image_shape[2]]],
            "spacing": [1.0, 1.0, 1.0],
        }
        (case_dir / "meta.json").write_text(json.dumps(meta))

    monkeypatch.setattr(clinical_jobs, "preprocess_case", _fake_preprocess_case_with_meta)

    series_uid = "1.2.840.dicom.series.t1ce"
    t1ce_native_path = tmp_path / "t1ce_native.nii.gz"
    _write_nifti(t1ce_native_path, image_shape)

    def _fake_ingest_study_with_assignment(cfg, study_dir, out_dir):
        return IngestResult(
            paths={
                role: (t1ce_native_path if role == "t1ce" else Path(f"/fake/{role}.nii.gz"))
                for role in ROLES
            },
            assignments={
                series_uid: RoleAssignment(
                    role="t1ce", score=5.0, reasons=(), outcome=SeriesOutcome.ASSIGNED
                )
            },
            missing_roles=(),
            rejected=(),
            warnings=(),
        )

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake_ingest_study_with_assignment)

    atlas_t1ce_path = tmp_path / "t1ce_atlas.nii.gz"
    _write_nifti(atlas_t1ce_path, image_shape)
    transformations_dir = tmp_path / "transformations"
    (transformations_dir / "t1ce").mkdir(parents=True, exist_ok=True)
    plan = SimpleNamespace(center_role="t1ce")

    def _fake_preprocess_clinical_study_full(cfg, inputs, out_dir=None):
        outputs = {
            role: (atlas_t1ce_path if role == "t1ce" else Path(f"/fake/prep_{role}.nii.gz"))
            for role in ROLES
        }
        return PreprocessResult(
            plan=plan,
            outputs=outputs,
            brain_mask=Path("/fake/no_such_brain_mask.nii.gz"),
            stages_run=(),
            warnings=(),
            transformations_dir=transformations_dir,
        )

    monkeypatch.setattr(
        clinical_jobs, "preprocess_clinical_study", _fake_preprocess_clinical_study_full
    )

    def _fake_resample_mask_to_source(
        mask, atlas_affine, transformations_dir, target_role, target_native_path, out_dir
    ):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros(image_shape, dtype=np.uint8), np.eye(4)), str(out_path))
        return out_path

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _fake_resample_mask_to_source
    )
    monkeypatch.setattr(
        clinical_jobs, "_collect_source_datasets", lambda raw_dicom_dir, series_uid: ["dataset_a"]
    )
    _patch_frame_helpers(monkeypatch)

    return series_uid


def test_run_clinical_job_dicom_seg_refusal_still_reaches_done_with_no_cached_dcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)

    def _refusing_write_dicom_seg(
        cfg, regions, source_datasets, out_path, mask_spacing_mm=None, **facts
    ):
        raise ValueError("refused: geometry mismatch")

    monkeypatch.setattr(
        "neurovision.reporting.dicom_seg.write_dicom_seg", _refusing_write_dicom_seg
    )

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"
    dicom_seg_path = (
        clinical_jobs.jobs.job_root(settings) / job.job_id / "dicom_seg" / f"{job.case_id}.dcm"
    )
    assert not dicom_seg_path.exists()


def test_run_clinical_job_dicom_seg_unexpected_exception_isolated_still_reaches_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)

    def _raising_resample(*args, **kwargs):
        raise RuntimeError("sentinel: unexpected resample failure")

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _raising_resample
    )

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"
    dicom_seg_path = (
        clinical_jobs.jobs.job_root(settings) / job.job_id / "dicom_seg" / f"{job.case_id}.dcm"
    )
    assert not dicom_seg_path.exists()


def test_run_clinical_job_dicom_seg_success_caches_dcm_at_expected_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)

    def _fake_write_dicom_seg(
        cfg, regions, source_datasets, out_path, mask_spacing_mm=None, **facts
    ):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"fake dicom bytes")
        return Path(out_path)

    monkeypatch.setattr("neurovision.reporting.dicom_seg.write_dicom_seg", _fake_write_dicom_seg)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    dicom_seg_path = (
        clinical_jobs.jobs.job_root(settings) / job.job_id / "dicom_seg" / f"{job.case_id}.dcm"
    )
    assert dicom_seg_path.is_file()
    assert dicom_seg_path.read_bytes() == b"fake dicom bytes"


# --- _validate_dicom_seg_cfg: static config bugs vs. per-case refusals ------


def _fake_dicom_seg_cfg(
    segmentation_type: str = "BINARY", series_description: str = "ok"
) -> SimpleNamespace:
    """A minimal cfg-like object exposing only what `_validate_dicom_seg_cfg` reads."""
    return SimpleNamespace(
        clinical=SimpleNamespace(
            dicom_seg=SimpleNamespace(
                segmentation_type=segmentation_type,
                series_description=series_description,
                series_description_after_caution="short",
            )
        )
    )


def test_validate_dicom_seg_cfg_accepts_binary_and_short_description() -> None:
    clinical_jobs._validate_dicom_seg_cfg(_fake_dicom_seg_cfg())  # must not raise


def test_validate_dicom_seg_cfg_accepts_exactly_64_character_description() -> None:
    cfg = _fake_dicom_seg_cfg(series_description="x" * 64)
    clinical_jobs._validate_dicom_seg_cfg(cfg)  # boundary: exactly 64 is allowed


def test_validate_dicom_seg_cfg_rejects_non_binary_segmentation_type() -> None:
    cfg = _fake_dicom_seg_cfg(segmentation_type="FRACTIONAL")
    with pytest.raises(ValueError, match="BINARY"):
        clinical_jobs._validate_dicom_seg_cfg(cfg)


def test_validate_dicom_seg_cfg_rejects_over_length_series_description() -> None:
    cfg = _fake_dicom_seg_cfg(series_description="x" * 65)
    with pytest.raises(ValueError, match="64"):
        clinical_jobs._validate_dicom_seg_cfg(cfg)


# --- run_clinical_job: a dicom_seg config bug surfaces distinguishably -------


def _wire_dicom_seg_chain_with_cfg_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **dicom_seg_overrides: object
) -> None:
    """Extends `_wire_dicom_seg_chain` with a STATIC `dicom_seg` config override.

    Composes the real config exactly the way `_compose_clinical_cfg` does,
    mutates `cfg.clinical.dicom_seg` with `dicom_seg_overrides`, then
    monkeypatches `_compose_clinical_cfg` to return that mutated copy --
    so `run_clinical_job` runs against a config that is broken in precisely
    the way `_validate_dicom_seg_cfg` exists to catch, everything else about
    the pipeline unchanged.
    """
    _wire_dicom_seg_chain(monkeypatch, tmp_path)
    real_cfg = clinical_jobs._compose_clinical_cfg()
    for key, value in dicom_seg_overrides.items():
        setattr(real_cfg.clinical.dicom_seg, key, value)
    monkeypatch.setattr(clinical_jobs, "_compose_clinical_cfg", lambda: real_cfg)


def test_run_clinical_job_bad_segmentation_type_logged_at_error_not_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain_with_cfg_override(monkeypatch, tmp_path, segmentation_type="FRACTIONAL")

    with caplog.at_level(logging.WARNING, logger=clinical_jobs.logger.name):
        result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"
    dicom_seg_path = (
        clinical_jobs.jobs.job_root(settings) / job.job_id / "dicom_seg" / f"{job.case_id}.dcm"
    )
    assert not dicom_seg_path.exists()

    # Distinguishable path #1: an ERROR record, with a traceback, from the
    # generic "unexpected chain failure" handler -- not a WARNING.
    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("DICOM-SEG export failed unexpectedly" in r.message for r in error_records)
    assert all(r.exc_info is not None for r in error_records)

    # Distinguishable path #2: the routine per-case geometry-refusal WARNING
    # `_export_dicom_seg` logs for write_dicom_seg's own refusal was NEVER
    # logged for this job -- a config bug never reaches that code at all.
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert not any("write_dicom_seg refused" in r.message for r in warning_records)


def test_run_clinical_job_over_length_series_description_logged_at_error_not_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain_with_cfg_override(monkeypatch, tmp_path, series_description="x" * 65)

    with caplog.at_level(logging.WARNING, logger=clinical_jobs.logger.name):
        result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"
    dicom_seg_path = (
        clinical_jobs.jobs.job_root(settings) / job.job_id / "dicom_seg" / f"{job.case_id}.dcm"
    )
    assert not dicom_seg_path.exists()

    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("DICOM-SEG export failed unexpectedly" in r.message for r in error_records)
    assert all(r.exc_info is not None for r in error_records)

    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert not any("write_dicom_seg refused" in r.message for r in warning_records)


# --- Structured report (Phase 4) wiring: _generate_report -------------------


# The three volumes every report reads from the burden table.
_NO_VOLUMES = {"vol_WT_mm3": 0.0, "vol_TC_mm3": 0.0, "vol_ET_mm3": 0.0}


class _FakeAtlas:
    """A minimal `Atlas`-shaped stand-in: only the attributes `_generate_report`
    and the REAL (unmocked) `atlas_for_case`/`region_mask` actually touch."""

    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.name = "FakeAtlas"
        self.version = "9.9"
        self.source = "unit-test atlas"
        self.parcellation = np.zeros(shape, dtype=np.int16)
        self.tissue = None


class _FakeKnowledge:
    """A minimal `KnowledgeBase`-shaped stand-in."""

    def __init__(self) -> None:
        self.eloquence = {"Structure_A": "eloquent", "Structure_B": "unclassified"}
        self.lobe = {"Structure_A": "Frontal"}
        self.evidence = "fake evidence sentence"
        self.citation = "fake citation"
        self.classification_name = "Fake Classification"
        self.coverage_gaps = ("gap1",)
        self.near_eloquent_mm = 10.0

    def coverage_line(self, n_structures: int) -> str:
        return f"fake coverage line for {n_structures} structures"


def _build_generate_report_fixture(
    tmp_path: Path, shape: tuple[int, int, int] = (4, 5, 6)
) -> dict[str, object]:
    """Builds everything `_generate_report` needs directly: a job, its own
    segmentation `Settings`, a real `meta.json`, and a real cached prediction --
    the same minimal shape `_build_export_dicom_seg_fixture` builds for
    `_export_dicom_seg`, with NO cropping (bbox == full shape).
    """
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job.gatekeeper_decision = {"decision": "proceed", "verdicts": []}
    job_dir = clinical_jobs.jobs.job_root(settings) / job.job_id

    job_prep_dir = job_dir / "prep"
    job_cache_dir = job_dir / "cache"
    clinical_settings = clinical_jobs.clinical_segmentation_settings(job_prep_dir, job_cache_dir)

    case_dir = job_prep_dir / job.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "cropped_shape": list(shape),
        "original_shape": list(shape),
        "bbox": [[0, shape[0]], [0, shape[1]], [0, shape[2]]],
        "spacing": [1.0, 1.0, 1.0],
        "affine": np.eye(4).tolist(),
    }
    (case_dir / "meta.json").write_text(json.dumps(meta))

    classes = np.zeros(shape, dtype=np.uint8)
    classes[1, 1, 1] = 3  # one ET voxel -> also WT (class 3 is in {1,2,3})
    pred_path = inference.cached_prediction_path(clinical_settings, job.case_id)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pred_path, classes)

    return {
        "job": job,
        "job_dir": job_dir,
        "clinical_settings": clinical_settings,
        "classes": classes,
        "meta": meta,
        "shape": shape,
    }


def _patch_anatomy_loaders(
    monkeypatch: pytest.MonkeyPatch,
    *,
    atlas: object,
    knowledge: object,
    classification_version: int = 3,
    groups: object = "fake-groups",
    involvement_notes: tuple[str, ...] = ("caveat one", "caveat two"),
) -> None:
    """Monkeypatches every atlas/knowledge-base LOADING call `_generate_report` makes.

    None of these touch real atlas/knowledge files on disk -- keeping the
    test hermetic and fast regardless of whether `data/atlas/sri24` (fetched
    separately, gitignored) happens to be present on the machine running it.
    """
    monkeypatch.setattr("neurovision.anatomy.atlas.load_atlas", lambda cfg: atlas)
    monkeypatch.setattr(
        "neurovision.anatomy.localize.load_knowledge",
        lambda eloquence_path, lobe_path, atlas_: knowledge,
    )
    monkeypatch.setattr(
        "neurovision.anatomy.localize.load_classification",
        lambda eloquence_path: SimpleNamespace(version=classification_version),
    )
    monkeypatch.setattr(
        "neurovision.anatomy.involvement.load_involvement_groups",
        lambda path, atlas_: groups,
    )
    monkeypatch.setattr(
        "neurovision.anatomy.involvement.load_involvement_notes",
        lambda path: involvement_notes,
    )


def test_generate_report_calls_underlying_functions_with_expected_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves `_generate_report` wires `localize_case`/`summarize_case`/`burden_profile`/
    `involvement_profile`/`build_report` together correctly -- not that those functions
    are themselves correct (covered by their own modules' tests)."""
    fixture = _build_generate_report_fixture(tmp_path)
    job = fixture["job"]
    classes = fixture["classes"]
    meta = fixture["meta"]

    cfg = clinical_jobs._compose_clinical_cfg()
    fake_atlas = _FakeAtlas(fixture["shape"])
    fake_knowledge = _FakeKnowledge()
    _patch_anatomy_loaders(monkeypatch, atlas=fake_atlas, knowledge=fake_knowledge)

    localize_calls: list[dict] = []
    # frac_of_structure/frac_of_tumour both above the configured min_frac, so
    # _generate_report's own min_frac filter (Bug 2 fix) is a content-
    # preserving no-op here -- that filter gets its own dedicated test below.
    fake_table = pd.DataFrame(
        {
            "region": ["WT"],
            "structure": ["Structure_A"],
            "frac_of_structure": [1.0],
            "frac_of_tumour": [1.0],
        }
    )

    def _fake_localize_case(classes_, atlas_, meta_, *, cropped, regions, knowledge):
        localize_calls.append(
            {
                "classes": classes_,
                "atlas": atlas_,
                "meta": meta_,
                "cropped": cropped,
                "regions": regions,
                "knowledge": knowledge,
            }
        )
        return fake_table

    monkeypatch.setattr("neurovision.anatomy.localize.localize_case", _fake_localize_case)

    summarize_calls: list[dict] = []
    fake_summary = {"n_structures_involved": 1, "distance_to_eloquent_mm": float("nan")}

    def _fake_summarize_case(table, knowledge):
        summarize_calls.append({"table": table, "knowledge": knowledge})
        return fake_summary

    monkeypatch.setattr("neurovision.anatomy.localize.summarize_case", _fake_summarize_case)

    # Bug 1 fix wiring: _generate_report must call eloquent_union_mask /
    # distance_to_eloquent itself and overwrite summarize_case's own
    # (geometry-blind) distance -- not trust summarize_case's NaN/0.0 alone.
    eloquent_union_mask_calls: list[dict] = []
    fake_eloquent_mask = np.zeros(fixture["shape"], dtype=bool)

    def _fake_eloquent_union_mask(atlas_, knowledge_):
        eloquent_union_mask_calls.append({"atlas": atlas_, "knowledge": knowledge_})
        return fake_eloquent_mask

    monkeypatch.setattr(
        "neurovision.anatomy.localize.eloquent_union_mask", _fake_eloquent_union_mask
    )

    distance_to_eloquent_calls: list[dict] = []

    def _fake_distance_to_eloquent(mask, eloquent_mask, *, spacing):
        distance_to_eloquent_calls.append(
            {"mask": mask, "eloquent_mask": eloquent_mask, "spacing": spacing}
        )
        return 7.5

    monkeypatch.setattr(
        "neurovision.anatomy.localize.distance_to_eloquent", _fake_distance_to_eloquent
    )

    burden_calls: list[dict] = []
    fake_burden = {"vol_WT_mm3": 42.0, "vol_TC_mm3": 7.0, "vol_ET_mm3": 1.0}

    def _fake_burden_profile(classes_, geom, *, min_volume_mm3, connectivity):
        burden_calls.append(
            {
                "classes": classes_,
                "geom": geom,
                "min_volume_mm3": min_volume_mm3,
                "connectivity": connectivity,
            }
        )
        return fake_burden

    monkeypatch.setattr("neurovision.anatomy.burden.burden_profile", _fake_burden_profile)

    involvement_calls: list[dict] = []
    fake_involvement = {"ventricle_contact": False}

    def _fake_involvement_profile(
        mask, parcellation, tissue, atlas_, groups_, geom, *, min_overlap_mm3, lobe
    ):
        involvement_calls.append(
            {
                "mask": mask,
                "parcellation": parcellation,
                "tissue": tissue,
                "atlas": atlas_,
                "groups": groups_,
                "geom": geom,
                "min_overlap_mm3": min_overlap_mm3,
                "lobe": lobe,
            }
        )
        return fake_involvement

    monkeypatch.setattr(
        "neurovision.anatomy.involvement.involvement_profile", _fake_involvement_profile
    )

    build_report_calls: list[dict] = []
    fake_report = {"case_id": job.case_id, "report_version": 1, "fake": True}

    def _fake_build_report(case_id, burden, anatomy_table, anatomy_summary, provenance, **kwargs):
        build_report_calls.append(
            {
                "case_id": case_id,
                "burden": burden,
                "anatomy_table": anatomy_table,
                "anatomy_summary": anatomy_summary,
                "provenance": provenance,
                **kwargs,
            }
        )
        return fake_report

    monkeypatch.setattr("neurovision.reporting.report.build_report", _fake_build_report)

    result = clinical_jobs._generate_report(
        job, fixture["clinical_settings"], fixture["job_dir"], cfg
    )

    expected_path = fixture["job_dir"] / "report" / f"{job.case_id}.json"
    assert result == expected_path
    assert expected_path.is_file()
    assert json.loads(expected_path.read_text()) == fake_report

    # localize_case got THIS job's own cached prediction and meta.json, the
    # loaded atlas/knowledge, cropped=True (a clinical job's cached
    # prediction is always in the cropped research frame), and the
    # configured region list.
    assert len(localize_calls) == 1
    call = localize_calls[0]
    np.testing.assert_array_equal(call["classes"], classes)
    assert call["atlas"] is fake_atlas
    assert call["meta"] == meta
    assert call["cropped"] is True
    assert call["regions"] == [str(r) for r in cfg.analysis.localize.regions]
    assert call["knowledge"] is fake_knowledge

    # summarize_case got localize_case's OWN returned table, run through
    # _generate_report's own min_frac filter (Bug 2 fix) -- every row here is
    # above threshold, so the filter is a content-preserving no-op, but it
    # always returns a NEW DataFrame (never the same object, even when it
    # drops nothing), so this checks content, not identity.
    assert len(summarize_calls) == 1
    pd.testing.assert_frame_equal(
        summarize_calls[0]["table"].reset_index(drop=True), fake_table.reset_index(drop=True)
    )
    assert summarize_calls[0]["knowledge"] is fake_knowledge

    # Bug 1 fix: eloquent_union_mask got the loaded atlas/knowledge;
    # distance_to_eloquent got THIS job's WT mask, that eloquent mask, and
    # this case's spacing -- and its result overwrote summarize_case's own
    # (here NaN) distance, with near_eloquent recomputed from it.
    assert len(eloquent_union_mask_calls) == 1
    assert eloquent_union_mask_calls[0]["atlas"] is fake_atlas
    assert eloquent_union_mask_calls[0]["knowledge"] is fake_knowledge
    assert len(distance_to_eloquent_calls) == 1
    np.testing.assert_array_equal(distance_to_eloquent_calls[0]["mask"], classes > 0)
    np.testing.assert_array_equal(
        distance_to_eloquent_calls[0]["eloquent_mask"], fake_eloquent_mask
    )
    assert distance_to_eloquent_calls[0]["spacing"] == (1.0, 1.0, 1.0)
    assert fake_summary["distance_to_eloquent_mm"] == 7.5
    assert fake_summary["near_eloquent"] is True  # 7.5 <= fake_knowledge.near_eloquent_mm (10.0)

    # burden_profile got this job's classes and the configured thresholds.
    assert len(burden_calls) == 1
    np.testing.assert_array_equal(burden_calls[0]["classes"], classes)
    assert burden_calls[0]["min_volume_mm3"] == float(cfg.analysis.burden.min_volume_mm3)
    assert burden_calls[0]["connectivity"] == int(cfg.analysis.burden.connectivity)

    # involvement_profile got the WT mask derived from THIS job's classes,
    # the atlas parcellation/tissue in the SAME (cropped) frame, the loaded
    # groups, and the knowledge base's own lobe map.
    assert len(involvement_calls) == 1
    inv_call = involvement_calls[0]
    np.testing.assert_array_equal(inv_call["mask"], classes > 0)  # WT: only class 3 present here
    np.testing.assert_array_equal(inv_call["parcellation"], fake_atlas.parcellation)
    assert inv_call["tissue"] is None
    assert inv_call["atlas"] is fake_atlas
    assert inv_call["groups"] == "fake-groups"
    assert inv_call["lobe"] is fake_knowledge.lobe
    assert inv_call["min_overlap_mm3"] == float(cfg.analysis.localize.involvement.min_overlap_mm3)

    # build_report got localize_case/summarize_case/burden_profile/
    # involvement_profile's own outputs, unchanged, plus the knowledge base's
    # eloquence/citation/coverage fields and this job's own provenance.
    assert len(build_report_calls) == 1
    br = build_report_calls[0]
    assert br["case_id"] == job.case_id
    assert br["burden"] is fake_burden
    pd.testing.assert_frame_equal(
        br["anatomy_table"].reset_index(drop=True), fake_table.reset_index(drop=True)
    )
    assert br["anatomy_summary"] is fake_summary
    assert br["evidence"] == fake_knowledge.evidence
    assert br["citation"] == fake_knowledge.citation
    assert br["classification_name"] == fake_knowledge.classification_name
    assert br["coverage_line"] == fake_knowledge.coverage_line(len(fake_knowledge.eloquence))
    assert br["coverage_gaps"] == fake_knowledge.coverage_gaps
    assert br["near_eloquent_mm"] == fake_knowledge.near_eloquent_mm
    assert br["top_n"] == int(cfg.analysis.report.top_n)
    assert br["involvement"] is fake_involvement
    assert br["involvement_caveats"] == ("caveat one", "caveat two")

    # T4.3: geometry is always computed and passed, unconditionally, on the
    # clinical path (no config flag) -- built from THIS job's own classes and
    # the same geom burden_profile above was given. shape_profile/CaseGeometry
    # are the real (unmocked) functions here, so this pins content, not just
    # presence.
    expected_geom = CaseGeometry.from_meta(
        meta, cropped=True, midline_index=cfg.analysis.burden.midline_index
    )
    expected_geometry = shape_profile(classes, expected_geom)
    # Plain `==` on the two dicts would fail here: shape_profile fills
    # undefined regions (e.g. ET has < 4 voxels in this fixture) with NaN,
    # and NaN != NaN even when both sides came from the identical
    # computation -- compare key-by-key with `math.isnan` standing in for
    # NaN equality instead.
    assert br["geometry"].keys() == expected_geometry.keys()
    for key, expected_value in expected_geometry.items():
        actual_value = br["geometry"][key]
        if isinstance(expected_value, float) and math.isnan(expected_value):
            assert math.isnan(actual_value), key
        else:
            assert actual_value == expected_value, key
    assert "elongation_WT" in br["geometry"]

    from neurovision.reporting.molecular import load_molecular_knowledge
    from neurovision.utils.io import read_yaml

    expected_aal_version = int(read_yaml(cfg.analysis.localize.lobe_map)["version"])
    # T5.4: the real (unmocked) molecular knowledge file, loaded the same way
    # _generate_report loads it, just to read its own `version` field.
    expected_molecular_version = load_molecular_knowledge(
        Path(cfg.analysis.report.molecular_markers)
    ).version
    provenance = br["provenance"]
    assert provenance.atlas_name == "FakeAtlas"
    assert provenance.atlas_version == "9.9"
    assert provenance.atlas_source == "unit-test atlas"
    assert provenance.atlas_licence == str(cfg.anatomy.licence)
    assert provenance.knowledge_versions == {
        "eloquence_map": 3,
        "aal_lobes": expected_aal_version,
        "molecular_markers": expected_molecular_version,
    }
    assert provenance.segmentation_source == "prediction"
    assert job.job_id in provenance.segmentation_dir
    assert provenance.code_revision == clinical_jobs._code_state()[0]

    # T5.4: _generate_report always passes the EMPTY molecular block (every
    # marker "Not entered", IDH's ai_estimate the fixed unavailability
    # string, cns5.name None) -- entered pathology is merged in later, at
    # READ time by the API, never baked into this cached artifact.
    assert isinstance(br["molecular"], dict)
    assert br["molecular"]["markers"]["IDH"]["ai_estimate"] == {
        "status": "not available — model not trained"
    }
    assert br["molecular"]["cns5"]["name"] is None


def test_generate_report_involvement_disabled_skips_involvement_and_passes_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    job = fixture["job"]

    cfg = clinical_jobs._compose_clinical_cfg()
    cfg.analysis.localize.involvement.enabled = False  # mutate the composed DictConfig directly

    fake_atlas = _FakeAtlas(fixture["shape"])
    fake_knowledge = _FakeKnowledge()
    _patch_anatomy_loaders(monkeypatch, atlas=fake_atlas, knowledge=fake_knowledge)

    involvement_groups_calls: list[object] = []
    monkeypatch.setattr(
        "neurovision.anatomy.involvement.load_involvement_groups",
        lambda *a: involvement_groups_calls.append(a),
    )
    involvement_profile_calls: list[object] = []
    monkeypatch.setattr(
        "neurovision.anatomy.involvement.involvement_profile",
        lambda *a, **kw: involvement_profile_calls.append((a, kw)),
    )

    monkeypatch.setattr(
        "neurovision.anatomy.localize.localize_case",
        lambda *a, **kw: pd.DataFrame(
            {
                "region": ["WT"],
                "structure": ["Structure_A"],
                "frac_of_structure": [1.0],
                "frac_of_tumour": [1.0],
            }
        ),
    )
    monkeypatch.setattr("neurovision.anatomy.localize.summarize_case", lambda *a, **kw: {})
    monkeypatch.setattr(
        "neurovision.anatomy.burden.burden_profile", lambda *a, **kw: dict(_NO_VOLUMES)
    )
    # _FakeAtlas has no `structure_mask` (it is not a real Atlas) -- Bug 1's
    # fix calls eloquent_union_mask unconditionally, so it must be mocked
    # here too, same as every other _generate_report test using _FakeAtlas.
    monkeypatch.setattr(
        "neurovision.anatomy.localize.eloquent_union_mask",
        lambda atlas_, knowledge_: np.zeros(fixture["shape"], dtype=bool),
    )
    monkeypatch.setattr(
        "neurovision.anatomy.localize.distance_to_eloquent",
        lambda mask, eloquent_mask, *, spacing: float("nan"),
    )

    build_report_calls: list[dict] = []

    def _fake_build_report(case_id, burden, anatomy_table, anatomy_summary, provenance, **kwargs):
        build_report_calls.append(kwargs)
        return {"case_id": case_id}

    monkeypatch.setattr("neurovision.reporting.report.build_report", _fake_build_report)

    clinical_jobs._generate_report(job, fixture["clinical_settings"], fixture["job_dir"], cfg)

    # Involvement is disabled: neither loading it nor computing it ever ran.
    assert involvement_groups_calls == []
    assert involvement_profile_calls == []
    assert build_report_calls[0]["involvement"] is None
    assert build_report_calls[0]["involvement_caveats"] == ()


def _real_atlas_with_one_structure_at(
    shape: tuple[int, int, int],
    structure_voxel: tuple[int, int, int],
    structure_name: str = "Structure_A",
) -> Atlas:
    """A REAL `Atlas` (not `_FakeAtlas`) with exactly one structure, at one voxel.

    Needed for `test_generate_report_near_eloquent_gets_real_distance_not_null`,
    which exercises the REAL (unmocked) `eloquent_union_mask` /
    `distance_to_eloquent` -- unlike every other `_generate_report` test in this
    file, which mocks them because `_FakeAtlas` has no `structure_mask` method.
    `Atlas.structure_mask` (`np.isin(self.parcellation, structure.label_ids)`)
    is real, geometric code; giving it a real, tiny parcellation is simpler and
    more honest than re-mocking that method too.
    """
    parcellation = np.zeros(shape, dtype=np.int16)
    parcellation[structure_voxel] = 7
    labels = AtlasLabels(
        structures=(AtlasStructure(name=structure_name, label_ids=(7,), laterality="midline"),),
        unmapped_name="unmapped",
    )
    return Atlas(
        parcellation=parcellation,
        labels=labels,
        tissue=None,
        tissue_codes={},
        name="RealAtlasForDistanceTest",
        version="1.0",
        source="unit-test",
        unmapped_ids=(),
    )


def test_generate_report_near_eloquent_gets_real_distance_not_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 1, the exact false negative it produced: a mask that does NOT overlap
    an eloquent structure, but sits well within the configured near-eloquent
    threshold, must get the real measured mm distance and near_eloquent=True --
    not summarize_case's own geometry-blind NaN/False.
    """
    shape = (10, 10, 10)
    fixture = _build_generate_report_fixture(tmp_path, shape=shape)
    job = fixture["job"]

    # One WT voxel at (2, 2, 2). The eloquent structure (below) sits at
    # (2, 2, 5) -- 3 voxels away along one axis only, so at this fixture's
    # isotropic 1mm spacing the Euclidean distance is EXACTLY 3.0mm: inside
    # _FakeKnowledge's near_eloquent_mm=10.0 threshold, but not overlapping.
    classes = np.zeros(shape, dtype=np.uint8)
    classes[2, 2, 2] = 2  # oedema -- WT only, no ET/TC
    pred_path = inference.cached_prediction_path(fixture["clinical_settings"], job.case_id)
    np.save(pred_path, classes)

    cfg = clinical_jobs._compose_clinical_cfg()
    cfg.analysis.localize.involvement.enabled = False  # not under test here

    real_atlas = _real_atlas_with_one_structure_at(shape, structure_voxel=(2, 2, 5))
    fake_knowledge = _FakeKnowledge()  # near_eloquent_mm=10.0, "Structure_A" eloquent
    _patch_anatomy_loaders(monkeypatch, atlas=real_atlas, knowledge=fake_knowledge)

    monkeypatch.setattr(
        "neurovision.anatomy.localize.localize_case",
        lambda *a, **kw: pd.DataFrame(
            {
                "region": ["WT"],
                "structure": ["Structure_A"],
                "frac_of_structure": [1.0],
                "frac_of_tumour": [1.0],
            }
        ),
    )
    monkeypatch.setattr(
        "neurovision.anatomy.localize.summarize_case",
        # The exact shape of the OLD bug: summarize_case alone can only ever
        # report 0.0 (overlap) or NaN (no overlap) here -- NaN, since this
        # case does not overlap.
        lambda table, knowledge: {"distance_to_eloquent_mm": float("nan")},
    )
    monkeypatch.setattr(
        "neurovision.anatomy.burden.burden_profile", lambda *a, **kw: dict(_NO_VOLUMES)
    )

    build_report_calls: list[dict] = []

    def _fake_build_report(case_id, burden, anatomy_table, anatomy_summary, provenance, **kwargs):
        build_report_calls.append({"anatomy_summary": anatomy_summary})
        return {"case_id": case_id}

    monkeypatch.setattr("neurovision.reporting.report.build_report", _fake_build_report)

    clinical_jobs._generate_report(job, fixture["clinical_settings"], fixture["job_dir"], cfg)

    summary = build_report_calls[0]["anatomy_summary"]
    assert summary["distance_to_eloquent_mm"] == pytest.approx(3.0)
    assert summary["near_eloquent"] is True


def test_generate_report_near_eloquent_distance_survives_non_trivial_bbox_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression trap for the crop arithmetic itself, not just the fix's happy path.

    Every other `_generate_report` test uses an IDENTITY bbox
    (`[[0, shape[0]], [0, shape[1]], [0, shape[2]]]`), which slices the
    eloquent mask unchanged regardless of axis order or off-by-one errors --
    none of them would catch a regression in
    `eloquent_mask[tuple(slice(start, end) for start, end in bbox)]` itself.

    This test uses a DIFFERENT, asymmetric offset per axis (2, 1, 0) cropping
    a (14, 14, 14) full atlas down to a (6, 8, 10) cropped frame, with the
    eloquent structure placed well inside the crop (not at a boundary, so an
    off-by-one at the edges would not accidentally cancel out). The WT voxel
    and the structure are 3 voxels apart on axis 0 only in CROPPED
    coordinates, so the correct answer is exactly 3.0mm at 1mm isotropic
    spacing -- but only if the crop offset (2, 1, 0) is subtracted correctly,
    per axis, from the structure's FULL-frame position (7, 6, 5) to land it
    at cropped position (5, 5, 5).

    Two plausible bugs this specifically catches, by hand:
      - Swapped axis-0/axis-1 offsets (using 1 for axis 0, 2 for axis 1):
        the structure would land at cropped (6, 4, 5) instead of (5, 5, 5),
        giving distance sqrt(4^2 + 1^2) = sqrt(17) ~= 4.123mm, not 3.0mm.
      - An off-by-one on the axis-0 start (1 instead of 2, or 3 instead of
        2): the structure lands at cropped (6, 5, 5) or (4, 5, 5), giving
        distance 4.0mm or 2.0mm, not 3.0mm.
    Either bug produces a WRONG but well-formed number, which is exactly the
    failure mode `pytest.approx(3.0)` below is positioned to catch.
    """
    full_shape = (14, 14, 14)
    bbox = [[2, 8], [1, 9], [0, 10]]
    cropped_shape = (6, 8, 10)

    fixture = _build_generate_report_fixture(tmp_path, shape=cropped_shape)
    job = fixture["job"]

    # Overwrite the fixture's default identity-bbox meta.json with the real,
    # asymmetric crop under test.
    meta = {
        "cropped_shape": list(cropped_shape),
        "original_shape": list(full_shape),
        "bbox": bbox,
        "spacing": [1.0, 1.0, 1.0],
        "affine": np.eye(4).tolist(),
    }
    case_dir = fixture["clinical_settings"].prep_dir / job.case_id
    (case_dir / "meta.json").write_text(json.dumps(meta))

    # WT voxel at cropped-frame (2, 5, 5).
    classes = np.zeros(cropped_shape, dtype=np.uint8)
    classes[2, 5, 5] = 2  # oedema -- WT only
    pred_path = inference.cached_prediction_path(fixture["clinical_settings"], job.case_id)
    np.save(pred_path, classes)

    cfg = clinical_jobs._compose_clinical_cfg()
    cfg.analysis.localize.involvement.enabled = False  # not under test here

    # Structure at FULL-frame (7, 6, 5) -> cropped (7-2, 6-1, 5-0) = (5, 5, 5)
    # when the bbox offset is subtracted correctly, per axis.
    real_atlas = _real_atlas_with_one_structure_at(full_shape, structure_voxel=(7, 6, 5))
    fake_knowledge = _FakeKnowledge()  # near_eloquent_mm=10.0, "Structure_A" eloquent
    _patch_anatomy_loaders(monkeypatch, atlas=real_atlas, knowledge=fake_knowledge)

    monkeypatch.setattr(
        "neurovision.anatomy.localize.localize_case",
        lambda *a, **kw: pd.DataFrame(
            {
                "region": ["WT"],
                "structure": ["Structure_A"],
                "frac_of_structure": [1.0],
                "frac_of_tumour": [1.0],
            }
        ),
    )
    monkeypatch.setattr(
        "neurovision.anatomy.localize.summarize_case",
        lambda table, knowledge: {"distance_to_eloquent_mm": float("nan")},
    )
    monkeypatch.setattr(
        "neurovision.anatomy.burden.burden_profile", lambda *a, **kw: dict(_NO_VOLUMES)
    )

    build_report_calls: list[dict] = []

    def _fake_build_report(case_id, burden, anatomy_table, anatomy_summary, provenance, **kwargs):
        build_report_calls.append({"anatomy_summary": anatomy_summary})
        return {"case_id": case_id}

    monkeypatch.setattr("neurovision.reporting.report.build_report", _fake_build_report)

    clinical_jobs._generate_report(job, fixture["clinical_settings"], fixture["job_dir"], cfg)

    summary = build_report_calls[0]["anatomy_summary"]
    assert summary["distance_to_eloquent_mm"] == pytest.approx(3.0)
    assert summary["near_eloquent"] is True


def test_generate_report_min_frac_drops_low_overlap_row_from_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug 2: `_generate_report` used to pass `localize_case`'s raw table straight
    through with no `min_frac` filtering at all. A row below the configured
    threshold on BOTH `frac_of_structure` and `frac_of_tumour` must not survive
    into the final report's `eloquence.involved` list or `n_structures_involved`
    -- exactly what `scripts/localize.py::localize_one`'s own filter prevents.
    Runs the REAL `summarize_case`/`build_report` (unmocked) so the assertions
    are about the actual report, not about what got passed to a mock.
    """
    fixture = _build_generate_report_fixture(tmp_path)
    job = fixture["job"]

    cfg = clinical_jobs._compose_clinical_cfg()
    cfg.analysis.localize.involvement.enabled = False  # not under test here
    min_frac = float(cfg.analysis.localize.min_frac)
    assert min_frac > 0.0  # sanity: the config actually sets a positive threshold

    fake_atlas = _FakeAtlas(fixture["shape"])
    fake_knowledge = _FakeKnowledge()
    _patch_anatomy_loaders(monkeypatch, atlas=fake_atlas, knowledge=fake_knowledge)
    monkeypatch.setattr(
        "neurovision.anatomy.localize.eloquent_union_mask",
        lambda atlas_, knowledge_: np.zeros(fixture["shape"], dtype=bool),
    )
    monkeypatch.setattr(
        "neurovision.anatomy.localize.distance_to_eloquent",
        lambda mask, eloquent_mask, *, spacing: float("nan"),
    )
    monkeypatch.setattr(
        "neurovision.anatomy.burden.burden_profile", lambda *a, **kw: dict(_NO_VOLUMES)
    )

    # "Structure_A" is well above min_frac on both fractions (survives).
    # "Structure_B" is below min_frac on BOTH fractions (must be dropped) --
    # both rows are marked "eloquent", so an unfiltered table would inflate
    # n_structures_involved to 2 and list both in eloquence.involved.
    below_threshold = min_frac / 10.0
    raw_table = pd.DataFrame(
        {
            "region": ["WT", "WT"],
            "structure": ["Structure_A", "Structure_B"],
            "laterality": ["L", "R"],
            "lobe": ["Frontal", "Parietal"],
            "eloquence": ["eloquent", "eloquent"],
            "matched_term": ["", ""],
            "n_voxels": [100, 1],
            "volume_mm3": [100.0, 1.0],
            "frac_of_tumour": [0.9, below_threshold],
            "frac_of_structure": [0.5, below_threshold],
        }
    )
    monkeypatch.setattr("neurovision.anatomy.localize.localize_case", lambda *a, **kw: raw_table)

    result_path = clinical_jobs._generate_report(
        job, fixture["clinical_settings"], fixture["job_dir"], cfg
    )
    report = json.loads(result_path.read_text())

    involved_names = {row["structure"] for row in report["eloquence"]["involved"]}
    assert involved_names == {"Structure_A"}
    assert "Structure_B" not in involved_names
    assert report["anatomy"]["n_structures_involved"] == 1

    # T4.3: the geometry block is attached unconditionally on the clinical
    # path (no config flag -- see _generate_report's docstring), in the
    # position build_report documents: after "anatomy" (and "involvement",
    # when present), before "eloquence". It always carries a non-empty
    # "caveat" string and a "rim" sub-block with the ET rim-thickness keys.
    keys = list(report.keys())
    assert keys.index("geometry") < keys.index("eloquence")
    assert isinstance(report["geometry"]["caveat"], str) and report["geometry"]["caveat"]
    assert "rim_thickness_ET_median_mm" in report["geometry"]["rim"]

    # T5.4: the real (unmocked) molecular block, written straight to this
    # job's cached report file.
    assert isinstance(report["molecular"]["caveat"], str) and report["molecular"]["caveat"]
    assert "molecular_markers" in report["provenance"]["knowledge_versions"]


def test_generate_report_missing_meta_json_raises(tmp_path: Path) -> None:
    """No `_generate_report`-internal try/except absorbs this -- see its own
    docstring: `run_clinical_job`'s wrapping try/except is the only layer."""
    fixture = _build_generate_report_fixture(tmp_path)
    (fixture["job_dir"] / "prep" / fixture["job"].case_id / "meta.json").unlink()
    cfg = clinical_jobs._compose_clinical_cfg()

    with pytest.raises(FileNotFoundError):
        clinical_jobs._generate_report(
            fixture["job"], fixture["clinical_settings"], fixture["job_dir"], cfg
        )


# --- run_clinical_job: report-generation wiring and failure isolation -------


def test_run_clinical_job_calls_generate_report_and_reaches_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "neurovision.reporting.dicom_seg.write_dicom_seg",
        lambda cfg, regions, source_datasets, out_path, **kwargs: None,
    )

    calls: list[dict] = []

    def _fake_generate_report(job_, clinical_settings, job_dir, cfg, seg_export):
        calls.append({"job": job_, "clinical_settings": clinical_settings, "job_dir": job_dir})
        out_dir = job_dir / "report"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{job_.case_id}.json"
        out_path.write_text(json.dumps({"case_id": job_.case_id}))
        return out_path

    monkeypatch.setattr(clinical_jobs, "_generate_report", _fake_generate_report)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert len(calls) == 1
    assert calls[0]["job"].job_id == job.job_id
    assert calls[0]["job_dir"] == clinical_jobs.jobs.job_root(settings) / job.job_id
    report_path = calls[0]["job_dir"] / "report" / f"{job.case_id}.json"
    assert report_path.is_file()


def test_run_clinical_job_report_generation_failure_isolated_still_reaches_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report-generation failure must never turn a good segmentation into `"failed"`."""
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "neurovision.reporting.dicom_seg.write_dicom_seg",
        lambda cfg, regions, source_datasets, out_path, **kwargs: None,
    )

    def _raising_generate_report(job_, clinical_settings, job_dir, cfg, seg_export):
        raise RuntimeError("sentinel: report generation blew up")

    monkeypatch.setattr(clinical_jobs, "_generate_report", _raising_generate_report)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done"
    assert result.state != "failed"
    report_path = (
        clinical_jobs.jobs.job_root(settings) / job.job_id / "report" / f"{job.case_id}.json"
    )
    assert not report_path.exists()


# --- get / list / delete / start: quick sanity, mirroring test_app_jobs.py ----


def test_get_clinical_job_returns_none_for_unknown_id() -> None:
    assert clinical_jobs.get_clinical_job("no-such-job-id") is None


def test_delete_clinical_job_removes_directory_then_second_call_returns_false(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job_dir = clinical_jobs.jobs.job_root(settings) / job.job_id
    assert job_dir.is_dir()

    assert clinical_jobs.delete_clinical_job(settings, job.job_id) is True
    assert not job_dir.exists()
    assert clinical_jobs.get_clinical_job(job.job_id) is None
    assert clinical_jobs.delete_clinical_job(settings, job.job_id) is False


def test_delete_clinical_job_refuses_path_outside_job_root(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    clinical_jobs.jobs.job_root(settings)  # ensure the root itself exists
    with pytest.raises(ValueError, match="job_root"):
        clinical_jobs.delete_clinical_job(settings, "../escaped")


# --- T0.5: job.json persistence and rehydration after a backend restart -----


def test_create_clinical_job_writes_job_json(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    job_json = clinical_jobs.jobs.job_root(settings) / job.job_id / "job.json"
    assert job_json.is_file()
    assert json.loads(job_json.read_text()) == dataclasses.asdict(job)


def test_update_clinical_job_rewrites_job_json(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job_dir = clinical_jobs.jobs.job_root(settings) / job.job_id

    clinical_jobs._update_clinical_job(settings, job, stage="x")

    on_disk = json.loads((job_dir / "job.json").read_text())
    assert on_disk["stage"] == "x"
    assert not (job_dir / "job.json.tmp").exists()


def test_rehydrate_restores_done_job_after_store_cleared(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    clinical_jobs._update_clinical_job(settings, job, preprocess_warnings=("w1",))
    clinical_jobs._update_clinical_job(settings, job, state="done", stage="done", progress=1.0)

    clinical_jobs._CLINICAL_JOBS.clear()

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 1

    restored = clinical_jobs.get_clinical_job(job.job_id)
    assert restored is not None
    assert restored.state == "done"
    assert restored.preprocess_warnings == ("w1",)
    assert isinstance(restored.preprocess_warnings, tuple)
    assert [j.job_id for j in clinical_jobs.list_clinical_jobs()] == [job.job_id]


def test_rehydrate_marks_interrupted_running_job_failed(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    clinical_jobs._update_clinical_job(settings, job, state="running", stage="segmenting")

    clinical_jobs._CLINICAL_JOBS.clear()

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 1

    restored = clinical_jobs.get_clinical_job(job.job_id)
    assert restored is not None
    assert restored.state == "failed"
    assert "restarted" in restored.error.lower()

    job_json = clinical_jobs.jobs.job_root(settings) / job.job_id / "job.json"
    assert json.loads(job_json.read_text())["state"] == "failed"


def test_rehydrate_skips_corrupt_job_json(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    bad_job_dir = clinical_jobs.jobs.job_root(settings) / "bad-job"
    bad_job_dir.mkdir(parents=True)
    (bad_job_dir / "job.json").write_text("not valid json {{{")

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 0
    assert clinical_jobs.get_clinical_job("bad-job") is None


def test_rehydrate_does_not_overwrite_in_memory_job(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    # Diverge the in-memory copy from job.json (still "queued" on disk)
    # without going through `_update_clinical_job`, so a rehydration that
    # incorrectly re-read the file would visibly clobber this.
    job.state = "done"

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 0
    restored = clinical_jobs.get_clinical_job(job.job_id)
    assert restored is job
    assert restored.state == "done"


def test_persist_io_error_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    def _raising_replace(*args: object, **kwargs: object) -> None:
        raise OSError("sentinel: disk hiccup")

    monkeypatch.setattr(os, "replace", _raising_replace)

    with caplog.at_level(logging.ERROR, logger="app.backend.clinical_jobs"):
        clinical_jobs._update_clinical_job(settings, job, stage="y")

    assert job.stage == "y"
    assert any(record.levelno == logging.ERROR for record in caplog.records)


# --- upload error texts -------------------------------------------------------


def test_oversized_message_names_size_and_limit_in_mb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_ZIP_BYTES", 2 * 1024**2)
    with pytest.raises(ValueError) as excinfo:
        clinical_jobs.create_clinical_job(_settings(tmp_path), b"x" * (3 * 1024**2))
    assert str(excinfo.value) == (
        "This file is 3 MB; the limit is 2 MB. Upload one study at a time."
    )


def test_upload_error_texts_are_plain_sentences(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError) as empty:
        clinical_jobs.create_clinical_job(settings, b"")
    assert str(empty.value) == "The file is empty. Choose the .zip that holds the DICOM study."
    with pytest.raises(ValueError) as not_zip:
        clinical_jobs.create_clinical_job(settings, b"nope")
    assert str(not_zip.value) == (
        "This is not a .zip file. Put the study's DICOM folder in a .zip and upload that."
    )
    with pytest.raises(ValueError) as slip:
        clinical_jobs.create_clinical_job(settings, _zip_bytes({"../x.dcm": b"a"}))
    assert str(slip.value) == (
        "This .zip has a file path that points outside the archive (../x.dcm), "
        "so it was not opened."
    )
    for exc in (empty, not_zip, slip):
        assert "create_clinical_job" not in str(exc.value)


def test_text_only_zip_is_refused_with_plain_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E1 sees no DICOM series at all (faked, as in the refusal test above)."""
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _zip_bytes({"readme.txt": b"hello"}))

    def _fake_ingest_study(cfg, study_dir, out_dir):
        return IngestResult(
            paths={},
            assignments={},
            missing_roles=("t1", "t1ce", "t2", "flair"),
            rejected=(),
            warnings=(),
        )

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake_ingest_study)
    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "refused"
    assert result.error == "No DICOM images were found in this .zip."
    assert "Traceback" not in result.error


def test_series_seen_but_unassignable_keeps_role_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    def _fake_ingest_study(cfg, study_dir, out_dir):
        return IngestResult(
            paths={},
            assignments={},
            missing_roles=("t1", "t1ce", "t2", "flair"),
            rejected=(("1.2.3", "image_type contains ['LOCALIZER']"),),
            warnings=(),
        )

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake_ingest_study)
    result = clinical_jobs.run_clinical_job(settings, job.job_id)
    assert result.state == "refused"
    assert "No DICOM series could be assigned" in result.error


# --- entered patient age --------------------------------------------------------


def _run_to_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dicom_age: float | None,
    entered_age: float | None,
) -> tuple[clinical_jobs.ClinicalJob, list[float | None]]:
    """Runs the faked pipeline to the gatekeeper; returns the job and the ages the gate saw."""
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    monkeypatch.setattr(
        clinical_jobs,
        "ingest_study",
        lambda cfg, study_dir, out_dir: dataclasses.replace(
            _fake_ingest_study_all_roles(cfg, study_dir, out_dir), patient_age_years=dicom_age
        ),
    )
    seen: list[float | None] = []

    def _gate(cfg, signals):
        seen.append(signals.patient_age_years)
        return run_gatekeeper(cfg, signals)

    monkeypatch.setattr(clinical_jobs, "run_gatekeeper", _gate)
    job = clinical_jobs.create_clinical_job(
        settings, _valid_study_zip(), entered_age_years=entered_age
    )
    clinical_jobs.run_clinical_job(settings, job.job_id)
    return job, seen


def test_entered_age_reaches_gate_when_dicom_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, seen = _run_to_gate(tmp_path, monkeypatch, dicom_age=None, entered_age=57.0)
    assert seen == [57.0]
    assert job.entered_age_years == 57.0
    assert job.ingest_result["patient_age_years"] is None  # DICOM truth untouched
    assert not any("Age entered" in w for w in job.preprocess_warnings or ())


def test_dicom_age_wins_and_large_disagreement_is_warned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, seen = _run_to_gate(tmp_path, monkeypatch, dicom_age=60.0, entered_age=40.0)
    assert seen == [60.0]
    assert job.ingest_result["patient_age_years"] == 60.0
    assert (
        "Age entered at upload (40 y) differs from the age in the DICOM files (60 y). "
        "The DICOM age was used."
    ) in job.preprocess_warnings


def test_small_age_disagreement_is_not_warned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, seen = _run_to_gate(tmp_path, monkeypatch, dicom_age=60.0, entered_age=60.5)
    assert seen == [60.0]
    assert not any("Age entered" in w for w in job.preprocess_warnings or ())


def test_no_age_anywhere_reaches_gate_as_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job, seen = _run_to_gate(tmp_path, monkeypatch, dicom_age=None, entered_age=None)
    assert seen == [None]


def test_entered_age_under_18_is_refused_like_a_dicom_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Now refused EARLY (before preprocessing), so the end-of-job gate never runs.
    job, seen = _run_to_gate(tmp_path, monkeypatch, dicom_age=None, entered_age=9.0)
    assert seen == []
    assert job.state == "refused"
    assert "adult glioma only (age 9 y < 18 y)" in job.error


# --- early intended-use refusal (before the minutes of preprocessing) -----------


def _run_counting_preprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dicom_age: float | None,
    entered_age: float | None,
) -> tuple[clinical_jobs.ClinicalJob, list[int]]:
    """Like `_run_to_gate`, but also counts calls to the (faked) E2 preprocessing."""
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    monkeypatch.setattr(
        clinical_jobs,
        "ingest_study",
        lambda cfg, study_dir, out_dir: dataclasses.replace(
            _fake_ingest_study_all_roles(cfg, study_dir, out_dir), patient_age_years=dicom_age
        ),
    )
    calls: list[int] = []

    def _counting_preprocess(cfg, inputs, out_dir=None):
        calls.append(1)
        return _fake_preprocess_clinical_study(cfg, inputs, out_dir)

    monkeypatch.setattr(clinical_jobs, "preprocess_clinical_study", _counting_preprocess)
    job = clinical_jobs.create_clinical_job(
        settings, _valid_study_zip(), entered_age_years=entered_age
    )
    clinical_jobs.run_clinical_job(settings, job.job_id)
    return job, calls


def _assert_refused_early(job: clinical_jobs.ClinicalJob, calls: list[int]) -> None:
    assert job.state == "refused"
    assert job.stage == "input_qc (pre-preprocessing)"
    assert job.gatekeeper_decision["decision"] == "refuse"
    assert [v["signal"] for v in job.gatekeeper_decision["verdicts"]] == ["intended_use"]
    assert "intended_use" in job.error
    assert calls == []  # preprocessing never ran


def test_dicom_age_under_18_is_refused_before_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_counting_preprocess(tmp_path, monkeypatch, dicom_age=9.0, entered_age=None)
    _assert_refused_early(job, calls)


def test_entered_age_under_18_is_refused_before_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_counting_preprocess(tmp_path, monkeypatch, dicom_age=None, entered_age=9.0)
    _assert_refused_early(job, calls)


def test_dicom_adult_age_beats_typed_child_age_and_job_runs_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_counting_preprocess(tmp_path, monkeypatch, dicom_age=60.0, entered_age=9.0)
    assert calls == [1]
    assert job.state != "refused"


def test_missing_age_does_not_stop_the_job_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_counting_preprocess(tmp_path, monkeypatch, dicom_age=None, entered_age=None)
    assert calls == [1]
    assert job.state != "refused"


def test_age_exactly_18_is_not_refused_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_counting_preprocess(tmp_path, monkeypatch, dicom_age=18.0, entered_age=None)
    assert calls == [1]
    assert job.state != "refused"


def test_job_json_without_entered_age_rehydrates(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job_json = clinical_jobs.jobs.job_root(settings) / job.job_id / "job.json"
    data = json.loads(job_json.read_text())
    del data["entered_age_years"]  # what a pre-change job.json looks like
    job_json.write_text(json.dumps(data))
    clinical_jobs._CLINICAL_JOBS.clear()

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 1
    assert clinical_jobs.get_clinical_job(job.job_id).entered_age_years is None


# --- one examination per study ------------------------------------------------


def _ingest_with_identity(monkeypatch: pytest.MonkeyPatch, identity: StudyIdentity) -> None:
    def _fake(cfg, study_dir, out_dir):
        result = _fake_ingest_study_all_roles(cfg, study_dir, out_dir)
        paths = {} if identity.conflict else result.paths
        return dataclasses.replace(result, paths=paths, identity=identity)

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake)


def test_identity_conflict_refuses_the_job_with_the_conflict_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    conflict = "The sequences in this .zip come from different days."
    _ingest_with_identity(monkeypatch, StudyIdentity(None, None, None, conflict, ()))
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert (result.state, result.stage, result.error) == ("refused", "ingest", conflict)
    assert result.patient_id is None
    assert result.ingest_result["identity"]["conflict"] == conflict


def test_identity_fields_are_filled_after_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    _ingest_with_identity(monkeypatch, StudyIdentity("A123", "9.1", "2026-01-10", None, ()))
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert (result.patient_id, result.study_uid, result.study_date) == (
        "A123",
        "9.1",
        "2026-01-10",
    )
    json.dumps(result.ingest_result)


# --- earlier treatment --------------------------------------------------------


def test_create_job_defaults_prior_treatment_to_unknown(tmp_path: Path) -> None:
    job = clinical_jobs.create_clinical_job(_settings(tmp_path), _valid_study_zip())
    assert job.prior_treatment == "unknown"


def test_create_job_rejects_an_unknown_prior_treatment_answer(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="none, yes or unknown"):
        clinical_jobs.create_clinical_job(
            _settings(tmp_path), _valid_study_zip(), prior_treatment="maybe"
        )
    assert clinical_jobs.list_clinical_jobs() == []


@pytest.mark.parametrize(
    ("stored", "seen_by_gate"), [("none", "none"), ("unknown", "unknown"), (None, "unknown")]
)
def test_gate_is_always_given_the_prior_treatment_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str | None, seen_by_gate: str
) -> None:
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    seen: list[str | None] = []

    def _gate(cfg, signals):
        seen.append(signals.prior_treatment)
        return GateDecision(decision=Decision.PROCEED, verdicts=())

    monkeypatch.setattr(clinical_jobs, "run_gatekeeper", _gate)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job.prior_treatment = stored  # None: a hand-edited record must still not pass as "not asked"

    clinical_jobs.run_clinical_job(settings, job.job_id)

    assert seen == [seen_by_gate]


def _run_treated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, age: float
) -> tuple[clinical_jobs.ClinicalJob, list[int]]:
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    calls: list[int] = []

    def _counting_preprocess(cfg, inputs, out_dir=None):
        calls.append(1)
        return _fake_preprocess_clinical_study(cfg, inputs, out_dir)

    monkeypatch.setattr(clinical_jobs, "preprocess_clinical_study", _counting_preprocess)
    job = clinical_jobs.create_clinical_job(
        settings, _valid_study_zip(), entered_age_years=age, prior_treatment="yes"
    )
    return clinical_jobs.run_clinical_job(settings, job.job_id), calls


def test_treated_patient_is_refused_before_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_treated(tmp_path, monkeypatch, age=50.0)

    assert (job.state, job.stage) == ("refused", "input_qc (pre-preprocessing)")
    assert [v["signal"] for v in job.gatekeeper_decision["verdicts"]] == ["prior_treatment"]
    assert job.error.startswith(
        "Gatekeeper refused: prior_treatment: This scan was marked as taken after surgery"
    )
    assert calls == []


def test_treated_child_is_refused_for_both_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, calls = _run_treated(tmp_path, monkeypatch, age=9.0)

    assert job.error.startswith(
        "Gatekeeper refused: intended_use: outside intended use: adult glioma only "
        "(age 9 y < 18 y).; prior_treatment: "
    )
    assert calls == []


def test_child_refusal_message_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _ = _run_counting_preprocess(tmp_path, monkeypatch, dicom_age=9.0, entered_age=None)
    assert job.error == (
        "Gatekeeper refused: intended_use: outside intended use: adult glioma only "
        "(age 9 y < 18 y)."
    )


def test_job_json_from_before_these_fields_still_loads(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job_json = clinical_jobs.jobs.job_root(settings) / job.job_id / "job.json"
    data = json.loads(job_json.read_text())
    for field in ("patient_id", "study_date", "study_uid", "prior_treatment", "diagnosis"):
        del data[field]
    job_json.write_text(json.dumps(data))
    clinical_jobs._CLINICAL_JOBS.clear()

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 1
    restored = clinical_jobs.get_clinical_job(job.job_id)
    assert (restored.patient_id, restored.prior_treatment, restored.diagnosis) == (
        None,
        "unknown",
        "unknown",
    )


# --- the disease ---------------------------------------------------------------


def test_create_job_stores_the_diagnosis_and_rejects_an_unknown_answer(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert clinical_jobs.create_clinical_job(settings, _valid_study_zip()).diagnosis == "unknown"
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip(), diagnosis="glioma")
    assert job.diagnosis == "glioma"
    with pytest.raises(ValueError, match="glioma, other or unknown"):
        clinical_jobs.create_clinical_job(settings, _valid_study_zip(), diagnosis="metastasis")
    assert len(clinical_jobs.list_clinical_jobs()) == 2


@pytest.mark.parametrize(
    ("stored", "seen_by_gate"), [("glioma", "glioma"), ("unknown", "unknown"), (None, "unknown")]
)
def test_gate_is_always_given_the_diagnosis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str | None, seen_by_gate: str
) -> None:
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    seen: list[str | None] = []

    def _gate(cfg, signals):
        seen.append(signals.diagnosis)
        return GateDecision(decision=Decision.PROCEED, verdicts=())

    monkeypatch.setattr(clinical_jobs, "run_gatekeeper", _gate)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job.diagnosis = stored  # None: a hand-edited record must still not pass as "not asked"

    clinical_jobs.run_clinical_job(settings, job.job_id)

    assert seen == [seen_by_gate]


def test_another_disease_is_refused_before_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _wire_full_pipeline_to_gatekeeper(monkeypatch, tmp_path)
    calls: list[int] = []
    monkeypatch.setattr(clinical_jobs, "preprocess_clinical_study", lambda *a, **k: calls.append(1))
    job = clinical_jobs.create_clinical_job(
        settings,
        _valid_study_zip(),
        entered_age_years=50.0,
        prior_treatment="none",
        diagnosis="other",
    )
    job = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert (job.state, job.stage) == ("refused", "input_qc (pre-preprocessing)")
    assert [v["signal"] for v in job.gatekeeper_decision["verdicts"]] == ["diagnosis"]
    assert job.error.startswith(
        "Gatekeeper refused: diagnosis: This was marked as another disease than a glioma."
    )
    assert calls == []


# --- sliding-window overlap ---------------------------------------------------


@pytest.mark.parametrize(("raw", "expected"), [(None, 0.5), ("0", 0.0), ("0.25", 0.25)])
def test_clinical_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: float
) -> None:
    monkeypatch.setenv("NVX_DEMO_OVERLAP", "0.1")  # the demo's setting must not leak in
    if raw is None:
        monkeypatch.delenv("NVX_CLINICAL_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVX_CLINICAL_OVERLAP", raw)
    settings = clinical_jobs.clinical_segmentation_settings(tmp_path, tmp_path)
    assert settings.demo_overlap == expected


@pytest.mark.parametrize("raw", ["1", "1.5", "-0.1", "nan", "half", ""])
def test_clinical_overlap_out_of_range_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("NVX_CLINICAL_OVERLAP", raw)
    with pytest.raises(ValueError, match="NVX_CLINICAL_OVERLAP"):
        clinical_jobs.clinical_segmentation_settings(tmp_path, tmp_path)


# --- one study at a time ------------------------------------------------------


def _held_worker(
    monkeypatch: pytest.MonkeyPatch, fail: tuple[str, ...] = ()
) -> tuple[list[str], threading.Semaphore, threading.Semaphore]:
    """Fakes the pipeline so each job blocks until the test lets it go."""
    ran: list[str] = []
    started = threading.Semaphore(0)
    release = threading.Semaphore(0)

    def _fake_run(settings, job_id):
        job = clinical_jobs.get_clinical_job(job_id)
        clinical_jobs._update_clinical_job(settings, job, state="running")
        ran.append(job_id)
        started.release()
        assert release.acquire(timeout=5)
        if job_id in fail:
            raise RuntimeError("boom")
        clinical_jobs._update_clinical_job(settings, job, state="done")

    monkeypatch.setattr(clinical_jobs, "run_clinical_job", _fake_run)
    return ran, started, release


def _wait_for_queue() -> None:
    """`Queue.join` with a time limit, so a stuck worker fails the test instead of hanging it."""
    waiter = threading.Thread(target=clinical_jobs._QUEUE.join, daemon=True)
    waiter.start()
    waiter.join(timeout=5)
    assert not waiter.is_alive()


def _queue_jobs(settings: Settings, count: int) -> list[str]:
    ids = []
    for _ in range(count):
        job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
        clinical_jobs.start_clinical_job(settings, job.job_id)
        ids.append(job.job_id)
    return ids


def test_jobs_run_one_at_a_time_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    ran, started, release = _held_worker(monkeypatch)
    first, second, third = _queue_jobs(settings, 3)
    clinical_jobs.start_clinical_job(settings, third)  # asking twice adds nothing

    assert started.acquire(timeout=5)
    assert ran == [first]
    assert clinical_jobs.get_clinical_job(second).state == "queued"
    assert [clinical_jobs.queue_position(i) for i in (first, second, third)] == [None, 1, 2]

    release.release(3)
    _wait_for_queue()
    assert ran == [first, second, third]
    assert clinical_jobs.queue_position(third) is None


def test_job_deleted_while_waiting_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    ran, started, release = _held_worker(monkeypatch)
    first, second, third = _queue_jobs(settings, 3)
    assert started.acquire(timeout=5)

    assert clinical_jobs.delete_clinical_job(settings, second)
    assert clinical_jobs.queue_position(third) == 1

    release.release(2)
    _wait_for_queue()
    assert ran == [first, third]


def test_running_job_cannot_be_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    ran, started, release = _held_worker(monkeypatch)
    running = _queue_jobs(settings, 1)[0]
    assert started.acquire(timeout=5)

    with pytest.raises(clinical_jobs.JobRunningError, match="running"):
        clinical_jobs.delete_clinical_job(settings, running)
    assert (clinical_jobs.jobs.job_root(settings) / running).is_dir()
    assert clinical_jobs.get_clinical_job(running) is not None

    release.release(1)
    _wait_for_queue()
    assert ran == [running]
    assert clinical_jobs.delete_clinical_job(settings, running)


def test_worker_goes_on_after_an_unexpected_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    fail: list[str] = []
    ran, _started, release = _held_worker(monkeypatch, fail)
    first = clinical_jobs.create_clinical_job(settings, _valid_study_zip()).job_id
    fail.append(first)
    clinical_jobs.start_clinical_job(settings, first)
    second = _queue_jobs(settings, 1)[0]

    release.release(2)
    _wait_for_queue()

    assert ran == [first, second]
    assert clinical_jobs.get_clinical_job(first).state == "failed"
    assert clinical_jobs.get_clinical_job(second).state == "done"


# --- safe uploads -------------------------------------------------------------


def test_create_job_from_a_file_leaves_the_file_alone(tmp_path: Path) -> None:
    path = tmp_path / "study.zip"
    path.write_bytes(_valid_study_zip())

    job = clinical_jobs.create_clinical_job(_settings(tmp_path), path)

    raw = clinical_jobs.jobs.job_root(_settings(tmp_path)) / job.job_id / "raw_dicom"
    assert (raw / "STUDY/SERIES2/IM001.dcm").read_bytes() == b"placeholder dicom bytes 3"
    assert path.is_file()


def _assert_refused_leaving_nothing(tmp_path: Path, payload: bytes, match: str) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError, match=match):
        clinical_jobs.create_clinical_job(settings, payload)
    assert list(clinical_jobs.jobs.job_root(settings).iterdir()) == []
    assert clinical_jobs.list_clinical_jobs() == []


def test_zip_with_too_many_files_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_ZIP_FILES", 2)
    _assert_refused_leaving_nothing(tmp_path, _valid_study_zip(), "holds 3 files")


def test_zip_that_unpacks_too_large_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_UNCOMPRESSED_BYTES", 10)
    _assert_refused_leaving_nothing(tmp_path, _valid_study_zip(), "unpacks to")


def test_zip_that_understates_a_file_size_is_refused(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a.dcm", b"0" * 5000)
    payload = bytearray(buf.getvalue())
    # Offset 24 of a central-directory entry is the declared uncompressed size.
    offset = payload.index(b"PK\x01\x02") + 24
    payload[offset : offset + 4] = (10).to_bytes(4, "little")

    _assert_refused_leaving_nothing(tmp_path, bytes(payload), "could not be unpacked")


def test_copy_never_writes_past_the_declared_size() -> None:
    target = io.BytesIO()
    with pytest.raises(ValueError, match="could not be unpacked"):
        clinical_jobs._copy_at_most(io.BytesIO(b"12345"), target, 4)
    assert target.getvalue() == b""


# --- the report's "clinical" block, and the facts written into the SEG --------


def _write_report_with_fake_anatomy(
    fixture: dict, monkeypatch: pytest.MonkeyPatch, cfg: object, **kwargs: object
) -> dict:
    """Runs the real `_generate_report` with the atlas work faked; returns the report."""
    shape = fixture["shape"]
    cfg.analysis.localize.involvement.enabled = False
    _patch_anatomy_loaders(monkeypatch, atlas=_FakeAtlas(shape), knowledge=_FakeKnowledge())
    table = pd.DataFrame(
        {
            "region": ["WT"],
            "structure": ["Structure_A"],
            "frac_of_structure": [1.0],
            "frac_of_tumour": [1.0],
        }
    )
    for name, fake in {
        "localize.localize_case": lambda *a, **kw: table,
        "localize.summarize_case": lambda *a, **kw: {},
        "localize.eloquent_union_mask": lambda *a: np.zeros(shape, dtype=bool),
        "localize.distance_to_eloquent": lambda *a, **kw: float("nan"),
    }.items():
        monkeypatch.setattr(f"neurovision.anatomy.{name}", fake)
    path = clinical_jobs._generate_report(
        fixture["job"], fixture["clinical_settings"], fixture["job_dir"], cfg, **kwargs
    )
    return json.loads(path.read_text())


def _series_header(uid: str, description: str, n_instances: int) -> SimpleNamespace:
    return SimpleNamespace(series_uid=uid, series_description=description, n_instances=n_instances)


def test_report_clinical_block_carries_study_verdict_and_software(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    job = fixture["job"]
    job.patient_id = "SYNTH-PID-42"
    job.study_date = "2026-05-04"
    job.entered_age_years = 61.0
    job.ingest_result = {
        "patient_age_years": None,
        "assignments": {"1.2.t1": {"role": "t1"}, "1.2.loc": {"role": None}},
    }
    job.gatekeeper_decision = GateDecision(
        decision=Decision.PROCEED_WITH_CAUTION, verdicts=()
    ).to_dict()
    monkeypatch.setattr(clinical_jobs, "_code_state", lambda: ("a" * 40, True))
    monkeypatch.setattr(
        clinical_jobs,
        "read_series_headers",
        lambda path: [_series_header("1.2.t1", "AX T1", 24)],
    )
    export = clinical_jobs.SegExport(None, "why not", {"WT": 2.0, "TC": 1.0, "ET": 0.0})

    with caplog.at_level(logging.DEBUG):
        report = _write_report_with_fake_anatomy(
            fixture, monkeypatch, clinical_jobs._compose_clinical_cfg(), seg_export=export
        )

    block = report["clinical"]
    assert list(report).index("clinical") == list(report).index("not_claimed") + 1
    assert block["study"]["patient_id"] == "SYNTH-PID-42"
    assert (block["study"]["age_years"], block["study"]["age_source"]) == (61.0, "entered")
    assert block["study"]["series"] == [{"role": "t1", "description": "AX T1", "n_images": 24}]
    assert block["gate"]["decision"] == "proceed_with_caution"
    assert block["segmentation_object"] == {
        "status": "not_written",
        "reason": "why not",
        "native_volumes_mm3": {"WT": 2.0, "TC": 1.0, "ET": 0.0},
    }
    assert block["software"]["code_revision"] == "a" * 40
    assert block["software"]["code_modified"] is True
    assert block["software"]["window_overlap"] == 0.5
    assert block["software"]["registration_seed"] == 42
    assert block["software"]["checkpoint_sha256"] is None  # no checkpoint file here
    assert report["provenance"]["code_revision"] == "a" * 40
    # One ET voxel of 1 mm3: the printed volumes are the burden table's own.
    assert block["volumes"]["regions"]["ET"]["mm3"] == report["burden"]["volumes"]["vol_ET_mm3"]
    assert block["volumes"]["no_range_reason"].startswith("The volume range is switched off")
    assert "SYNTH-PID-42" not in caplog.text


def test_report_series_survive_unreadable_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    fixture["job"].ingest_result = {"assignments": {"1.2.f": {"role": "flair"}}}

    def _boom(path):
        raise OSError("a file name that could name the patient")

    monkeypatch.setattr(clinical_jobs, "read_series_headers", _boom)
    series = clinical_jobs._report_series(fixture["job"], tmp_path)
    assert series == [{"role": "flair", "description": None, "n_images": None}]


def _enable_ranges(fixture: dict, tmp_path: Path, model: str = "neurovision") -> object:
    """Config with the range switched on, a small fits file, saved logits and matching weights."""
    job = fixture["job"]
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    fixture["clinical_settings"] = replace(
        fixture["clinical_settings"], checkpoint=checkpoint, demo_overlap=0.5
    )
    job.prior_treatment = "none"
    job.diagnosis = "glioma"
    job.entered_age_years = 50.0
    band = {"F3": {"q": 0.0, "level": 0.9, "n": 3}}
    fits = {
        "model": model,
        "method_chosen": "band",
        "thresholds": {"small_mask": 0.9, "large_mask": 0.1},
        "sources": {"a": {"n": 1}, "b": {"n": 2}},
        "fits": {region: {"0.90": {"band": band}} for region in ("WT", "TC", "ET")},
    }
    fits_path = tmp_path / "fits.json"
    fits_path.write_text(json.dumps(fits))
    # sigmoid(5) passes both thresholds, sigmoid(0) only the low one: 1 and 3 voxels.
    logits = np.full((3, *fixture["shape"]), -20.0, dtype=np.float16)
    logits[:, 0, 0, 0] = 5.0
    logits[:, 0, 0, 1:3] = 0.0
    path = inference.cached_logits_path(fixture["clinical_settings"], job.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, logits)

    cfg = clinical_jobs._compose_clinical_cfg()
    cfg.clinical.volume_interval.enabled = True
    cfg.clinical.volume_interval.fits = str(fits_path)
    cfg.clinical.volume_interval.fitted_checkpoint_sha256 = hashlib.sha256(b"weights").hexdigest()
    return cfg


def test_report_volume_range_from_saved_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    cfg = _enable_ranges(fixture, tmp_path)
    report = _write_report_with_fake_anatomy(fixture, monkeypatch, cfg)

    volumes = report["clinical"]["volumes"]
    assert volumes["no_range_reason"] is None
    # q = 0: the raw range is 1 to 3 mm3, and the reported ET volume is 1 mm3.
    assert volumes["regions"]["ET"]["range_mm3"] == pytest.approx([1.0, 3.0])
    assert volumes["range"]["n_patients"] == 3
    assert volumes["range"]["sources"] == ["a", "b"]


@pytest.mark.parametrize("broken", ["missing_file", "other_model"])
def test_report_without_a_range_when_it_cannot_be_computed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    broken: str,
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    cfg = _enable_ranges(
        fixture, tmp_path, model="baseline_unet3d" if broken == "other_model" else "neurovision"
    )
    if broken == "missing_file":
        cfg.clinical.volume_interval.fits = str(tmp_path / "nowhere.json")

    report = _write_report_with_fake_anatomy(fixture, monkeypatch, cfg)

    volumes = report["clinical"]["volumes"]
    assert volumes["no_range_reason"] == (
        "The volume range could not be computed; see the server log."
    )
    assert volumes["range"] is None
    assert any("the volume range failed" in r.message for r in caplog.records)


@pytest.mark.parametrize("changed", ["overlap", "weights"])
def test_report_prints_no_range_for_another_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    cfg = _enable_ranges(fixture, tmp_path)
    if changed == "overlap":
        fixture["clinical_settings"] = replace(fixture["clinical_settings"], demo_overlap=0.25)
    else:
        (tmp_path / "weights.pt").write_bytes(b"retrained")

    volumes = _write_report_with_fake_anatomy(fixture, monkeypatch, cfg)["clinical"]["volumes"]
    assert volumes["range"] is None
    assert volumes["no_range_reason"] == (
        "The volume range was set for another version or setting of the model."
    )


def test_configured_weights_are_the_committed_ones() -> None:
    manifest = clinical_jobs.REPO_ROOT / "docs/data_manifests/checkpoints.sha256"
    rows = dict(reversed(line.split(None, 1)) for line in manifest.read_text().splitlines())
    block = clinical_jobs._compose_clinical_cfg().clinical.volume_interval
    assert block.fitted_checkpoint_sha256 == rows["outputs/neurovision/checkpoints/best.pt"]
    assert block.fitted_overlap == clinical_jobs._DEFAULT_CLINICAL_OVERLAP


def test_report_is_not_written_without_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_generate_report_fixture(tmp_path)
    fixture["job"].gatekeeper_decision = None
    with pytest.raises(ValueError, match="no gate decision"):
        _write_report_with_fake_anatomy(fixture, monkeypatch, clinical_jobs._compose_clinical_cfg())


def test_run_clinical_job_passes_a_failed_export_on_to_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)

    def _raising_export(*args):
        raise RuntimeError("sentinel")

    seen: list[object] = []
    monkeypatch.setattr(clinical_jobs, "_export_dicom_seg", _raising_export)
    monkeypatch.setattr(clinical_jobs, "_generate_report", lambda *args: seen.append(args[-1]))

    assert clinical_jobs.run_clinical_job(settings, job.job_id).state == "done"
    assert seen == [
        clinical_jobs.SegExport(None, "The export failed unexpectedly; see the server log.", None)
    ]


def test_export_dicom_seg_hands_over_verdict_revision_and_native_volumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    fixture["job"].gatekeeper_decision = {"decision": "proceed_with_caution", "verdicts": []}
    monkeypatch.setattr(clinical_jobs, "_code_state", lambda: ("0123456789abcdef" * 2, True))

    native = np.zeros(fixture["shape"], dtype=np.uint8)
    native[0, 0, 0], native[0, 0, 1], native[0, 0, 2] = 1, 2, 3

    def _fake_resample(
        mask, atlas_affine, transformations_dir, target_role, target_native_path, out_dir
    ):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(out_dir) / "resampled.nii.gz"
        nib.save(nib.Nifti1Image(native, np.diag([0.5, 2.0, 3.0, 1.0])), str(out_path))
        return out_path

    written: dict = {}
    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source", _fake_resample
    )
    monkeypatch.setattr(
        clinical_jobs, "_collect_source_datasets", lambda raw_dicom_dir, series_uid: ["a"]
    )
    monkeypatch.setattr(
        "neurovision.reporting.dicom_seg.write_dicom_seg",
        lambda cfg, regions, datasets, out_path, **kwargs: written.update(kwargs),
    )
    _patch_frame_helpers(monkeypatch)

    result = clinical_jobs._export_dicom_seg(
        fixture["job"],
        fixture["preprocess_result"],
        fixture["ingest_result"],
        fixture["clinical_settings"],
        fixture["job_dir"],
        cfg=None,
    )

    assert written["verdict"] == "proceed_with_caution"
    assert written["software_version"] == "0123456789ab-modified"
    # 3 mm3 voxels: WT holds all three classes, TC classes 1 and 3, ET class 3.
    assert result.native_volumes_mm3 == pytest.approx({"WT": 9.0, "TC": 6.0, "ET": 3.0})


def test_validate_dicom_seg_cfg_rejects_over_length_caution_description() -> None:
    cfg = _fake_dicom_seg_cfg()
    cfg.clinical.dicom_seg.series_description_after_caution = "x" * 55  # 65 with the prefix
    with pytest.raises(ValueError, match="65"):
        clinical_jobs._validate_dicom_seg_cfg(cfg)


def test_rehydrate_deletes_leftover_uploads_only(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    root = clinical_jobs.jobs.job_root(settings)
    leftover = root / "upload-abc123.zip.part"
    kept = [root / "study.zip", root / "upload-abc.zip", root / "job1" / "upload-x.zip.part"]
    for path in (leftover, *kept):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    clinical_jobs.rehydrate_clinical_jobs(settings)

    assert not leftover.exists()
    assert all(path.exists() for path in kept)


# --- DICOM SR (the report's volumes) ------------------------------------------


def _write_fake_report(job_dir: Path, case_id: str) -> Path:
    path = job_dir / "report" / f"{case_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"clinical": {"marker": case_id}}))
    return path


def _record_sr_writes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replaces the SR writer; returns its call log."""
    calls: list[dict[str, Any]] = []

    def _write(cfg, clinical_block, source_datasets, out_path, seg_path=None):
        calls.append(
            {
                "block": clinical_block,
                "datasets": list(source_datasets),
                "out_path": out_path,
                "seg_path": seg_path,
            }
        )
        return out_path

    monkeypatch.setattr("neurovision.reporting.dicom_sr.write_measurement_report", _write)
    return calls


def _call_export_sr(
    fixture: dict[str, object], cfg: object, report_path: Path | None, seg_export: object
) -> Path | None:
    return clinical_jobs._export_dicom_sr(
        fixture["job"],
        report_path,
        fixture["preprocess_result"],
        fixture["ingest_result"],
        fixture["job_dir"],
        cfg,
        seg_export,
    )


def _sr_cfg(enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(clinical=SimpleNamespace(dicom_sr=SimpleNamespace(enabled=enabled)))


def test_export_dicom_sr_takes_the_reports_block_and_the_headers_already_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    job, job_dir = fixture["job"], fixture["job_dir"]
    calls = _record_sr_writes(monkeypatch)
    collected: list[str] = []
    monkeypatch.setattr(
        clinical_jobs, "_collect_source_datasets", lambda *a: collected.append("x") or []
    )
    seg_path = job_dir / "dicom_seg" / "s.dcm"
    seg_export = clinical_jobs.SegExport(seg_path, None, None, ("header",))

    written = _call_export_sr(
        fixture, _sr_cfg(), _write_fake_report(job_dir, job.case_id), seg_export
    )

    assert written == job_dir / "dicom_sr" / f"{job.case_id}.dcm"
    assert calls == [
        {
            "block": {"marker": job.case_id},
            "datasets": ["header"],
            "out_path": written,
            "seg_path": seg_path,
        }
    ]
    assert collected == []
    assert "header" not in repr(seg_export)  # headers hold patient data


def test_export_dicom_sr_reads_the_headers_itself_if_the_segmentation_did_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    job, job_dir = fixture["job"], fixture["job_dir"]
    calls = _record_sr_writes(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(
        clinical_jobs,
        "_collect_source_datasets",
        lambda raw_dir, uid: asked.append(uid) or ["collected"],
    )
    seg_export = clinical_jobs.SegExport(None, "it failed", None)

    _call_export_sr(fixture, _sr_cfg(), _write_fake_report(job_dir, job.case_id), seg_export)

    assert asked == [fixture["series_uid"]]
    assert calls[0]["datasets"] == ["collected"] and calls[0]["seg_path"] is None


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("off", "switched off"),
        ("no_block", "switched off"),
        ("no_report", "no report"),
        ("no_files", "no source series"),
        ("no_plan", "no source series"),
    ],
)
def test_export_dicom_sr_says_why_it_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
    reason: str,
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    job, job_dir = fixture["job"], fixture["job_dir"]
    calls = _record_sr_writes(monkeypatch)
    monkeypatch.setattr(clinical_jobs, "_collect_source_datasets", lambda *a: [])
    cfg = _sr_cfg(enabled=case != "off")
    if case == "no_block":
        cfg = SimpleNamespace(clinical=SimpleNamespace())
    report = None if case == "no_report" else _write_fake_report(job_dir, job.case_id)
    if case == "no_plan":
        fixture["preprocess_result"] = SimpleNamespace(plan=None)

    with caplog.at_level(logging.INFO, logger=clinical_jobs.logger.name):
        written = _call_export_sr(fixture, cfg, report, None)

    assert written is None and calls == []
    assert any(reason in r.message and r.levelno == logging.INFO for r in caplog.records)


def test_run_clinical_job_writes_the_sr_after_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)
    job_dir = clinical_jobs.jobs.job_root(settings) / job.job_id
    monkeypatch.setattr("neurovision.reporting.dicom_seg.write_dicom_seg", lambda *a, **kw: None)
    monkeypatch.setattr(
        clinical_jobs,
        "_generate_report",
        lambda *args: _write_fake_report(job_dir, job.case_id),
    )
    calls = _record_sr_writes(monkeypatch)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done" and result.stage == "done"
    assert [c["out_path"] for c in calls] == [job_dir / "dicom_sr" / f"{job.case_id}.dcm"]
    assert calls[0]["datasets"] == ["dataset_a"]


def test_run_clinical_job_failing_sr_never_fails_the_job_or_logs_its_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)
    job_dir = clinical_jobs.jobs.job_root(settings) / job.job_id
    monkeypatch.setattr("neurovision.reporting.dicom_seg.write_dicom_seg", lambda *a, **kw: None)
    monkeypatch.setattr(
        clinical_jobs,
        "_generate_report",
        lambda *args: _write_fake_report(job_dir, job.case_id),
    )

    # Put together here, so the name is in the message and not in the source line logged.
    message = "bad value " + "^".join(("Doe", "Jane"))

    def _fail(*args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr("neurovision.reporting.dicom_sr.write_measurement_report", _fail)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "done" and result.error is None
    errors = [r for r in caplog.records if "DICOM SR could not be written" in r.getMessage()]
    assert len(errors) == 1 and errors[0].levelno == logging.ERROR
    assert "RuntimeError" in errors[0].getMessage()
    assert "Doe" not in caplog.text


def test_run_clinical_job_refused_writes_no_sr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    _wire_dicom_seg_chain(monkeypatch, tmp_path)
    monkeypatch.setattr(
        clinical_jobs,
        "run_gatekeeper",
        lambda cfg, signals: GateDecision(decision=Decision.REFUSE, verdicts=()),
    )
    calls = _record_sr_writes(monkeypatch)

    result = clinical_jobs.run_clinical_job(settings, job.job_id)

    assert result.state == "refused" and calls == []
    assert not (clinical_jobs.jobs.job_root(settings) / job.job_id / "dicom_sr").exists()


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ('{"sequences_without_skull": ["t1ce"]}', "not needed: the images arrived without a skull"),
        ('{"sequences_without_skull": []}', "HD-BET, mode fast, test-time augmentation off"),
        ("not json", "HD-BET, mode fast, test-time augmentation off"),
        (None, "HD-BET, mode fast, test-time augmentation off"),  # jobs from before the record
    ],
)
def test_the_report_says_when_the_skull_was_already_gone(
    tmp_path: Path, record: str | None, expected: str
) -> None:
    if record is not None:
        (tmp_path / clinical_jobs.BRAIN_MASK_RECORD).write_text(record)
    settings = SimpleNamespace(brain_extraction=True, hd_bet_mode="fast", hd_bet_tta=False)
    assert clinical_jobs._brain_step(settings, tmp_path) == expected
    settings.brain_extraction = False
    assert clinical_jobs._brain_step(settings, tmp_path) == "off"
