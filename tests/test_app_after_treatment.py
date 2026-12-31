"""Tests for the second model: scans taken after surgery or radiotherapy.

Synthetic and CPU-only. The nnU-Net is a fake that returns logits with known
cubes, so no network, weights or download is involved; everything around it
(files, post-processing, gate, report, routes) is the real code.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from app.backend import after_treatment, api, clinical_jobs, config, inference, jobs
from fastapi.testclient import TestClient

from neurovision.inference import nnunet_model
from neurovision.inference.gatekeeper import Decision, GateDecision, GateSignals
from neurovision.inference.input_qc import Finding, InputQCReport, Severity
from neurovision.reporting.clinical_block import ratio_volume_intervals, volumes_part
from neurovision.reporting.visit_change import compare_visits
from tests.test_app_clinical_jobs import (
    _build_export_dicom_seg_fixture,
    _fake_ingest_study_all_roles,
    _fake_load_volume_infos,
    _fake_preprocess_clinical_study,
    _fake_run_input_qc,
    _FakeAtlas,
    _FakeKnowledge,
    _patch_anatomy_loaders,
    _patch_frame_helpers,
    _valid_study_zip,
)
from tests.test_dicom_seg import _make_source_datasets, _written_seg
from tests.test_dicom_sr import _walk

SHAPE = (12, 12, 12)
WEIGHTS = b"after-treatment weights"
NOTICE_START = "This scan is from after treatment."


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NVX_JOB_DIR", str(tmp_path / "jobs"))
    checkpoint = tmp_path / "neurovision.pt"
    checkpoint.write_bytes(b"neurovision weights")
    monkeypatch.setenv("NVX_CLINICAL_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("NVX_CLINICAL_OVERLAP", raising=False)
    # `.venv` has no nnunetv2; the network is faked anyway.
    monkeypatch.setattr(after_treatment, "_nnunet_installed", lambda: True)
    clinical_jobs._CLINICAL_JOBS.clear()
    config.get_settings.cache_clear()
    yield
    clinical_jobs._CLINICAL_JOBS.clear()
    config.get_settings.cache_clear()


def _model_folder(tmp_path: Path, cavity: bool = True) -> Path:
    """An nnU-Net folder with just enough in it to pass the checks."""
    folder = tmp_path / "nnunet"
    (folder / "fold_all").mkdir(parents=True, exist_ok=True)
    labels = {
        "background": 0,
        "whole tumor": [1, 2, 3],
        "tumor core": [2, 3],
        "enhancing tumor": [3],
    }
    order = [1, 2, 3]
    if cavity:
        labels["resection cavity"], order = [4], [1, 2, 3, 4]
    (folder / "dataset.json").write_text(
        json.dumps({"labels": labels, "regions_class_order": order})
    )
    (folder / "plans.json").write_text("{}")
    (folder / "fold_all" / "checkpoint_final.pth").write_bytes(WEIGHTS)
    return folder


def _fits_file(tmp_path: Path, **overrides: object) -> Path:
    """A `tool_fits.json` for the fake model, in the analysis script's format."""
    fit = {"q_lo": -0.05, "q_hi": 0.1, "level": 0.9}
    payload = {
        "scale": "ln(v + 0.5 cm3)",
        "level": 0.9,
        "prior_treatment": "yes",
        "model": "nnunet_prepost",
        "checkpoint_sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        "window_overlap": 0.5,
        "caveat": "Set on one hospital.",
        "single": {"WT": {**fit, "n": 7}, "TC": {**fit, "n": 5}, "ET": {**fit, "n": 6}},
        "change": dict.fromkeys(("WT", "TC", "ET"), {**fit, "n": 4}),
    }
    payload.update(overrides)
    path = tmp_path / "tool_fits.json"
    path.write_text(json.dumps(payload))
    return path


def _configure(monkeypatch: pytest.MonkeyPatch, **after: object) -> None:
    """Changes keys of `clinical.after_treatment` in every config composed from now on."""
    composed = _REAL_COMPOSE()  # once: composing is the slow part of these tests

    def _compose():
        cfg = copy.deepcopy(composed)
        for key, value in after.items():
            cfg.clinical.after_treatment[key] = value
        return cfg

    monkeypatch.setattr(clinical_jobs, "_compose_clinical_cfg", _compose)


_REAL_COMPOSE = clinical_jobs._compose_clinical_cfg


def _switch_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cavity: bool = True, **more: object
) -> Path:
    folder = _model_folder(tmp_path, cavity)
    values = {
        "enabled": True,
        "model_folder": str(folder),
        "checkpoint_sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        "fits": str(_fits_file(tmp_path)),
    }
    _configure(monkeypatch, **{**values, **more})
    return folder


def _fake_logits(n_channels: int) -> np.ndarray:
    """WT 6x6x6, TC = ET 4x4x4, and a 6x6x3 cavity whose first slice overlaps the WT cube."""
    logits = np.full((n_channels, *SHAPE), -12.0, dtype=np.float16)
    logits[0, 2:6, 2:6, 2:6] = 8.0  # ET
    logits[1, 2:6, 2:6, 2:6] = 8.0  # TC
    logits[2, 1:7, 1:7, 1:7] = 8.0  # WT
    if n_channels == 4:
        logits[3, 1:7, 1:7, 6:9] = 8.0
    return logits


def _fake_nnunet(monkeypatch: pytest.MonkeyPatch, n_channels: int = 4) -> list[dict]:
    calls: list[dict] = []

    def _load(model_folder, device, mirroring=True):
        calls.append({"folder": Path(model_folder), "device": device.type, "mirroring": mirroring})
        return SimpleNamespace(n_channels=n_channels)

    def _predict(model, image):
        assert image.shape == (4, *SHAPE)
        return _fake_logits(n_channels)

    monkeypatch.setattr(nnunet_model, "load_nnunet", _load)
    monkeypatch.setattr(nnunet_model, "predict_logits", _predict)
    return calls


def _never(name: str):
    def _raise(*args, **kwargs):
        raise AssertionError(f"{name} must not be called for this study")

    return _raise


def _wire_pipeline(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fakes E1-E3, preprocessing, the atlas and the DICOM export. Returns E2's call log."""
    calls: list[int] = []

    def _preprocess_study(cfg, inputs, out_dir=None):
        calls.append(1)
        return _fake_preprocess_clinical_study(cfg, inputs, out_dir)

    def _preprocess_case(case, out_dir, **kwargs):
        case_dir = out_dir / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        np.save(case_dir / "image.npy", np.zeros((4, *SHAPE), dtype=np.float16))
        meta = {
            "cropped_shape": list(SHAPE),
            "original_shape": list(SHAPE),
            "bbox": [[0, n] for n in SHAPE],
            "spacing": [1.0, 1.0, 1.0],
            "affine": np.eye(4).tolist(),
        }
        (case_dir / "meta.json").write_text(json.dumps(meta))

    monkeypatch.setattr(clinical_jobs, "ingest_study", _fake_ingest_study_all_roles)
    monkeypatch.setattr(clinical_jobs, "load_volume_infos", _fake_load_volume_infos)
    monkeypatch.setattr(clinical_jobs, "run_input_qc", _fake_run_input_qc)
    monkeypatch.setattr(clinical_jobs, "preprocess_clinical_study", _preprocess_study)
    monkeypatch.setattr(clinical_jobs, "preprocess_case", _preprocess_case)
    monkeypatch.setattr(
        clinical_jobs,
        "_export_dicom_seg",
        lambda *args: clinical_jobs.SegExport(None, "not in this test", None),
    )

    _patch_anatomy_loaders(monkeypatch, atlas=_FakeAtlas(SHAPE), knowledge=_FakeKnowledge())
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
        "localize.eloquent_union_mask": lambda *a: np.zeros(SHAPE, dtype=bool),
        "localize.distance_to_eloquent": lambda *a, **kw: float("nan"),
        "involvement.involvement_profile": lambda *a, **kw: None,
        "localize.atlas_for_case": lambda *a, **kw: (None, None),
    }.items():
        monkeypatch.setattr(f"neurovision.anatomy.{name}", fake)
    return calls


def _fake_neurovision(monkeypatch: pytest.MonkeyPatch) -> None:
    """`neurovision`'s segmentation, Grad-CAM and QC model, faked."""

    def _segment(settings, case_id, *, save_logits=False, progress=None):
        logits_path = inference.cached_logits_path(settings, case_id)
        logits_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(logits_path, _fake_logits(3))
        classes = np.zeros(SHAPE, dtype=np.uint8)
        classes[1:7, 1:7, 1:7] = 2
        np.save(inference.cached_prediction_path(settings, case_id), classes)

    monkeypatch.setattr(inference, "segment_case", _segment)
    monkeypatch.setattr(inference, "explain_case", lambda *a, **kw: None)
    monkeypatch.setattr(clinical_jobs, "_load_qc_model_and_cfg", lambda path: (None, None))
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: Path("/nowhere/fit.json"))
    monkeypatch.setattr(
        clinical_jobs,
        "run_gatekeeper",
        lambda cfg, signals: GateDecision(decision=Decision.PROCEED, verdicts=()),
    )


def _run(
    prior_treatment: str, age: float = 50.0, diagnosis: str = "glioma"
) -> clinical_jobs.ClinicalJob:
    settings = config.get_settings()
    job = clinical_jobs.create_clinical_job(
        settings,
        _valid_study_zip(),
        entered_age_years=age,
        prior_treatment=prior_treatment,
        diagnosis=diagnosis,
    )
    return clinical_jobs.run_clinical_job(settings, job.job_id)


def _job_dir(job: clinical_jobs.ClinicalJob) -> Path:
    return jobs.job_root(config.get_settings()) / job.job_id


def _report(job: clinical_jobs.ClinicalJob) -> dict:
    return json.loads((_job_dir(job) / "report" / f"{job.case_id}.json").read_text())


def _forbid_neurovision_parts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Makes `neurovision`'s own steps fail. Returns the Grad-CAM calls made.

    Grad-CAM failures are swallowed by the job, so those are recorded instead.
    """
    explained: list[str] = []
    monkeypatch.setattr(inference, "explain_case", lambda s, c, region: explained.append(region))
    for target, name in (
        (inference, "segment_case"),
        (clinical_jobs, "_load_qc_model_and_cfg"),
        (clinical_jobs, "_load_conformal_fitted_thresholds"),
        (clinical_jobs, "_live_predicted_dice"),
        (clinical_jobs, "_live_conformal_band_width"),
    ):
        monkeypatch.setattr(target, name, _never(name))
    return explained


def _run_after_treatment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **switch: object
) -> tuple[clinical_jobs.ClinicalJob, list[dict]]:
    n_channels = 4 if switch.get("cavity", True) else 3
    _switch_on(monkeypatch, tmp_path, **switch)
    _wire_pipeline(monkeypatch)
    explained = _forbid_neurovision_parts(monkeypatch)
    loads = _fake_nnunet(monkeypatch, n_channels)
    job = _run("yes")
    assert explained == []
    return job, loads


# --- switched off --------------------------------------------------------------


def test_shipped_config_has_the_second_model_off() -> None:
    at_cfg = _REAL_COMPOSE().clinical.after_treatment
    assert (at_cfg.enabled, at_cfg.checkpoint_sha256, at_cfg.model) == (
        False,
        None,
        "nnunet_prepost",
    )
    assert at_cfg.notice.startswith(NOTICE_START)


def test_off_a_treated_study_is_refused_with_the_same_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preprocessed = _wire_pipeline(monkeypatch)
    monkeypatch.setattr(nnunet_model, "load_nnunet", _never("load_nnunet"))

    job = _run("yes")

    assert (job.state, job.stage) == ("refused", "input_qc (pre-preprocessing)")
    assert job.error == (
        "Gatekeeper refused: prior_treatment: This scan was marked as taken after surgery or "
        "radiotherapy. The model has only learned scans from before treatment, so its outline "
        "cannot be trusted here."
    )
    assert job.segmentation_model == "neurovision"
    assert preprocessed == [] and not (_job_dir(job) / "cache").exists()


# --- switched on: the run ------------------------------------------------------


def test_on_a_treated_study_runs_the_second_model_and_is_cautioned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, loads = _run_after_treatment(monkeypatch, tmp_path)

    assert (job.state, job.error) == ("done", None)
    assert job.segmentation_model == "nnunet_prepost"
    assert loads == [{"folder": tmp_path / "nnunet", "device": "cpu", "mirroring": True}]

    cache = _job_dir(job) / "cache"
    assert not (cache / "neurovision").exists()
    model_cache = cache / "nnunet_prepost"
    classes = np.load(model_cache / f"{job.case_id}.npy")
    cavity = np.load(model_cache / "cavity" / f"{job.case_id}.npy")
    logits = np.load(model_cache / "logits" / f"{job.case_id}.npy")
    assert logits.dtype == np.float16 and cavity.dtype == np.uint8 and classes.dtype == np.uint8
    # Cavity wins the 36 voxels it shares with the WT cube: 216 - 36 = 180 left.
    assert [(classes == c).sum() for c in (1, 2, 3)] == [0, 180 - 64, 64]
    assert cavity.sum() == 108
    assert not ((cavity > 0) & (classes > 0)).any()

    gate = job.gatekeeper_decision
    assert gate["decision"] == "proceed_with_caution"
    verdicts = {v["signal"]: v for v in gate["verdicts"]}
    notice = verdicts["prior_treatment"]
    assert (notice["decision"], notice["enabled"]) == ("proceed_with_caution", True)
    assert notice["message"] == _REAL_COMPOSE().clinical.after_treatment.notice
    for signal in ("predicted_dice", "conformal_band", "ood_score"):
        assert verdicts[signal]["enabled"] is False
        assert verdicts[signal]["decision"] == "proceed"
        assert verdicts[signal]["message"] == "Not available for scans after treatment."


def test_on_report_has_cavity_ranges_and_names_the_second_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _ = _run_after_treatment(monkeypatch, tmp_path)
    block = _report(job)["clinical"]

    volumes = block["volumes"]
    assert volumes["cavity_mm3"] == 108.0
    assert {r: v["mm3"] for r, v in volumes["regions"].items()} == {"WT": 180, "TC": 64, "ET": 64}
    # ln(v + 0.5 cm3) - 0.05 .. + 0.1, by hand.
    for region, cm3 in (("WT", 0.180), ("ET", 0.064)):
        expected = [((cm3 + 0.5) * math.exp(q) - 0.5) * 1000 for q in (-0.05, 0.1)]
        assert volumes["regions"][region]["range_mm3"] == pytest.approx(expected)
    described = volumes["range"]
    assert (described["method"], described["fit"]) == ("ratio", "after_treatment")
    assert (described["n_patients"], described["sources"]) == (5, ["MU-Glioma-Post"])
    assert described["caveat"] == "Set on one hospital."
    assert described["statement"].startswith("In 9 of 10 patients like those used to set it")
    assert volumes["no_range_reason"] is None

    software = block["software"]
    assert software["model"] == "nnunet_prepost"
    assert software["checkpoint_sha256"] == hashlib.sha256(WEIGHTS).hexdigest()
    assert software["window_overlap"] == 0.5
    assert "nnunetv2" in software["libraries"]

    assert [r["signal"] for r in block["gate"]["reasons"]] == ["prior_treatment"]
    assert block["study"]["prior_treatment"] == "yes"


@pytest.mark.parametrize(
    "broken, reason",
    [
        ("no_fits", "No volume range has been set"),
        ("missing_file", "No volume range has been set"),
        ("other_weights", "another version or setting"),
        ("no_weights_named", "another version or setting"),
        ("other_model", "another version or setting"),
        ("other_overlap", "another version or setting"),
        ("no_mirroring", "another version or setting"),
        ("open_end", "could not be computed"),
    ],
)
def test_on_no_range_unless_the_fits_belong_to_this_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str, reason: str
) -> None:
    open_fit = {r: {"q_lo": "-inf", "q_hi": 0.1, "level": 0.9, "n": 2} for r in ("WT", "TC", "ET")}
    switch: dict[str, object] = {}
    changes = {
        "other_weights": {"checkpoint_sha256": "0" * 64},
        "no_weights_named": {"checkpoint_sha256": None},
        "other_model": {"model": "nnunet_gatea"},
        "other_overlap": {"window_overlap": 0.25},
        "open_end": {"single": open_fit},
    }
    if broken == "no_fits":
        switch["fits"] = None
    elif broken == "missing_file":
        switch["fits"] = str(tmp_path / "nowhere.json")
    elif broken == "no_mirroring":
        switch["mirroring"] = False
    else:
        (tmp_path / "other").mkdir()
        switch["fits"] = str(_fits_file(tmp_path / "other", **changes[broken]))

    job, _ = _run_after_treatment(monkeypatch, tmp_path, **switch)

    volumes = _report(job)["clinical"]["volumes"]
    assert job.state == "done"
    assert volumes["range"] is None
    assert reason in volumes["no_range_reason"]
    assert volumes["cavity_mm3"] == 108.0


def test_on_ranges_do_not_follow_neurovisions_switch_and_need_a_known_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _switch_on(monkeypatch, tmp_path)
    at_cfg = clinical_jobs._compose_clinical_cfg()
    assert at_cfg.clinical.volume_interval.enabled is False  # ranges appear all the same
    settings = clinical_jobs.clinical_segmentation_settings(tmp_path, tmp_path, "nnunet_prepost")
    reported = {"WT": 180.0, "TC": 64.0, "ET": 64.0}

    intervals, reason = after_treatment.volume_ranges(
        at_cfg.clinical.after_treatment, settings, reported, 50.0, 18.0
    )
    assert reason is None and intervals is not None
    intervals, reason = after_treatment.volume_ranges(
        at_cfg.clinical.after_treatment, settings, reported, None, 18.0
    )
    assert intervals is None and "age is not known" in reason


def test_saved_logits_say_no_tumour_inside_the_cavity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As `scripts/severity_ladder.py` scores the model: same threshold, same precision."""
    job, _ = _run_after_treatment(monkeypatch, tmp_path)
    cache = _job_dir(job) / "cache"
    settings = clinical_jobs.clinical_segmentation_settings(
        _job_dir(job) / "prep", cache, job.segmentation_model
    )
    raw = _fake_logits(4)
    cavity = raw[3] >= 0

    saved = np.load(inference.cached_logits_path(settings, job.case_id))

    assert saved.dtype == np.float16 and cavity.any()
    assert (saved[:, cavity] == np.float16(-13.8155)).all()
    np.testing.assert_array_equal(saved[:, ~cavity], raw[:3].astype(np.float16)[:, ~cavity])


def test_on_a_model_without_a_cavity_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _ = _run_after_treatment(monkeypatch, tmp_path, cavity=False)

    assert job.state == "done"
    assert not (_job_dir(job) / "cache" / "nnunet_prepost" / "cavity").exists()
    volumes = _report(job)["clinical"]["volumes"]
    assert volumes["cavity_mm3"] is None
    assert volumes["regions"]["WT"]["mm3"] == 216.0


def test_second_model_result_is_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job, loads = _run_after_treatment(monkeypatch, tmp_path)
    cfg = clinical_jobs._compose_clinical_cfg()
    settings = clinical_jobs.clinical_segmentation_settings(
        _job_dir(job) / "prep", _job_dir(job) / "cache", job.segmentation_model
    )

    inference.segment_case_nnunet(settings, job.case_id, cfg, checkpoint_sha256="unused")

    assert len(loads) == 1


def test_weights_are_checked_again_right_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _switch_on(monkeypatch, tmp_path)
    loads = _fake_nnunet(monkeypatch)
    settings = clinical_jobs.clinical_segmentation_settings(
        tmp_path / "prep", tmp_path / "cache", "nnunet_prepost"
    )
    (tmp_path / "prep" / "case").mkdir(parents=True)
    np.save(tmp_path / "prep" / "case" / "image.npy", np.zeros((4, *SHAPE)))
    (folder / "fold_all" / "checkpoint_final.pth").write_bytes(b"swapped during preprocessing")

    with pytest.raises(RuntimeError, match="not the ones named"):
        inference.segment_case_nnunet(
            settings,
            "case",
            clinical_jobs._compose_clinical_cfg(),
            checkpoint_sha256=hashlib.sha256(WEIGHTS).hexdigest(),
        )
    assert loads == []


@pytest.mark.parametrize(
    "broken, words",
    [
        ("no_folder", "its folder is missing"),
        ("no_plans", "its folder is incomplete"),
        ("no_checkpoint", "its weights file is missing"),
        ("no_hash", "no checksum is set"),
        ("wrong_hash", "not the one named"),
        ("wrong_labels", "do not describe the expected outputs"),
        ("name_taken", "its name in the configuration"),
        ("no_package", "nnunetv2 package is not installed"),
    ],
)
def test_on_but_unusable_fails_before_any_work_and_never_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str, words: str
) -> None:
    more: dict[str, object] = {}
    if broken == "no_folder":
        more["model_folder"] = str(tmp_path / "nowhere")
    elif broken == "no_hash":
        more["checkpoint_sha256"] = None
    elif broken == "wrong_hash":
        more["checkpoint_sha256"] = "0" * 64
    elif broken == "name_taken":
        more["model"] = "neurovision"
    folder = _switch_on(monkeypatch, tmp_path, **more)
    if broken == "no_plans":
        (folder / "plans.json").unlink()
    elif broken == "no_checkpoint":
        (folder / "fold_all" / "checkpoint_final.pth").unlink()
    elif broken == "wrong_labels":
        (folder / "dataset.json").write_text(json.dumps({"labels": {"background": 0}}))
    elif broken == "no_package":
        monkeypatch.setattr(after_treatment, "_nnunet_installed", lambda: False)
    preprocessed = _wire_pipeline(monkeypatch)
    _forbid_neurovision_parts(monkeypatch)
    monkeypatch.setattr(nnunet_model, "load_nnunet", _never("load_nnunet"))

    job = _run("yes")

    assert (job.state, job.stage) == ("failed", "input_qc (pre-preprocessing)")
    assert words in job.error and job.error.endswith("Nothing was segmented.")
    assert str(tmp_path) not in job.error
    assert preprocessed == [] and not (_job_dir(job) / "cache").exists()
    assert clinical_jobs.after_treatment_available() is False


def test_on_a_child_is_still_refused_and_only_for_the_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _switch_on(monkeypatch, tmp_path)
    preprocessed = _wire_pipeline(monkeypatch)

    job = _run("yes", age=9.0)

    assert job.state == "refused" and preprocessed == []
    assert [v["signal"] for v in job.gatekeeper_decision["verdicts"]] == ["intended_use"]


def test_gate_keeps_a_refusal_and_does_not_change_the_config() -> None:
    cfg = _REAL_COMPOSE()
    before = copy.deepcopy(cfg)
    refused = InputQCReport(
        verdict=Severity.REFUSE,
        findings=(Finding("check", Severity.REFUSE, "bad scan", {}),),
    )
    signals = GateSignals(input_qc=refused, patient_age_years=50.0, prior_treatment="yes")

    decision = after_treatment.with_notice(
        clinical_jobs.run_gatekeeper(after_treatment.gate_config(cfg), signals), "notice"
    )

    assert decision.decision is Decision.REFUSE
    assert [v.signal for v in decision.refusals()] == ["input_qc"]
    assert cfg == before


# --- switched on: studies that stay with neurovision ---------------------------


@pytest.mark.parametrize("answer", ["none", "unknown"])
def test_on_other_studies_are_processed_exactly_as_with_the_switch_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    _wire_pipeline(monkeypatch)
    _fake_neurovision(monkeypatch)
    monkeypatch.setattr(nnunet_model, "load_nnunet", _never("load_nnunet"))
    off = _run(answer)
    _switch_on(monkeypatch, tmp_path)
    on = _run(answer)

    assert off.state == on.state == "done"
    assert off.segmentation_model == on.segmentation_model == "neurovision"
    assert off.gatekeeper_decision == on.gatekeeper_decision
    files = {}
    for job in (off, on):
        root = _job_dir(job) / "cache"
        files[job.job_id] = {
            str(p.relative_to(root)).replace(job.case_id, "ID"): p.read_bytes()
            for p in sorted(root.rglob("*.npy"))
        }
    assert files[off.job_id] == files[on.job_id] and len(files[on.job_id]) == 2
    blocks = [_report(job)["clinical"] for job in (off, on)]
    assert blocks[0] == blocks[1]
    assert blocks[0]["volumes"]["cavity_mm3"] is None
    assert blocks[0]["software"]["model"] == "neurovision"
    assert "nnunetv2" not in blocks[0]["software"]["libraries"]


def test_old_job_file_rehydrates_as_neurovision(tmp_path: Path) -> None:
    settings = config.get_settings()
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job_json = _job_dir(job) / "job.json"
    data = json.loads(job_json.read_text())
    del data["segmentation_model"]
    job_json.write_text(json.dumps(data))
    clinical_jobs._CLINICAL_JOBS.clear()

    assert clinical_jobs.rehydrate_clinical_jobs(settings) == 1
    assert clinical_jobs.get_clinical_job(job.job_id).segmentation_model == "neurovision"


# --- routes and report -----------------------------------------------------------


def _client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api.clinical_jobs, "start_clinical_job", lambda settings, job_id: None)
    return TestClient(api.create_app(), base_url="http://localhost")


def test_routes_of_an_after_treatment_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job, _ = _run_after_treatment(monkeypatch, tmp_path)
    client = _client(monkeypatch)
    base = f"/api/clinical/jobs/{job.job_id}"

    assert client.get(base).json()["segmentation_model"] == "nnunet_prepost"
    mask = client.get(f"{base}/mask/prediction")
    cavity = client.get(f"{base}/mask/cavity")
    assert mask.status_code == cavity.status_code == 200
    assert cavity.headers["x-volume-shape"] == "12,12,12"
    assert cavity.headers["x-volume-dtype"] == "uint8"
    values = np.frombuffer(cavity.content, dtype=np.uint8)
    assert (values.size, values.sum(), values.max()) == (12**3, 108, 1)
    assert client.get(f"{base}/uncertainty").status_code == 200
    for path in ("gradcam/WT", "gradcam/TC", "conformal-band/WT"):
        response = client.get(f"{base}/{path}")
        assert response.status_code == 404
        assert response.json() == {"detail": "Not available for scans after treatment."}
    markdown = client.get(f"{base}/report/markdown").text
    assert "Resection cavity (not tumour): 0.1 cm³" in markdown

    # Switching the model off later does not lose a finished study's files.
    _configure(monkeypatch, enabled=False)
    assert client.get(f"{base}/mask/prediction").status_code == 200
    assert client.get(f"{base}/mask/cavity").status_code == 200


def test_health_and_cavity_route_without_the_second_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _wire_pipeline(monkeypatch)
    _fake_neurovision(monkeypatch)
    job = _run("none")
    client = _client(monkeypatch)

    assert client.get("/api/health").json()["after_treatment_available"] is False
    response = client.get(f"/api/clinical/jobs/{job.job_id}/mask/cavity")
    assert response.status_code == 404
    markdown = client.get(f"/api/clinical/jobs/{job.job_id}/report/markdown").text
    assert "Resection cavity (not tumour)" not in markdown

    _switch_on(monkeypatch, tmp_path)
    assert client.get("/api/health").json()["after_treatment_available"] is True


def test_health_survives_a_broken_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clinical_jobs, "_compose_clinical_cfg", _never("compose"))
    assert clinical_jobs.after_treatment_available() is False


def test_two_after_treatment_studies_compare_with_error_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, _ = _run_after_treatment(monkeypatch, tmp_path)
    earlier = _report(job)["clinical"]
    later = copy.deepcopy(earlier)
    earlier["study"].update(patient_id="P1", study_date="2026-01-01", study_uid="1.1")
    later["study"].update(patient_id="P1", study_date="2026-04-01", study_uid="1.2")
    later["volumes"]["regions"]["WT"]["mm3"] = 1800.0
    visits = [{"job_id": "a", "clinical": earlier}, {"job_id": "b", "clinical": later}]
    fits = json.loads((tmp_path / "tool_fits.json").read_text())

    result = compare_visits(*visits, fits, "unused")
    without = compare_visits(*visits, None, "No fits.")

    assert result["regions"]["WT"]["reading"] == "larger"
    assert result["regions"]["ET"]["reading"] == "within_error"
    assert result["no_error_reason"] is None
    assert without["error"] is None and without["no_error_reason"] == "No fits."
    assert not any("different versions" in caution for caution in result["cautions"])


# --- ranges, on their own ------------------------------------------------------


def _fits(**single: object) -> dict:
    fit = {"q_lo": 0.1, "q_hi": 0.2, "level": 0.9, "n": 4, **single}
    return {
        "scale": "ln(v + 0.5 cm3)",
        "level": 0.9,
        "prior_treatment": "yes",
        "caveat": "one hospital",
        "single": {"WT": fit},
    }


def test_ratio_range_is_widened_to_contain_the_reported_volume() -> None:
    # Both corrections are upward, so the raw range starts above the reported 1000 mm3.
    intervals = ratio_volume_intervals({"WT": 1000.0}, _fits())
    low, high = intervals.ranges["WT"]
    assert low == 1000.0
    assert high == pytest.approx((1.5 * math.exp(0.2) - 0.5) * 1000)
    part = volumes_part({"WT": 1000.0, "TC": 0.0, "ET": 0.0}, None, "none")
    assert part["cavity_mm3"] is None


@pytest.mark.parametrize(
    "fits",
    [
        _fits(q_hi="inf"),
        _fits(q_lo=0.3),
        _fits(level=0.8),
        {**_fits(), "scale": "cm3"},
        {**_fits(), "prior_treatment": "none"},
        {**_fits(), "caveat": " "},
    ],
)
def test_ratio_range_refuses_a_file_that_does_not_fit(fits: dict) -> None:
    with pytest.raises(ValueError):
        ratio_volume_intervals({"WT": 1000.0}, fits)


# --- the DICOM segmentation names the model that drew it ---------------------------


@pytest.mark.parametrize("model", ["neurovision", "nnunet_prepost"])
def test_export_names_the_model_that_drew_the_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    fixture = _build_export_dicom_seg_fixture(tmp_path)
    job = fixture["job"]
    if model != "neurovision":
        classes = np.load(
            inference.cached_prediction_path(fixture["clinical_settings"], job.case_id)
        )
        job.segmentation_model = model
        fixture["clinical_settings"] = clinical_jobs.clinical_segmentation_settings(
            fixture["job_dir"] / "prep", fixture["job_dir"] / "cache", model
        )
        path = inference.cached_prediction_path(fixture["clinical_settings"], job.case_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, classes)
    written: dict = {}

    def _write(cfg, regions, source_datasets, out_path, **facts):
        written.update(facts, name=cfg.clinical.dicom_seg.manufacturer_model_name)
        return out_path

    monkeypatch.setattr(
        "neurovision.data.clinical_resample.resample_mask_to_source",
        lambda *a, **kw: fixture["preprocess_result"].outputs["t1ce"],
    )
    monkeypatch.setattr("neurovision.reporting.dicom_seg.write_dicom_seg", _write)
    monkeypatch.setattr(clinical_jobs, "_collect_source_datasets", lambda *a: ["dataset"])
    _patch_frame_helpers(monkeypatch)
    cfg = _REAL_COMPOSE()

    clinical_jobs._export_dicom_seg(
        job,
        fixture["preprocess_result"],
        fixture["ingest_result"],
        fixture["clinical_settings"],
        fixture["job_dir"],
        cfg,
    )

    configured = cfg.clinical.dicom_seg.manufacturer_model_name
    assert "dual-encoder" in configured  # the caller's config is left alone
    if model == "neurovision":
        assert written["name"] == configured and "algorithm_family" not in written
    else:
        assert written["name"] == "NeuroVision-X nnU-Net segmentation"
        assert written["algorithm_family"] == "nnU-Net segmentation model"


def test_written_object_carries_the_given_algorithm_family(tmp_path: Path) -> None:
    seg = _written_seg(tmp_path, algorithm_family="nnU-Net segmentation model")
    algorithm = seg.SegmentSequence[0].SegmentationAlgorithmIdentificationSequence[0]
    assert algorithm.AlgorithmFamilyCodeSequence[0].CodeMeaning == "nnU-Net segmentation model"


# --- the DICOM SR, from a real report to a real file ------------------------------


@pytest.mark.parametrize("prior_treatment", ["none", "yes"])
def test_the_written_sr_carries_the_numbers_of_the_written_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior_treatment: str
) -> None:
    """Both models, nothing faked between the report on disk and the SR file."""
    pytest.importorskip("highdicom")
    import pydicom

    _switch_on(monkeypatch, tmp_path)
    _wire_pipeline(monkeypatch)
    if prior_treatment == "yes":
        _fake_nnunet(monkeypatch)
    else:
        _fake_neurovision(monkeypatch)
        checkpoint = tmp_path / "clinical_checkpoint.pt"
        checkpoint.write_bytes(b"segment_case is faked")
        monkeypatch.setenv("NVX_CLINICAL_CHECKPOINT", str(checkpoint))
    sources = _make_source_datasets(n_slices=2)
    monkeypatch.setattr(
        clinical_jobs,
        "_export_dicom_seg",
        lambda *args: clinical_jobs.SegExport(None, "not in this test", None, tuple(sources)),
    )

    job = _run(prior_treatment)

    assert (job.state, job.error) == ("done", None)
    volumes = _report(job)["clinical"]["volumes"]
    document = pydicom.dcmread(str(_job_dir(job) / "dicom_sr" / f"{job.case_id}.dcm"))
    measured = [
        float(item.MeasuredValueSequence[0].NumericValue)
        for item in _walk(document)
        if item.ValueType == "NUM" and item.ConceptNameCodeSequence[0].CodeValue == "118565006"
    ]
    expected = [volumes["regions"][region]["mm3"] / 1000 for region in ("WT", "TC", "ET")]
    if prior_treatment == "yes":
        expected.append(volumes["cavity_mm3"] / 1000)
    assert measured == pytest.approx(expected, abs=0.001)
    assert max(measured) > 0
    comments = " ".join(item.TextValue for item in _walk(document) if item.ValueType == "TEXT")
    assert (NOTICE_START in comments) == (prior_treatment == "yes")
