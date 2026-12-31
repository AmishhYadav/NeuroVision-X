"""Tests for `scripts/audit_studies.py` and `neurovision.onboarding.audit`.

The clinical pipeline is replaced by a fake that lays down the files a finished job leaves, on a
10x10x10 grid. No DICOM, no checkpoint, no registration.
"""

from __future__ import annotations

import json
import logging
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import scripts.audit_studies as script
from app.backend import clinical_jobs
from omegaconf import OmegaConf

from neurovision.onboarding import audit
from neurovision.onboarding.site_cohort import load_site_cohort
from neurovision.utils.provenance import file_sha256

GRID = (10, 10, 10)
AFFINE = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 9], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])  # LPS
BBOX = [[2, 6], [2, 6], [2, 6]]
PATIENT_ID = "MRN-998877"
FITS = {
    "model": "neurovision",
    "method_chosen": "band",
    "thresholds": {"small_mask": 0.9, "large_mask": 0.1},
    # q = 0: the range runs from the small mask's volume to the large mask's.
    "fits": {
        r: {"0.90": {"band": {"F3": {"q": 0.0, "level": 0.9, "n": 19}}}} for r in ("WT", "TC", "ET")
    },
}


def _save_nifti(array: np.ndarray, path: Path, affine: np.ndarray = AFFINE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine), path)
    return path


def _lay_down_job(job_dir: Path, job_id: str) -> None:
    """The files of a job with a mask: the tool draws 32 voxels of enhancing tumour."""
    registered = job_dir / "clinical_prep" / "_brainles_tmp" / "atlas-correction"
    for name in script._REGISTERED.values():
        _save_nifti(np.ones(GRID, dtype=np.float32), registered / name)
    brain = np.zeros(GRID, dtype=np.uint8)
    brain[:6] = 1
    _save_nifti(brain, job_dir / "clinical_prep" / "brain_mask.nii.gz")
    (job_dir / "clinical_prep" / "brain_mask.json").write_text('{"sequences_without_skull": []}')
    (job_dir / "clinical_prep" / "intermediate").mkdir()
    (job_dir / "ingest").mkdir()

    prep = job_dir / "prep" / job_id
    prep.mkdir(parents=True)
    np.save(prep / "image.npy", np.ones((4, 4, 4, 4), dtype=np.float16))
    meta = {
        "case_id": job_id,
        "original_shape": list(GRID),
        "cropped_shape": [4, 4, 4],
        "bbox": BBOX,
        "affine": AFFINE.tolist(),
        "spacing": [1.0, 1.0, 1.0],
        "has_label": False,
        "label_voxel_counts": None,
    }
    (prep / "meta.json").write_text(json.dumps(meta))

    classes = np.zeros((4, 4, 4), dtype=np.uint8)
    classes[:2] = 3
    logits = np.full((3, 4, 4, 4), -20.0, dtype=np.float16)
    logits[:, classes == 3] = 20.0
    logits[2, 2] = 0.0  # probability 0.5: in the WT large mask only
    cache = job_dir / "cache" / "neurovision"
    (cache / "logits").mkdir(parents=True)
    np.save(cache / f"{job_id}.npy", classes)
    np.save(cache / "logits" / f"{job_id}.npy", logits)


def _job(job_id: str, **fields: object) -> clinical_jobs.ClinicalJob:
    values = dict(
        job_id=job_id, state="queued", stage="queued", progress=0.0, case_id=job_id, error=None,
        ingest_result=None, input_qc_pre=None, input_qc_post=None, preprocess_warnings=None,
        gatekeeper_decision=None, created_at=0.0, updated_at=0.0,
    )  # fmt: skip
    return clinical_jobs.ClinicalJob(**{**values, **fields})


@pytest.fixture
def program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replaces the pipeline. A study's `kind.txt` says how its job ends."""
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    fits = tmp_path / "fits.json"
    fits.write_text(json.dumps(FITS))
    cfg = OmegaConf.create(
        {
            "clinical": {
                "volume_interval": {
                    "enabled": False,
                    "fits": str(fits),
                    "level": 0.9,
                    "fit": "F3",
                    "fitted_overlap": 0.5,
                    "fitted_checkpoint_sha256": file_sha256(checkpoint),
                }
            }
        }
    )
    # The script sets these itself; setting them here makes pytest restore them afterwards.
    monkeypatch.setenv("NVX_JOB_DIR", str(tmp_path / "unused"))
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setenv("NVX_CLINICAL_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("NVX_CLINICAL_OVERLAP", raising=False)
    monkeypatch.setattr("app.backend.config.get_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(clinical_jobs, "_compose_clinical_cfg", lambda: cfg)
    monkeypatch.setattr(script, "git_revision", lambda root: ("abc123", False))
    created: list[str] = []
    asked: list[tuple[str, str]] = []  # what the tool was told about each study
    kinds: dict[str, str] = {}

    def create(
        settings, path, entered_age_years=None, prior_treatment="unknown", diagnosis="unknown"
    ):
        job_id = f"job{len(created)}"
        raw = clinical_jobs.jobs.job_root(settings) / job_id / "raw_dicom"
        with zipfile.ZipFile(path) as archive:
            archive.extractall(raw)
        kinds[job_id] = (raw / "kind.txt").read_text()
        created.append(job_id)
        asked.append((prior_treatment, diagnosis))
        return _job(
            job_id,
            entered_age_years=entered_age_years,
            prior_treatment=prior_treatment,
            diagnosis=diagnosis,
        )

    def run_job(settings, job_id):
        job_dir = clinical_jobs.jobs.job_root(settings) / job_id
        kind = kinds[job_id]
        if kind == "crash":
            os.write(1, b"pipeline output about MRN-998877\n")
            raise RuntimeError(f"could not read {PATIENT_ID}")
        if kind == "conflict":
            conflict = f"patient IDs differ: {PATIENT_ID} and MRN-1"
            return _job(
                job_id,
                state="refused",
                stage="ingest",
                error=conflict,
                patient_id=PATIENT_ID,
                ingest_result={"identity": {"conflict": conflict}, "patient_age_years": None},
            )
        _lay_down_job(job_dir, job_id)
        spacing = {"check": "spacing_range", "severity": "warn", "message": "thick"}
        spacing["detail"] = {"spacing_mm": {"flair": [0.5, 0.5, 5.0]}}
        return _job(
            job_id,
            state="done",
            stage="done",
            patient_id=PATIENT_ID,
            entered_age_years=50.0,
            input_qc_pre={"findings": [spacing]},
            gatekeeper_decision={
                "decision": "proceed_with_caution",
                "verdicts": [
                    {"signal": "input_qc", "decision": "proceed_with_caution", "message": "thick"},
                    {"signal": "intended_use", "decision": "proceed", "message": "adult"},
                    {
                        "signal": "predicted_dice",
                        "decision": "proceed_with_caution",
                        "message": "predicted_dice: worst region",
                    },
                ],
            },
        )

    monkeypatch.setattr(clinical_jobs, "create_clinical_job", create)
    monkeypatch.setattr(clinical_jobs, "run_clinical_job", run_job)
    return SimpleNamespace(created=created, asked=asked, checkpoint=checkpoint, cfg=cfg)


def _add_study(folder: Path, name: str, kind: str = "done") -> None:
    (folder / name).mkdir(parents=True)
    (folder / name / "kind.txt").write_text(kind)


def _run(studies: Path, out: Path, *extra: str) -> None:
    script.main(
        [
            "run",
            "--studies",
            str(studies),
            "--out",
            str(out),
            "--prior-treatment",
            "none",
            "--diagnosis",
            "glioma",
            *extra,
        ]
    )


def _record(out: Path, name: str) -> dict:
    return json.loads((out / "studies" / f"{name}.json").read_text())


def _outline(path: Path, second_block: bool = True, affine: np.ndarray = AFFINE) -> Path:
    """32 voxels where the tool drew, and by default 32 more outside its image."""
    outline = np.zeros(GRID, dtype=np.uint8)
    outline[2:4, 2:6, 2:6] = 3
    if second_block:
        outline[8:10, 2:6, 2:6] = 2
    return _save_nifti(outline, path, affine)


# --- find_studies and ages -----------------------------------------------------------------


def test_find_studies_takes_folders_and_zips_sorted(tmp_path: Path) -> None:
    (tmp_path / "S2").mkdir()
    (tmp_path / "S1.zip").write_bytes(b"z")
    (tmp_path / ".DS_Store").write_bytes(b"x")
    found = audit.find_studies(tmp_path)
    assert list(found) == ["S1", "S2"]
    assert found["S1"] == tmp_path / "S1.zip"


@pytest.mark.parametrize(
    ("folders", "files", "match"),
    [
        (["Sharma Ravi"], [], "cannot be a study number"),
        (["a1"], ["A1.zip"], "two entries"),
        (["S1"], ["notes.txt"], "neither a folder"),
        ([], [], "no examinations"),
    ],
)
def test_find_studies_refuses(tmp_path: Path, folders, files, match) -> None:
    for name in folders:
        (tmp_path / name).mkdir()
    for name in files:
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(ValueError, match=match):
        audit.find_studies(tmp_path)


def test_read_ages_keeps_leading_zeros_and_refuses_bad_values(tmp_path: Path) -> None:
    path = tmp_path / "ages.csv"
    path.write_text("study,age_years\n007,45\n008,\n")
    assert audit.read_ages(path) == {"007": 45.0}
    path.write_text("study,age_years\n007,abc\n")
    with pytest.raises(ValueError, match="007"):
        audit.read_ages(path)


# --- run -----------------------------------------------------------------------------------


def test_run_writes_records_without_identifiers_and_reads_only_new_studies(
    tmp_path: Path, program: SimpleNamespace, caplog, capfd
) -> None:
    studies, out = tmp_path / "studies", tmp_path / "audit"
    for name, kind in (("S1", "done"), ("S2", "conflict"), ("S3", "crash")):
        _add_study(studies, name, kind)
    source_before = sorted(p.relative_to(studies) for p in studies.rglob("*"))

    with caplog.at_level(logging.INFO):
        _run(studies, out)

    done, conflict, failed = (_record(out, n) for n in ("S1", "S2", "S3"))
    assert (done["state"], done["decision"], done["has_mask"]) == (
        "done",
        "proceed_with_caution",
        True,
    )
    assert done["stopped_at"] is None and done["age_known"] is True
    assert done["reasons"] == ["input_qc: thick", "predicted_dice: worst region"]
    assert done["slice_mm_flair"] == 5.0 and done["slice_mm_t1"] is None
    assert done["arrived_without_skull"] is False
    assert done["vol_WT_ml"] == pytest.approx(0.032)
    # q = 0: WT from the 32 voxels above 0.9 to the 48 above 0.1.
    assert done["range_lo_WT_ml"] == pytest.approx(0.032)
    assert done["range_hi_WT_ml"] == pytest.approx(0.048)
    assert done["range_hi_TC_ml"] == pytest.approx(0.032)
    assert conflict["reasons"] == ["the files belong to more than one patient or day"]
    assert conflict["stopped_at"] == "ingest" and conflict["has_mask"] is False
    assert failed["state"] == "failed" and failed["reasons"] == ["the program failed"]
    assert failed["job_id"] == "job2"

    written = [p for p in out.rglob("*") if p.is_file() and "jobs" not in p.parts]
    assert all(PATIENT_ID.encode() not in p.read_bytes() for p in written)
    assert PATIENT_ID not in caplog.text
    assert PATIENT_ID not in "".join(capfd.readouterr())
    assert PATIENT_ID in (out / "jobs" / "pipeline.log").read_text()  # kept, inside jobs/

    job_dir = out / "jobs" / "job0"
    assert not any((job_dir / name).exists() for name in script._DICOM_COPIES)
    assert (job_dir / "prep" / "job0" / "image.npy").is_file()
    assert not (out / "jobs" / "job2" / "raw_dicom").exists()  # also after a crash
    assert sorted(p.name for p in (out / "for_reader" / "S1").iterdir()) == [
        "flair.nii.gz",
        "t1.nii.gz",
        "t1ce.nii.gz",
        "t2.nii.gz",
    ]
    assert not (out / "for_reader" / "S2").exists()  # no mask, so nothing to outline
    assert not list(out.glob("*.zip"))
    assert sorted(p.relative_to(studies) for p in studies.rglob("*")) == source_before
    assert (out / "studies.csv").read_text().count("\n") == 4

    _run(studies, out)
    assert len(program.created) == 3  # nothing read again
    _add_study(studies, "S4")
    _run(studies, out)
    assert len(program.created) == 4
    assert _record(out, "S4")["state"] == "done"


def test_both_answers_reach_the_tool(tmp_path: Path, program: SimpleNamespace) -> None:
    _add_study(tmp_path / "studies", "S1")
    _run(tmp_path / "studies", tmp_path / "audit")
    assert program.asked == [("none", "glioma")]


def test_run_keep_dicom_and_limit(tmp_path: Path, program: SimpleNamespace) -> None:
    studies, out = tmp_path / "studies", tmp_path / "audit"
    _add_study(studies, "S1")
    _add_study(studies, "S2")
    _run(studies, out, "--keep-dicom", "--limit", "1")
    assert (out / "jobs" / "job0" / "raw_dicom" / "kind.txt").is_file()
    assert (out / "jobs" / "job0" / "clinical_prep" / "_brainles_tmp").is_dir()
    assert not (out / "studies" / "S2.json").exists()


def test_changed_checkpoint_stops_the_run_until_accepted(
    tmp_path: Path, program: SimpleNamespace
) -> None:
    studies, out = tmp_path / "studies", tmp_path / "audit"
    _add_study(studies, "S1")
    _run(studies, out)
    program.checkpoint.write_bytes(b"other weights")

    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _run(studies, out)
    _run(studies, out, "--accept-new-version")

    frozen = json.loads((out / "frozen.json").read_text())
    assert len(frozen["changes"]) == 1
    assert frozen["changes"][0]["checkpoint_sha256"] == file_sha256(program.checkpoint)
    assert frozen["checkpoint_sha256"] != file_sha256(program.checkpoint)
    assert frozen["changes"][0]["volume_range"]["applies"] is False  # fits are for the old ones
    _run(studies, out)  # the accepted state is now the reference


# --- read_reference ------------------------------------------------------------------------


def test_read_reference_turns_flipped_axes_and_rewrites_label_4(tmp_path: Path) -> None:
    grid = _save_nifti(np.zeros(GRID, dtype=np.float32), tmp_path / "t1ce.nii.gz")
    outline = np.zeros(GRID, dtype=np.uint8)
    outline[1, 2, 3] = 4
    outline[2, 2, 3] = 1
    same = audit.read_reference(_save_nifti(outline, tmp_path / "a.nii.gz"), grid)
    assert same.dtype == np.uint8 and same[1, 2, 3] == 3 and same[2, 2, 3] == 1
    assert same.sum() == 4

    flipped = nib.Nifti1Image(outline, AFFINE).as_reoriented([[0, -1], [1, 1], [2, 1]])
    nib.save(flipped, tmp_path / "b.nii.gz")
    np.testing.assert_array_equal(audit.read_reference(tmp_path / "b.nii.gz", grid), same)


@pytest.mark.parametrize(
    ("values", "shift", "match"),
    [
        ({(1, 1, 1): 1}, 1.0, "not drawn on the images"),
        ({(1, 1, 1): 3, (2, 2, 2): 4}, 0.0, "3 and 4"),
        ({}, 0.0, "no tumour"),
        ({(1, 1, 1): 0.5}, 0.0, "whole numbers"),
    ],
)
def test_read_reference_refuses(tmp_path: Path, values, shift, match) -> None:
    grid = _save_nifti(np.zeros(GRID, dtype=np.float32), tmp_path / "t1ce.nii.gz")
    outline = np.zeros(GRID, dtype=np.float32)
    for voxel, value in values.items():
        outline[voxel] = value
    affine = AFFINE.copy()
    affine[0, 3] += shift
    with pytest.raises(ValueError, match=match):
        audit.read_reference(_save_nifti(outline, tmp_path / "a.nii.gz", affine), grid)


# --- judging -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "n", "verdict"),
    [(4, 100, "yes"), (5, 100, "not decided"), (16, 100, "not decided"), (17, 100, "no")],
)
def test_judge_share(k: int, n: int, verdict: str) -> None:
    assert audit.judge_share(k, n)["verdict"] == verdict


def test_judge_share_of_nothing() -> None:
    result = audit.judge_share(0, 0)
    assert result["verdict"] == "not decided"
    assert result["ci_lo"] is None and result["ci_hi"] is None


@pytest.mark.parametrize(
    ("state", "second_block", "outcome"),
    [
        ("done", False, "usable and accepted"),
        ("done", True, "silent failure"),
        ("refused", False, "usable but refused"),
        ("refused", True, "unusable and refused"),
    ],
)
def test_the_four_outcomes(tmp_path: Path, state: str, second_block: bool, outcome: str) -> None:
    _lay_down_job(tmp_path / "job", "j")
    job = {"job_id": "j", "state": state, "stage": "gatekeeper"}
    record = audit.make_record(
        "S1", job, tmp_path / "job", fits=None, level=0.9, fit_name="F3", seconds=1.0,
        code_revision=None,
    )  # fmt: skip
    grid = _save_nifti(np.zeros(GRID, dtype=np.float32), tmp_path / "t1ce.nii.gz")
    outline = _outline(tmp_path / "S1.nii.gz", second_block)
    row, _ = audit.compare_study(record, tmp_path / "job", grid, outline)
    assert row["outcome"] == outcome
    assert row["inside_range_WT"] is None  # no fits, no range


def test_a_failed_record_never_repeats_the_error_text() -> None:
    job = {"state": "failed", "stage": "segmenting", "error": f"no file for {PATIENT_ID}"}
    record = audit.make_record(
        "S1", job, None, fits=None, level=0.9, fit_name="F3", seconds=1.0, code_revision=None
    )
    assert record["reasons"] == ["the program failed"]
    assert PATIENT_ID not in json.dumps(record)
    assert tuple(record) == audit.RECORD_COLUMNS


# --- compare -------------------------------------------------------------------------------


def test_compare_numbers_site_folder_and_report(tmp_path: Path, program: SimpleNamespace) -> None:
    studies, out = tmp_path / "studies", tmp_path / "audit"
    _add_study(studies, "S1")
    _add_study(studies, "S2")
    _run(studies, out)
    references, second = tmp_path / "references", tmp_path / "second"
    _outline(references / "S1.nii.gz")
    second_outline = np.zeros(GRID, dtype=np.uint8)
    second_outline[2:4, 2:6, 2:6] = 3  # 32 voxels
    second_outline[8, 2:6, 2:6] = 2  # 16 more
    _save_nifti(second_outline, second / "S1.nii.gz")

    script.main(
        ["compare", "--out", str(out), "--references", str(references)]
        + ["--second-references", str(second), "--site-name", "test-site"]
    )

    header, line = (out / "comparison.csv").read_text().splitlines()
    row = dict(zip(header.split(","), line.split(","), strict=True))
    # Tool: 32 voxels. Outline: the same 32 and 32 outside the tool's image and brain mask.
    assert float(row["dice_WT"]) == pytest.approx(2 * 32 / (32 + 64))
    assert float(row["dice_TC"]) == 1.0 and float(row["dice_ET"]) == 1.0
    assert float(row["ref_vol_WT_ml"]) == pytest.approx(0.064)
    assert float(row["ratio_WT"]) == pytest.approx(0.5)
    assert float(row["outside_brain_share"]) == pytest.approx(0.5)
    assert row["inside_range_WT"] == "False" and row["inside_range_TC"] == "True"
    assert row["outcome"] == "silent failure"

    summary = json.loads((out / "audit_summary.json").read_text())
    assert summary["counts"] == {
        "read": 2,
        "refused": 0,
        "failed": 0,
        "outlined": 1,
        "not_outlined": ["S2"],
    }
    assert (summary["questions"]["range_WT"]["k"], summary["questions"]["range_WT"]["n"]) == (1, 1)
    assert summary["questions"]["silent_failures"]["k"] == 1
    assert summary["by_thickest_slice"]["above 3 mm"]["silent_failures"]["n"] == 1
    assert summary["by_thickest_slice"]["up to 3 mm"]["silent_failures"]["n"] == 0
    assert summary["outside_brain_over_10pct"] == ["S1"]
    assert summary["second_reader"]["readers_median_pct"] == pytest.approx(25.0)
    assert summary["second_reader"]["tool_median_pct"] == pytest.approx(50.0)
    assert "written_utc" in summary

    report = (out / "audit_report.md").read_text()
    assert "1. The range holds" in report and "2. Few silent failures" in report
    assert "commit abc123" in report and "jobs/" in report
    assert report.strip().endswith("Research use only. This is not a clinical validation.")

    cohort = load_site_cohort(
        out / "site" / "prep",
        out / "site" / "eval",
        model="neurovision",
        min_k=1,
        curves_cache_dir=tmp_path / "curves",
    )
    assert cohort.case_ids == ("S1",)
    # Half of the outlined tumour lies outside the tool's image: missed at every threshold.
    np.testing.assert_allclose(cohort.curves["WT"][0].miss_rate(), 0.5)
    np.testing.assert_allclose(cohort.curves["TC"][0].miss_rate(), 0.0)
    image = np.load(out / "site" / "prep" / "S1" / "image.npy")
    assert image.shape == (4, 8, 4, 4)
    assert image[:, :4].min() == 1.0 and image[:, 4:].max() == 0.0
    meta = json.loads((out / "site" / "prep" / "S1" / "meta.json").read_text())
    assert meta["bbox"] == [[2, 10], [2, 6], [2, 6]]
    assert meta["label_voxel_counts"] == {"0": 64, "2": 32, "3": 32}


def test_numbered_studies_with_leading_zeros_still_load(
    tmp_path: Path, program: SimpleNamespace
) -> None:
    studies, out = tmp_path / "studies", tmp_path / "audit"
    _add_study(studies, "007")
    _run(studies, out)
    _outline(tmp_path / "references" / "007.nii.gz")
    script.main(["compare", "--out", str(out), "--references", str(tmp_path / "references")])
    cohort = load_site_cohort(
        out / "site" / "prep",
        out / "site" / "eval",
        model="neurovision",
        min_k=1,
        curves_cache_dir=tmp_path / "curves",
    )
    assert cohort.case_ids == ("study_007",)
    assert audit.site_case_ids(["7", "12"]) == {"7": "7", "12": "12"}


def test_compare_reports_all_problems_in_one_error(
    tmp_path: Path, program: SimpleNamespace
) -> None:
    studies, out = tmp_path / "studies", tmp_path / "audit"
    _add_study(studies, "S1")
    _add_study(studies, "S2", "conflict")
    _run(studies, out)
    references = tmp_path / "references"
    _save_nifti(np.zeros(GRID, dtype=np.uint8), references / "S1.nii.gz")  # empty
    _outline(references / "S2.nii.gz")  # no mask
    _outline(references / "S9.nii.gz")  # no record
    (references / "notes.txt").write_text("x")

    with pytest.raises(ValueError) as error:
        script.main(["compare", "--out", str(out), "--references", str(references)])

    message = str(error.value)
    for part in ("S1: the outline holds no tumour", "S2: there is no", "S9: there is no", "notes"):
        assert part in message
    assert not (out / "comparison.csv").exists() and not (out / "site").exists()
