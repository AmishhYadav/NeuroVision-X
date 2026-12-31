"""Tests for the `/api/clinical/*` routes in `app.backend.api`.

Mirrors `tests/test_app_job_routes.py`'s structure exactly, applied to the
clinical (raw DICOM study) pipeline instead of the demo upload pipeline: a
synthetic zip archive stands in for a real DICOM study (nothing here calls
`neurovision.data.dicom_ingest.ingest_study` for real), and
`clinical_jobs.start_clinical_job` is monkeypatched to a no-op so
`POST /api/clinical/upload` never spawns a background thread that runs the
real (torch-requiring, ANTs/HD-BET-requiring) pipeline -- the routes under
test are the HTTP wiring onto `clinical_jobs.py`, which
`tests/test_app_clinical_jobs.py` already covers at the function level.

A `"done"` or `"refused"` job is fabricated directly, the same way
`test_app_job_routes.py._fabricate_done_job` does: create a real (queued) job
through `clinical_jobs.create_clinical_job`, then write the files a finished
pipeline would have written and mutate the `ClinicalJob` dataclass fields in
place (safe because `get_clinical_job` always returns the SAME in-memory
instance).
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from app.backend import api, clinical_jobs, config, inference, jobs, volumes
from fastapi import HTTPException
from fastapi.testclient import TestClient

from neurovision.reporting.molecular import empty_molecular_block, load_molecular_knowledge


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    """Builds a small in-memory zip archive from filename -> content bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buf.getvalue()


def _valid_study_zip() -> bytes:
    """A tiny, arbitrarily nested placeholder "DICOM study" zip.

    Nothing in these tests calls `ingest_study` for real on this archive's
    contents (either not reached, or the job is monkeypatched away before it
    runs), so the "DICOM" files are just placeholder bytes -- only the
    archive's own structure is exercised by `create_clinical_job`.
    """
    return _zip_bytes(
        {
            "STUDY/SERIES1/IM001.dcm": b"placeholder dicom bytes 1",
            "STUDY/SERIES1/IM002.dcm": b"placeholder dicom bytes 2",
        }
    )


def _clear_caches() -> None:
    """Clears the process-global caches other test files also clear (see test_app_api.py)."""
    config.get_settings.cache_clear()


@pytest.fixture
def backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Points settings and the clinical job store at fresh directories under `tmp_path`."""
    prep_dir = tmp_path / "prep"
    eval_dir = tmp_path / "eval"
    cache_dir = tmp_path / "cache"
    job_dir = tmp_path / "jobs"
    prep_dir.mkdir()
    eval_dir.mkdir()

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"placeholder -- clinical segmentation is never reached in these tests")

    monkeypatch.setenv("NVX_PREP_DIR", str(prep_dir))
    monkeypatch.setenv("NVX_EVAL_DIR", str(eval_dir))
    monkeypatch.setenv("NVX_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("NVX_CHECKPOINT", str(checkpoint))
    monkeypatch.setenv("NVX_JOB_DIR", str(job_dir))
    monkeypatch.setenv("NVX_MAX_CASES", "24")

    clinical_jobs._CLINICAL_JOBS.clear()
    _clear_caches()
    yield tmp_path
    clinical_jobs._CLINICAL_JOBS.clear()
    _clear_caches()


@pytest.fixture
def client(backend: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A `TestClient` with `clinical_jobs.start_clinical_job` monkeypatched to a no-op."""
    monkeypatch.setattr(api.clinical_jobs, "start_clinical_job", lambda settings, job_id: None)
    return TestClient(api.create_app(), base_url="http://localhost")


def _upload(client: TestClient, payload: bytes):
    return client.post(
        "/api/clinical/upload",
        files={"dicom_zip": ("study.zip", payload, "application/zip")},
    )


def _fabricate_refused_clinical_job(settings: config.Settings) -> clinical_jobs.ClinicalJob:
    """Creates a clinical job and drives it directly to a `"refused"` terminal state.

    No real E1/E3/E5 gate runs here -- the fields below are exactly the shape
    those gates would have left behind (see `clinical_jobs.ClinicalJob`'s
    docstring), written by hand so the route under test is exercised without
    any of the heavy pipeline it normally follows.
    """
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job.ingest_result = {
        "paths": {"t1": "/x/t1.nii.gz"},
        "assignments": {},
        "missing_roles": [],
        "rejected": [],
        "warnings": [],
    }
    job.input_qc_pre = {"verdict": "pass", "findings": []}
    job.input_qc_post = {"verdict": "pass", "findings": []}
    job.gatekeeper_decision = {"decision": "refuse", "signals": {}}
    job.state = "refused"
    job.stage = "gatekeeper"
    job.error = "Gatekeeper refused: predicted_dice: below threshold"
    return job


def _fabricate_done_clinical_job(settings: config.Settings) -> clinical_jobs.ClinicalJob:
    """Creates a clinical job and drives it directly to a `"done"` terminal state.

    Writes a preprocessed case (`image.npy` + `meta.json`) and a cached
    prediction directly to disk, under the SAME directories
    `clinical_jobs.clinical_segmentation_settings` resolves for this job --
    the same "fabricate the finished job's files by hand" approach
    `test_app_job_routes.py._fabricate_done_job` uses for the plain upload
    job.
    """
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    job_prep_dir = jobs.job_root(settings) / job.job_id / "prep"
    job_cache_dir = jobs.job_root(settings) / job.job_id / "cache"
    clinical_settings = clinical_jobs.clinical_segmentation_settings(job_prep_dir, job_cache_dir)

    case_dir = job_prep_dir / job.case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    shape = (5, 6, 7)
    image = np.zeros((4, *shape), dtype=np.float16)
    image[:, 1:4, 1:4, 1:4] = 1.0
    np.save(case_dir / "image.npy", image)
    meta = {
        "cropped_shape": list(shape),
        "original_shape": list(shape),
        "bbox": [[0, shape[0]], [0, shape[1]], [0, shape[2]]],
        "spacing": [1.0, 1.0, 1.0],
    }
    (case_dir / "meta.json").write_text(json.dumps(meta))

    pred_path = inference.cached_prediction_path(clinical_settings, job.case_id)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    prediction = np.zeros(shape, dtype=np.uint8)
    prediction[1:3, 1:3, 1:3] = 3
    np.save(pred_path, prediction)

    # Goes through `_update_clinical_job` rather than setting attributes
    # directly so the fabricated job's `job.json` on disk matches its
    # in-memory state -- needed by tests that clear `_CLINICAL_JOBS` and
    # rehydrate from disk (see `test_clinical_jobs_survive_app_recreation`).
    clinical_jobs._update_clinical_job(settings, job, state="done", stage="done", progress=1.0)
    return job


def _fabricate_running_clinical_job(settings: config.Settings) -> clinical_jobs.ClinicalJob:
    """Creates a clinical job and drives it directly to state `"running"`.

    Same "create then hand-mutate the dataclass in place" approach as
    `_fabricate_refused_clinical_job` -- `get_clinical_job` always returns
    the SAME in-memory instance, so setting `.state` here is visible to any
    route the test exercises next. Used only to prove `PUT .../pathology`
    409s on a not-yet-`"done"` job, same as every other clinical job route.
    """
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())
    job.state = "running"
    job.stage = "segmentation"
    return job


# --- T5.5: PUT/GET /api/clinical/jobs/{job_id}/pathology, GET /report merge -
#
# These tests load the REAL, committed `knowledge/molecular_markers.yaml`
# (via `load_molecular_knowledge`, unmocked) rather than monkeypatching a
# fake bundle the way the atlas tests above do -- T5.5's spec calls for
# exercising the real CNS5 lookup rows, not a stand-in vocabulary.


def _real_molecular_knowledge():
    """Loads the real, committed molecular-marker knowledge base.

    The same file `api._molecular_knowledge()` composes onto in production
    (`cfg.analysis.report.molecular_markers`, which
    `configs/analysis/default.yaml` points at
    `knowledge/molecular_markers.yaml`) -- read directly here, by path, so
    these tests need no Hydra composition or monkeypatch of their own.
    """
    return load_molecular_knowledge(config.REPO_ROOT / "knowledge" / "molecular_markers.yaml")


def _write_clinical_report_with_empty_molecular(
    settings: config.Settings, job: clinical_jobs.ClinicalJob
) -> tuple[Path, dict]:
    """Writes a minimal cached report JSON carrying an empty molecular block.

    Mirrors `_write_clinical_report`'s own path convention
    (`<job_dir>/report/<case_id>.json`); returns both the path written and
    the payload, so a test can compare bytes before/after a PUT that must
    never touch this file.
    """
    knowledge = _real_molecular_knowledge()
    payload = {
        "case_id": job.case_id,
        "report_version": 1,
        "molecular": empty_molecular_block(knowledge),
    }
    path = _write_clinical_report(settings, job, payload)
    return path, payload


def test_put_pathology_valid_sets_cns5_and_never_rewrites_report_file(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    report_path, _ = _write_clinical_report_with_empty_molecular(settings, job)
    report_bytes_before = report_path.read_bytes()

    response = client.put(
        f"/api/clinical/jobs/{job.job_id}/pathology",
        json={"IDH": "Wildtype", "histology": "Glioblastoma pattern"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == job.job_id
    assert body["pathology"] == {"IDH": "Wildtype", "histology": "Glioblastoma pattern"}
    assert body["cns5"]["name"] == "Glioblastoma, IDH-wildtype"

    # The cached report JSON on disk is never touched by PUT -- the merge
    # happens only at GET /report read time.
    assert report_path.read_bytes() == report_bytes_before

    report_response = client.get(f"/api/clinical/jobs/{job.job_id}/report")
    assert report_response.status_code == 200
    molecular = report_response.json()["molecular"]
    assert molecular["markers"]["IDH"]["confirmed_pathology"] == "Wildtype"
    assert molecular["cns5"]["name"] == "Glioblastoma, IDH-wildtype"

    # Still byte-identical after the GET too -- reads never write.
    assert report_path.read_bytes() == report_bytes_before


def test_put_pathology_second_put_retains_previous_keys(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report_with_empty_molecular(settings, job)

    first = client.put(
        f"/api/clinical/jobs/{job.job_id}/pathology",
        json={"IDH": "Wildtype", "histology": "Glioblastoma pattern"},
    )
    assert first.status_code == 200

    second = client.put(
        f"/api/clinical/jobs/{job.job_id}/pathology",
        json={"MGMT": "Methylated"},
    )
    assert second.status_code == 200
    body = second.json()
    # Partial merge: the new key is added, the earlier two keys survive.
    assert body["pathology"] == {
        "IDH": "Wildtype",
        "histology": "Glioblastoma pattern",
        "MGMT": "Methylated",
    }
    assert body["cns5"]["name"] == "Glioblastoma, IDH-wildtype"


def test_put_pathology_unknown_marker_is_400(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report_with_empty_molecular(settings, job)

    response = client.put(f"/api/clinical/jobs/{job.job_id}/pathology", json={"BRAF": "Mutant"})
    assert response.status_code == 400
    assert "BRAF" in response.json()["detail"]


def test_put_pathology_out_of_vocabulary_value_is_400_naming_allowed_values(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report_with_empty_molecular(settings, job)

    response = client.put(f"/api/clinical/jobs/{job.job_id}/pathology", json={"IDH": "Positive"})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Mutant" in detail
    assert "Wildtype" in detail


def test_put_pathology_unknown_job_is_404(client: TestClient) -> None:
    response = client.put("/api/clinical/jobs/no-such-job/pathology", json={"IDH": "Wildtype"})
    assert response.status_code == 404


def test_put_pathology_not_done_job_is_409(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_running_clinical_job(settings)

    response = client.put(f"/api/clinical/jobs/{job.job_id}/pathology", json={"IDH": "Wildtype"})
    assert response.status_code == 409
    assert "running" in response.json()["detail"]


def test_get_pathology_round_trip(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report_with_empty_molecular(settings, job)

    empty = client.get(f"/api/clinical/jobs/{job.job_id}/pathology")
    assert empty.status_code == 200
    assert empty.json() == {"job_id": job.job_id, "pathology": {}}

    put_response = client.put(
        f"/api/clinical/jobs/{job.job_id}/pathology",
        json={"IDH": "Mutant", "1p/19q": "Codeleted", "histology": "Oligodendroglial"},
    )
    assert put_response.status_code == 200

    after = client.get(f"/api/clinical/jobs/{job.job_id}/pathology")
    assert after.status_code == 200
    assert after.json() == {
        "job_id": job.job_id,
        "pathology": {
            "IDH": "Mutant",
            "1p/19q": "Codeleted",
            "histology": "Oligodendroglial",
        },
    }


def test_get_pathology_unknown_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/no-such-job/pathology")
    assert response.status_code == 404


def test_get_pathology_not_done_job_is_409(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_running_clinical_job(settings)
    response = client.get(f"/api/clinical/jobs/{job.job_id}/pathology")
    assert response.status_code == 409


def test_get_report_without_molecular_block_is_unaffected_by_pathology_file(
    client: TestClient, backend: Path
) -> None:
    """A report predating T5.4 (no "molecular" key) is returned untouched."""
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    payload = {"case_id": job.case_id, "report_version": 1}
    _write_clinical_report(settings, job, payload)

    put_response = client.put(
        f"/api/clinical/jobs/{job.job_id}/pathology", json={"IDH": "Wildtype"}
    )
    assert put_response.status_code == 200

    response = client.get(f"/api/clinical/jobs/{job.job_id}/report")
    assert response.status_code == 200
    assert response.json() == payload
    assert "molecular" not in response.json()


def test_get_report_corrupt_pathology_file_returns_report_unmerged(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    report_path, payload = _write_clinical_report_with_empty_molecular(settings, job)

    pathology_path = jobs.job_root(settings) / job.job_id / "pathology.json"
    pathology_path.write_text("not valid json {")

    response = client.get(f"/api/clinical/jobs/{job.job_id}/report")
    assert response.status_code == 200
    assert response.json()["molecular"] == payload["molecular"]


def test_get_pathology_corrupt_file_returns_empty_block(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report_with_empty_molecular(settings, job)

    pathology_path = jobs.job_root(settings) / job.job_id / "pathology.json"
    pathology_path.parent.mkdir(parents=True, exist_ok=True)
    pathology_path.write_text("not valid json {")

    response = client.get(f"/api/clinical/jobs/{job.job_id}/pathology")
    assert response.status_code == 200
    assert response.json() == {"job_id": job.job_id, "pathology": {}}


# --- POST /api/clinical/upload, happy path ----------------------------------


def test_clinical_upload_valid_returns_202_with_job_id_and_state(client: TestClient) -> None:
    response = _upload(client, _valid_study_zip())
    assert response.status_code == 202
    body = response.json()
    assert body["job_id"]
    assert body["state"] == "queued"
    assert body["case_id"] == body["job_id"]


# --- POST /api/clinical/upload, rejections ----------------------------------


def test_clinical_upload_empty_payload_is_400(client: TestClient) -> None:
    response = _upload(client, b"")
    assert response.status_code == 400
    assert "The file is empty" in response.json()["detail"]


def test_clinical_upload_non_zip_payload_is_400(client: TestClient) -> None:
    response = _upload(client, b"this is definitely not a zip archive")
    assert response.status_code == 400
    assert "This is not a .zip file" in response.json()["detail"]


# --- POST /api/clinical/upload, optional patient age --------------------------


def _upload_with_age(client: TestClient, age: str | None):
    return client.post(
        "/api/clinical/upload",
        files={"dicom_zip": ("study.zip", _valid_study_zip(), "application/zip")},
        data={} if age is None else {"patient_age_years": age},
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, None), ("", None), ("57", 57.0), ("0", 0.0), ("120", 120.0), ("42.5", 42.5)],
)
def test_clinical_upload_age_accepted(client: TestClient, raw: str | None, expected) -> None:
    response = _upload_with_age(client, raw)
    assert response.status_code == 202
    assert response.json()["entered_age_years"] == expected


@pytest.mark.parametrize("raw", ["abc", "-1", "121", "nan", "inf", "-inf"])
def test_clinical_upload_bad_age_is_400_and_creates_no_job(client: TestClient, raw: str) -> None:
    response = _upload_with_age(client, raw)
    assert response.status_code == 400
    assert response.json()["detail"] == ("Patient age must be a number of years between 0 and 120.")
    assert clinical_jobs.list_clinical_jobs() == []


# --- GET /api/clinical/jobs --------------------------------------------------


def test_list_clinical_jobs_includes_created_job(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    body = client.get("/api/clinical/jobs").json()
    ids = [j["job_id"] for j in body["jobs"]]
    assert created["job_id"] in ids


# --- GET /api/clinical/jobs/{job_id} -----------------------------------------


def test_get_unknown_clinical_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/does-not-exist")
    assert response.status_code == 404


def test_refused_clinical_job_detail_is_200_with_full_diagnostic_payload(
    client: TestClient, backend: Path
) -> None:
    """A refused job is a normal, successful response -- not a 4xx/5xx."""
    settings = config.get_settings()
    job = _fabricate_refused_clinical_job(settings)

    response = client.get(f"/api/clinical/jobs/{job.job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "refused"
    assert body["error"]
    assert body["ingest_result"] is not None
    assert body["input_qc_pre"] is not None
    assert body["input_qc_post"] is not None
    assert body["gatekeeper_decision"] is not None


# --- DELETE /api/clinical/jobs/{job_id} --------------------------------------


def test_delete_clinical_job_then_second_delete_is_404(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    job_id = created["job_id"]

    first = client.delete(f"/api/clinical/jobs/{job_id}")
    assert first.status_code == 200
    assert first.json()["deleted"] is True

    assert client.get(f"/api/clinical/jobs/{job_id}").status_code == 404

    second = client.delete(f"/api/clinical/jobs/{job_id}")
    assert second.status_code == 404


def test_delete_running_clinical_job_is_409(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = _upload(client, _valid_study_zip()).json()["job_id"]
    monkeypatch.setattr(clinical_jobs, "_ACTIVE_JOB_ID", job_id)

    assert client.delete(f"/api/clinical/jobs/{job_id}").status_code == 409
    assert client.get(f"/api/clinical/jobs/{job_id}").status_code == 200


# --- volume / mask: not-done jobs are 409, unknown ids/modalities are 404 ----


def test_clinical_volume_on_queued_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/volume/t1")
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]


def test_clinical_mask_on_queued_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/mask/prediction")
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]


def test_clinical_volume_on_refused_job_is_409_worded_neutrally(
    client: TestClient, backend: Path
) -> None:
    """A refused job is a legitimate terminal state -- the 409 must not read as a bug report."""
    settings = config.get_settings()
    job = _fabricate_refused_clinical_job(settings)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/volume/t1")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert "was refused" in detail and "yet" not in detail  # a refusal is final
    # Must not phrase the state itself as a problem -- only report it.
    assert "bug" not in detail.lower()
    assert "invalid" not in detail.lower()


def test_clinical_mask_on_refused_job_is_409_worded_neutrally(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_refused_clinical_job(settings)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/mask/prediction")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert "was refused" in detail and "yet" not in detail  # a refusal is final


def test_clinical_volume_and_mask_on_unknown_job_is_404(client: TestClient) -> None:
    assert client.get("/api/clinical/jobs/no-such-job/volume/t1").status_code == 404
    assert client.get("/api/clinical/jobs/no-such-job/mask/prediction").status_code == 404


# --- volume / mask: a done job serves bytes matching the /jobs/... contract -


def test_done_clinical_job_serves_volume_and_mask_matching_job_route_contract(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)

    vol_response = client.get(f"/api/clinical/jobs/{job.job_id}/volume/t1")
    assert vol_response.status_code == 200
    assert vol_response.headers["content-type"] == "application/octet-stream"
    assert vol_response.headers["x-volume-shape"] == "5,6,7"
    assert vol_response.headers["x-volume-dtype"] == "uint8"
    assert len(vol_response.content) == 5 * 6 * 7

    mask_response = client.get(f"/api/clinical/jobs/{job.job_id}/mask/prediction")
    assert mask_response.status_code == 200
    assert mask_response.headers["content-type"] == "application/octet-stream"
    assert mask_response.headers["x-volume-shape"] == "5,6,7"
    assert mask_response.headers["x-volume-dtype"] == "uint8"
    mask_arr = np.frombuffer(mask_response.content, dtype=np.uint8).reshape((5, 6, 7))
    assert mask_arr[1, 1, 1] == 3
    assert mask_arr[0, 0, 0] == 0


def test_clinical_volume_unknown_modality_on_done_job_is_404(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    response = client.get(f"/api/clinical/jobs/{job.job_id}/volume/bogus")
    assert response.status_code == 404


# --- GET /api/clinical/jobs/{job_id}/uncertainty -----------------------------


def _write_clinical_logits(
    settings: config.Settings, job: clinical_jobs.ClinicalJob, logits: np.ndarray
) -> Path:
    """Writes a `(3, D, H, W)` logits array to this job's namespaced logits cache.

    Mirrors `_fabricate_done_clinical_job`'s own resolution of the job's
    dedicated clinical `Settings` -- the logits must land where
    `inference.cached_logits_path` (via `clinical_segmentation_settings`)
    actually looks, not under the generic `settings`.
    """
    job_prep_dir = jobs.job_root(settings) / job.job_id / "prep"
    job_cache_dir = jobs.job_root(settings) / job.job_id / "cache"
    clinical_settings = clinical_jobs.clinical_segmentation_settings(job_prep_dir, job_cache_dir)
    logits_path = inference.cached_logits_path(clinical_settings, job.case_id)
    logits_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(logits_path, logits.astype(np.float32))
    return logits_path


def test_clinical_job_uncertainty_done_with_logits_is_200(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    shape = (5, 6, 7)
    _write_clinical_logits(settings, job, np.zeros((3, *shape), dtype=np.float32))

    response = client.get(f"/api/clinical/jobs/{job.job_id}/uncertainty")
    assert response.status_code == 200
    assert response.headers["x-uncertainty-kind"] == "predictive-entropy-single-pass"
    assert response.headers["x-volume-shape"] == "5,6,7"
    assert len(response.content) == 5 * 6 * 7


def test_clinical_job_uncertainty_done_without_logits_is_404(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    response = client.get(f"/api/clinical/jobs/{job.job_id}/uncertainty")
    assert response.status_code == 404


# --- GET /api/clinical/jobs/{job_id}/conformal-band/{region} ----------------


def test_clinical_job_conformal_band_valid_region_with_threshold_is_200(
    client: TestClient, backend: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    shape = (5, 6, 7)
    _write_clinical_logits(settings, job, np.zeros((3, *shape), dtype=np.float32))

    # Real cfg.clinical.gatekeeper.conformal_alpha is 0.10; f"{0.10}" == "0.1",
    # so the fit.json key convention here must match that exactly (see
    # `clinical_jobs._load_conformal_fitted_thresholds`'s docstring).
    fit_path = tmp_path / "fit.json"
    fit_path.write_text(json.dumps({"WT__alpha_0.1": {"threshold": 0.3}}))
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/conformal-band/WT")
    assert response.status_code == 200
    assert response.headers["x-uncertainty-kind"] == "conformal-band"
    assert response.headers["x-volume-shape"] == "5,6,7"
    assert len(response.content) == 5 * 6 * 7
    # fitted_threshold=0.3 <= reference_threshold=0.5 -> permissive side.
    assert response.headers["x-conformal-threshold"] == "0.3000"
    assert response.headers["x-conformal-reference"] == "0.5"
    assert response.headers["x-conformal-side"] == "permissive"
    assert response.headers["x-conformal-alpha"] == "0.1"


def test_clinical_job_conformal_band_restrictive_side_is_200(
    client: TestClient, backend: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # F5 (2026-09-18): the deployed alpha=0.10 fit puts WT/TC on the
    # RESTRICTIVE side (fitted > 0.5) -- this used to 500 with an
    # "invariant violated" ValueError; it must now serve a 200 with
    # X-Conformal-Side: restrictive.
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    shape = (5, 6, 7)
    _write_clinical_logits(settings, job, np.zeros((3, *shape), dtype=np.float32))

    fit_path = tmp_path / "fit.json"
    fit_path.write_text(json.dumps({"WT__alpha_0.1": {"threshold": 0.725}}))
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/conformal-band/WT")
    assert response.status_code == 200
    assert response.headers["x-uncertainty-kind"] == "conformal-band"
    assert response.headers["x-volume-shape"] == "5,6,7"
    assert len(response.content) == 5 * 6 * 7
    assert response.headers["x-conformal-threshold"] == "0.7250"
    assert response.headers["x-conformal-reference"] == "0.5"
    assert response.headers["x-conformal-side"] == "restrictive"
    assert response.headers["x-conformal-alpha"] == "0.1"


def test_clinical_job_conformal_band_invalid_region_is_404(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    # "ET" is not in the real cfg.clinical.gatekeeper.regions ([WT, TC]).
    response = client.get(f"/api/clinical/jobs/{job.job_id}/conformal-band/ET")
    assert response.status_code == 404


def test_clinical_job_conformal_band_no_fitted_threshold_is_404(
    client: TestClient, backend: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    shape = (5, 6, 7)
    _write_clinical_logits(settings, job, np.zeros((3, *shape), dtype=np.float32))

    missing_fit_path = tmp_path / "does_not_exist" / "fit.json"
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: missing_fit_path)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/conformal-band/WT")
    assert response.status_code == 404


def test_clinical_job_conformal_band_null_threshold_is_404_not_500(
    client: TestClient, backend: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An infeasible fit (threshold=null) is a display-only miss, not a crash --
    the route must fall through to its existing 404 branch, never raise (regression
    for the route calling `_load_conformal_fitted_thresholds` without `strict=False`).
    """
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    shape = (5, 6, 7)
    _write_clinical_logits(settings, job, np.zeros((3, *shape), dtype=np.float32))

    fit_path = tmp_path / "fit.json"
    fit_path.write_text(json.dumps({"WT__alpha_0.1": {"threshold": None}}))
    monkeypatch.setattr(clinical_jobs, "_conformal_fit_path", lambda: fit_path)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/conformal-band/WT")
    assert response.status_code == 404
    assert "WT" in response.json()["detail"]


# --- GET /api/clinical/jobs/{job_id}/gradcam/{region} -----------------------


def _write_clinical_gradcam(
    settings: config.Settings,
    job: clinical_jobs.ClinicalJob,
    region: str,
    shape: tuple[int, int, int],
) -> Path:
    """Writes a cached Grad-CAM heatmap directly to disk for a fabricated 'done' job.

    Mirrors `_write_clinical_logits`'s own resolution of the job's dedicated
    clinical `Settings` -- the heatmap must land where
    `inference.cached_gradcam_path` (via `clinical_segmentation_settings`)
    actually looks, not under the generic `settings`.
    """
    job_prep_dir = jobs.job_root(settings) / job.job_id / "prep"
    job_cache_dir = jobs.job_root(settings) / job.job_id / "cache"
    clinical_settings = clinical_jobs.clinical_segmentation_settings(job_prep_dir, job_cache_dir)
    gradcam_path = inference.cached_gradcam_path(clinical_settings, job.case_id, region)
    gradcam_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(gradcam_path, np.zeros(shape, dtype=np.uint8))
    return gradcam_path


def test_clinical_job_gradcam_valid_region_with_cached_cam_is_200(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    shape = (5, 6, 7)
    _write_clinical_gradcam(settings, job, "WT", shape)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/gradcam/WT")
    assert response.status_code == 200
    assert response.headers["x-uncertainty-kind"] == "gradcam"
    assert response.headers["x-volume-shape"] == "5,6,7"
    assert response.headers["x-volume-dtype"] == "uint8"
    assert len(response.content) == 5 * 6 * 7


def test_clinical_job_gradcam_invalid_region_is_404(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    # "ET" is out of scope for live Grad-CAM (see inference.explain_case's docstring).
    response = client.get(f"/api/clinical/jobs/{job.job_id}/gradcam/ET")
    assert response.status_code == 404


def test_clinical_job_gradcam_no_cached_cam_is_404(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    # Valid region, but nothing was ever written for it (e.g. this job predates
    # the feature, or that region's Grad-CAM failed during the job's run).
    response = client.get(f"/api/clinical/jobs/{job.job_id}/gradcam/WT")
    assert response.status_code == 404


# --- GET /api/clinical/jobs/{job_id}/dicom-seg -------------------------------


def _write_clinical_dicom_seg(
    settings: config.Settings, job: clinical_jobs.ClinicalJob, content: bytes = b"fake dicom bytes"
) -> Path:
    """Writes a placeholder `.dcm` file at the path `clinical_jobs._export_dicom_seg`
    would have cached it at: `<job_dir>/dicom_seg/<case_id>.dcm`, NOT namespaced by
    experiment/checkpoint the way logits/Grad-CAM are -- see that function's own
    docstring for why (one clinical job produces at most one SEG object).
    """
    job_dir = jobs.job_root(settings) / job.job_id
    dicom_seg_path = job_dir / "dicom_seg" / f"{job.case_id}.dcm"
    dicom_seg_path.parent.mkdir(parents=True, exist_ok=True)
    dicom_seg_path.write_bytes(content)
    return dicom_seg_path


def test_clinical_job_dicom_seg_cached_is_200_binary_download(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_dicom_seg(settings, job, b"fake dicom bytes")

    response = client.get(f"/api/clinical/jobs/{job.job_id}/dicom-seg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/dicom"
    assert response.content == b"fake dicom bytes"


def test_clinical_job_dicom_seg_no_cached_object_is_404(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    # A done job that never produced a SEG object (export failed/refused, or
    # this job predates the feature) -- nothing to serve for THIS job.
    response = client.get(f"/api/clinical/jobs/{job.job_id}/dicom-seg")
    assert response.status_code == 404


def test_clinical_job_dicom_seg_on_queued_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/dicom-seg")
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]


def test_clinical_job_dicom_seg_unknown_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/no-such-job/dicom-seg")
    assert response.status_code == 404


# --- GET /api/clinical/jobs/{job_id}/dicom-sr --------------------------------


def _write_clinical_dicom_sr(
    settings: config.Settings, job: clinical_jobs.ClinicalJob, content: bytes = b"fake sr bytes"
) -> Path:
    """A placeholder at `<job_dir>/dicom_sr/<case_id>.dcm`, where the job writes the SR."""
    path = jobs.job_root(settings) / job.job_id / "dicom_sr" / f"{job.case_id}.dcm"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_clinical_job_dicom_sr_cached_is_200_binary_download(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_dicom_sr(settings, job)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/dicom-sr")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/dicom"
    assert f'filename="sr-{job.case_id}.dcm"' in response.headers["content-disposition"]
    assert response.content == b"fake sr bytes"


def test_clinical_job_dicom_sr_absent_is_404_without_a_path(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_dicom_seg(settings, job)  # the segmentation is not the measurement report

    response = client.get(f"/api/clinical/jobs/{job.job_id}/dicom-sr")

    assert response.status_code == 404
    assert "no DICOM measurement report" in response.json()["detail"]
    assert str(backend) not in response.text


def test_clinical_job_dicom_sr_on_queued_or_unknown_job(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()

    assert client.get(f"/api/clinical/jobs/{created['job_id']}/dicom-sr").status_code == 409
    assert client.get("/api/clinical/jobs/no-such-job/dicom-sr").status_code == 404


def _write_clinical_report(
    settings: config.Settings,
    job: clinical_jobs.ClinicalJob,
    payload: dict | None = None,
) -> Path:
    """Writes a placeholder report JSON at the path `clinical_jobs._generate_report`
    would have cached it at: `<job_dir>/report/<case_id>.json` -- mirroring
    `_write_clinical_dicom_seg`'s own convention exactly.
    """
    job_dir = jobs.job_root(settings) / job.job_id
    report_path = job_dir / "report" / f"{job.case_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload if payload is not None else {"case_id": job.case_id}))
    return report_path


def test_clinical_job_report_cached_is_200_with_json_payload(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    payload = {
        "case_id": job.case_id,
        "report_version": 1,
        "disclaimer": "research and educational decision-support artifact",
    }
    _write_clinical_report(settings, job, payload)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/report")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == payload


def test_clinical_job_report_no_cached_report_is_404(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    # A done job that never produced a report (generation failed for this
    # job, or it predates the feature) -- nothing to serve for THIS job.
    response = client.get(f"/api/clinical/jobs/{job.job_id}/report")
    assert response.status_code == 404


def test_clinical_job_report_on_queued_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/report")
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]


def test_clinical_job_report_unknown_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/no-such-job/report")
    assert response.status_code == 404


# --- T6.1: GET /api/clinical/jobs/{job_id}/report/markdown -----------------
#
# `render_markdown` (unlike the JSON route, which just reads-and-merges a
# dict) indexes required top-level blocks -- `burden`, `anatomy`,
# `eloquence`, `disclaimer`, `not_claimed`, `provenance` -- directly, so the
# minimal placeholder payloads the JSON-route tests above use (e.g.
# `_write_clinical_report_with_empty_molecular`'s `{case_id, report_version,
# molecular}`) would raise a `KeyError` here. `_full_clinical_report` below
# builds a real `build_report` output instead -- with an empty anatomy table
# (valid input, per that function's own docstring) so it stays small -- put
# through the same `json_safe` pass `write_report` applies before caching,
# so it matches what a real clinical job would have on disk.


def _full_clinical_report(case_id: str, *, molecular: dict | None = None) -> dict:
    """Builds a complete, `render_markdown`-safe report dict for a fabricated case."""
    from neurovision.reporting import report as report_module

    provenance = report_module.Provenance(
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
    report = report_module.build_report(
        case_id=case_id,
        burden={"vol_WT_mm3": 5400.0, "vol_ET_mm3": 800.0},
        anatomy_table=pd.DataFrame(),
        anatomy_summary={},
        provenance=provenance,
        evidence="Sawaya's eloquent set: motor/sensory cortices, visual center, speech center.",
        citation="Sawaya et al. 1998, PMID 9433896",
        classification_name="Sawaya eloquence grading",
        coverage_line="23 of 122 structures classified eloquent, 99 unclassified",
        coverage_gaps=["internal capsule"],
        near_eloquent_mm=10.0,
        molecular=molecular,
    )
    return report_module.json_safe(report)


def test_clinical_job_report_markdown_ok(client: TestClient, backend: Path) -> None:
    from neurovision.reporting.report import render_markdown

    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))

    json_response = client.get(f"/api/clinical/jobs/{job.job_id}/report")
    assert json_response.status_code == 200

    response = client.get(f"/api/clinical/jobs/{job.job_id}/report/markdown")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert job.case_id in response.text
    assert "## Tumour Burden Profile" in response.text
    assert response.text == render_markdown(json_response.json())


def test_clinical_job_report_markdown_reflects_entered_pathology(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    knowledge = _real_molecular_knowledge()
    report_path = _write_clinical_report(
        settings,
        job,
        _full_clinical_report(job.case_id, molecular=empty_molecular_block(knowledge)),
    )
    report_bytes_before = report_path.read_bytes()

    put_response = client.put(
        f"/api/clinical/jobs/{job.job_id}/pathology",
        json={"IDH": "Wildtype", "histology": "Glioblastoma pattern"},
    )
    assert put_response.status_code == 200

    response = client.get(f"/api/clinical/jobs/{job.job_id}/report/markdown")
    assert response.status_code == 200
    assert "## Confirmed pathology (entered by user)" in response.text
    assert "Wildtype" in response.text

    # Same "reads never write" guarantee as the JSON route's own test.
    assert report_path.read_bytes() == report_bytes_before


def test_clinical_job_report_markdown_no_cached_report_is_404(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    response = client.get(f"/api/clinical/jobs/{job.job_id}/report/markdown")
    assert response.status_code == 404


def test_clinical_job_report_markdown_on_queued_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/report/markdown")
    assert response.status_code == 409


def test_clinical_job_report_markdown_unknown_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/no-such-job/report/markdown")
    assert response.status_code == 404


# --- GET /api/clinical/jobs/{job_id}/geometry --------------------------------


def test_clinical_geometry_returns_meta_for_done_job(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/geometry")
    assert response.status_code == 200
    body = response.json()
    assert body["shape"] == [5, 6, 7]
    assert body["spacing"] == [1.0, 1.0, 1.0]
    assert body["bbox"] == [[0, 5], [0, 6], [0, 7]]
    assert body["case_id"] == job.job_id
    assert body["has_label"] is False
    # Honest, not a bug: `clinical_segmentation_settings` caches a job's
    # prediction under `cache_dir/<experiment>/<case_id>.npy`
    # (`inference.cached_prediction_path`, what `/mask/prediction` reads),
    # while `CaseMeta.has_prediction` checks the unrelated
    # `eval_dir/"predictions"` path -- `eval_dir` is a harmless placeholder
    # for a clinical job (see that function's docstring), so this is always
    # False here even though a prediction IS cached for this job elsewhere.
    assert body["has_prediction"] is False
    assert body["planes"] == {"sagittal": 5, "coronal": 6, "axial": 7}


def test_clinical_geometry_matches_cases_meta_shape(client: TestClient, backend: Path) -> None:
    """Proves byte-compatibility: same key set as the `meta` block `/api/cases/{id}` nests."""
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/geometry")
    assert response.status_code == 200

    reference = volumes.CaseMeta(
        case_id="x",
        shape=(1, 2, 3),
        original_shape=(1, 2, 3),
        bbox=((0, 1), (0, 2), (0, 3)),
        spacing=(1.0, 1.0, 1.0),
        has_label=False,
        has_prediction=False,
        has_logits=False,
    )
    assert set(response.json().keys()) == set(reference.to_json().keys())


def test_clinical_geometry_unknown_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/no-such-job/geometry")
    assert response.status_code == 404


def test_clinical_geometry_not_done_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/geometry")
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]


def test_clinical_geometry_done_job_without_meta_is_404(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    job_prep_dir = jobs.job_root(settings) / job.job_id / "prep"
    (job_prep_dir / job.case_id / "meta.json").unlink()

    response = client.get(f"/api/clinical/jobs/{job.job_id}/geometry")
    assert response.status_code == 404


# --- pre-existing routes still answer ----------------------------------------


def test_preexisting_routes_still_answer(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    cases = client.get("/api/cases")
    assert cases.status_code == 200
    assert cases.json() == {"cases": []}


# --- T0.5: a clinical job's job.json survives a backend restart -------------


def test_clinical_jobs_survive_app_recreation(client: TestClient, backend: Path) -> None:
    """A done job's `job.json` outlives one `create_app()` process and is
    reloaded by the next -- the demo scenario T0.5 exists for: reopen a
    finished study after the backend restarts.
    """
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)

    # Simulate the restart: the in-process store is gone, only job.json
    # (written by `_fabricate_done_clinical_job`'s `_update_clinical_job`
    # call) survives on disk.
    clinical_jobs._CLINICAL_JOBS.clear()

    client2 = TestClient(api.create_app(), base_url="http://localhost")
    response = client2.get(f"/api/clinical/jobs/{job.job_id}")

    assert response.status_code == 200
    assert response.json()["state"] == "done"


# --- GET /api/atlas/structures and GET /api/clinical/jobs/{job_id}/atlas ----
#
# `_atlas_bundle` is monkeypatched wholesale in every test below -- it is the
# one seam T3.2's spec calls out precisely so these tests never load the real
# SRI24 atlas or knowledge YAML files. `fake_atlas` only needs `.name` and
# `.version`, since that is all `get_atlas_structures` reads off it.


def _fake_atlas_bundle(
    index_volume: np.ndarray, table: list[dict] | None = None
) -> tuple[SimpleNamespace, np.ndarray, list[dict]]:
    """Builds a `(fake_atlas, fake_index_volume, fake_table)` triple for monkeypatching."""
    fake_atlas = SimpleNamespace(name="SRI24/TZO", version="1.0")
    fake_table = (
        table
        if table is not None
        else [
            {
                "index": 1,
                "name": "Insula_L",
                "laterality": "L",
                "lobe": "Insula",
                "eloquence": "eloquent",
                "matched_term": "insula",
            },
            {
                "index": 2,
                "name": "Insula_R",
                "laterality": "R",
                "lobe": "Insula",
                "eloquence": "eloquent",
                "matched_term": "insula",
            },
        ]
    )
    return fake_atlas, index_volume, fake_table


def test_atlas_structures_returns_table(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_volume = (np.arange(5 * 6 * 7).reshape(5, 6, 7) % 3).astype(np.uint8)
    bundle = _fake_atlas_bundle(index_volume)
    monkeypatch.setattr(api, "_atlas_bundle", lambda: bundle)

    response = client.get("/api/atlas/structures")
    assert response.status_code == 200
    body = response.json()
    assert body["atlas"] == "SRI24/TZO"
    assert body["version"] == "1.0"
    assert body["n_structures"] == 2
    assert body["structures"] == bundle[2]


def test_clinical_job_atlas_done_job_is_200(
    client: TestClient, backend: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole-volume bbox (as `_fabricate_done_clinical_job` writes): the crop is a no-op."""
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)

    shape = (5, 6, 7)
    fake_volume = (np.arange(5 * 6 * 7).reshape(shape) % 3).astype(np.uint8)
    bundle = _fake_atlas_bundle(fake_volume)
    monkeypatch.setattr(api, "_atlas_bundle", lambda: bundle)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/atlas")
    assert response.status_code == 200
    assert response.headers["x-volume-shape"] == "5,6,7"
    assert response.headers["x-uncertainty-kind"] == "atlas-structure-index"
    assert response.content == fake_volume.tobytes()


def test_clinical_job_atlas_unknown_job_is_404(client: TestClient) -> None:
    response = client.get("/api/clinical/jobs/no-such-job/atlas")
    assert response.status_code == 404


def test_clinical_job_atlas_not_done_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = client.get(f"/api/clinical/jobs/{created['job_id']}/atlas")
    assert response.status_code == 409


def test_clinical_job_atlas_applies_job_bbox_crop_offset(
    client: TestClient, backend: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A strict sub-box bbox proves the crop offset is applied, not just the shape."""
    settings = config.get_settings()
    job = clinical_jobs.create_clinical_job(settings, _valid_study_zip())

    job_prep_dir = jobs.job_root(settings) / job.job_id / "prep"
    job_cache_dir = jobs.job_root(settings) / job.job_id / "cache"
    clinical_settings = clinical_jobs.clinical_segmentation_settings(job_prep_dir, job_cache_dir)

    case_dir = job_prep_dir / job.case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    cropped_shape = (3, 3, 3)
    image = np.zeros((4, *cropped_shape), dtype=np.float16)
    np.save(case_dir / "image.npy", image)
    meta = {
        "cropped_shape": list(cropped_shape),
        "original_shape": [8, 8, 8],
        "bbox": [[1, 4], [2, 5], [3, 6]],
        "spacing": [1.0, 1.0, 1.0],
    }
    (case_dir / "meta.json").write_text(json.dumps(meta))

    pred_path = inference.cached_prediction_path(clinical_settings, job.case_id)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(pred_path, np.zeros(cropped_shape, dtype=np.uint8))

    clinical_jobs._update_clinical_job(settings, job, state="done", stage="done", progress=1.0)

    fake_volume = (np.arange(8 * 8 * 8).reshape(8, 8, 8) % 256).astype(np.uint8)
    bundle = _fake_atlas_bundle(fake_volume)
    monkeypatch.setattr(api, "_atlas_bundle", lambda: bundle)

    response = client.get(f"/api/clinical/jobs/{job.job_id}/atlas")
    assert response.status_code == 200
    assert response.headers["x-volume-shape"] == "3,3,3"
    expected = fake_volume[1:4, 2:5, 3:6]
    assert response.content == expected.tobytes()


# --- T6.3: POST /api/clinical/jobs/{job_id}/export ---------------------------


def _tiny_png(rgb: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    """Builds a minimal valid 1x1 PNG by hand -- no Pillow, per this module's constraints."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1, 8-bit, RGB, no interlace
    raw_scanline = b"\x00" + bytes(rgb)  # filter byte 0 ("none") + one RGB pixel
    idat = zlib.compress(raw_scanline)
    return signature + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _export(client: TestClient, job_id: str, snapshots: list[tuple[str, bytes]] | None = None):
    files = [("snapshots", (name, content, "image/png")) for name, content in (snapshots or [])]
    return client.post(f"/api/clinical/jobs/{job_id}/export", files=files or None)


def test_export_bundle_contains_every_artifact(client: TestClient, backend: Path) -> None:
    from neurovision.reporting.report import render_markdown

    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    payload = _full_clinical_report(job.case_id)
    _write_clinical_report(settings, job, payload)
    seg_bytes = b"fake dicom bytes for export"
    _write_clinical_dicom_seg(settings, job, seg_bytes)

    response = _export(
        client, job.job_id, [("a.png", _tiny_png()), ("b.png", _tiny_png((0, 255, 0)))]
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert f'filename="neurovision-{job.job_id}.zip"' in response.headers["content-disposition"]

    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert set(archive.namelist()) == {
        "report.json",
        "report.md",
        "dicom-seg.dcm",
        "job.json",
        "snapshots/a.png",
        "snapshots/b.png",
        "MANIFEST.txt",
    }

    report_json_bytes = archive.read("report.json")
    report_json = json.loads(report_json_bytes)
    assert report_json["case_id"] == job.case_id
    assert archive.read("report.md").decode("utf-8") == render_markdown(report_json)
    assert archive.read("dicom-seg.dcm") == seg_bytes

    manifest = archive.read("MANIFEST.txt").decode("utf-8")
    assert f"job={job.job_id}" in manifest
    assert f"case={job.case_id}" in manifest
    expected_digest = hashlib.sha256(report_json_bytes).hexdigest()
    assert f"report.json  {len(report_json_bytes)} bytes  sha256={expected_digest}" in manifest


def test_export_bundle_without_dicom_seg_marks_it_absent_in_manifest(
    client: TestClient, backend: Path
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))

    response = _export(client, job.job_id)
    assert response.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert "dicom-seg.dcm" not in archive.namelist()
    manifest = archive.read("MANIFEST.txt").decode("utf-8")
    assert "dicom-seg.dcm  ABSENT" in manifest


def test_export_bundle_no_snapshots_is_fine(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))

    response = _export(client, job.job_id)
    assert response.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert not any(name.startswith("snapshots/") for name in archive.namelist())


def test_export_bundle_rejects_non_png_snapshot(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))

    response = _export(client, job.job_id, [("x.png", b"hello")])
    assert response.status_code == 400
    assert "PNG" in response.json()["detail"]


def test_export_bundle_sanitises_snapshot_names(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))

    response = _export(client, job.job_id, [("../../evil name.PNG", _tiny_png())])
    assert response.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert "snapshots/evil_name.png" in archive.namelist()


def test_export_bundle_no_cached_report_is_404(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    response = _export(client, job.job_id)
    assert response.status_code == 404


def test_export_bundle_on_queued_job_is_409(client: TestClient) -> None:
    created = _upload(client, _valid_study_zip()).json()
    response = _export(client, created["job_id"])
    assert response.status_code == 409


def test_export_bundle_on_unknown_job_is_404(client: TestClient) -> None:
    response = _export(client, "no-such-job")
    assert response.status_code == 404


def test_export_bundle_writes_nothing_under_job_dir(client: TestClient, backend: Path) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))
    job_dir = jobs.job_root(settings) / job.job_id

    before = sorted(p.relative_to(job_dir) for p in job_dir.rglob("*") if p.is_file())
    response = _export(client, job.job_id, [("a.png", _tiny_png())])
    assert response.status_code == 200
    after = sorted(p.relative_to(job_dir) for p in job_dir.rglob("*") if p.is_file())
    assert before == after


# --- earlier treatment, queue position, streamed uploads ------------------------


def _upload_with_treatment(client: TestClient, answer: str | None):
    return client.post(
        "/api/clinical/upload",
        files={"dicom_zip": ("study.zip", _valid_study_zip(), "application/zip")},
        data={} if answer is None else {"prior_treatment": answer},
    )


@pytest.mark.parametrize(
    ("raw", "stored"),
    [(None, "unknown"), ("", "unknown"), ("none", "none"), ("yes", "yes")],
)
def test_upload_stores_the_prior_treatment_answer(
    client: TestClient, raw: str | None, stored: str
) -> None:
    body = _upload_with_treatment(client, raw).json()
    assert body["prior_treatment"] == stored
    assert (body["patient_id"], body["study_date"], body["study_uid"]) == (None, None, None)
    assert body["queue_position"] is None  # never put in line here


@pytest.mark.parametrize("raw", ["no", "Yes", "maybe"])
def test_upload_bad_prior_treatment_is_400_and_creates_no_job(client: TestClient, raw: str) -> None:
    response = _upload_with_treatment(client, raw)
    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Earlier treatment must be answered with none, yes or unknown."
    )
    assert clinical_jobs.list_clinical_jobs() == []


@pytest.mark.parametrize(
    ("raw", "stored"),
    [(None, "unknown"), ("", "unknown"), ("glioma", "glioma"), ("other", "other")],
)
def test_upload_stores_the_diagnosis(client: TestClient, raw: str | None, stored: str) -> None:
    response = client.post(
        "/api/clinical/upload",
        files={"dicom_zip": ("study.zip", _valid_study_zip(), "application/zip")},
        data={} if raw is None else {"diagnosis": raw},
    )
    assert response.json()["diagnosis"] == stored


def test_upload_bad_diagnosis_is_400_and_creates_no_job(client: TestClient) -> None:
    response = client.post(
        "/api/clinical/upload",
        files={"dicom_zip": ("study.zip", _valid_study_zip(), "application/zip")},
        data={"diagnosis": "metastasis"},
    )
    assert response.status_code == 400
    assert (
        response.json()["detail"] == "The disease must be answered with glioma, other or unknown."
    )
    assert clinical_jobs.list_clinical_jobs() == []


def test_job_json_reports_queue_position(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _upload(client, _valid_study_zip()).json()["job_id"]
    second = _upload(client, _valid_study_zip()).json()["job_id"]
    monkeypatch.setattr(clinical_jobs, "_WAITING", [first, second])
    monkeypatch.setattr(clinical_jobs, "_ACTIVE_JOB_ID", "someone-else")

    assert client.get(f"/api/clinical/jobs/{second}").json()["queue_position"] == 2


def _leftover_uploads() -> list[Path]:
    return list(jobs.job_root(config.get_settings()).glob("upload-*"))


@pytest.mark.parametrize(("payload", "status"), [(None, 202), (b"not a zip", 400)])
def test_upload_temporary_file_is_removed(
    client: TestClient, payload: bytes | None, status: int
) -> None:
    assert _upload(client, payload or _valid_study_zip()).status_code == status
    assert _leftover_uploads() == []


def test_upload_over_the_limit_stops_reading_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "_UPLOAD_CHUNK_BYTES", 4)
    monkeypatch.setattr(clinical_jobs, "MAX_STUDY_ZIP_BYTES", 10)
    source = io.BytesIO(b"x" * 100)

    async def _read(size: int) -> bytes:
        return source.read(size)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(api._save_upload(SimpleNamespace(read=_read), tmp_path))

    assert caught.value.status_code == 400
    assert "too large" in caught.value.detail
    assert source.tell() == 12  # stopped at the first chunk past the limit
    assert list(tmp_path.iterdir()) == []


# --- export without local paths -------------------------------------------------


def _exported(client: TestClient, patient_id: str | None, seg: bytes | None, **fields: object):
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))
    if seg is not None:
        _write_clinical_dicom_seg(settings, job, seg)
    job_dir = jobs.job_root(settings) / job.job_id
    full_path = str(job_dir / "ingest" / "t1.nii.gz")
    clinical_jobs._update_clinical_job(
        settings,
        job,
        patient_id=patient_id,
        ingest_result={"paths": {"t1": full_path}},
        **fields,
    )
    response = _export(client, job.job_id)
    assert response.status_code == 200
    return zipfile.ZipFile(io.BytesIO(response.content)), job_dir, full_path


def test_export_shortens_paths_in_job_json_but_not_on_disk(
    client: TestClient, backend: Path
) -> None:
    archive, job_dir, full_path = _exported(client, None, None)

    text = archive.read("job.json").decode("utf-8")
    assert json.loads(text)["ingest_result"]["paths"] == {"t1": "t1.nii.gz"}
    assert str(backend) not in text
    on_disk = json.loads((job_dir / "job.json").read_text())
    assert on_disk["ingest_result"]["paths"] == {"t1": full_path}
    manifest = archive.read("MANIFEST.txt").decode("utf-8")
    digest = hashlib.sha256(archive.read("job.json")).hexdigest()
    assert digest in manifest


@pytest.mark.parametrize(
    ("patient_id", "seg", "answer"),
    [(None, None, "no"), ("A123", None, "yes"), (None, b"seg", "yes")],
)
def test_export_manifest_says_whether_it_identifies_the_patient(
    client: TestClient, patient_id: str | None, seg: bytes | None, answer: str
) -> None:
    archive, _, _ = _exported(client, patient_id, seg)

    lines = archive.read("MANIFEST.txt").decode("utf-8").splitlines()
    assert lines[1] == f"Contains patient identifiers: {answer}"
    note = "carries the patient tags of the source study"
    assert any(note in line for line in lines) == (seg is not None)


@pytest.mark.parametrize("field", [{"study_uid": "1.2.3"}, {"study_date": "2026-03-02"}])
def test_export_manifest_counts_the_examination_as_an_identifier(
    client: TestClient, field: dict[str, str]
) -> None:
    archive, _, _ = _exported(client, None, None, **field)
    lines = archive.read("MANIFEST.txt").decode("utf-8").splitlines()
    assert lines[1] == "Contains patient identifiers: yes"


# --- GET /api/clinical/compare ----------------------------------------------


def _comparable_block(day: str, wt_mm3: float, patient_id: str | None = "P-1") -> dict:
    """The parts of a report's `clinical` block that a comparison reads."""
    return {
        "study": {
            "patient_id": patient_id,
            "study_date": day,
            "prior_treatment": "yes",
            "diagnosis": "glioma",
        },
        "gate": {"decision": "proceed"},
        "volumes": {"regions": {r: {"mm3": wt_mm3} for r in ("WT", "TC", "ET")}},
        "software": {
            "model": "neurovision",
            "checkpoint_sha256": "a" * 64,
            "window_overlap": 0.5,
        },
    }


def _job_with_block(block: dict | None) -> str:
    """A done job whose cached report holds `block`, or none for `None`."""
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    report: dict = {"case_id": job.case_id}
    if block is not None:
        report["clinical"] = block
    _write_clinical_report(settings, job, report)
    return job.job_id


def _two_jobs() -> tuple[str, str]:
    return (
        _job_with_block(_comparable_block("2026-01-01", 9500.0)),
        _job_with_block(_comparable_block("2026-03-02", 19500.0)),
    )


def _compare(client: TestClient, first: str, second: str):
    return client.get("/api/clinical/compare", params={"first": first, "second": second})


def _configure_comparison(monkeypatch: pytest.MonkeyPatch, **values: object) -> None:
    visit_change = SimpleNamespace(**({"enabled": True, "fits": None} | values))
    cfg = SimpleNamespace(clinical=SimpleNamespace(visit_change=visit_change))
    monkeypatch.setattr(api.clinical_jobs, "_compose_clinical_cfg", lambda: cfg)


def _change_fits() -> dict:
    fit = {"q_lo": -0.1, "q_hi": 0.1, "level": 0.9, "n": 20}
    return {
        "scale": "ln(v + 0.5 cm3)",
        "level": 0.9,
        "prior_treatment": "yes",
        "model": "neurovision",
        "checkpoint_sha256": "a" * 64,
        "window_overlap": 0.5,
        "caveat": "One hospital.",
        "change": {region: dict(fit) for region in ("WT", "TC", "ET")},
    }


def test_compare_with_the_committed_config_gives_change_and_no_range(client: TestClient) -> None:
    first, second = _two_jobs()

    response = _compare(client, second, first)

    assert response.status_code == 200
    body = response.json()
    assert (body["earlier"]["job_id"], body["later"]["job_id"]) == (first, second)
    assert body["days_between"] == 60
    assert body["regions"]["WT"]["change_percent"] == pytest.approx(100.0)
    assert body["regions"]["WT"]["range_percent"] is None
    assert body["error"] is None
    assert "has not been measured" in body["no_error_reason"]


def test_compare_reads_the_fits_file(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits_path = tmp_path / "tool_fits.json"
    fits_path.write_text(json.dumps(_change_fits()), encoding="utf-8")
    _configure_comparison(monkeypatch, fits=str(fits_path))

    body = _compare(client, *_two_jobs()).json()

    assert body["regions"]["WT"]["reading"] == "larger"
    assert (body["error"]["n_patients"], body["no_error_reason"]) == (20, None)


@pytest.mark.parametrize("content", [None, "{not json", "[]", '{"level": 0.9}'])
def test_compare_with_an_unreadable_fits_file_answers_without_a_range(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: str | None,
) -> None:
    fits_path = tmp_path / "tool_fits.json"
    if content is not None:
        fits_path.write_text(content, encoding="utf-8")
    _configure_comparison(monkeypatch, fits=str(fits_path))

    response = _compare(client, *_two_jobs())

    assert response.status_code == 200
    assert response.json()["no_error_reason"] == "The error range could not be read."
    assert response.json()["error"] is None


def test_compare_switched_off_is_404(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_comparison(monkeypatch, enabled=False)

    response = _compare(client, *_two_jobs())

    assert response.status_code == 404
    assert "switched off" in response.json()["detail"]


def test_compare_unknown_job_is_404(client: TestClient) -> None:
    done = _job_with_block(_comparable_block("2026-01-01", 1.0))

    assert _compare(client, done, "no-such-job").status_code == 404
    assert _compare(client, "no-such-job", done).status_code == 404


def test_compare_job_that_is_not_done_is_409(client: TestClient) -> None:
    done = _job_with_block(_comparable_block("2026-01-01", 1.0))
    queued = _upload(client, _valid_study_zip()).json()["job_id"]

    assert _compare(client, done, queued).status_code == 409


def test_compare_report_without_a_clinical_block_is_409(client: TestClient) -> None:
    done = _job_with_block(_comparable_block("2026-01-01", 1.0))

    response = _compare(client, done, _job_with_block(None))

    assert response.status_code == 409
    assert "Upload it again" in response.json()["detail"]


def test_compare_two_patients_is_409_without_naming_them(client: TestClient) -> None:
    first = _job_with_block(_comparable_block("2026-01-01", 1.0))
    second = _job_with_block(_comparable_block("2026-02-01", 1.0, patient_id="P-2"))

    response = _compare(client, first, second)

    assert response.status_code == 409
    assert "different patient IDs" in response.json()["detail"]
    assert "P-2" not in response.json()["detail"]


# --- the export zip and the DICOM SR ------------------------------------------


@pytest.mark.parametrize(
    ("seg", "sr", "named"),
    [
        (b"seg", b"sr", "(dicom-seg.dcm, dicom-sr.dcm)"),
        (None, b"sr", "(dicom-sr.dcm)"),
        (b"seg", None, "(dicom-seg.dcm)"),
        (None, None, None),
    ],
)
def test_export_bundle_and_manifest_cover_both_dicom_files(
    client: TestClient, backend: Path, seg: bytes | None, sr: bytes | None, named: str | None
) -> None:
    settings = config.get_settings()
    job = _fabricate_done_clinical_job(settings)
    _write_clinical_report(settings, job, _full_clinical_report(job.case_id))
    if seg is not None:
        _write_clinical_dicom_seg(settings, job, seg)
    if sr is not None:
        _write_clinical_dicom_sr(settings, job, sr)

    archive = zipfile.ZipFile(io.BytesIO(_export(client, job.job_id).content))
    manifest = archive.read("MANIFEST.txt").decode("utf-8")
    lines = manifest.splitlines()

    if sr is None:
        assert "dicom-sr.dcm" not in archive.namelist()
        assert "dicom-sr.dcm  ABSENT" in manifest
    else:
        assert archive.read("dicom-sr.dcm") == sr
        assert f"dicom-sr.dcm  {len(sr)} bytes  sha256={hashlib.sha256(sr).hexdigest()}" in lines
    # The fabricated job has no patient ID, study number or date: only the DICOM files identify.
    assert lines[1] == f"Contains patient identifiers: {'yes' if named else 'no'}"
    notes = [line for line in lines if "carries the patient tags of the source study" in line]
    assert len(notes) == (named is not None)
    assert named is None or named in notes[0]
