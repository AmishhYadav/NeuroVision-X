"""Real-DICOM-study -> refusal-gated segmentation, as a pollable background job.

`app/backend/jobs.py` wires the DEMO path: four already-registered,
already-skull-stripped BraTS-style NIfTI files in, preprocess, segment. This
module wires the REAL path: a raw hospital DICOM study (a zip of an
arbitrarily-nested folder of `.dcm` files) in, through every Milestone 4
Phase E gate that has to run before a model is allowed to see it, out to a
PROCEED / PROCEED_WITH_CAUTION / REFUSE decision. The pipeline, in order:

    E1 ingest (`neurovision.data.dicom_ingest.ingest_study`; a .zip that mixes
      two patients or two examination days is refused here, unconverted)
      -> E3 input QC on the raw ingested volumes
      -> an early scope check (a KNOWN age under the adult minimum, or an
         upload marked as already treated, is refused here, before the minutes
         of E2 and segmentation; the full gatekeeper below still judges
         everything, including a missing age or answer)
      -> E2 clinical preprocessing (co-registration, atlas registration,
         skull-stripping; `neurovision.data.clinical_preprocess`)
      -> E3 input QC again, now with a brain mask available
      -> the EXISTING research preprocessing path
         (`neurovision.data.preprocessing.preprocess_case`, unmodified)
      -> the EXISTING segmentation path (`app.backend.inference.segment_case`,
         unmodified, called with `save_logits=True`)
      -> two label-free safety signals computed HERE (`_live_predicted_dice`,
         `_live_conformal_band_width`)
      -> E5 the gatekeeper (`neurovision.inference.gatekeeper.run_gatekeeper`)

E6 (DICOM-SEG export, `_export_dicom_seg`) now runs after the gatekeeper, as
a SUPPLEMENTARY artifact -- never a requirement for the clinical decision the
job has already made by the time it runs. The chain: uncrop the cropped
research-frame prediction back to the full atlas-space grid E2 produced
(`neurovision.inference.postprocess.uncrop_to_original`); resample that
ATLAS-SPACE CLASS MAP (not yet split into regions) back into the center
modality's native (pre-E2) geometry through E2's own saved inverse transform
(`neurovision.data.clinical_resample.resample_mask_to_source`); find that
modality's own raw DICOM headers under this job's `raw_dicom/` directory and
sort them into physical slice order
(`neurovision.reporting.dicom_frames.sort_datasets_along_normal`); sample the
resampled, native-space class map onto THAT exact DICOM pixel grid, via the
DICOM headers' own geometry and the resampled mask's NIfTI affine -- not by
assuming the NIfTI array's axes line up with DICOM's row/col/slice axes,
which they need not (`neurovision.reporting.dicom_frames.mask_to_dicom_frames`;
see that module's docstring for why the old "just reshape the array" approach
silently mis-registered a real study on 2026-09-18); only THEN split the
sampled, DICOM-frame-ordered class map into the three nested ET/TC/WT region
channels `neurovision.reporting.dicom_seg.write_dicom_seg` wants; and write
the SEG object, passing it the SAME sorted dataset list `mask_to_dicom_frames`
used (see that module's own ordering trap) and this series' own spacing
(`neurovision.reporting.dicom_seg.read_source_geometry`) rather than the
historical fixed atlas spacing. A `ValueError` from `mask_to_dicom_frames`
(the two grids are not actually the same grid) or from `write_dicom_seg`
itself (a residual geometry mismatch) is caught, logged, and turned into "no
SEG object for this job" -- it can never turn an otherwise-good segmentation
into a `"failed"` job, mirroring exactly the failure-isolation philosophy the
Grad-CAM block right before it already established.

Before any of that chain runs, `_validate_dicom_seg_cfg` checks the STATIC,
config-derived parts of `cfg.clinical.dicom_seg` (`segmentation_type`,
`series_description` length) exactly once per job, from a call site OUTSIDE
`_export_dicom_seg`'s own narrow `except ValueError` around
`write_dicom_seg`'s call. Those two checks are properties of the deployed
CONFIG, not of any one case -- wrong for every job, forever, if wrong at
all -- so they must never blend into the same routine per-job
geometry-refusal WARNING `_export_dicom_seg` logs for a genuine per-case
outcome. A validation failure still reaches `run_clinical_job`'s own generic
"DICOM-SEG export failed unexpectedly" catch (the same "unexpected exception
in the export chain" path any other unexpected failure in this chain already
takes), logged at ERROR with a full traceback -- distinguishable from, never
conflated with, a genuine refusal, and still never `"failed"`: this remains a
supplementary artifact.

After the structured report is written, `_export_dicom_sr` writes its volumes
as a DICOM Structured Report (`neurovision.reporting.dicom_sr`), with the same
failure isolation: it takes every number from the report's `clinical` block,
so no report means no DICOM SR.

**`"refused"` is a distinct, successful terminal state, never `"failed"`.**
A `state="refused"` job means one of the label-free gates (E3's input QC, or
E5's gatekeeper) looked at this exact study and correctly said "no" for a
named, structured reason -- the pipeline working exactly as designed. A
`state="failed"` job means something unexpected blew up (a bad checkpoint
path, a bug, a missing dependency). Conflating the two would hide the one
signal this whole module exists to produce: a study can be refused without
anything having gone wrong. Every `state="refused"` job still carries a
non-`None` `error` naming which check refused and why, exactly like a
`"failed"` job's `error` -- the DIFFERENCE is `state`, never the presence of
`error`.

**Which model runs a clinical job is fixed, independent of the generic
backend `Settings`.** (One exception, switched off by default: a study marked as
already treated goes to a second model when `clinical.after_treatment.enabled`;
see `after_treatment.py`. The job records it in `segmentation_model`.)
`app.backend.config.Settings` (used by the demo's `/cases` routes) can be
pointed at any experiment with `NVX_EXPERIMENT` --
correct for browsing precomputed comparison cases, but the QC checkpoint
(`outputs/neurovision/qc/best.pt`) and this project's calibrated
`gatekeeper.enabled_signals` were measured ONLY against the `neurovision`
checkpoint (see `configs/clinical/default.yaml`'s `gatekeeper.enabled_signals`
comment and the master plan's Gate C result). So every public function here
that needs `settings` only for `jobs.job_root(settings)` path resolution
reads `settings.checkpoint` / `settings.experiment` from NOWHERE -- the
segmentation step always builds its OWN dedicated `Settings` via
`_clinical_segmentation_settings`, pinned to `experiment="neurovision"` and a
checkpoint resolved from the (new) `NVX_CLINICAL_CHECKPOINT` environment
variable, never from whatever the generic backend `Settings` happens to name.

**Lazy imports, and why.** Following `jobs.py`'s and `inference.py`'s own
discipline: `app.backend.inference.segment_case` is imported inside
`run_clinical_job`, at the point it is called, for the same reason
`jobs.run_job` does -- it is the one call that reaches torch via
`inference._load_model`, and a module that imports torch eagerly at import
time is a module that can fail to import on a machine with no GPU stack
configured, for no reason a caller who only wants `create_clinical_job` would
expect. Hydra composition (`_compose_clinical_cfg`, `_load_qc_model_and_cfg`)
likewise imports `hydra` lazily, inside the function body, and is guarded by
the SAME `app.backend.inference._HYDRA_LOCK` every other Hydra composition in
this backend uses -- `hydra.compose` mutates a process-global singleton, so
two threads composing at once can corrupt each other's state.

**One study at a time.** One study needs about 12 GB of memory on a 16 GB
machine, so uploads are not each given a thread: `start_clinical_job` puts the
job on a first-in, first-out queue served by a single worker thread, and a job
that is waiting stays in state `"queued"`. `queue_position` says how many are
ahead of it.

**In-process job store.** Same shape as `jobs.py`: a module-level dict behind
one lock, not shared across processes, does not survive a restart. See
`jobs.py`'s own module docstring for the reasoning; it applies unchanged
here. This module's jobs live in a DIFFERENT in-memory dict (`_CLINICAL_JOBS`,
keyed by a freshly generated `uuid.uuid4().hex`, so collision with a `jobs.py`
job id is not a real possibility) but under the SAME `jobs.job_root(settings)`
parent directory, each in its own `<job_id>/` subdirectory with different
internal layout (`raw_dicom/`, `ingest/`, `clinical_prep/`, `prep/`, `cache/`)
than a `jobs.py` job's (`raw/`, `prep/`, `cache/`).

**Persistence.** `_CLINICAL_JOBS` is forgotten on every backend restart, but
every artifact a job writes under its `<job_id>/` directory survives one --
so each job also mirrors its state to `<job_id>/job.json`, the exact same
dict `GET /api/clinical/jobs/{id}` serves (`dataclasses.asdict(job)`),
written atomically (`job.json.tmp` then `os.replace`) on every
`_update_clinical_job` call and once at creation. `rehydrate_clinical_jobs`
is called once, from `app.backend.api.create_app`, to repopulate
`_CLINICAL_JOBS` from whatever `job.json` files it finds under
`jobs.job_root(settings)` before the first request is served -- a job whose
persisted state was still `"queued"` or `"running"` was interrupted mid-run
by the restart, so it is rehydrated as `"failed"` rather than replayed
(nothing here puts it back on the queue). Persistence is a
best-effort convenience, never a correctness requirement: a write failure is
logged and swallowed, and a corrupt `job.json` is skipped at rehydration
time -- neither may ever crash a running job or a server startup.
"""

from __future__ import annotations

import copy
import functools
import io
import json
import logging
import math
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal, get_args

import nibabel as nib
import numpy as np
import torch
from scipy.special import expit

from neurovision.analysis.qc_inference import CaseArrays, entropy_from_logits, pack_sample
from neurovision.data.brats import BratsCase
from neurovision.data.clinical_preprocess import (
    BRAIN_MASK_RECORD,
    PreprocessResult,
    preprocess_clinical_study,
)
from neurovision.data.dicom_ingest import (
    ROLES,
    IngestResult,
    ingest_study,
    read_series_headers,
)
from neurovision.data.preprocessing import preprocess_case
from neurovision.data.shading import estimate_shading
from neurovision.data.transforms import REGION_NAMES
from neurovision.inference.gatekeeper import (
    DIAGNOSIS_ANSWERS,
    PRIOR_TREATMENT_ANSWERS,
    Decision,
    GateDecision,
    GateSignals,
    judge_diagnosis,
    judge_intended_use,
    judge_prior_treatment,
    run_gatekeeper,
)
from neurovision.inference.input_qc import InputQCReport, Severity, load_volume_infos, run_input_qc
from neurovision.inference.postprocess import postprocess_logits, uncrop_to_original
from neurovision.models.qc import build_segqc
from neurovision.models.qc import predicted_dice as qc_predicted_dice
from neurovision.reporting.clinical_block import (
    GLIOMA_ONLY_REASON,
    REPORT_REGIONS,
    VolumeIntervals,
    build_clinical_block,
    gate_part,
    no_range_reason,
    segmentation_object_part,
    small_region_note,
    software_part,
    study_part,
    volume_intervals,
    volumes_part,
)
from neurovision.training.checkpoint import load_checkpoint
from neurovision.utils.device import get_device
from neurovision.utils.provenance import file_sha256, git_revision, library_versions

from . import after_treatment, inference, jobs, volumes
from .config import REPO_ROOT, Settings, _path_env

logger = logging.getLogger(__name__)

# The one deployed model a clinical job always runs, regardless of what
# experiment the generic app.backend.config.Settings the rest of the backend
# is configured to show. See the module docstring's "which model" section.
_CLINICAL_EXPERIMENT = "neurovision"

# The reserved role key `neurovision.inference.input_qc.load_volume_infos`
# treats specially (see that module's `_BRAIN_MASK_KEY` and its docstring).
# Kept as this module's own literal, rather than importing the private name,
# because it is part of that function's PUBLIC docstring contract ("a path
# keyed `"brain_mask"`"), not an implementation detail.
_BRAIN_MASK_ROLE_KEY = "brain_mask"

# Must match neurovision.anatomy.localize's internal `_UNLABELLED_NAME`
# exactly -- it is not exported, since it is an implementation detail of that
# module's table, but `_generate_report`'s own min_frac filter has to name it
# too when deciding which row `min_frac` filtering may never drop. Same
# constant, same reasoning, as `scripts/localize.py`'s own
# `_UNLABELLED_STRUCTURE_NAME`.
_UNLABELLED_STRUCTURE_NAME = "unlabelled"

# A real multi-series brain MRI study (localisers, scouts, T1/T1CE/T2/FLAIR,
# sometimes DWI/perfusion series a real hospital PACS exports alongside them)
# can run to several hundred MB compressed; 2 GiB is generous headroom over
# that so a genuine study is never rejected, while still bounding how much an
# unbounded upload can make this process buffer in memory at once -- the same
# resource-abuse-limit reasoning as `jobs.py`'s `MAX_UPLOAD_BYTES`, just sized
# for a whole DICOM study instead of one NIfTI volume.
MAX_STUDY_ZIP_BYTES = 2 * 1024**3

# Limits on what a .zip may unpack to. A few megabytes of zip can expand to
# fill the disk, so both are checked before anything is written. Both sit far
# above a real brain MRI study.
MAX_STUDY_UNCOMPRESSED_BYTES = 8 * 1024**3
MAX_STUDY_ZIP_FILES = 50_000

_COPY_CHUNK_BYTES = 1024 * 1024

# The temporary files `api._save_upload` writes into the job root. It removes
# them itself; one survives only if the process died during an upload.
_LEFTOVER_UPLOAD_GLOB = "upload-*.zip.part"

# Distributions whose version can change a live result, as pip names them.
_REPORTED_LIBRARIES = (
    "torch",
    "monai",
    "numpy",
    "scipy",
    "nibabel",
    "antspyx",
    "brainles-preprocessing",
    "brainles-hd-bet",  # the copy that runs; the "HD-BET" package is not used
    "dcm2niix",
    "pydicom",
    "highdicom",
)

_EXPORT_FAILED_REASON = "The export failed unexpectedly; see the server log."
_RANGE_FAILED_REASON = "The volume range could not be computed; see the server log."
_RANGE_OTHER_SETUP_REASON = "The volume range was set for another version or setting of the model."

# What `zipfile` raises for an archive that is damaged, lies about its sizes,
# is encrypted, uses an unsupported compression, or names a file and a folder
# the same thing. All are the upload's fault, not the server's.
_UNREADABLE_ZIP_ERRORS = (
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    RuntimeError,
    FileExistsError,
    IsADirectoryError,
    NotADirectoryError,
)
_UNREADABLE_ZIP_MESSAGE = (
    "This .zip could not be unpacked: it is damaged, password protected or in an "
    "unusual format. Make a new, plain .zip and upload that."
)

# The sliding-window overlap the cohort evaluations, the gate's thresholds and
# the conformal fit were computed with.
_DEFAULT_CLINICAL_OVERLAP = 0.5

JobState = Literal["queued", "running", "done", "refused", "failed"]


@dataclass
class ClinicalJob:
    """State of one clinical (raw DICOM study) job.

    See the module docstring for why `"refused"` is a distinct state from
    `"failed"`, and for the fixed pipeline order that populates the fields
    below, roughly left-to-right through the pipeline.

    Attributes:
        job_id: Server-generated identifier (`uuid.uuid4().hex`).
        state: Current lifecycle state.
        stage: Human-readable label for what is happening right now. Free
            text -- callers should not match on it beyond display.
        progress: Fraction complete, `0.0`..`1.0`, monotonically
            non-decreasing over the job's lifetime.
        case_id: The preprocessed-case identifier this job produces (equal
            to `job_id`).
        error: Set whenever `state` is `"refused"` or `"failed"`, naming the
            reason (which check refused, or what broke). `None` otherwise.
        ingest_result: `_ingest_result_to_dict` of E1's `IngestResult`, or
            `None` before E1 has run. Written even when E1 leads straight to
            a refusal -- it is the audit trail.
        input_qc_pre: E3's `InputQCReport.to_dict()` from the check run on
            the raw ingested volumes, before E2. `None` before that check
            has run.
        input_qc_post: E3's `InputQCReport.to_dict()` from the check run
            after E2, with the brain mask (when E2 produced one). `None`
            before that check has run.
        preprocess_warnings: E2's `PreprocessResult.warnings`, or `None`
            before E2 has run.
        gatekeeper_decision: E5's `GateDecision.to_dict()`, or `None` before
            the gatekeeper has run.
        created_at: `time.time()` when the job was created.
        updated_at: `time.time()` of the most recent state change.
        entered_age_years: Patient age the uploader typed in, or `None`.
            Used for the gatekeeper's age check only when the DICOM files
            carry no age; the DICOM value always wins. Has a default, like
            every field below it, so `job.json` files written before these
            fields existed still load.
        patient_id: Patient ID read from the chosen series, or `None`.
        study_date: Examination date (`YYYY-MM-DD`), or `None`.
        study_uid: StudyInstanceUID, or `None`.
        prior_treatment: The uploader's answer about earlier surgery or
            radiotherapy: `"none"`, `"yes"` or `"unknown"`.
        diagnosis: The uploader's answer about the disease: `"glioma"` (known
            or suspected), `"other"` or `"unknown"`.
        segmentation_model: The model this job uses, chosen when it starts to
            run. Its cached files are stored under this name.
    """

    job_id: str
    state: JobState
    stage: str
    progress: float
    case_id: str
    error: str | None
    ingest_result: dict[str, Any] | None
    input_qc_pre: dict[str, Any] | None
    input_qc_post: dict[str, Any] | None
    preprocess_warnings: tuple[str, ...] | None
    gatekeeper_decision: dict[str, Any] | None
    created_at: float
    updated_at: float
    entered_age_years: float | None = None
    patient_id: str | None = None
    study_date: str | None = None
    study_uid: str | None = None
    prior_treatment: str = "unknown"
    diagnosis: str = "unknown"
    segmentation_model: str = _CLINICAL_EXPERIMENT


# In-process job store -- see the module docstring for why this is a
# separate dict from `jobs._JOBS`, under the same lock-guards-both-together
# pattern `jobs.py` uses.
_LOCK = threading.Lock()
_CLINICAL_JOBS: dict[str, ClinicalJob] = {}

# The single worker's queue. `_WAITING` mirrors the queue's order so a position
# can be read and a deleted job dropped, which `queue.Queue` itself cannot do.
# `_WAITING`, `_ACTIVE_JOB_ID` and `_WORKER` are guarded by `_LOCK`.
_QUEUE: queue.Queue[tuple[Settings, str]] = queue.Queue()
_WAITING: list[str] = []
_ACTIVE_JOB_ID: str | None = None
_WORKER: threading.Thread | None = None


@functools.lru_cache(maxsize=1)
def _code_state() -> tuple[str | None, bool | None]:
    """The git revision of the running code, read once per process.

    First called at server start (`rehydrate_clinical_jobs`), so a commit made
    while the server runs is not reported for code that was loaded before it.

    Returns:
        `neurovision.utils.provenance.git_revision(REPO_ROOT)`.
    """
    return git_revision(REPO_ROOT)


def _conformal_fit_path() -> Path:
    """Path to the frozen conformal `fit.json` for the one deployed model.

    Hardcoded to `outputs/conformal/neurovision/fit.json` rather than
    derived from any `Settings`/`cfg` value -- this artifact belongs to the
    ONE deployed `neurovision` checkpoint, the same convention
    `configs/analysis/default.yaml`'s `qc_validate.checkpoint` already uses
    for the same reason (see that file's comment on why it is not
    `${output_dir}`-interpolated). A function, not a bare module-level
    constant, so a test can monkeypatch it to point at a small synthetic
    `fit.json` instead of the real repo file.

    Returns:
        `REPO_ROOT / "outputs/conformal/neurovision/fit.json"`.
    """
    return REPO_ROOT / "outputs" / "conformal" / _CLINICAL_EXPERIMENT / "fit.json"


# ---------------------------------------------------------------------------
# create_clinical_job / get / list / delete / start
# ---------------------------------------------------------------------------


def study_too_large_message(size: int | None = None) -> str:
    """The sentence shown when an upload is over `MAX_STUDY_ZIP_BYTES`.

    Args:
        size: The upload's size in bytes, or `None` if reading stopped at the
            limit, so the full size is not known.
    """
    subject = "too large" if size is None else f"{size / 1024**2:.0f} MB"
    return (
        f"This file is {subject}; the limit is {MAX_STUDY_ZIP_BYTES / 1024**2:.0f} MB. "
        "Upload one study at a time."
    )


def _copy_at_most(source: IO[bytes], target: IO[bytes], limit: int) -> None:
    """Copies `source` to `target`, refusing to write more than `limit` bytes.

    A zip's list of files can understate how big a member really is, so the
    declared size that passed the total check is also enforced while writing.

    Args:
        source: An open zip member.
        target: The file being written.
        limit: The size the archive declared for this member.

    Raises:
        ValueError: If `source` holds more than `limit` bytes.
    """
    written = 0
    while chunk := source.read(_COPY_CHUNK_BYTES):
        written += len(chunk)
        if written > limit:
            raise ValueError(_UNREADABLE_ZIP_MESSAGE)
        target.write(chunk)


def create_clinical_job(
    settings: Settings,
    dicom_zip: bytes | Path,
    entered_age_years: float | None = None,
    prior_treatment: str = "unknown",
    diagnosis: str = "unknown",
) -> ClinicalJob:
    """Validates and extracts a raw DICOM study .zip, then queues a job.

    Every zip member is checked for path traversal ("zip slip") BEFORE any
    member is extracted: a member whose path would resolve outside this
    job's own `raw_dicom/` directory (e.g. `"../../etc/passwd"`, or an
    absolute path) causes the WHOLE archive to be rejected, with nothing
    extracted -- the same "never trust a caller-controlled path component"
    discipline `jobs.py`'s module docstring states for upload role names,
    applied here to a zip member's internal path instead.

    Args:
        settings: Resolved backend settings, used only to locate
            `jobs.job_root(settings)`.
        dicom_zip: A `.zip` archive containing one DICOM study's files, in
            an arbitrarily nested directory layout: its raw bytes, or the
            path of a file holding it. The file is only read, never removed.
        entered_age_years: Optional patient age typed in by the uploader
            (already range-checked by the caller). Stored on the job.
        prior_treatment: The uploader's answer about earlier surgery or
            radiotherapy: `"none"`, `"yes"` or `"unknown"`.
        diagnosis: The uploader's answer about the disease: `"glioma"`,
            `"other"` or `"unknown"`.

    Returns:
        A new `ClinicalJob` in state `"queued"`.

    Raises:
        ValueError: If `prior_treatment` or `diagnosis` is not a known answer; if
            `dicom_zip` is empty, is larger than `MAX_STUDY_ZIP_BYTES` or is
            not a valid zip archive; if it declares more than
            `MAX_STUDY_ZIP_FILES` files or `MAX_STUDY_UNCOMPRESSED_BYTES`
            unpacked; if a member cannot be unpacked; or if a member's path
            would extract outside this job's raw DICOM directory (naming the
            offending member). Nothing is left on disk in any of these cases.
    """
    # The ValueError texts below are shown verbatim on the upload page, so
    # they are written for the person uploading; technical detail goes to the log.
    if prior_treatment not in PRIOR_TREATMENT_ANSWERS:
        raise ValueError("Earlier treatment must be answered with none, yes or unknown.")
    if diagnosis not in DIAGNOSIS_ANSWERS:
        raise ValueError("The disease must be answered with glioma, other or unknown.")
    from_file = isinstance(dicom_zip, Path)
    size = dicom_zip.stat().st_size if from_file else len(dicom_zip)
    if not size:
        raise ValueError("The file is empty. Choose the .zip that holds the DICOM study.")
    if size > MAX_STUDY_ZIP_BYTES:
        logger.warning(
            "create_clinical_job: dicom_zip is %d bytes, over the %d-byte limit",
            size,
            MAX_STUDY_ZIP_BYTES,
        )
        raise ValueError(study_too_large_message(size))

    try:
        archive = zipfile.ZipFile(dicom_zip if from_file else io.BytesIO(dicom_zip))
    except zipfile.BadZipFile as exc:
        logger.warning("create_clinical_job: dicom_zip is not a valid zip archive: %s", exc)
        raise ValueError(
            "This is not a .zip file. Put the study's DICOM folder in a .zip and upload that."
        ) from exc

    job_id = uuid.uuid4().hex
    job_dir = jobs.job_root(settings) / job_id
    raw_dicom_dir = job_dir / "raw_dicom"
    root_resolved = raw_dicom_dir.resolve()

    with archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if len(members) > MAX_STUDY_ZIP_FILES:
            raise ValueError(
                f"This .zip holds {len(members):,} files; the limit is "
                f"{MAX_STUDY_ZIP_FILES:,}. Upload one study at a time."
            )
        declared = sum(member.file_size for member in members)
        if declared > MAX_STUDY_UNCOMPRESSED_BYTES:
            raise ValueError(
                f"This .zip unpacks to {declared / 1024**2:,.0f} MB; the limit is "
                f"{MAX_STUDY_UNCOMPRESSED_BYTES / 1024**2:,.0f} MB. Upload one study at a time."
            )

        # Validate EVERY member before extracting ANY of them: a zip-slip
        # guard that rejects the archive after having already extracted a
        # few "safe" members first would still have written attacker-chosen
        # content to disk.
        targets: list[tuple[zipfile.ZipInfo, Path]] = []
        for member in members:
            destination = (raw_dicom_dir / member.filename).resolve()
            escapes = destination != root_resolved and root_resolved not in destination.parents
            if escapes:
                logger.warning(
                    "create_clinical_job: zip member %r would extract outside the job's "
                    "raw DICOM directory; refusing the whole archive, extracting nothing.",
                    member.filename,
                )
                raise ValueError(
                    "This .zip has a file path that points outside the archive "
                    f"({member.filename}), so it was not opened."
                )
            targets.append((member, destination))

        try:
            raw_dicom_dir.mkdir(parents=True, exist_ok=True)
            for member, destination in targets:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as target:
                    _copy_at_most(source, target, member.file_size)
        except _UNREADABLE_ZIP_ERRORS as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            # The exception text can hold file names from the study, which may name
            # the patient, so only its type is logged.
            logger.warning(
                "create_clinical_job: the archive could not be unpacked (%s)", type(exc).__name__
            )
            raise ValueError(_UNREADABLE_ZIP_MESSAGE) from exc
        except Exception:
            # A half-unpacked study must not stay behind, whatever went wrong.
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

    now = time.time()
    job = ClinicalJob(
        job_id=job_id,
        state="queued",
        stage="queued",
        progress=0.0,
        case_id=job_id,
        error=None,
        ingest_result=None,
        input_qc_pre=None,
        input_qc_post=None,
        preprocess_warnings=None,
        gatekeeper_decision=None,
        created_at=now,
        updated_at=now,
        entered_age_years=entered_age_years,
        prior_treatment=prior_treatment,
        diagnosis=diagnosis,
    )
    with _LOCK:
        _CLINICAL_JOBS[job_id] = job
        snapshot = asdict(job)
    _persist_clinical_job(settings, job_id, snapshot)
    logger.info("Queued clinical job %s (%d DICOM file(s))", job_id, len(members))
    return job


def get_clinical_job(job_id: str) -> ClinicalJob | None:
    """Current state of one clinical job, or `None` if unknown.

    Returns the SAME `ClinicalJob` instance held in the in-process store,
    not a copy -- a caller polling this while `run_clinical_job` executes
    sees live `stage` / `progress` updates for free.

    Args:
        job_id: A job id, as returned by `create_clinical_job`.

    Returns:
        The `ClinicalJob`, or `None` if `job_id` is not known.
    """
    with _LOCK:
        return _CLINICAL_JOBS.get(job_id)


def list_clinical_jobs() -> list[ClinicalJob]:
    """All known clinical jobs, newest first (by `created_at`)."""
    with _LOCK:
        return sorted(_CLINICAL_JOBS.values(), key=lambda job: job.created_at, reverse=True)


def _job_json_path(settings: Settings, job_id: str) -> Path:
    """Where one clinical job's persisted state lives.

    Args:
        settings: Resolved backend settings, used only to locate
            `jobs.job_root(settings)`.
        job_id: A job id.

    Returns:
        `jobs.job_root(settings) / job_id / "job.json"`.
    """
    return jobs.job_root(settings) / job_id / "job.json"


def _persist_clinical_job(settings: Settings, job_id: str, snapshot: dict[str, Any]) -> None:
    """Writes one job's state snapshot to `job.json`, atomically, best-effort.

    Takes the already-serialised snapshot dict (an `dataclasses.asdict(job)`
    taken by the caller, typically under `_LOCK`) rather than the `job`
    object itself, so this function never needs the lock and can safely run
    after it has been released.

    Written to `<job_id>/job.json.tmp` first, then moved into place with
    `os.replace` -- a reader (this process rehydrating on the next
    restart, or a human `cat`-ing the file) never observes a half-written
    file, and no stray `.tmp` file is left behind on success.

    Never raises: persistence is a convenience for surviving a restart, not
    a correctness requirement, so any I/O failure (full disk, missing
    directory, permission error) is logged at ERROR with a traceback and
    swallowed -- a job must keep running even if its disk write fails.

    Args:
        settings: Resolved backend settings, used only to locate
            `jobs.job_root(settings)`.
        job_id: The job this snapshot belongs to.
        snapshot: A JSON-native dict (every field of `ClinicalJob` is
            already a plain type once `preprocess_warnings`'s tuple is
            accepted by `json.dumps`, which serialises a tuple exactly like
            a list).
    """
    path = _job_json_path(settings, job_id)
    tmp_path = path.parent / f"{path.name}.tmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(snapshot, indent=2))
        os.replace(tmp_path, path)
    except OSError:
        logger.error(
            "_persist_clinical_job: failed to write %s for job %s; continuing without "
            "persisting this update",
            path,
            job_id,
            exc_info=True,
        )


def _update_clinical_job(settings: Settings, job: ClinicalJob, **fields: object) -> None:
    """Mutates `job`'s fields in place, bumps `updated_at`, and persists to `job.json`.

    The mutation and the `asdict` snapshot happen under `_LOCK`; the disk
    write happens after the lock is released, so a slow write never blocks
    another thread's read of `job`'s in-memory state.

    Args:
        settings: Resolved backend settings, forwarded to
            `_persist_clinical_job` for `jobs.job_root(settings)`
            resolution.
        job: The job to mutate. Must already be the instance held in
            `_CLINICAL_JOBS` (same convention as before this change).
        **fields: Field name -> new value, applied via `setattr`.
    """
    with _LOCK:
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = time.time()
        snapshot = asdict(job)
    _persist_clinical_job(settings, job.job_id, snapshot)


def _remove_leftover_uploads(root: Path) -> None:
    """Deletes half-received uploads left directly in `root` by a crashed process.

    Each one holds a patient's whole study, so it must not stay. The file names
    are random, so they are safe to log.

    Args:
        root: The job root.
    """
    for path in root.glob(_LEFTOVER_UPLOAD_GLOB):
        if not path.is_file():
            continue
        try:
            path.unlink()
        except OSError:
            logger.warning("Could not delete the leftover upload %s", path.name, exc_info=True)
        else:
            logger.info("Deleted the leftover upload %s", path.name)


def rehydrate_clinical_jobs(settings: Settings) -> int:
    """Repopulates `_CLINICAL_JOBS` from `job.json` files left by a prior process.

    Called once, from `app.backend.api.create_app`, before the first
    request is served. Scans `jobs.job_root(settings)` for
    `<job_id>/job.json` files and loads each into `_CLINICAL_JOBS` -- unless
    a job with that id is already in memory (e.g. this function is called
    twice, or a job was somehow created between two calls), in which case
    the in-memory copy wins and the file is left untouched.

    A job whose persisted `state` was still `"queued"` or `"running"` was
    interrupted by the restart -- nothing here puts it back on the queue, so it
    is rehydrated as `state="failed"` with a named `error`, and that corrected
    state is written back to `job.json` so a second rehydration (or a human
    reading the file) sees the same answer.

    Half-received `upload-*.zip.part` files in the job root are deleted first.

    A `job.json` that fails to parse, or whose `state` is not one of
    `JobState`'s literal values, is logged at WARNING and skipped -- a
    corrupt file from an old, incompatible version of this module must
    never crash server startup.

    Args:
        settings: Resolved backend settings, used to locate
            `jobs.job_root(settings)`.

    Returns:
        The number of jobs newly loaded into `_CLINICAL_JOBS` (0 if none,
        or if every job on disk was already in memory).
    """
    _code_state()  # read the revision now, while it still matches the loaded code
    _remove_leftover_uploads(jobs.job_root(settings))
    valid_states = get_args(JobState)
    loaded = 0
    for job_dir in sorted(jobs.job_root(settings).iterdir()):
        job_json = job_dir / "job.json"
        if not job_json.is_file():
            continue
        job_id = job_dir.name

        try:
            data = json.loads(job_json.read_text())
            warnings = data.get("preprocess_warnings")
            data["preprocess_warnings"] = tuple(warnings) if warnings is not None else None
            if data.get("state") not in valid_states:
                raise ValueError(f"unknown state {data.get('state')!r}")
            job = ClinicalJob(**data)
        except Exception:  # noqa: BLE001 - a corrupt job.json must never crash startup
            logger.warning(
                "rehydrate_clinical_jobs: skipping unreadable %s", job_json, exc_info=True
            )
            continue

        interrupted = job.state in ("queued", "running")
        if interrupted:
            job.state = "failed"
            job.error = "Backend restarted before this job finished; upload the study again."
            job.updated_at = time.time()

        with _LOCK:
            if job_id in _CLINICAL_JOBS:
                continue
            _CLINICAL_JOBS[job_id] = job

        if interrupted:
            _persist_clinical_job(settings, job_id, asdict(job))
        loaded += 1

    if loaded:
        logger.info("rehydrate_clinical_jobs: loaded %d clinical job(s) from disk", loaded)
    return loaded


class JobRunningError(RuntimeError):
    """A job cannot be deleted while the worker is writing its files."""


def delete_clinical_job(settings: Settings, job_id: str) -> bool:
    """Removes a clinical job and everything it wrote to disk.

    Args:
        settings: Resolved backend settings, used to locate `jobs.job_root`.
        job_id: A job id.

    Returns:
        `True` if the job existed (in the in-memory store, on disk, or
        both) and was removed; `False` if there was nothing to remove.

    Raises:
        ValueError: If `job_id` resolves to a directory outside
            `jobs.job_root(settings)` -- the same "never trust an id used as
            a path component" discipline `jobs.delete_job` applies.
        JobRunningError: If the worker is running this job now. Its folder is
            being written, and the finished result would come back after the
            user was told it is gone.
    """
    root = jobs.job_root(settings).resolve()
    job_dir = (root / job_id).resolve()
    if job_dir != root and root not in job_dir.parents:
        raise ValueError(
            f"delete_clinical_job: resolved job directory {job_dir} falls outside "
            f"job_root {root}; refusing to delete"
        )

    with _LOCK:
        if job_id == _ACTIVE_JOB_ID:
            raise JobRunningError(f"clinical job {job_id!r} is running; delete it after it ends.")
        existed_in_store = _CLINICAL_JOBS.pop(job_id, None) is not None
        if job_id in _WAITING:
            _WAITING.remove(job_id)  # the worker skips what is no longer listed

    existed_on_disk = job_dir.is_dir()
    if existed_on_disk:
        shutil.rmtree(job_dir)

    return existed_in_store or existed_on_disk


def start_clinical_job(settings: Settings, job_id: str) -> None:
    """Puts a queued clinical job in line for the single worker thread.

    Returns at once: progress and the terminal result are read back through
    `get_clinical_job`. The worker is started on first use. Asking again for a
    job that is already waiting or running does nothing.

    Args:
        settings: Resolved backend settings, forwarded to `run_clinical_job`.
        job_id: A job created by `create_clinical_job`.
    """
    global _WORKER
    with _LOCK:
        if job_id in _WAITING or job_id == _ACTIVE_JOB_ID:
            return
        _WAITING.append(job_id)
        _QUEUE.put((settings, job_id))
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(
                target=_work_through_queue, daemon=True, name="nvx-clinical-worker"
            )
            _WORKER.start()


def queue_position(job_id: str) -> int | None:
    """How many jobs are ahead of a waiting job, the running one included.

    Args:
        job_id: A job id.

    Returns:
        The number ahead (`0` means it is next to run), or `None` if the job is
        unknown, is not in state `"queued"`, or was never put in line.
    """
    with _LOCK:
        job = _CLINICAL_JOBS.get(job_id)
        if job is None or job.state != "queued":
            return None
        if job_id in _WAITING:
            return _WAITING.index(job_id) + (_ACTIVE_JOB_ID is not None)
        return 0 if job_id == _ACTIVE_JOB_ID else None


def _work_through_queue() -> None:
    """The worker thread: runs waiting jobs one at a time, in order, for ever."""
    global _ACTIVE_JOB_ID
    while True:
        settings, job_id = _QUEUE.get()
        try:
            with _LOCK:
                if job_id not in _WAITING:  # deleted while it waited
                    continue
                _WAITING.remove(job_id)
                _ACTIVE_JOB_ID = job_id
            run_clinical_job(settings, job_id)
        except Exception:  # noqa: BLE001 - one bad job must not stop the ones behind it
            logger.error("Clinical worker: job %s raised unexpectedly", job_id, exc_info=True)
            _fail_unfinished_job(settings, job_id)
        finally:
            with _LOCK:
                if _ACTIVE_JOB_ID == job_id:
                    _ACTIVE_JOB_ID = None
            _QUEUE.task_done()


def _fail_unfinished_job(settings: Settings, job_id: str) -> None:
    """Marks a job `"failed"` if it was left waiting or running, so it is not polled for ever."""
    job = get_clinical_job(job_id)
    if job is None or job.state not in ("queued", "running"):
        return
    try:
        _update_clinical_job(
            settings,
            job,
            state="failed",
            error="Something went wrong while this study was being processed. Upload it again.",
        )
    except Exception:  # noqa: BLE001 - already handling a failure; the worker must go on
        logger.error("Clinical worker: could not record the failure of %s", job_id, exc_info=True)


# ---------------------------------------------------------------------------
# Config composition
# ---------------------------------------------------------------------------


def _compose_clinical_cfg() -> Any:
    """Composes the shared, CPU-only config used by E1, E2, E3 and E5.

    Unlike `inference._compose_cfg`, this never builds a segmentation model
    (E1-E3 read only `cfg.clinical.*`; E5 reads only
    `cfg.clinical.gatekeeper`), so it needs no `+experiment=...` override --
    just `device=cpu`, so nothing downstream can disagree about the device.
    `cfg.clinical.*` and `cfg.analysis.*` are both reachable off the result:
    `configs/config.yaml`'s `defaults:` list already includes `clinical:
    default` and `analysis: default`.

    Guarded by `inference._HYDRA_LOCK` -- the SAME lock every other Hydra
    composition in this backend uses, since `hydra.compose` mutates a
    process-global singleton and two threads composing at once can corrupt
    each other's state.

    Returns:
        The composed `DictConfig`.
    """
    import hydra

    config_dir = str(REPO_ROOT / "configs")
    with inference._HYDRA_LOCK:
        with hydra.initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = hydra.compose(config_name="config", overrides=["device=cpu"])
    return cfg


def _load_qc_model_and_cfg(qc_checkpoint: Path) -> tuple[Any, Any]:
    """Builds `SegQC`, composes its own `model=segqc` config, and loads its checkpoint.

    Degrades gracefully rather than crashing the whole job: a fresh clone of
    this repo may not have `outputs/neurovision/qc/best.pt` restored yet, and
    a missing QC checkpoint should mean "predicted_dice is unavailable for
    this case", never a hard failure of the whole clinical pipeline.

    Args:
        qc_checkpoint: Path to the trained `SegQC` checkpoint (this
            project's convention: `outputs/neurovision/qc/best.pt`).

    Returns:
        `(model, cfg)`: `model` in eval mode on CPU, and the composed config
        it was built from (`_live_predicted_dice` needs
        `cfg.inference.postprocess` off it). `(None, None)` if
        `qc_checkpoint` does not exist on disk.
    """
    if not qc_checkpoint.is_file():
        logger.warning(
            "_load_qc_model_and_cfg: no SegQC checkpoint at %s; predicted_dice will be "
            "unavailable for this clinical job.",
            qc_checkpoint,
        )
        return None, None

    import hydra

    config_dir = str(REPO_ROOT / "configs")
    with inference._HYDRA_LOCK:
        with hydra.initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = hydra.compose(config_name="config", overrides=["model=segqc", "device=cpu"])

    device = get_device(cfg)  # resolves to cpu, since cfg.device == "cpu" above
    model = build_segqc(cfg).to(device)
    load_checkpoint(
        qc_checkpoint, model, optimizer=None, map_location=str(device), restore_rng=False
    )
    model.eval()
    logger.info("_load_qc_model_and_cfg: loaded SegQC checkpoint %s", qc_checkpoint)
    return model, cfg


def _clinical_overlap() -> float:
    """The sliding-window overlap for clinical jobs, from `NVX_CLINICAL_OVERLAP`.

    Returns:
        The overlap, `0.5` when the variable is not set.

    Raises:
        ValueError: If the variable is not a number in `[0, 1)`.
    """
    raw = os.environ.get("NVX_CLINICAL_OVERLAP", str(_DEFAULT_CLINICAL_OVERLAP))
    try:
        overlap = float(raw)
    except ValueError:
        overlap = math.nan
    if not 0.0 <= overlap < 1.0:  # also False for NaN
        raise ValueError(f"NVX_CLINICAL_OVERLAP must be at least 0 and below 1, got {raw!r}.")
    return overlap


def after_treatment_available() -> bool:
    """Whether a study marked as already treated would be processed. Never raises."""
    try:
        at_cfg = _compose_clinical_cfg().clinical.after_treatment
        return (
            bool(at_cfg.enabled)
            and after_treatment.unusable_reason(at_cfg, _CLINICAL_EXPERIMENT) is None
        )
    except Exception:  # noqa: BLE001 - the health route must never fail
        logger.warning("The after-treatment settings could not be checked.", exc_info=True)
        return False


def clinical_segmentation_settings(
    job_prep_dir: Path, job_cache_dir: Path, model: str = _CLINICAL_EXPERIMENT
) -> Settings:
    """Builds a dedicated `Settings` for the segmentation step of a clinical job.

    For a `model` other than `neurovision` (the after-treatment nnU-Net) the
    checkpoint comes from `clinical.after_treatment.model_folder` and the
    overlap is nnU-Net's own. What follows is about `neurovision`.

    A clinical job ALWAYS segments with the `neurovision` checkpoint,
    independent of whatever experiment the generic `app.backend.config
    .Settings` the rest of the backend is configured to show (see the
    module docstring). So this function never reads a caller-supplied
    `Settings` for `checkpoint` / `experiment` at all: `checkpoint` is
    resolved from the (new) `NVX_CLINICAL_CHECKPOINT` environment variable,
    repo-relative-by-default via `_path_env` (the same resolution
    `app.backend.config` already uses for every other path-shaped setting),
    and `experiment` is the literal `"neurovision"`.

    `eval_dir` / `max_cases` / `report_dir` are never read by
    `app.backend.inference.segment_case`, so they are set to harmless,
    unused placeholders here rather than left as a required-positional
    crash. `demo_overlap` DOES affect `segment_case` (it drives the
    sliding-window overlap `inference._compose_cfg` composes with). It comes
    from `NVX_CLINICAL_OVERLAP`, default 0.5: the cohort evaluations, the
    gate's thresholds and the conformal fit were computed at 0.5, so a live
    study read at any other overlap is judged by limits that were not measured
    for it. `NVX_DEMO_OVERLAP` belongs to the demo viewer only, where a lower,
    faster value is harmless.

    Args:
        job_prep_dir: This job's own preprocessed-case directory
            (`jobs.job_root(settings)/job_id/prep`).
        job_cache_dir: This job's own live-inference cache directory
            (`jobs.job_root(settings)/job_id/cache`).
        model: The job's `segmentation_model`.

    Returns:
        A `Settings` ready to pass to `inference.segment_case` (or, for the
        second model, `inference.segment_case_nnunet`).
    """
    if model == _CLINICAL_EXPERIMENT:
        checkpoint = _path_env("NVX_CLINICAL_CHECKPOINT", "outputs/neurovision/checkpoints/best.pt")
        overlap = _clinical_overlap()
    else:
        at_cfg = _compose_clinical_cfg().clinical.after_treatment
        folder = after_treatment.resolve_path(at_cfg.model_folder)
        checkpoint = inference.nnunet_checkpoint_path(folder)
        overlap = after_treatment.NNUNET_OVERLAP
    return Settings(
        prep_dir=job_prep_dir,
        eval_dir=job_cache_dir,  # unused by segment_case; harmless placeholder
        checkpoint=checkpoint,
        experiment=model,
        cache_dir=job_cache_dir,
        max_cases=1,  # unused by segment_case
        demo_overlap=overlap,
        report_dir=job_cache_dir,  # unused by segment_case; harmless placeholder
    )


# ---------------------------------------------------------------------------
# The three derived, label-free safety signals
# ---------------------------------------------------------------------------


def _live_brightness_strength(image: np.ndarray) -> float | None:
    """How unevenly bright the images are, or `None` if that cannot be estimated.

    Takes about 5 seconds. The gate turns `None` into a caution, so a failure here never fails
    the job and never passes unnoticed either.

    Args:
        image: The case's preprocessed `image.npy`, `(4, D, H, W)`.
    """
    try:
        return estimate_shading(image).scan_strength
    except Exception:  # noqa: BLE001 -- see the docstring
        logger.exception("The brightness field could not be estimated")
        return None


def _live_predicted_dice(
    cfg: Any,
    qc_model: Any,
    logits: np.ndarray,
    image_modality: np.ndarray,
    regions: Sequence[str],
) -> dict[str, float]:
    """Runs the QC model on one case's saved logits, one region at a time.

    Args:
        cfg: The `model=segqc` composed config `qc_model` was built from
            (read for `cfg.inference.postprocess` and
            `cfg.analysis.qc.target_shape`).
        qc_model: The loaded `SegQC`, in eval mode.
        logits: `(3, D, H, W)` raw model logits, channel order `(ET, TC,
            WT)` -- exactly what `inference.cached_logits_path` persists.
        image_modality: `(D, H, W)` one MRI modality's voxel values (picked
            by `cfg.analysis.qc.modality_index` from the case's
            preprocessed `image.npy`).
        regions: Region names to score, e.g. `("WT", "TC")`.

    Returns:
        region -> the QC model's predicted Dice in `[0, 1]`, one entry per
        entry of `regions`.
    """
    pred_mask = (
        postprocess_logits(torch.from_numpy(logits).unsqueeze(0), cfg)[0].numpy().astype(np.uint8)
    )  # (3, D, H, W)
    entropy = entropy_from_logits(torch.from_numpy(logits)).numpy()  # (3, D, H, W), nats

    # `label` is a documented, deliberate dummy: `pack_sample` never reads
    # `.label` (verified by reading its body before writing this code), and
    # there is no ground truth for a live clinical case -- a zero array is a
    # structural placeholder, never a claim about this case.
    arrays = CaseArrays(
        pred_mask=pred_mask,
        label=np.zeros(pred_mask.shape[1:], dtype=np.int64),
        image_modality=image_modality,
        entropy=entropy,
    )

    target_shape = tuple(int(v) for v in cfg.analysis.qc.target_shape)
    result: dict[str, float] = {}
    for region in regions:
        region_channel = REGION_NAMES.index(region)
        packed = pack_sample(arrays, arrays.pred_mask, region_channel, target_shape)
        packed = packed.unsqueeze(0)  # (1, 3, D', H', W'): pack_sample has no batch dim
        with torch.no_grad():
            dice = qc_predicted_dice(qc_model(packed))
        result[region] = float(dice.item())
    return result


def _live_conformal_band_width(
    logits: np.ndarray,
    region_channel: int,
    fitted_threshold: float,
    reference_threshold: float = 0.5,
) -> float:
    """Ratio of the conformal (fitted-threshold) mask size to the reference-threshold mask size.

    Fully label-free: unlike `neurovision.uncertainty.conformal.CaseLossCurve
    .mask_inflation` (which needs ground truth to build its false-negative
    curve across many calibration cases), this is just two voxel counts of
    the SAME predicted probability map at two thresholds -- exactly the
    signal `judge_conformal_band` in `neurovision.inference.gatekeeper`
    needs, computed with no label at all.

    Args:
        logits: `(3, D, H, W)` raw model logits, channel order `(ET, TC,
            WT)`.
        region_channel: Which of the 3 region channels to read (0=ET, 1=TC,
            2=WT, per `neurovision.data.transforms.REGION_NAMES`).
        fitted_threshold: The region's fitted conformal threshold (from
            `_load_conformal_fitted_thresholds`).
        reference_threshold: The ordinary segmentation threshold the fitted
            threshold is compared against. Default `0.5`, this project's
            standard operating point.

    Returns:
        `fitted_voxels / ref_voxels`, or `float("nan")` if the
        reference-threshold mask has zero voxels (an empty reference mask
        makes the ratio undefined, not zero -- mirroring
        `CaseLossCurve.mask_inflation`'s own 0/0 handling).
        `neurovision.inference.gatekeeper`'s own `_is_bad_number` already
        treats NaN as "unmeasured" and REFUSEs an enabled signal on it, so
        this is not special-cased any further here.
    """
    prob = expit(logits[region_channel].astype(np.float64))
    ref_voxels = int((prob > reference_threshold).sum())
    fitted_voxels = int((prob > fitted_threshold).sum())
    if ref_voxels == 0:
        return float("nan")
    return fitted_voxels / ref_voxels


def conformal_band_side(
    fitted_threshold: float, reference_threshold: float = 0.5
) -> Literal["permissive", "restrictive"]:
    """Which side of the reference threshold a fitted conformal threshold falls on.

    F5 (2026-09-18): at the deployed operating point (`conformal_alpha=0.10`),
    `outputs/conformal/neurovision/fit.json` fits WT=0.725 and TC=0.6, both
    ABOVE the 0.5 reference threshold -- i.e. RESTRICTIVE, not permissive.
    `clinical_conformal_band_mask` used to assume every fitted threshold was
    permissive (fitted <= reference, so its mask could only be bigger than
    the reference mask) and raised on any case where that was not true. That
    assumption was never a property of the conformal calibration -- it
    depends on which alpha and region the fit lands on -- so it was refusing
    to serve the band at the exact operating point this project actually
    deploys. This function names the side so the caller can encode either
    one honestly instead of asserting one of them can't happen.

    Args:
        fitted_threshold: The region's fitted conformal threshold.
        reference_threshold: The ordinary segmentation threshold being
            compared against. Default `0.5`, this project's standard
            operating point.

    Returns:
        `"permissive"` if `fitted_threshold <= reference_threshold` (a lower
        threshold flags MORE voxels, so the fitted mask can only be a
        superset of the reference mask); `"restrictive"` otherwise (a higher
        threshold flags FEWER voxels, so the fitted mask can only be a
        subset of the reference mask).
    """
    if fitted_threshold <= reference_threshold:
        return "permissive"
    return "restrictive"


def clinical_conformal_band_mask(
    logits: np.ndarray,
    region_channel: int,
    fitted_threshold: float,
    *,
    reference_threshold: float = 0.5,
) -> np.ndarray:
    """Per-voxel conformal band, for visualization: which voxels are in which mask.

    Pure and label-free, like `_live_conformal_band_width` (which this does
    NOT replace -- that function stays the gatekeeper's scalar signal; this
    one is for drawing an overlay, at the SAME two thresholds on the SAME
    two masks).

    F5 (2026-09-18): this used to assume the fitted conformal threshold was
    always PERMISSIVE (`fitted_threshold <= reference_threshold`, so its mask
    could only be a superset of the reference mask) and raised `ValueError`
    otherwise. That assumption is false at the deployed operating point --
    `outputs/conformal/neurovision/fit.json` at `alpha=0.10` fits WT=0.725
    and TC=0.6, both RESTRICTIVE -- so the band could never be shown at the
    operating point this project actually deploys. See `conformal_band_side`.
    Both sides are now handled honestly: only the MEANING of the "band"
    voxels (encoded 128) changes with the side, not whether a band exists.

    Args:
        logits: `(3, D, H, W)` raw model logits, channel order (ET, TC, WT).
        region_channel: Which region channel to read (0=ET, 1=TC, 2=WT).
        fitted_threshold: The region's fitted conformal threshold.
        reference_threshold: The ordinary segmentation threshold, default 0.5.

    Returns:
        `(D, H, W)` uint8 array. Let `P = prob > reference_threshold` (the
        ordinary point-estimate mask) and `S = prob >= fitted_threshold` (the
        conformal set):
          - 0   = in neither mask
          - 255 = in both masks
          - 128 = in exactly one of the two masks. Which one depends on
                  `conformal_band_side(fitted_threshold, reference_threshold)`:
                  - permissive (fitted <= reference): the 128 voxels are
                    `S \\ P` -- the guaranteed-coverage margin BEYOND the
                    point estimate (voxels only the distribution-free
                    guarantee covers, not the point estimate).
                  - restrictive (fitted > reference): the 128 voxels are
                    `P \\ S` -- voxels the point estimate flags that fall
                    OUTSIDE the guaranteed-coverage set (the point estimate
                    is less conservative than the guarantee here).
                  Monotone thresholding of the SAME probability array means
                  only one of `S \\ P`, `P \\ S` can be non-empty for any
                  threshold pair, so this encoding is unambiguous -- asserted
                  below, not merely assumed.

    Raises:
        ValueError: If BOTH `S \\ P` and `P \\ S` are non-empty. For two
            thresholds applied to the same probability array this cannot
            happen (thresholding is monotone), so it would mean `S` and `P`
            were not, in fact, thresholds of the same underlying array --
            a real data inconsistency worth surfacing loudly rather than
            silently picking a side to encode.
    """
    prob = expit(logits[region_channel].astype(np.float64))
    point_mask = prob > reference_threshold  # P
    conformal_set = prob >= fitted_threshold  # S

    band_beyond_point = conformal_set & ~point_mask  # S \ P
    point_beyond_band = point_mask & ~conformal_set  # P \ S

    if band_beyond_point.any() and point_beyond_band.any():
        region_name = REGION_NAMES[region_channel]
        raise ValueError(
            f"clinical_conformal_band_mask: invariant violated for region {region_name!r} "
            f"(region_channel={region_channel}) -- at fitted_threshold={fitted_threshold}, "
            f"reference_threshold={reference_threshold}, both S\\P "
            f"({int(band_beyond_point.sum())} voxel(s)) and P\\S "
            f"({int(point_beyond_band.sum())} voxel(s)) are non-empty. Two thresholds on the "
            "same probability array can only disagree in one direction; this means S and P "
            "were not thresholds of the same underlying array."
        )

    band = np.zeros(prob.shape, dtype=np.uint8)
    band[band_beyond_point | point_beyond_band] = 128
    band[point_mask & conformal_set] = 255  # in both
    return band


def _load_conformal_fitted_thresholds(
    regions: Sequence[str], alpha: float, *, strict: bool
) -> dict[str, float]:
    """Loads the fitted conformal threshold for each region, at one alpha, from `fit.json`.

    Degrades gracefully when the file itself is absent (same philosophy as
    `_load_qc_model_and_cfg`): a caller with an empty dict back means
    `conformal_band` is simply not measured for this job, not a crash.

    Args:
        regions: Region names to look up, e.g. `("WT", "TC")`.
        alpha: `cfg.clinical.gatekeeper.conformal_alpha`, e.g. `0.10`. Keys
            are matched with a PLAIN f-string (`f"{alpha}"`), which for
            `alpha=0.1` gives `"0.1"` -- matching the key `"WT__alpha_0.1"`
            `scripts/conformal.py`'s `_fit_payload` actually writes. A
            fixed-decimals format (`f"{alpha:.2f}"` -> `"0.10"`) would
            silently miss every entry.
        strict: If `True`, a missing key or a null threshold raises (use
            this only when `conformal_band` can refuse a study). If
            `False`, either case is logged as a WARNING and that region is
            omitted from the result instead -- `conformal_band` is
            display-only, so a bad fit must not crash an otherwise-good job.

    Returns:
        region -> fitted threshold. `{}` if `_conformal_fit_path()` does not
        exist on disk. Under `strict=False`, regions with a missing key or a
        null threshold are simply absent from the dict.

    Raises:
        ValueError: If `strict=True` and a region's key is absent from the
            file, or if that entry's `"threshold"` is `None` (an infeasible
            fit cannot back a live signal).
    """
    path = _conformal_fit_path()
    if not path.is_file():
        logger.warning(
            "_load_conformal_fitted_thresholds: no fit.json at %s; conformal_band will be "
            "unavailable for this clinical job.",
            path,
        )
        return {}

    payload = json.loads(path.read_text())
    result: dict[str, float] = {}
    for region in regions:
        key = f"{region}__alpha_{alpha}"
        if key not in payload:
            if strict:
                raise ValueError(
                    f"_load_conformal_fitted_thresholds: missing key {key!r} in {path}."
                )
            logger.warning(
                "_load_conformal_fitted_thresholds: missing key %r in %s; region %r omitted "
                "(conformal_band is display-only).",
                key,
                path,
                region,
            )
            continue
        threshold = payload[key]["threshold"]
        if threshold is None:
            if strict:
                raise ValueError(
                    f"_load_conformal_fitted_thresholds: {path}'s entry for {key!r} has "
                    "threshold=null (an infeasible fit); it cannot back a live signal."
                )
            logger.warning(
                "_load_conformal_fitted_thresholds: %s's entry for %r has threshold=null "
                "(an infeasible fit); region %r omitted (conformal_band is display-only).",
                path,
                key,
                region,
            )
            continue
        result[region] = float(threshold)
    return result


# ---------------------------------------------------------------------------
# _ingest_result_to_dict
# ---------------------------------------------------------------------------


def _ingest_result_to_dict(result: IngestResult) -> dict[str, Any]:
    """Turns E1's `IngestResult` into a plain, `json.dumps`-safe dict.

    `IngestResult` has no built-in `.to_dict()`. Mirrors the shape
    `dicom_ingest.ingest_study`'s own `_build_manifest` writes to
    `ingest_manifest.json` on disk, rebuilt here from the already-in-memory
    result so a `ClinicalJob`'s own state carries the same audit trail
    without re-reading that file.

    Args:
        result: An `IngestResult` from `neurovision.data.dicom_ingest
            .ingest_study`.

    Returns:
        A JSON-serialisable dict: `paths` (role -> str path), `assignments`
        (series_uid -> `{role, score, reasons, outcome}`), `missing_roles`,
        `rejected` (`[{series_uid, reason}, ...]`), `warnings`,
        `patient_age_years` (P1.3a: read for a later gatekeeper signal,
        `None` when absent or when the assigned series disagreed) and
        `identity` (`StudyIdentity.to_dict()`, or `None`).
    """
    return {
        "paths": {role: str(path) for role, path in result.paths.items()},
        "assignments": {
            uid: {
                "role": assignment.role,
                "score": assignment.score,
                "reasons": list(assignment.reasons),
                "outcome": assignment.outcome.value,
            }
            for uid, assignment in result.assignments.items()
        },
        "missing_roles": list(result.missing_roles),
        "rejected": [{"series_uid": uid, "reason": reason} for uid, reason in result.rejected],
        "warnings": list(result.warnings),
        "patient_age_years": result.patient_age_years,
        "identity": None if result.identity is None else result.identity.to_dict(),
    }


# ---------------------------------------------------------------------------
# _export_dicom_seg (E6): the mask, as a DICOM Segmentation object.
# ---------------------------------------------------------------------------


def _class_map_to_regions(class_map: np.ndarray) -> np.ndarray:
    """Expands a `{0,1,2,3}` class map into `(3, D, H, W)` binary (ET, TC, WT) regions.

    The inverse of `neurovision.reporting.dicom_seg.classes_from_regions` --
    `write_dicom_seg` needs region channels IN, not a class map. Same nesting
    definition as `neurovision.data.transforms.ConvertToRegionsd._convert`
    and `app.backend.volumes.region_voxel_counts` (the canonical source of
    truth for these three lines): ET is class 3 alone, TC is necrotic core
    (1) or enhancing (3), WT is any nonzero class. Written directly rather
    than reusing `ConvertToRegionsd` itself, which is a MONAI dict-transform
    built for a keyed, tensor-based data-loading pipeline and is not a clean
    fit for a bare numpy array outside one.

    Args:
        class_map: `(D, H, W)` integer array, values in `{0, 1, 2, 3}`.

    Returns:
        `(3, D, H, W)` `uint8` array, channel order `(ET, TC, WT)`, values
        in `{0, 1}`.
    """
    et = class_map == 3
    tc = et | (class_map == 1)
    wt = tc | (class_map == 2)
    return np.stack([et, tc, wt], axis=0).astype(np.uint8)


def _series_uid_for_role(ingest_result: IngestResult, role: str) -> str | None:
    """Finds which series_uid E1 assigned to `role`, or `None` if none was.

    Args:
        ingest_result: E1's result.
        role: One of `neurovision.data.dicom_ingest.ROLES`.

    Returns:
        The series_uid whose `RoleAssignment.role == role`, or `None` if no
        series in `ingest_result.assignments` was assigned that role.
    """
    for uid, assignment in ingest_result.assignments.items():
        if assignment.role == role:
            return uid
    return None


def _collect_source_datasets(raw_dicom_dir: Path, series_uid: str) -> list[Any]:
    """Reads every DICOM file under `raw_dicom_dir` belonging to one series, header-only.

    Mirrors `neurovision.data.dicom_ingest.convert_series`'s own series-matching
    scan exactly (that function is the reference for "the real, correct way to
    collect one series' files" under this job's `raw_dicom/` directory): walk
    every file recursively, read its header only (`stop_before_pixels=True`,
    matching `dicom_seg.read_source_geometry`'s own stated "header only -- pixel
    data need not be loaded" contract), silently skip anything that is not
    readable DICOM (a DICOMDIR index, a stray README -- the same tolerance
    `read_series_headers`/`convert_series` already have for a real study
    folder), and keep the ones whose `SeriesInstanceUID` matches. This does NOT
    re-run role assignment; the series_uid to look for is already decided (see
    `_series_uid_for_role`).

    Args:
        raw_dicom_dir: This job's own extracted DICOM study directory
            (`<job_dir>/raw_dicom`).
        series_uid: The target series' `SeriesInstanceUID`.

    Returns:
        One `pydicom.Dataset` per matching file, in `raw_dicom_dir.rglob("*")`
        order (sorted, for a deterministic result). Possibly empty.
    """
    import pydicom

    datasets: list[Any] = []
    for path in sorted(Path(raw_dicom_dir).rglob("*")):
        if not path.is_file():
            continue
        try:
            dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:  # noqa: BLE001 - a study folder may hold non-DICOM files
            continue
        if str(getattr(dataset, "SeriesInstanceUID", "")) == series_uid:
            datasets.append(dataset)
    return datasets


@dataclass(frozen=True)
class SegExport:
    """What became of one job's DICOM segmentation.

    Attributes:
        path: The written `.dcm` file, or `None`.
        reason: Why there is none, in words for the report, or `None`. It holds
            no file path or job detail.
        native_volumes_mm3: WT/TC/ET volumes of the mask in the scanner's own
            geometry, or `None` if the mask was never resampled there.
        source_datasets: The source series' headers, if they were read, so the
            measurement report need not read the study again. They hold patient
            data, hence left out of `repr`.
    """

    path: Path | None
    reason: str | None
    native_volumes_mm3: dict[str, float] | None
    source_datasets: tuple[Any, ...] = field(default=(), repr=False, compare=False)


def _native_volumes_mm3(native_class_map: np.ndarray, affine: np.ndarray) -> dict[str, float]:
    """Nested region volumes of a class map on the scanner's own voxel grid.

    Args:
        native_class_map: Class map with values in `{0, 1, 2, 3}`.
        affine: Its `(4, 4)` voxel-to-mm affine.

    Returns:
        `{"WT", "TC", "ET"}` -> mm3.
    """
    from neurovision.anatomy.burden import region_mask

    # The determinant also gives the right voxel volume for a tilted acquisition.
    voxel_mm3 = float(abs(np.linalg.det(np.asarray(affine, dtype=np.float64)[:3, :3])))
    return {
        region: int(np.count_nonzero(region_mask(native_class_map, region))) * voxel_mm3
        for region in REPORT_REGIONS
    }


def _software_version_text() -> str | None:
    """The revision as written into the DICOM object, or `None` if unknown."""
    from neurovision.reporting.dicom_seg import revision_text

    return revision_text(*_code_state())


def _validate_dicom_seg_cfg(cfg: Any) -> None:
    """Validates the STATIC, config-derived parts of `cfg.clinical.dicom_seg`.

    Deliberately separate from `write_dicom_seg`'s own `ValueError`s (raised
    inside `neurovision.reporting.dicom_seg.write_dicom_seg`, per its
    `Raises` docstring): that function's checks mix genuine PER-CASE outcomes
    (a geometry mismatch against one job's own source series; one job's
    all-empty predicted class map) with checks that are actually properties
    of the CONFIG alone (`segmentation_type` not `"BINARY"`; an over-length
    `series_description`) -- wrong here means wrong for every job, forever,
    not just this one. `_export_dicom_seg`'s own `except ValueError` around
    `write_dicom_seg`'s call treats every one of those identically (a routine
    WARNING, no SEG object for this job), which is correct for the per-case
    ones but would quietly bury a config bug behind that same unremarkable
    per-job log line. This function exists so the caller (`run_clinical_job`)
    can check the config-derived pieces ONCE, from a call site that is NOT
    inside that narrow `except ValueError`, so a config bug instead surfaces
    through the caller's generic "something unexpected happened in this
    chain" handling -- logged distinguishably (see that call site) rather
    than silently.

    Does not check `regions`' shape/values (also named in
    `write_dicom_seg`'s `Raises` section): that one is driven entirely by
    `_class_map_to_regions`'s own output, which is well-formed by
    construction, never by anything in `cfg` -- there is no static config
    value to validate for it.

    Args:
        cfg: The composed config; reads `cfg.clinical.dicom_seg`.

    Raises:
        ValueError: If `cfg.clinical.dicom_seg.segmentation_type` is not
            `"BINARY"`, or if `cfg.clinical.dicom_seg.series_description` is
            longer than 64 characters -- DICOM's Long String (LO) value
            representation, which is what `SeriesDescription` uses, caps a
            value at 64 characters (the same limit
            `write_dicom_seg` itself enforces immediately before writing;
            checking it here as well means a misconfigured description is
            caught before any of this job's uncrop/resample work runs, not
            only after `write_dicom_seg` gets around to it).
    """
    dicom_seg_cfg = cfg.clinical.dicom_seg

    if dicom_seg_cfg.segmentation_type != "BINARY":
        raise ValueError(
            "_validate_dicom_seg_cfg: cfg.clinical.dicom_seg.segmentation_type must be "
            f"'BINARY', got {dicom_seg_cfg.segmentation_type!r}. This is a STATIC "
            "configuration problem -- it would misconfigure DICOM-SEG export for every "
            "clinical job, not just this one -- so it is checked here, separately from "
            "write_dicom_seg's own per-job ValueError, precisely so it cannot be mistaken for "
            "a routine per-case geometry refusal."
        )

    from neurovision.reporting.dicom_seg import series_description_for

    # Both forms, so a too-long caution form does not wait for the first
    # cautioned patient to be noticed.
    series_description = max(
        (series_description_for(dicom_seg_cfg, v) for v in ("proceed", "proceed_with_caution")),
        key=len,
    )
    if len(series_description) > 64:
        raise ValueError(
            "_validate_dicom_seg_cfg: cfg.clinical.dicom_seg.series_description is "
            f"{len(series_description)} characters, over DICOM's Long String (LO) "
            "SeriesDescription limit of 64. This is a STATIC configuration problem, checked "
            "here separately from write_dicom_seg's own per-job ValueError for the same "
            "reason as the segmentation_type check above."
        )


def _export_dicom_seg(
    job: ClinicalJob,
    preprocess_result: PreprocessResult,
    ingest_result: IngestResult,
    clinical_settings: Settings,
    job_dir: Path,
    cfg: Any,
) -> SegExport:
    """Exports E6's DICOM-SEG object for one finished clinical job, or gives up cleanly.

    The chain, in the order actually executed: (1) uncrop the cropped
    research-frame prediction back to the FULL, uncropped atlas-space grid E2
    produced (`neurovision.inference.postprocess.uncrop_to_original`, using
    `<job_prep_dir>/<case_id>/meta.json`'s `bbox`/`original_shape` -- read via
    `app.backend.volumes.read_meta`, the same helper the research/demo path
    already uses for this exact file); (2) resample THAT ATLAS-SPACE CLASS MAP
    -- not yet split into regions -- into the center-role modality's native
    (pre-E2) geometry, through E2's own saved inverse transform
    (`neurovision.data.clinical_resample.resample_mask_to_source`); this order
    matters and cannot be reversed, because `resample_mask_to_source`'s own
    docstring states its `mask` argument is a class map, not region channels;
    (3) find the center-role series' own raw DICOM headers under this job's
    `raw_dicom/` directory (`_series_uid_for_role` + `_collect_source_datasets`)
    and sort them into physical slice order
    (`neurovision.reporting.dicom_frames.sort_datasets_along_normal`) -- this
    has to happen BEFORE the next step, since sampling needs to know which
    DICOM pixel grid to sample onto; (4) sample the resampled, native-space
    class map onto that exact DICOM pixel grid, via the source series' own
    geometry and the resampled mask's own NIfTI affine
    (`neurovision.reporting.dicom_frames.mask_to_dicom_frames`) -- NOT by
    assuming the NIfTI array's `(x, y, z)` axes already line up with DICOM's
    `(slice, row, col)` axes, which they need not (see that module's
    docstring for the real study this used to silently mis-register); (5)
    only THEN split the sampled, DICOM-frame-ordered class map into the three
    nested ET/TC/WT region channels `write_dicom_seg` actually wants
    (`_class_map_to_regions`); (6) write the SEG object
    (`neurovision.reporting.dicom_seg.write_dicom_seg`), passing it the SAME
    sorted dataset list step (4) used, and this series' own spacing
    (`neurovision.reporting.dicom_seg.read_source_geometry`) rather than the
    historical fixed atlas-space spacing.

    `preprocess_result.plan.center_role` is used throughout -- as the resample
    target AND as the DICOM-SEG reference series -- rather than any separately
    chosen "which modality to attach the SEG to" policy, matching how this
    project already treats the center modality as the pipeline's anchor.

    This is a SUPPLEMENTARY artifact for PACS/OHIF interoperability, never a
    requirement for the clinical decision the job has already made by the time
    this runs (see `run_clinical_job`'s own Grad-CAM block, computed just
    before this one, for the same philosophy). Four "cannot export, but
    nothing is wrong" cases are absorbed HERE, returning a `SegExport` with a
    reason and no path rather than raising: no series was assigned the center
    role at all; no raw DICOM files under `raw_dicom/` actually match that
    series_uid; `mask_to_dicom_frames`'s own named refusal (`ValueError` -- the
    resampled mask and the source series turned out not to be on the same
    physical grid); and `write_dicom_seg`'s own named refusal (`ValueError` --
    e.g. a residual
    geometry mismatch after a correct resample, which should be rare and
    worth logging distinctly from a bug, but is handled identically). Any
    OTHER exception in this chain (a missing E2 transformations directory, a
    bad resample, a corrupt atlas NIfTI, ...) is NOT caught here -- it
    propagates, so `run_clinical_job`'s own outer try/except around this call
    (mirroring the Grad-CAM loop's per-region try/except) is the second,
    generic layer of the same failure-isolation contract.

    Args:
        job: The clinical job being exported. `job.case_id` names the cached
            prediction and the output filename.
        preprocess_result: E2's result -- `.outputs[plan.center_role]` is read
            for the atlas affine; `.plan.center_role` is the modality the SEG
            is anchored to throughout; `.transformations_dir` backs the
            resample.
        ingest_result: E1's result -- `.assignments` is searched for the
            series_uid E1 gave the center role; `.paths[center_role]` is the
            target native-geometry NIfTI `resample_mask_to_source` resamples
            onto.
        clinical_settings: This job's segmentation `Settings` (from
            `clinical_segmentation_settings`) -- `.prep_dir` is where
            `meta.json` for `job.case_id` lives (read via
            `app.backend.volumes.read_meta`), and it locates the cached
            prediction via `inference.cached_prediction_path`.
        job_dir: This job's own root directory (`<job root>/<job_id>`).
            `raw_dicom/` (E1's extracted study) and `dicom_seg/`/
            `dicom_seg_work/` (this function's own output and resample
            working directory) all live under here.
        cfg: The composed config, passed straight through to `write_dicom_seg`
            (reads `cfg.clinical.dicom_seg`).

    The object carries the gate's verdict (`job.gatekeeper_decision`) and the
    code revision.

    Returns:
        A `SegExport`: the written file, or the reason there is none (also
        logged at the point it happened), with the volumes on the scanner's
        grid whenever the resample succeeded.
    """
    from neurovision.data.clinical_resample import resample_mask_to_source
    from neurovision.reporting.dicom_frames import mask_to_dicom_frames, sort_datasets_along_normal
    from neurovision.reporting.dicom_seg import (
        model_name_for,
        read_source_geometry,
        write_dicom_seg,
    )

    center_role = preprocess_result.plan.center_role

    # --- 1. Uncrop the research-frame (cropped) prediction back to the full,
    # uncropped atlas-space grid E2 produced. ---------------------------------
    pred_path = inference.cached_prediction_path(clinical_settings, job.case_id)
    cropped_class_map = np.load(pred_path)  # (D, H, W), cropped research frame
    meta = volumes.read_meta(job.case_id, clinical_settings)
    atlas_class_map = uncrop_to_original(cropped_class_map, meta.bbox, meta.original_shape)

    # --- 2. Resample the atlas-space CLASS MAP -- resample_mask_to_source's
    # own docstring is explicit that `mask` is a class map, not region
    # channels, so this must happen BEFORE the region split, not after. ------
    atlas_affine = nib.load(str(preprocess_result.outputs[center_role])).affine
    resample_dir = job_dir / "dicom_seg_work"
    resampled_path = resample_mask_to_source(
        atlas_class_map,
        atlas_affine,
        preprocess_result.transformations_dir,
        center_role,
        ingest_result.paths[center_role],
        out_dir=resample_dir,
    )
    resampled_img = nib.load(str(resampled_path))
    native_class_map = np.asarray(resampled_img.dataobj).astype(np.uint8)  # (x, y, z), NIfTI axes
    native_affine = resampled_img.affine
    native_volumes = _native_volumes_mm3(native_class_map, native_affine)

    # --- 3. Find the center-role series' own raw DICOM headers and sort them
    # into physical slice order -- needed BEFORE sampling (step 4), since
    # that is the exact pixel grid being sampled onto. ------------------------
    series_uid = _series_uid_for_role(ingest_result, center_role)
    if series_uid is None:
        logger.warning(
            "_export_dicom_seg: no ingest assignment names role %r as a series_uid for job "
            "%s; skipping DICOM-SEG export.",
            center_role,
            job.job_id,
        )
        return SegExport(
            None,
            "No series could be identified to attach the segmentation to.",
            native_volumes,
        )

    raw_dicom_dir = job_dir / "raw_dicom"
    source_datasets = _collect_source_datasets(raw_dicom_dir, series_uid)
    if not source_datasets:
        logger.warning(
            "_export_dicom_seg: no DICOM file(s) under %s match series_uid %r for job %s; "
            "skipping DICOM-SEG export.",
            raw_dicom_dir,
            series_uid,
            job.job_id,
        )
        return SegExport(
            None, "The original DICOM files of that series were not found.", native_volumes
        )

    if any(int(getattr(d, "NumberOfFrames", None) or 1) > 1 for d in source_datasets):
        logger.info("_export_dicom_seg: multi-frame source for job %s; no export.", job.job_id)
        return SegExport(
            None,
            "The scanner saved this series as one multi-frame file, which the segmentation "
            "export does not support yet.",
            native_volumes,
            tuple(source_datasets),
        )

    sorted_datasets = sort_datasets_along_normal(source_datasets)

    # --- 4. Sample the resampled, native-space class map onto that exact
    # DICOM pixel grid -- never by assuming the NIfTI array's axes already
    # line up with DICOM's (slice, row, col) axes. ----------------------------
    try:
        frames = mask_to_dicom_frames(native_class_map, native_affine, sorted_datasets)
    except ValueError as exc:
        # The resampled mask and the source series turned out not to be on
        # the same physical grid -- see dicom_frames.py's own docstring. A
        # correct resample should make this rare; it is worth logging
        # distinctly from a bug, but the outcome (no SEG artifact, job still
        # reaches "done") is identical either way.
        logger.warning(
            "_export_dicom_seg: mask_to_dicom_frames refused for job %s: %s", job.job_id, exc
        )
        return SegExport(
            None,
            "The mask and the scanner images are not on the same grid.",
            native_volumes,
            tuple(sorted_datasets),
        )

    # --- 5. NOW split the sampled, DICOM-frame-ordered class map into the
    # three nested region channels write_dicom_seg wants. --------------------
    regions = _class_map_to_regions(frames)

    # --- 6. Write, passing the SAME sorted dataset list step 4 used, and this
    # series' own spacing -- or accept write_dicom_seg's own named refusal. --
    # The object names the model that drew the mask; the configured names are `neurovision`'s.
    naming: dict[str, str] = {}
    if job.segmentation_model != _CLINICAL_EXPERIMENT:
        cfg = copy.deepcopy(cfg)
        cfg.clinical.dicom_seg.manufacturer_model_name = model_name_for(
            cfg.clinical.dicom_seg, job.segmentation_model
        )
        naming["algorithm_family"] = "nnU-Net segmentation model"

    out_path = job_dir / "dicom_seg" / f"{job.case_id}.dcm"
    mask_spacing_mm = read_source_geometry(sorted_datasets)[1]
    try:
        write_dicom_seg(
            cfg,
            regions,
            sorted_datasets,
            out_path,
            mask_spacing_mm=mask_spacing_mm,
            verdict=(job.gatekeeper_decision or {}).get("decision"),
            software_version=_software_version_text(),
            **naming,
        )
    except ValueError as exc:
        # write_dicom_seg's own refusal (a residual geometry mismatch, an
        # all-empty class map, ...) -- see its docstring's Raises section.
        logger.warning("_export_dicom_seg: write_dicom_seg refused for job %s: %s", job.job_id, exc)
        reason = (
            "The segmentation object could not be written for this series."
            if np.any(regions)
            else "No tumour was outlined, so there is nothing to export."
        )
        return SegExport(None, reason, native_volumes, tuple(sorted_datasets))

    logger.info("_export_dicom_seg: wrote DICOM-SEG for job %s to %s", job.job_id, out_path)
    return SegExport(out_path, None, native_volumes, tuple(sorted_datasets))


# ---------------------------------------------------------------------------
# The report's "clinical" block: whose scan, the verdict, the ranges, the software.
# ---------------------------------------------------------------------------


def _report_series(job: ClinicalJob, raw_dicom_dir: Path) -> list[dict[str, Any]]:
    """Description and image count of the series used for each role.

    Args:
        job: Its `ingest_result` says which series got which role.
        raw_dicom_dir: The job's extracted study.

    Returns:
        One `{"role", "description", "n_images"}` per assigned role, in `ROLES`
        order. The last two are `None` if the headers cannot be read.
    """
    assignments = (job.ingest_result or {}).get("assignments") or {}
    uid_by_role: dict[str, str] = {}
    for uid, assignment in assignments.items():
        if assignment.get("role") in ROLES:
            uid_by_role.setdefault(assignment["role"], uid)
    if not uid_by_role:
        return []

    headers: dict[str, Any] = {}
    try:
        headers = {header.series_uid: header for header in read_series_headers(raw_dicom_dir)}
    except Exception as exc:  # noqa: BLE001 - the report is still worth writing without them
        # Only the type: the text can hold file names that name the patient.
        logger.warning(
            "Job %s: series headers could not be read for the report (%s).",
            job.job_id,
            type(exc).__name__,
        )

    series: list[dict[str, Any]] = []
    for role in ROLES:
        if role not in uid_by_role:
            continue
        header = headers.get(uid_by_role[role])
        series.append(
            {
                "role": role,
                "description": None if header is None else header.series_description,
                "n_images": None if header is None else header.n_instances,
            }
        )
    return series


def _fits_match_this_setup(clinical_settings: Settings, vi_cfg: Any) -> bool:
    """Whether the ranges were fitted with the weights and window overlap running here.

    Args:
        clinical_settings: This job's segmentation settings.
        vi_cfg: `cfg.clinical.volume_interval`.
    """
    return math.isclose(
        float(clinical_settings.demo_overlap), float(vi_cfg.fitted_overlap)
    ) and file_sha256(clinical_settings.checkpoint) == str(vi_cfg.fitted_checkpoint_sha256)


def _compute_volume_intervals(
    job: ClinicalJob,
    clinical_settings: Settings,
    vi_cfg: Any,
    reported_mm3: dict[str, float],
    voxel_mm3: float,
) -> VolumeIntervals:
    """Reads the fits file and this job's saved logits and computes the ranges.

    Args:
        job: The job.
        clinical_settings: Locates the cached logits; names the model.
        vi_cfg: `cfg.clinical.volume_interval`.
        reported_mm3: region -> reported volume.
        voxel_mm3: Volume of one voxel of the research frame.

    Returns:
        The ranges and their description.

    Raises:
        OSError, KeyError, ValueError: If the fits file or the logits are
            missing or malformed, or the fits belong to another model.
    """
    fits_path = Path(str(vi_cfg.fits))
    if not fits_path.is_absolute():
        fits_path = REPO_ROOT / fits_path
    fits = json.loads(fits_path.read_text(encoding="utf-8"))
    if fits["model"] != clinical_settings.experiment:
        raise ValueError(
            f"the ranges were fitted for model {fits['model']!r}, not "
            f"{clinical_settings.experiment!r}"
        )
    logits = np.load(inference.cached_logits_path(clinical_settings, job.case_id))
    return volume_intervals(
        logits, reported_mm3, voxel_mm3, fits, float(vi_cfg.level), str(vi_cfg.fit)
    )


def _brain_step(preprocess: Any, prep_dir: Path) -> str:
    """How the skull was removed, from the record of the run if there is one."""
    if not preprocess.brain_extraction:
        return "off"
    try:
        record = json.loads((prep_dir / BRAIN_MASK_RECORD).read_text(encoding="utf-8"))
        if record["sequences_without_skull"]:
            return "not needed: the images arrived without a skull"
    except (OSError, ValueError, KeyError):
        pass  # jobs from before 2026-12-31, or a run that left the mask to brainles
    tta = "on" if preprocess.hd_bet_tta else "off"
    return f"HD-BET, mode {preprocess.hd_bet_mode}, test-time augmentation {tta}"


def _software_block(clinical_settings: Settings, cfg: Any, prep_dir: Path) -> dict[str, object]:
    """Which code, weights, settings and libraries produced this job."""
    revision, modified = _code_state()
    try:
        checkpoint_sha256: str | None = file_sha256(clinical_settings.checkpoint)
    except OSError:
        logger.warning("The checkpoint could not be hashed for the report.", exc_info=True)
        checkpoint_sha256 = None

    seed = cfg.clinical.preprocess.registration_seed

    return software_part(
        code_revision=revision,
        code_modified=modified,
        model=clinical_settings.experiment,
        checkpoint_sha256=checkpoint_sha256,
        window_overlap=float(clinical_settings.demo_overlap),
        registration_seed=None if seed is None else int(seed),
        brain_extraction=_brain_step(cfg.clinical.preprocess, prep_dir),
        libraries=library_versions(
            _REPORTED_LIBRARIES
            if clinical_settings.experiment == _CLINICAL_EXPERIMENT
            else (*_REPORTED_LIBRARIES, "nnunetv2")
        ),
    )


def _clinical_block(
    job: ClinicalJob,
    clinical_settings: Settings,
    job_dir: Path,
    cfg: Any,
    burden: dict[str, Any],
    voxel_mm3: float,
    seg_export: SegExport | None,
) -> dict[str, object]:
    """Gathers this job's facts for the report's `clinical` block.

    Args:
        job: The job, with its ingest result and gate decision.
        clinical_settings: This job's segmentation settings.
        job_dir: The job's folder.
        cfg: The composed config.
        burden: `burden_profile` of the mask; the reported volumes come from it.
        voxel_mm3: Volume of one voxel of that mask.
        seg_export: What became of the DICOM segmentation, or `None` if the
            export did not run.

    Returns:
        `clinical_block.build_clinical_block`'s output.

    Raises:
        ValueError: If the job has no gate decision.
    """
    gate = gate_part(job.gatekeeper_decision)
    study = study_part(
        patient_id=job.patient_id,
        study_date=job.study_date,
        study_uid=job.study_uid,
        dicom_age_years=(job.ingest_result or {}).get("patient_age_years"),
        entered_age_years=job.entered_age_years,
        prior_treatment=job.prior_treatment,
        diagnosis=job.diagnosis,
        series=_report_series(job, job_dir / "raw_dicom"),
    )

    # The same numbers as the burden table, so the two can never disagree.
    reported = {region: float(burden[f"vol_{region}_mm3"]) for region in REPORT_REGIONS}
    intervals: VolumeIntervals | None = None
    cavity_mm3: float | None = None
    second_model = job.segmentation_model != _CLINICAL_EXPERIMENT
    if second_model:
        cavity_mm3 = after_treatment.cavity_volume_mm3(clinical_settings, job.case_id, voxel_mm3)
    try:
        adult_age = float(cfg.clinical.gatekeeper.intended_use.min_age_years)
        if second_model and job.diagnosis != "glioma":
            reason = GLIOMA_ONLY_REASON
        elif second_model:
            intervals, reason = after_treatment.volume_ranges(
                cfg.clinical.after_treatment,
                clinical_settings,
                reported,
                study["age_years"],
                adult_age,
            )
        else:
            vi_cfg = cfg.clinical.volume_interval
            reason = no_range_reason(
                bool(vi_cfg.enabled),
                job.prior_treatment,
                job.diagnosis,
                study["age_years"],
                adult_age,
            )
            if reason is None and not _fits_match_this_setup(clinical_settings, vi_cfg):
                reason = _RANGE_OTHER_SETUP_REASON
            if reason is None:
                intervals = _compute_volume_intervals(
                    job, clinical_settings, vi_cfg, reported, voxel_mm3
                )
    except Exception:  # noqa: BLE001 - a report without a range is better than no report
        logger.error("Job %s: the volume range failed.", job.job_id, exc_info=True)
        intervals, reason = None, _RANGE_FAILED_REASON

    if seg_export is None:
        seg_export = SegExport(None, "The export did not run.", None)
    return build_clinical_block(
        study=study,
        gate=gate,
        volumes=volumes_part(
            reported,
            intervals,
            reason,
            cavity_mm3,
            # The counts behind the note belong to the deployed model.
            note=None if second_model else small_region_note(reported),
        ),
        segmentation_object=segmentation_object_part(
            "not_written" if seg_export.path is None else "written",
            seg_export.reason,
            seg_export.native_volumes_mm3,
        ),
        software=_software_block(clinical_settings, cfg, job_dir / "clinical_prep"),
    )


# ---------------------------------------------------------------------------
# _generate_report: the Phase 4 structured anatomical report, computed live.
# ---------------------------------------------------------------------------


def _generate_report(
    job: ClinicalJob,
    clinical_settings: Settings,
    job_dir: Path,
    cfg: Any,
    seg_export: SegExport | None = None,
) -> Path | None:
    """Builds and caches one clinical job's structured anatomical report (Phase 4).

    `scripts/report.py` (the offline batch driver) only JOINS a `burden.csv`
    and an `anatomy.csv` that `scripts/burden.py` / `scripts/localize.py`
    already wrote for MANY cases -- a clinical job has exactly one case and
    nothing written for it yet, so there is no batch CSV to join. This
    function instead calls the single-case functions those two batch
    drivers call underneath (`localize_case`, `summarize_case`,
    `burden_profile`, `involvement_profile`) directly, on THIS job's own
    already-cached prediction and its own `meta.json`, and feeds their
    outputs straight into `build_report` -- the same assembly
    `scripts/report.py::report_one` does, minus the CSV round trip. One
    consequence of skipping that round trip: `report_one` pops
    `INVOLVEMENT_FIELDS` back OUT of an `anatomy_summary` row only because
    `scripts/localize.py`'s batch driver had already merged them IN for the
    CSV to carry as one row. `involvement_profile` is called here directly
    and its result is never merged into `summarize_case`'s own output in the
    first place, so there is nothing to split back out.

    Also computes `shape_descriptors.shape_profile` (T4.3: elongation,
    flatness, bounding-box extents, principal axis and enhancing-rim
    thickness, per region) and always passes it to `build_report` as the
    optional `geometry=` block. `scripts/report.py`'s batch driver leaves
    this OFF by default, because its `outputs/report_*` files are published
    artefacts already joined against scored `burden.csv`/`anatomy.csv` rows,
    and turning it on would change those files' byte-for-byte content for no
    research reason. A live clinical job protects no published number -- it
    is a brand new report for a brand new case -- so there is nothing this
    block could disturb, and the extra geometric detail is strictly
    additive value for the reader; hence it runs unconditionally here, with
    no config flag on this path.

    Two pieces of `localize_one`'s own post-processing are replicated here,
    NOT skipped: (1) the `cfg.analysis.localize.min_frac` filter, dropping
    non-`"unlabelled"` rows whose `frac_of_structure` AND `frac_of_tumour`
    are both below threshold, before the table reaches `summarize_case` /
    `build_report`; and (2) overwriting `summarize_case`'s
    `distance_to_eloquent_mm` (which can only ever be `0.0` on overlap or
    `NaN` otherwise, since a tidy table carries no voxel coordinates) with
    the real geometric distance from `distance_to_eloquent`, and
    `near_eloquent` recomputed from it -- otherwise a lesion sitting well
    within the configured near-eloquent threshold, but not overlapping an
    eloquent structure, would render as `distance_mm: null, near_eloquent:
    no` instead of the true, computable answer.

    Same failure-isolation PHILOSOPHY as `_export_dicom_seg` -- a report is
    a SUPPLEMENTARY artifact, never a requirement for the clinical decision
    already made by the time this runs (only reached after the gatekeeper's
    PROCEED/CAUTION) -- but a DIFFERENT SHAPE: `_export_dicom_seg` absorbs a
    few named, expected "cannot export, but nothing is wrong" cases itself
    and returns `None` for them. Every input this function touches (this
    job's own just-written `meta.json` and cached prediction; the atlas and
    knowledge files `scripts/fetch_atlas.py` and this repo's `knowledge/`
    directory are expected to provide) is either genuinely present or a real
    configuration problem worth surfacing loudly, so this function does not
    catch anything itself -- it raises freely, and `run_clinical_job`'s own
    try/except around this call (mirroring its DICOM-SEG try/except) is the
    ONLY layer that turns a failure here into "no report for this job",
    never `"failed"`.

    The atlas, knowledge base, and involvement groups are reloaded fresh on
    EVERY call, never cached across jobs at module scope. This matches the
    established convention elsewhere in this backend
    (`_load_qc_model_and_cfg` reloads the QC checkpoint every job; every
    Hydra composition here recomposes every call) for the same reason: a
    corrected `knowledge/eloquence_map.yaml` or a re-fetched atlas must take
    effect on the very next job, not after a process restart. The cost is a
    few small NIfTI files and two YAML files (single-digit MB, well under
    the segmentation step this function runs after), which this project's
    own convention already judges cheap enough to pay per request rather
    than risk a stale in-memory copy.

    Args:
        job: The clinical job to report on. `job.case_id` names the cached
            prediction and `meta.json`, and becomes the report's own
            `case_id`.
        clinical_settings: This job's segmentation `Settings` (from
            `clinical_segmentation_settings`) -- `.prep_dir` is where
            `meta.json` for `job.case_id` lives, and
            `inference.cached_prediction_path` locates the cached class map.
        job_dir: This job's own root directory (`<job root>/<job_id>`). The
            report is cached at `<job_dir>/report/<case_id>.json`, mirroring
            `_export_dicom_seg`'s own `<job_dir>/dicom_seg/<case_id>.dcm`
            convention.
        cfg: The composed config (`_compose_clinical_cfg`'s return value).
            Reads `cfg.anatomy`, `cfg.analysis.localize`,
            `cfg.analysis.burden`, and `cfg.analysis.report`.

    The report's `clinical` block (see `_clinical_block`) needs the job's gate
    decision, so a job without one gets no report.

    Returns:
        Path to the written `<case_id>.json`. This function never actually
        returns `None` itself: the `| None` in the signature says the report is
        supplementary and may not exist, and it is `run_clinical_job`'s
        wrapping try/except that turns a raised exception into "no report for
        this job".

    Raises:
        FileNotFoundError: If this job's `meta.json`, its cached prediction,
            or a required atlas/knowledge file is missing.
        ValueError: See `build_report`, `localize_case`, `load_knowledge`,
            or `load_involvement_groups`.
    """
    import math

    from neurovision.anatomy.atlas import load_atlas
    from neurovision.anatomy.burden import CaseGeometry, burden_profile, region_mask
    from neurovision.anatomy.involvement import (
        involvement_profile,
        load_involvement_groups,
        load_involvement_notes,
    )
    from neurovision.anatomy.localize import (
        atlas_for_case,
        distance_to_eloquent,
        eloquent_union_mask,
        load_classification,
        load_knowledge,
        localize_case,
        summarize_case,
    )
    from neurovision.anatomy.shape_descriptors import shape_profile
    from neurovision.reporting.molecular import empty_molecular_block, load_molecular_knowledge
    from neurovision.reporting.report import Provenance, build_report, write_report
    from neurovision.utils.io import read_json, read_yaml

    # --- This job's own artifacts first, so an incomplete pipeline fails
    # fast, before anything as comparatively expensive as an atlas load. ----
    meta_path = clinical_settings.prep_dir / job.case_id / "meta.json"
    meta = read_json(meta_path)  # a raw dict, not a CaseMeta -- see this
    # function's docstring: localize_case/atlas_for_case/CaseGeometry.from_meta
    # all index it like a plain Mapping (meta["bbox"], meta["affine"], ...),
    # which app.backend.volumes.CaseMeta does not expose.

    pred_path = inference.cached_prediction_path(clinical_settings, job.case_id)
    classes = np.load(pred_path)  # (D, H, W) uint8, cropped research frame, {0,1,2,3}

    localize_cfg = cfg.analysis.localize
    burden_cfg = cfg.analysis.burden
    report_cfg = cfg.analysis.report

    # --- Atlas + knowledge base, reloaded fresh every job -- see docstring. #
    atlas = load_atlas(cfg.anatomy)
    knowledge = load_knowledge(localize_cfg.eloquence_map, localize_cfg.lobe_map, atlas)

    # `KnowledgeBase` (above) carries no `version` field of its own --
    # `Classification` does, and the lobe map's version lives in that YAML
    # file directly. Read exactly like scripts/report.py::load_inputs does,
    # rather than adding a version field to KnowledgeBase for one caller.
    classification = load_classification(localize_cfg.eloquence_map)
    lobe_doc = read_yaml(localize_cfg.lobe_map)

    # T5.4: the molecular-marker knowledge base, loaded the same way as
    # eloquence_map/lobe_map above -- straight from the composed cfg's
    # (repo-relative) path string, no manual REPO_ROOT join, relying on the
    # same "process cwd is the repo root" convention hydra.job.chdir=false
    # already establishes for every other knowledge/atlas path this function
    # reads.
    molecular_knowledge = load_molecular_knowledge(Path(report_cfg.molecular_markers))
    knowledge_versions = {
        "eloquence_map": classification.version,
        "aal_lobes": int(lobe_doc["version"]),
        "molecular_markers": molecular_knowledge.version,
    }

    # T5.4: the report this function writes to <job_dir>/report/<case_id>.json
    # always carries the EMPTY molecular block -- every marker
    # "Not entered", IDH's ai_estimate the fixed "not available" string,
    # cns5["name"] None -- never a block built from any pathology a user has
    # since typed in. Entered pathology is merged in at READ time by the API
    # (T5.5, `merge_pathology` against `<job_dir>/pathology.json`), not here:
    # this function runs exactly once, right after the gatekeeper, so if it
    # baked entered values into the cached file, a value entered a week later
    # could never reach a report already on disk, and re-running this
    # function to pick it up would rewrite an artifact the pipeline itself
    # already finished producing. Keeping the written file always-empty means
    # the pipeline's own artifact stays exactly what the pipeline produced,
    # and every later read recomputes the CNS5 name fresh from whatever is
    # currently in pathology.json.
    molecular_block = empty_molecular_block(molecular_knowledge)

    # Unlike scripts/localize.py::resolve_involvement, this reads
    # cfg.analysis.localize.involvement directly rather than defensively via
    # `.get(...)`: that defensiveness exists there for an OLD, recorded
    # localize_config.yaml snapshot that might predate the key. cfg here is
    # always freshly composed by _compose_clinical_cfg, so the committed
    # configs/analysis/default.yaml's involvement block is always present.
    involvement_cfg = localize_cfg.involvement
    groups = None
    involvement_caveats: tuple[str, ...] = ()
    if bool(involvement_cfg.enabled):
        groups = load_involvement_groups(involvement_cfg.groups_map, atlas)
        involvement_caveats = load_involvement_notes(involvement_cfg.groups_map)

    # --- The four single-case functions scripts/burden.py's profile_case and
    # scripts/localize.py's localize_one each call, run directly for this one
    # case. ------------------------------------------------------------------
    regions = [str(r) for r in localize_cfg.regions]
    anatomy_table = localize_case(
        classes, atlas, meta, cropped=True, regions=regions, knowledge=knowledge
    )

    # Bug fix: this function used to pass localize_case's raw table straight
    # through, with no filtering at all. scripts/localize.py::localize_one
    # drops any non-"unlabelled" row where BOTH frac_of_structure and
    # frac_of_tumour are below cfg.analysis.localize.min_frac, BEFORE the
    # table reaches summarize_case/build_report -- this keeps boundary-noise,
    # single-voxel partial-volume overlaps out of the report's
    # eloquence.involved list and out of n_structures_involved. Replicated
    # here exactly (same three-part drop_mask localize_one builds; the
    # "unlabelled" row is never dropped by it).
    min_frac = float(localize_cfg.min_frac)
    drop_mask = (
        (anatomy_table["frac_of_structure"] < min_frac)
        & (anatomy_table["frac_of_tumour"] < min_frac)
        & (anatomy_table["structure"] != _UNLABELLED_STRUCTURE_NAME)
    )
    anatomy_table = anatomy_table.loc[~drop_mask].reset_index(drop=True)

    anatomy_summary = summarize_case(anatomy_table, knowledge)

    # Bug fix: summarize_case can only report 0.0 (the table already shows
    # overlap with an eloquent structure) or NaN (it doesn't) for
    # distance_to_eloquent_mm -- a tidy structure table carries no voxel
    # coordinates, so it has no geometric distance computation of its own by
    # design (see its own docstring). Left as-is, build_report's
    # `_near_eloquent` treats that NaN as "unmeasured" and reports
    # near_eloquent=False even when the true, computable distance is inside
    # the configured near-eloquent threshold -- a confident, well-formed "no"
    # where the right answer is "yes". Overwrite both fields with the real
    # geometric measurement here, replicating
    # scripts/localize.py::localize_one's own override exactly: the WT
    # (whole-tumour) mask against the knowledge base's eloquent-structure
    # union, cropped to this case's bbox the same way `atlas_for_case` crops
    # the parcellation, then compared against the same near-eloquent
    # threshold.
    wt_mask = region_mask(classes, "WT")
    spacing = tuple(float(s) for s in meta["spacing"])
    eloquent_mask = eloquent_union_mask(atlas, knowledge)
    bbox = tuple(tuple(int(v) for v in pair) for pair in meta["bbox"])
    cropped_eloquent_mask = eloquent_mask[tuple(slice(start, end) for start, end in bbox)]
    distance_mm = distance_to_eloquent(wt_mask, cropped_eloquent_mask, spacing=spacing)
    near_eloquent_mm = float(knowledge.near_eloquent_mm)
    # False (never NaN-propagated) when the distance is NaN: "near an
    # eloquent structure" cannot be true of an undefined distance -- same
    # rule localize_one applies.
    near_eloquent = bool(not math.isnan(distance_mm) and distance_mm <= near_eloquent_mm)
    anatomy_summary["distance_to_eloquent_mm"] = distance_mm
    anatomy_summary["near_eloquent"] = near_eloquent

    geom = CaseGeometry.from_meta(meta, cropped=True, midline_index=burden_cfg.midline_index)
    burden = burden_profile(
        classes,
        geom,
        min_volume_mm3=float(burden_cfg.min_volume_mm3),
        connectivity=int(burden_cfg.connectivity),
    )

    # T4.3 geometric shape descriptors -- unconditional here, unlike
    # scripts/report.py's batch driver (default OFF there). Additivity is
    # what makes the two defaults safe to disagree: the batch driver's
    # outputs/report_* files are already-published, already-scored
    # artefacts, so adding a new block would move their byte content for no
    # research reason; this is a brand new report for a brand new clinical
    # case with no published number to protect, so there is nothing to keep
    # stable and the extra detail is pure upside for the reader.
    geometry = shape_profile(classes, geom)

    involvement = None
    if groups is not None:
        # WT (never ET/TC), reusing the `wt_mask` already computed above for
        # the eloquence-distance fix: this layer answers "what does the
        # lesion touch overall", the same scope Phase 3b's own driver uses it
        # for -- see scripts/localize.py::localize_one's comment on this
        # exact choice.
        parcellation, tissue = atlas_for_case(atlas, meta, cropped=True)
        involvement = involvement_profile(
            wt_mask,
            parcellation,
            tissue,
            atlas,
            groups,
            geom,
            min_overlap_mm3=float(involvement_cfg.min_overlap_mm3),
            lobe=knowledge.lobe,
        )

    coverage_line = knowledge.coverage_line(len(knowledge.eloquence))

    provenance = Provenance(
        atlas_name=atlas.name,
        atlas_version=atlas.version,
        atlas_source=atlas.source,
        atlas_licence=str(cfg.anatomy.licence),
        knowledge_versions=knowledge_versions,
        # A live clinical job's mask is always the deployed model's own
        # prediction -- there is no ground truth to report against here.
        segmentation_source="prediction",
        # No <eval_dir> exists for a live job (see this module's docstring,
        # "which model" section) -- the job id is this artifact's own
        # sufficient provenance back to exactly which run produced it.
        segmentation_dir=f"live clinical pipeline, job {job.job_id}",
        code_revision=_code_state()[0],
        generated_utc=datetime.now(UTC).isoformat(),
    )

    report = build_report(
        job.case_id,
        burden,
        anatomy_table,
        anatomy_summary,
        provenance,
        evidence=knowledge.evidence,
        citation=knowledge.citation,
        classification_name=knowledge.classification_name,
        coverage_line=coverage_line,
        coverage_gaps=knowledge.coverage_gaps,
        near_eloquent_mm=knowledge.near_eloquent_mm,
        top_n=int(report_cfg.top_n),
        involvement=involvement,
        involvement_caveats=involvement_caveats,
        geometry=geometry,
        molecular=molecular_block,
        clinical=_clinical_block(
            job,
            clinical_settings,
            job_dir,
            cfg,
            burden,
            float(np.prod(spacing)),
            seg_export,
        ),
    )

    out_dir = job_dir / "report"
    written = write_report(report, out_dir, markdown=False)
    return written["json"]


# ---------------------------------------------------------------------------
# _export_dicom_sr: the report's volumes, as a DICOM Structured Report.
# ---------------------------------------------------------------------------


def _export_dicom_sr(
    job: ClinicalJob,
    report_path: Path | None,
    preprocess_result: PreprocessResult,
    ingest_result: IngestResult,
    job_dir: Path,
    cfg: Any,
    seg_export: SegExport | None,
) -> Path | None:
    """Writes `<job_dir>/dicom_sr/<case_id>.dcm` from the written report, if it can.

    The report's `clinical` block is the only source of the numbers, so the two
    cannot disagree. Supplementary, like the segmentation: nothing raises, and
    the job ends "done" with or without the file.

    Args:
        job: The job, past the gatekeeper.
        report_path: The written report, or `None` if there is none.
        preprocess_result: Its plan names the series the segmentation refers to.
        ingest_result: Says which series got that role.
        job_dir: The job's folder.
        cfg: The composed config; reads `cfg.clinical.dicom_sr` and `dicom_seg`.
        seg_export: What became of the segmentation; its headers are reused.

    Returns:
        The written file, or `None` (the reason is logged).
    """
    try:
        sr_cfg = getattr(cfg.clinical, "dicom_sr", None)
        if sr_cfg is None or not bool(sr_cfg.enabled):
            logger.info("Job %s: no DICOM SR, it is switched off in the config.", job.job_id)
            return None
        if report_path is None:
            logger.info(
                "Job %s: no DICOM SR, there is no report to take the numbers from.", job.job_id
            )
            return None

        datasets: Sequence[Any] = () if seg_export is None else seg_export.source_datasets
        if not datasets:
            center_role = getattr(preprocess_result.plan, "center_role", None)
            # A role of None would match any series that was given none.
            series_uid = (
                None if center_role is None else _series_uid_for_role(ingest_result, center_role)
            )
            if series_uid is not None:
                datasets = _collect_source_datasets(job_dir / "raw_dicom", series_uid)
        if not datasets:
            logger.info("Job %s: no DICOM SR, no source series was found.", job.job_id)
            return None

        from neurovision.reporting.dicom_sr import write_measurement_report

        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        written = write_measurement_report(
            cfg,
            report["clinical"],
            datasets,
            job_dir / "dicom_sr" / f"{job.case_id}.dcm",
            seg_path=None if seg_export is None else seg_export.path,
        )
        logger.info("Job %s: wrote the DICOM SR.", job.job_id)
        return written
    except Exception as exc:  # noqa: BLE001 - the measurement report must never fail the job
        # Type and code lines only: the message can quote patient fields or paths.
        logger.error(
            "Job %s: the DICOM SR could not be written (%s).\n%s",
            job.job_id,
            type(exc).__name__,
            "".join(traceback.format_tb(exc.__traceback__)),
        )
        return None


# ---------------------------------------------------------------------------
# Thick-slice caution: the one pre-registration finding the gatekeeper must see
# ---------------------------------------------------------------------------

# The only input-QC checks that can be carried from the pre-registration report.
# Everything else there either is re-measured after registration or is expected
# before it (geometry_consistency warns on almost every real study).
_THICK_SLICE_CHECKS = ("spacing_range", "anisotropy")


def _gate_input_qc_report(report_pre: InputQCReport, report_post: InputQCReport) -> InputQCReport:
    """The input-QC report the gatekeeper judges: `report_post` plus any thick-slice caution.

    Registration resamples every study to the 1 mm atlas grid, so slice
    thickness is visible only in `report_pre`. A `spacing_range` or
    `anisotropy` finding is carried over when it is a WARN with a non-empty
    `thick_roles` detail, which `check_spacing` sets only on a study let
    through by `thick_slice_policy: caution`. An ordinary anisotropy warning
    has no such key and is not carried.

    Args:
        report_pre: The `stage="pre_registration"` report.
        report_post: The `stage="post_registration"` report.

    Returns:
        `report_post` itself if there is nothing to carry; otherwise a copy
        with those findings replaced (a post REFUSE is never replaced) and the
        verdict recomputed.
    """
    carried = {
        finding.check: finding
        for finding in report_pre.findings
        if finding.check in _THICK_SLICE_CHECKS
        and finding.severity is Severity.WARN
        and finding.detail.get("thick_roles")
    }
    if not carried:
        return report_post

    findings = tuple(
        post if post.severity is Severity.REFUSE else carried.get(post.check, post)
        for post in report_post.findings
    )
    severities = {finding.severity for finding in findings}
    # Worst first.
    verdict = next(s for s in (Severity.REFUSE, Severity.WARN, Severity.OK) if s in severities)
    return InputQCReport(verdict=verdict, findings=findings)


# ---------------------------------------------------------------------------
# run_clinical_job
# ---------------------------------------------------------------------------


def _resolve_gate_age(dicom_age: float | None, entered_age: float | None) -> float | None:
    """The age the gatekeeper judges: the DICOM age if present, else the typed-in age.

    The DICOM age is the truth and always wins; the age typed in at upload is
    only a fallback for de-identified files that carry none.

    Args:
        dicom_age: `IngestResult.patient_age_years`, or `None`.
        entered_age: `ClinicalJob.entered_age_years`, or `None`.

    Returns:
        The age in years, or `None` if neither source has one.
    """
    return dicom_age if dicom_age is not None else entered_age


def _refuse_early_if_out_of_scope(
    settings: Settings,
    job: ClinicalJob,
    cfg: Any,
    gate_age: float | None,
    *,
    takes_treated: bool = False,
) -> bool:
    """Refuses the job now if it is already known to be out of scope.

    Why this exists: age, earlier treatment and the disease are known right after ingest, but
    the full gatekeeper only runs at the very end, after minutes of
    registration, skull-stripping and segmentation whose result would be thrown
    away. These are the SAME `intended_use`, `prior_treatment` and `diagnosis` rules with the
    SAME config thresholds (never a second set), just applied earlier. Only a
    definite fact stops a job here: a missing age or an unanswered question
    stays with the full gate at the end, which applies the configured policy.
    A signal that is disabled or has no config block is skipped silently (the
    full gate raises where it should).

    Args:
        settings: Backend settings (for persisting the job).
        job: The running job; mutated to `state="refused"` on a refusal.
        cfg: The composed clinical config.
        gate_age: Output of `_resolve_gate_age`.
        takes_treated: The second model takes this study, so earlier treatment
            is no reason to refuse it.

    Returns:
        `True` if the job was refused (the caller must return it), else `False`.
    """
    gk_cfg = cfg.clinical.gatekeeper
    verdicts = []
    intended_use_cfg = getattr(gk_cfg, "intended_use", None)
    if intended_use_cfg is not None and "intended_use" in gk_cfg.enabled_signals:
        verdicts.append(
            judge_intended_use(
                gate_age,
                min_age_years=float(intended_use_cfg.min_age_years),
                missing_age=str(intended_use_cfg.missing_age),
                enabled=True,
            )
        )
    prior_cfg = getattr(gk_cfg, "prior_treatment", None)
    if not takes_treated and prior_cfg is not None and "prior_treatment" in gk_cfg.enabled_signals:
        verdicts.append(
            judge_prior_treatment(
                job.prior_treatment,
                if_yes=str(prior_cfg.if_yes),
                if_unknown=str(prior_cfg.if_unknown),
                enabled=True,
            )
        )
    disease_cfg = getattr(gk_cfg, "diagnosis", None)
    if disease_cfg is not None and "diagnosis" in gk_cfg.enabled_signals:
        verdicts.append(
            judge_diagnosis(
                job.diagnosis,
                if_other=str(disease_cfg.if_other),
                if_unknown=str(disease_cfg.if_unknown),
                enabled=True,
            )
        )

    refusals = tuple(v for v in verdicts if v.decision is Decision.REFUSE and v.available)
    if not refusals:
        return False
    reasons = "; ".join(f"{v.signal}: {v.message}" for v in refusals)
    logger.info("Refusing job %s before preprocessing: %s", job.job_id, reasons)
    _update_clinical_job(
        settings,
        job,
        gatekeeper_decision=GateDecision(decision=Decision.REFUSE, verdicts=refusals).to_dict(),
        state="refused",
        # The job really stopped at input QC; the gatekeeper stage never ran.
        stage="input_qc (pre-preprocessing)",
        error=f"Gatekeeper refused: {reasons}",
    )
    return True


def run_clinical_job(settings: Settings, job_id: str) -> ClinicalJob:
    """Runs one queued clinical job SYNCHRONOUSLY, end to end.

    Never raises for a job-level outcome: any exception is caught,
    `state` is set to `"failed"`, `error=str(exc)`, and it is logged at
    ERROR with a traceback -- same contract as `jobs.run_job`. A REFUSAL
    from E3 or E5, in contrast, is not an exception at all: it is a normal
    return with `state="refused"` (see the module docstring for why the two
    must never be conflated).

    Args:
        settings: Resolved backend settings. Used only to locate
            `jobs.job_root(settings)` -- see the module docstring for why
            `settings.checkpoint` / `settings.experiment` are never read
            here.
        job_id: A job created by `create_clinical_job`.

    Returns:
        The same `ClinicalJob`, now in a terminal state (`"done"`,
        `"refused"` or `"failed"`).

    Raises:
        KeyError: If `job_id` names no known job -- a programming error by
            the caller, not a job-level outcome, so it is not swallowed the
            way an in-job exception is.
    """
    job = get_clinical_job(job_id)
    if job is None:
        raise KeyError(f"run_clinical_job: unknown job_id {job_id!r}")

    job_dir = jobs.job_root(settings) / job_id
    raw_dicom_dir = job_dir / "raw_dicom"

    try:
        _update_clinical_job(settings, job, state="running", stage="ingest", progress=0.05)
        cfg = _compose_clinical_cfg()
        at_cfg = cfg.clinical.after_treatment
        second_model = job.prior_treatment == "yes" and bool(at_cfg.enabled)
        if second_model:
            _update_clinical_job(settings, job, segmentation_model=str(at_cfg.model))

        # --- E1: DICOM ingest --------------------------------------------
        ingest_out_dir = job_dir / "ingest"
        ingest_result = ingest_study(cfg, raw_dicom_dir, ingest_out_dir)
        identity = ingest_result.identity
        _update_clinical_job(
            settings,
            job,
            ingest_result=_ingest_result_to_dict(ingest_result),
            patient_id=None if identity is None else identity.patient_id,
            study_date=None if identity is None else identity.study_date,
            study_uid=None if identity is None else identity.study_uid,
            progress=0.15,
        )

        # Checked first: a mixed study converts nothing, so the no-paths
        # message below would give the wrong reason. The conflict text is not
        # logged because it can name patient IDs.
        if identity is not None and identity.conflict is not None:
            logger.info("Refusing job %s: the series are not one examination.", job_id)
            _update_clinical_job(
                settings, job, state="refused", stage="ingest", error=identity.conflict
            )
            return job

        if not ingest_result.paths:
            if not ingest_result.assignments and not ingest_result.rejected:
                # Not a single DICOM series was read: the zip held no DICOM images
                # (e.g. only text files), which is a bad upload, not a missing sequence.
                no_paths_error = "No DICOM images were found in this .zip."
            else:
                no_paths_error = (
                    "No DICOM series could be assigned to any required modality role "
                    f"(missing: {', '.join(ingest_result.missing_roles)})."
                )
            _update_clinical_job(
                settings, job, state="refused", stage="ingest", error=no_paths_error
            )
            return job

        # --- E3, pre-E2 ----------------------------------------------------
        _update_clinical_job(settings, job, stage="input_qc (pre-preprocessing)")
        volumes, _brain_mask = load_volume_infos(ingest_result.paths)
        # Different modalities legitimately sit on different voxel grids
        # before E2 co-registers them -- stage="pre_registration" downgrades
        # that expected geometry mismatch from REFUSE to WARN so this pass
        # does not block every real study before E2 has run.
        report_pre: InputQCReport = run_input_qc(
            cfg, volumes, brain_mask=None, stage="pre_registration"
        )
        _update_clinical_job(settings, job, input_qc_pre=report_pre.to_dict(), progress=0.2)

        if report_pre.verdict is Severity.REFUSE:
            reasons = "; ".join(f.message for f in report_pre.refusals())
            _update_clinical_job(
                settings,
                job,
                state="refused",
                stage="input_qc (pre-preprocessing)",
                error=f"Input QC refused before clinical preprocessing: {reasons}",
            )
            return job

        # --- Early scope check (known child, or marked as already treated) -----
        if _refuse_early_if_out_of_scope(
            settings,
            job,
            cfg,
            _resolve_gate_age(ingest_result.patient_age_years, job.entered_age_years),
            takes_treated=second_model,
        ):
            return job

        # Before the minutes of preprocessing: a study for the second model is
        # never handed to `neurovision` when that model cannot be run.
        if second_model:
            problem = after_treatment.unusable_reason(at_cfg, _CLINICAL_EXPERIMENT)
            if problem is not None:
                logger.error("Job %s: the after-treatment model is unusable: %s", job_id, problem)
                _update_clinical_job(
                    settings,
                    job,
                    state="failed",
                    error=(
                        "Scans after treatment are switched on, but the model for them cannot be "
                        f"used: {problem}. Nothing was segmented."
                    ),
                )
                return job

        # --- E2: clinical preprocessing --------------------------------------
        _update_clinical_job(settings, job, stage="clinical_preprocessing")
        clinical_prep_dir = job_dir / "clinical_prep"
        preprocess_result = preprocess_clinical_study(
            cfg, ingest_result.paths, out_dir=clinical_prep_dir
        )
        _update_clinical_job(
            settings, job, preprocess_warnings=preprocess_result.warnings, progress=0.5
        )

        # --- E3, post-E2 -----------------------------------------------------
        _update_clinical_job(settings, job, stage="input_qc (post-preprocessing)")
        paths_for_qc: dict[str, Path] = dict(preprocess_result.outputs)
        if preprocess_result.brain_mask.is_file():
            paths_for_qc[_BRAIN_MASK_ROLE_KEY] = preprocess_result.brain_mask
        volumes2, brain_mask_arr = load_volume_infos(paths_for_qc)
        report_post: InputQCReport = run_input_qc(
            cfg, volumes2, brain_mask=brain_mask_arr, stage="post_registration"
        )
        _update_clinical_job(settings, job, input_qc_post=report_post.to_dict(), progress=0.55)

        if report_post.verdict is Severity.REFUSE:
            reasons = "; ".join(f.message for f in report_post.refusals())
            _update_clinical_job(
                settings,
                job,
                state="refused",
                stage="input_qc (post-preprocessing)",
                error=f"Input QC refused after clinical preprocessing: {reasons}",
            )
            return job

        # --- Research preprocessing (existing, unmodified path) --------------
        _update_clinical_job(settings, job, stage="research_preprocessing")
        missing_roles = [role for role in ROLES if role not in preprocess_result.outputs]
        if missing_roles:
            # E1/E3 should already have refused for this -- checked
            # defensively anyway, so a gap in an earlier gate surfaces as a
            # structured "refused", never a KeyError misreported as "failed".
            _update_clinical_job(
                settings,
                job,
                state="refused",
                stage="research_preprocessing",
                error=(
                    "Clinical preprocessing did not produce all required modalities; "
                    f"missing: {', '.join(missing_roles)}."
                ),
            )
            return job

        case = BratsCase(
            case_id=job.case_id,
            t1=preprocess_result.outputs["t1"],
            t1ce=preprocess_result.outputs["t1ce"],
            t2=preprocess_result.outputs["t2"],
            flair=preprocess_result.outputs["flair"],
            seg=None,
        )
        job_prep_dir = job_dir / "prep"
        preprocess_case(
            case, job_prep_dir, label_convention="brats2021", target_axcodes=("L", "P", "S")
        )
        _update_clinical_job(settings, job, progress=0.6)

        # --- Segmentation (neurovision, or the after-treatment nnU-Net) -------
        _update_clinical_job(settings, job, stage="segmenting")
        job_cache_dir = job_dir / "cache"
        clinical_settings = clinical_segmentation_settings(
            job_prep_dir, job_cache_dir, job.segmentation_model
        )

        # The second model's weights are checked above and again right before loading.
        if not second_model and not inference.checkpoint_available(clinical_settings):
            # A missing DEPLOYED checkpoint is a server-configuration
            # problem, not a per-case refusal -- it must surface as "failed",
            # since it says nothing about whether THIS study is safe to
            # segment.
            raise RuntimeError(
                f"no checkpoint at {clinical_settings.checkpoint}; set NVX_CLINICAL_CHECKPOINT "
                "to the deployed neurovision checkpoint's .pt file."
            )

        def _forward_progress(stage: str, fraction: float) -> None:
            _update_clinical_job(
                settings,
                job,
                stage=f"segmenting: {stage}",
                progress=min(0.6 + fraction * 0.25, 0.85),
            )

        if second_model:
            inference.segment_case_nnunet(
                clinical_settings,
                job.case_id,
                cfg,
                checkpoint_sha256=str(at_cfg.checkpoint_sha256),
                mirroring=bool(at_cfg.mirroring),
                progress=_forward_progress,
            )
        else:
            # Lazy: see the module docstring's "lazy imports" note.
            from .inference import segment_case

            segment_case(
                clinical_settings, job.case_id, save_logits=True, progress=_forward_progress
            )

        # --- Signals + gatekeeper --------------------------------------------
        _update_clinical_job(settings, job, stage="gatekeeper", progress=0.85)

        # The QC model and the conformal fit belong to `neurovision`: neither is
        # computed, or shown, for the second model.
        predicted_dice_map: dict[str, float] | None = None
        conformal_band_map: dict[str, float] | None = None
        brightness_strength: float | None = None
        if not second_model:
            qc_checkpoint = Path(str(cfg.analysis.qc_validate.checkpoint))
            if not qc_checkpoint.is_absolute():
                qc_checkpoint = REPO_ROOT / qc_checkpoint
            qc_model, qc_cfg = _load_qc_model_and_cfg(qc_checkpoint)

            logits_path = inference.cached_logits_path(clinical_settings, job.case_id)
            logits = np.load(logits_path).astype(np.float32)  # (3, D, H, W)

            image = np.load(job_prep_dir / job.case_id / "image.npy").astype(np.float32)
            image_modality = image[int(cfg.analysis.qc.modality_index)]  # (D, H, W)
            if "uneven_brightness" in cfg.clinical.gatekeeper.enabled_signals:
                brightness_strength = _live_brightness_strength(image)

            regions = [str(r) for r in cfg.clinical.gatekeeper.regions]

            if qc_model is not None:
                predicted_dice_map = _live_predicted_dice(
                    qc_cfg, qc_model, logits, image_modality, regions
                )

            alpha = float(cfg.clinical.gatekeeper.conformal_alpha)
            # Strict (raise on a bad fit) only when conformal_band can actually refuse a
            # study -- as a display-only signal it must never crash an otherwise-good job.
            strict_conformal = "conformal_band" in cfg.clinical.gatekeeper.enabled_signals
            fitted = _load_conformal_fitted_thresholds(regions, alpha, strict=strict_conformal)
            if fitted:
                missing_fitted = [r for r in regions if r not in fitted]
                if missing_fitted:
                    logger.warning(
                        "run_clinical_job: no fitted conformal threshold for region(s) %s; "
                        "conformal_band will only be reported for %s.",
                        missing_fitted,
                        sorted(fitted),
                    )
                conformal_band_map = {
                    region: _live_conformal_band_width(
                        logits, REGION_NAMES.index(region), fitted[region]
                    )
                    for region in regions
                    if region in fitted
                }

        gate_age = _resolve_gate_age(ingest_result.patient_age_years, job.entered_age_years)
        if (
            ingest_result.patient_age_years is not None
            and job.entered_age_years is not None
            and abs(job.entered_age_years - ingest_result.patient_age_years) > 1.0
        ):
            age_note = (
                f"Age entered at upload ({job.entered_age_years:g} y) differs from the age "
                f"in the DICOM files ({ingest_result.patient_age_years:g} y). "
                "The DICOM age was used."
            )
            _update_clinical_job(
                settings,
                job,
                preprocess_warnings=(*(job.preprocess_warnings or ()), age_note),
            )

        signals = GateSignals(
            # job.input_qc_post stays as measured; only the gate's copy
            # carries the thick-slice caution from before registration.
            input_qc=_gate_input_qc_report(report_pre, report_post),
            predicted_dice=predicted_dice_map,
            conformal_band=conformal_band_map,
            ood_score=None,
            brightness_strength=brightness_strength,
            patient_age_years=gate_age,
            # Never None: None means "never asked" and is only for replaying
            # saved research cases.
            prior_treatment=job.prior_treatment or "unknown",
            diagnosis=job.diagnosis or "unknown",
        )
        if second_model:
            decision = after_treatment.with_notice(
                run_gatekeeper(after_treatment.gate_config(cfg), signals), at_cfg.notice
            )
        else:
            decision = run_gatekeeper(cfg, signals)
        _update_clinical_job(settings, job, gatekeeper_decision=decision.to_dict())

        if decision.decision is Decision.REFUSE:
            reasons = "; ".join(f"{v.signal}: {v.message}" for v in decision.refusals())
            _update_clinical_job(
                settings,
                job,
                state="refused",
                stage="gatekeeper",
                error=f"Gatekeeper refused: {reasons}",
            )
            return job

        # --- Explainability (supplementary; failures here must never fail the job) --
        # Only reached once the gatekeeper has already said PROCEED/CAUTION -- a
        # refused segmentation is never explained (see this module's docstring: it
        # has already been rejected). Grad-CAM is a supplementary feature, not core
        # to producing a valid segmentation, so each region gets its OWN try/except:
        # a WT failure must not also skip TC, and neither must ever turn an
        # otherwise-good job into "failed". `inference.explain_case` already handles
        # the normal, expected "no predicted foreground for this region" case
        # gracefully (see `center_patch_on_mask`'s own empty-mask fallback), so a
        # raise here means something more unusual happened -- worth logging loudly,
        # not worth losing the whole job over.
        _update_clinical_job(settings, job, stage="explaining", progress=0.9)
        # Grad-CAM explains `neurovision`; it would say nothing about the second model.
        for region in () if second_model else ("WT", "TC"):
            try:
                inference.explain_case(clinical_settings, job.case_id, region)
            except Exception:  # noqa: BLE001 - explainability must never fail the job
                logger.error(
                    "run_clinical_job: Grad-CAM failed for job %s, region %s",
                    job_id,
                    region,
                    exc_info=True,
                )

        # --- DICOM-SEG export (E6; supplementary, must never fail the job) --
        # `_validate_dicom_seg_cfg` checks the STATIC, config-derived parts of
        # cfg.clinical.dicom_seg (segmentation_type, series_description
        # length) ONCE, here -- deliberately OUTSIDE `_export_dicom_seg`'s own
        # narrow `except ValueError` around write_dicom_seg's call, so a
        # config bug (wrong for EVERY job, forever) cannot blend into that
        # per-job geometry-refusal WARNING. `_export_dicom_seg` itself already
        # absorbs write_dicom_seg's own named refusal and a couple of
        # "nothing to export" edge cases internally (returning None); this
        # try/except is the second, generic layer that catches anything else
        # in the chain -- a config bug raised by the validation call just
        # below, a missing E2 transformations directory, a bad resample, ...
        # -- same failure-isolation pattern as the Grad-CAM loop just above,
        # applied to a single call instead of a per-region loop. Either way
        # the job still reaches "done": a config bug is made DISTINGUISHABLE
        # (this ERROR log with a traceback, vs. the routine WARNING
        # `_export_dicom_seg` logs for a genuine per-case refusal), not
        # FATAL -- this remains a supplementary artifact.
        _update_clinical_job(settings, job, stage="exporting_dicom_seg", progress=0.95)
        seg_export: SegExport | None = None
        try:
            _validate_dicom_seg_cfg(cfg)
            seg_export = _export_dicom_seg(
                job, preprocess_result, ingest_result, clinical_settings, job_dir, cfg
            )
            if seg_export is None or seg_export.path is None:
                logger.info(
                    "run_clinical_job: no DICOM-SEG object produced for job %s (see the "
                    "preceding log line for why).",
                    job_id,
                )
        except Exception:  # noqa: BLE001 - DICOM-SEG export must never fail the job
            logger.error(
                "run_clinical_job: DICOM-SEG export failed unexpectedly for job %s",
                job_id,
                exc_info=True,
            )
            seg_export = SegExport(None, _EXPORT_FAILED_REASON, None)

        # --- Structured anatomical report (Phase 4; supplementary, must
        # never fail the job) -- same failure-isolation philosophy as
        # Grad-CAM and DICOM-SEG export just above. Unlike DICOM-SEG's own
        # export function, `_generate_report` absorbs nothing internally
        # (see its own docstring for why); this try/except is the ONLY
        # layer that keeps a report-generation failure from turning an
        # otherwise-good job into "failed".
        _update_clinical_job(settings, job, stage="generating_report", progress=0.98)
        report_path: Path | None = None
        try:
            report_path = _generate_report(job, clinical_settings, job_dir, cfg, seg_export)
            logger.info(
                "run_clinical_job: wrote structured report for job %s to %s",
                job_id,
                report_path,
            )
        except Exception:  # noqa: BLE001 - report generation must never fail the job
            logger.error(
                "run_clinical_job: report generation failed unexpectedly for job %s",
                job_id,
                exc_info=True,
            )

        # --- DICOM SR (supplementary). After the report, whose numbers it carries.
        _export_dicom_sr(
            job, report_path, preprocess_result, ingest_result, job_dir, cfg, seg_export
        )

        _update_clinical_job(settings, job, state="done", stage="done", progress=1.0)
        return job
    except Exception as exc:  # noqa: BLE001 - a failed job must stay reportable, never crash
        logger.error("Clinical job %s failed at stage %r", job_id, job.stage, exc_info=True)
        _update_clinical_job(settings, job, state="failed", error=str(exc))
        return job
