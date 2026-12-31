"""The parts of a hospital audit that need no pipeline: which examinations there are, what a
finished job says, how a radiologist's outline compares with it, and the audit's two answers.

Command line: `scripts/audit_studies.py`.
Specification: docs/research/hospital_audit_commands_spec.md.
Nothing here imports the web app or a DICOM library. Nothing returned by this module for writing
outside `<out>/jobs/` carries a patient name, ID, date or UID.

Volumes are `(D, H, W)` unless a docstring says otherwise. Class maps use 0 background, 1 necrotic
core, 2 oedema, 3 enhancing tumour.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel import orientations

from neurovision.anatomy.burden import region_mask
from neurovision.inference.postprocess import uncrop_to_original
from neurovision.reporting.clinical_block import volume_ranges
from neurovision.uncertainty.volume_interval import clopper_pearson

logger = logging.getLogger(__name__)

SEQUENCES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
REGIONS: tuple[str, ...] = ("WT", "TC", "ET")
_REGION_NAMES = {"WT": "Whole tumour", "TC": "Tumour core", "ET": "Enhancing tumour"}
USABLE_DICE = 0.7
ALLOWED_SHARE = 0.10
THICK_SLICE_MM = 3.0
# Logit of a voxel the program never saw: probability 2e-9, under every threshold anyone fits.
UNSEEN_LOGIT = -20.0
_GRID_TOLERANCE_MM = 0.1
_STUDY_NUMBER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_FROZEN_KEYS = ("code", "checkpoint_sha256", "config_sha256", "volume_range")
RECORD_COLUMNS: tuple[str, ...] = (
    "study", "state", "decision", "stopped_at", "reasons", "job_id", "seconds", "age_known",
    *(f"slice_mm_{sequence}" for sequence in SEQUENCES),
    "arrived_without_skull",
    *(f"{kind}_{region}_ml" for kind in ("vol", "range_lo", "range_hi") for region in REGIONS),
    "has_mask", "code_revision", "finished_utc",
)  # fmt: skip


def utc_now() -> str:
    """The current time in UTC, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _plain(value: Any) -> Any:
    """Turns numpy scalars into Python ones and NaN or infinity into `None`, at any depth."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def save_json(obj: Any, path: Path) -> None:
    """Writes strict JSON under a temporary name, then renames: a killed run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_plain(obj), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def find_studies(folder: Path) -> dict[str, Path]:
    """Lists the examinations: every direct sub-folder or `.zip` of `folder` is one.

    Args:
        folder: The hospital's folder of examinations.

    Returns:
        study number -> folder or zip, sorted by study number.

    Raises:
        ValueError: A name is not a study number, two entries have one number, an entry is
            another kind of file, or there is nothing.
    """
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder.")
    found: dict[str, Path] = {}
    seen: set[str] = set()
    for entry in folder.iterdir():
        if entry.name.startswith("."):
            continue
        is_zip = entry.is_file() and entry.suffix.lower() == ".zip"
        if not (entry.is_dir() or is_zip):
            raise ValueError(f"{entry.name} is neither a folder nor a .zip file.")
        number = entry.stem if is_zip else entry.name
        if not _STUDY_NUMBER.fullmatch(number):
            raise ValueError(
                f"{number!r} cannot be a study number: use up to 64 letters, digits, '.', '_' "
                "or '-', starting with a letter or digit."
            )
        # casefold: on a Mac "a1.json" and "A1.json" are the same file.
        if number.casefold() in seen:
            raise ValueError(f"two entries have the study number {number!r}.")
        seen.add(number.casefold())
        found[number] = entry
    if not found:
        raise ValueError(f"{folder} holds no examinations.")
    return dict(sorted(found.items()))


def read_ages(path: Path) -> dict[str, float]:
    """Reads the CSV `study,age_years`; a study with an empty age is left out.

    Raises:
        ValueError: A column is missing, a study appears twice, or an age is not from 0 to 120.
    """
    table = pd.read_csv(path, dtype=str, skipinitialspace=True)
    if not {"study", "age_years"} <= set(table.columns):
        raise ValueError(f"{path.name} needs the columns study,age_years.")
    if table["study"].duplicated().any():
        raise ValueError(f"{path.name} names a study twice.")
    ages: dict[str, float] = {}
    for study, text in zip(table["study"], table["age_years"], strict=True):
        if pd.isna(text):
            continue
        age = pd.to_numeric(text, errors="coerce")
        if not 0 <= age <= 120:  # also False for "not a number"
            raise ValueError(
                f"{path.name}: the age of study {study} is not a number from 0 to 120."
            )
        ages[str(study).strip()] = float(age)
    return ages


def config_sha256(config: Mapping[str, Any]) -> str:
    """SHA-256 of a plain config, independent of the order of its keys."""
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def check_frozen(
    frozen: Mapping[str, Any] | None, state: Mapping[str, Any], accept_new_version: bool
) -> dict[str, Any] | None:
    """Stops an audit whose program changed half way.

    Args:
        frozen: The content of `frozen.json`, or `None` at the first run.
        state: The program now: `code`, `checkpoint_sha256`, `config_sha256`, `volume_range`.
        accept_new_version: Record a change instead of stopping.

    Returns:
        The new content of `frozen.json`, or `None` if the file stays as it is.

    Raises:
        ValueError: The program differs from the last recorded one.
    """
    state = _plain(state)
    if frozen is None:
        return {**state, "started_utc": utc_now(), "changes": []}
    last = frozen["changes"][-1] if frozen["changes"] else frozen
    changed = [key for key in _FROZEN_KEYS if last[key] != state[key]]
    if not changed:
        return None
    if not accept_new_version:
        raise ValueError(
            f"The program changed since this audit started: {', '.join(changed)}. Go back to the "
            "earlier version, start a new audit folder, or give --accept-new-version to record it."
        )
    return {**frozen, "changes": [*frozen["changes"], {**state, "changed_utc": utc_now()}]}


def _class_map_path(job_dir: Path, job_id: str) -> Path | None:
    """`cache/<model>/<job>.npy`; a job has one model, so at most one such file."""
    return next(iter(job_dir.glob(f"cache/*/{job_id}.npy")), None)


def _findings(job: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    """The input-QC findings of `stage` ("pre" or "post"), or none."""
    return (job.get(f"input_qc_{stage}") or {}).get("findings", [])


def _reasons(job: Mapping[str, Any]) -> list[str]:
    """Why a job was stopped or warned about, without any identifier."""
    if job["state"] == "failed":
        return ["the program failed"]  # an error text can hold anything, names included
    if job.get("stage") == "ingest":
        identity = (job.get("ingest_result") or {}).get("identity") or {}
        if identity.get("conflict"):
            return ["the files belong to more than one patient or day"]  # the text names IDs
        return [job["error"]]
    gate = job.get("gatekeeper_decision") or {}
    # Some gate messages already start with the name of their signal.
    reasons = [
        f"{v['signal']}: {v['message'].removeprefix(v['signal'] + ': ')}"
        for v in gate.get("verdicts", [])
        if v["decision"] != "proceed"
    ]
    reasons += [
        f["message"]
        for stage in ("pre", "post")
        for f in _findings(job, stage)
        if f["severity"] == "refuse"
    ]
    if job["state"] == "refused" and not reasons and job.get("error"):
        reasons.append(job["error"])
    return reasons


def make_record(
    study: str,
    job: Mapping[str, Any],
    job_dir: Path | None,
    *,
    fits: Mapping[str, Any] | None,
    level: float,
    fit_name: str,
    seconds: float,
    code_revision: str | None,
) -> dict[str, Any]:
    """What the audit keeps about one examination.

    Args:
        study: The study number.
        job: A finished `ClinicalJob` as a dict. For a run that crashed, `{"state": "failed"}`
            with whatever else is known.
        job_dir: The job's folder, or `None` if there is none.
        fits: The volume-range fits, or `None` if they were made for another setup.
        level: Coverage of the range.
        fit_name: Which fit, e.g. "F3".
        seconds: How long the study took.
        code_revision: Git commit of the program.

    Returns:
        A dict with the keys `RECORD_COLUMNS`.
    """
    state, stage, job_id = job["state"], job.get("stage"), job.get("job_id")
    ingest = job.get("ingest_result") or {}
    record: dict[str, Any] = dict.fromkeys(RECORD_COLUMNS)
    record.update(
        study=study,
        state=state,
        decision=(job.get("gatekeeper_decision") or {}).get("decision"),
        stopped_at=None if state == "done" else stage,
        reasons=_reasons(job),
        job_id=job_id,
        seconds=round(seconds, 1),
        age_known=job.get("entered_age_years") is not None
        or ingest.get("patient_age_years") is not None,
        has_mask=False,
        code_revision=code_revision,
        finished_utc=utc_now(),
    )
    for finding in _findings(job, "pre"):
        if finding["check"] == "spacing_range":
            # On a thick study this lists only the thick sequences, so the others stay empty;
            # the largest value is still the thickest slice.
            for sequence, edges in finding["detail"].get("spacing_mm", {}).items():
                if sequence in SEQUENCES:
                    record[f"slice_mm_{sequence}"] = max(edges)
    if job_dir is None:
        return record

    mask_record = job_dir / "clinical_prep" / "brain_mask.json"
    if mask_record.is_file():
        record["arrived_without_skull"] = bool(
            json.loads(mask_record.read_text(encoding="utf-8")).get("sequences_without_skull")
        )
    got_mask = state == "done" or (state == "refused" and stage == "gatekeeper")
    class_path = _class_map_path(job_dir, job_id) if got_mask else None
    if class_path is None:
        return record

    meta = json.loads((job_dir / "prep" / job_id / "meta.json").read_text(encoding="utf-8"))
    voxel_mm3 = math.prod(float(edge) for edge in meta["spacing"])
    classes = np.load(class_path)
    volumes_mm3 = {r: float(region_mask(classes, r).sum()) * voxel_mm3 for r in REGIONS}
    record["has_mask"] = True
    record.update({f"vol_{r}_ml": volumes_mm3[r] / 1000.0 for r in REGIONS})
    # The volume-range setting `enabled` is ignored on purpose: the audit is what tests the range.
    if fits is not None and fits["model"] == class_path.parent.name:
        try:
            logits = np.load(class_path.parent / "logits" / f"{job_id}.npy")
            ranges = volume_ranges(logits, volumes_mm3, voxel_mm3, fits, level, fit_name)
        except (OSError, KeyError, ValueError) as exc:
            logger.warning("study %s: no volume range (%s)", study, type(exc).__name__)
        else:
            for region, (low, high) in ranges.items():
                record[f"range_lo_{region}_ml"] = low / 1000.0
                record[f"range_hi_{region}_ml"] = high / 1000.0
    return record


def judge_share(k: int, n: int, allowed: float = ALLOWED_SHARE) -> dict[str, Any]:
    """Whether the share `k / n` is at most `allowed`, judged by its exact 95% interval.

    Returns:
        `k`, `n`, `share`, `ci_lo`, `ci_hi` (both `None` for `n = 0`) and `verdict`: "yes" if the
        interval ends at or below `allowed`, "no" if it starts above it, else "not decided".
    """
    result: dict[str, Any] = {"k": k, "n": n, "share": None, "ci_lo": None, "ci_hi": None}
    result["verdict"] = "not decided"
    if n == 0:
        return result
    low, high = clopper_pearson(k, n)
    result.update(share=k / n, ci_lo=low, ci_hi=high)
    if high <= allowed:
        result["verdict"] = "yes"
    elif low > allowed:
        result["verdict"] = "no"
    return result


def _same_grid(image: Any, shape: Sequence[int], affine: np.ndarray) -> bool:
    """Whether every corner of `image`'s grid is within 0.1 mm of the same corner of the other."""
    if image.shape != tuple(shape):
        return False
    corners = np.array(np.meshgrid(*[(0, n - 1) for n in shape], indexing="ij")).reshape(3, -1)
    corners = np.vstack([corners, np.ones(corners.shape[1])])
    shift = (image.affine - np.asarray(affine)) @ corners
    return bool(np.linalg.norm(shift[:3], axis=0).max() <= _GRID_TOLERANCE_MM)


def read_reference(path: Path, grid_path: Path) -> np.ndarray:
    """Loads a radiologist's outline and checks that it belongs to the images.

    Args:
        path: The outline, `.nii` or `.nii.gz`.
        grid_path: The image it was to be drawn on (`for_reader/<number>/t1ce.nii.gz`).

    Returns:
        uint8 class map on the grid of `grid_path`, label 4 rewritten to 3.

    Raises:
        ValueError: Another grid, values that are no tumour labels, or no tumour at all.
    """
    grid, image = nib.load(grid_path), nib.load(path)
    have = orientations.io_orientation(image.affine)
    want = orientations.io_orientation(grid.affine)
    if not np.array_equal(have, want):
        # Some viewers save with flipped or swapped axes; turning them loses nothing.
        image = image.as_reoriented(orientations.ornt_transform(have, want))
    if not _same_grid(image, grid.shape, grid.affine):
        raise ValueError("the outline was not drawn on the images in for_reader")
    values = np.asanyarray(image.dataobj)
    labels = np.unique(values)
    if not np.isin(labels, (0, 1, 2, 3, 4)).all():
        raise ValueError("the values must be whole numbers from 0 to 4")
    if 3 in labels and 4 in labels:
        raise ValueError("labels 3 and 4 both occur; 4 is the old code for 3")
    if not (labels > 0).any():
        raise ValueError("the outline holds no tumour (an unfinished file?)")
    return np.where(values == 4, 3, values).astype(np.uint8)


def site_case_ids(studies: Sequence[str]) -> dict[str, str]:
    """study number -> its name in the onboarding kit's folder.

    The kit reads `case_id` with pandas, which turns a column such as "007", "012" into the numbers
    7 and 12 and then no longer finds the cases. Such a set gets "study_" in front of every name.
    """
    text = "\n".join(["case_id", *studies])
    back = pd.read_csv(io.StringIO(text))["case_id"].astype(str).tolist() if studies else []
    prefix = "" if back == list(studies) else "study_"
    return {study: prefix + study for study in studies}


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int((a & b).sum()) / total


def compare_study(
    record: Mapping[str, Any],
    job_dir: Path,
    grid_path: Path,
    reference_path: Path,
    second_path: Path | None = None,
    case_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compares one job with the radiologist's outline and prepares it for the onboarding kit.

    Args:
        record: The study's record (`make_record`), with a mask.
        job_dir: The job's folder.
        grid_path: The image the outlines were drawn on (`for_reader/<number>/t1ce.nii.gz`).
        reference_path: The radiologist's outline.
        second_path: A second reader's outline, if there is one.
        case_id: The study's name in the onboarding kit's folder (`site_case_ids`).

    Returns:
        `(row, site)`. `row` is the line of `comparison.csv`. `site` holds `image`
        `(4, d, h, w)`, `logits` `(3, d, h, w)`, `label` `(d, h, w)` and `meta`, all cut to the
        smallest box with both the program's image and the reference tumour.

    Raises:
        ValueError: An outline is unusable (`read_reference`), or the program's frame is not
            the grid the outline was drawn on.
    """
    job_id = record["job_id"]
    prep = job_dir / "prep" / job_id
    meta = json.loads((prep / "meta.json").read_text(encoding="utf-8"))
    class_path = _class_map_path(job_dir, job_id)
    brain_path = job_dir / "clinical_prep" / "brain_mask.nii.gz"
    frame = np.asarray(meta["affine"])
    # The program's crop (`bbox`) is only meaningful on the outline if both share one grid.
    if not _same_grid(nib.load(grid_path), meta["original_shape"], frame):
        raise ValueError(f"study {record['study']}: the program worked on another grid.")
    reference = read_reference(reference_path, grid_path)
    second = None if second_path is None else read_reference(second_path, grid_path)
    voxel_mm3 = math.prod(float(edge) for edge in meta["spacing"])
    predicted = uncrop_to_original(np.load(class_path), meta["bbox"], meta["original_shape"])

    row: dict[str, Any] = {key: record[key] for key in ("study", "state", "decision", "stopped_at")}
    for region in REGIONS:
        # Full grid, so tumour outside the program's image counts as missed.
        truth, tool = region_mask(reference, region), region_mask(predicted, region)
        # Same arithmetic as the record's volumes, so equal voxel counts give equal numbers.
        volume = float(truth.sum()) * voxel_mm3 / 1000.0
        low, high = record[f"range_lo_{region}_ml"], record[f"range_hi_{region}_ml"]
        row[f"dice_{region}"] = _dice(tool, truth)
        row[f"ref_vol_{region}_ml"] = volume
        row[f"vol_{region}_ml"] = record[f"vol_{region}_ml"]
        row[f"ratio_{region}"] = record[f"vol_{region}_ml"] / volume if volume else None
        row[f"range_lo_{region}_ml"], row[f"range_hi_{region}_ml"] = low, high
        row[f"inside_range_{region}"] = None if low is None else bool(low <= volume <= high)

    tumour = reference > 0
    row["outside_brain_share"] = None
    if brain_path.is_file():
        brain_image = nib.load(brain_path)
        if not _same_grid(brain_image, reference.shape, frame):
            raise ValueError(f"study {record['study']}: the brain mask is on another grid.")
        brain = np.asanyarray(brain_image.dataobj) > 0
        row["outside_brain_share"] = float((tumour & ~brain).sum() / tumour.sum())
    edges = [record[f"slice_mm_{s}"] for s in SEQUENCES if record[f"slice_mm_{s}"] is not None]
    row["thickest_slice_mm"] = max(edges, default=None)
    row["second_ref_vol_WT_ml"] = (
        None if second is None else float((second > 0).sum()) * voxel_mm3 / 1000.0
    )
    row["usable"] = row["dice_WT"] >= USABLE_DICE and row["dice_TC"] >= USABLE_DICE
    row["accepted"] = record["state"] == "done"
    row["outcome"] = {
        (True, True): "usable and accepted",
        (True, False): "silent failure",
        (False, True): "usable but refused",
        (False, False): "unusable and refused",
    }[row["accepted"], row["usable"]]

    logits = np.load(class_path.parent / "logits" / f"{job_id}.npy")
    image = np.load(prep / "image.npy")
    box = [
        (min(start, int(where.min())), max(end, int(where.max()) + 1))
        for (start, end), where in zip(meta["bbox"], np.nonzero(tumour), strict=True)
    ]
    size = tuple(end - start for start, end in box)
    # Where the program's crop sits inside the wider box.
    inner = tuple(
        slice(start - low, end - low)
        for (start, end), (low, _) in zip(meta["bbox"], box, strict=True)
    )
    wide_image = np.zeros((len(image), *size), dtype=image.dtype)
    wide_image[(slice(None), *inner)] = image
    wide_logits = np.full((len(logits), *size), UNSEEN_LOGIT, dtype=logits.dtype)
    wide_logits[(slice(None), *inner)] = logits
    label = reference[tuple(slice(low, high) for low, high in box)]
    values, counts = np.unique(label, return_counts=True)
    site_meta = {
        **meta,
        "case_id": case_id or record["study"],
        "bbox": [list(side) for side in box],
        "cropped_shape": list(size),
        "has_label": True,
        "label_voxel_counts": {str(int(v)): int(c) for v, c in zip(values, counts, strict=True)},
    }
    return row, {"image": wide_image, "logits": wide_logits, "label": label, "meta": site_meta}


def _quartiles(values: Sequence[float | None]) -> dict[str, float] | None:
    known = [v for v in values if v is not None]
    if not known:
        return None
    q1, median, q3 = np.percentile(known, [25, 50, 75])
    return {"n": len(known), "q1": float(q1), "median": float(median), "q3": float(q3)}


def _two_questions(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Range holds (per region) and silent failures, both among the accepted studies."""
    accepted = [row for row in rows if row["accepted"]]
    questions = {}
    for region in REGIONS:
        inside = [r[f"inside_range_{region}"] for r in accepted]
        inside = [value for value in inside if value is not None]
        questions[f"range_{region}"] = judge_share(inside.count(False), len(inside))
    questions["silent_failures"] = judge_share(
        sum(not r["usable"] for r in accepted), len(accepted)
    )
    return questions


def _reason_group(reason: str) -> str:
    """A signal name ("predicted_dice: ...") stands for its group; free text stays whole."""
    head = reason.split(":", 1)[0]
    return reason if " " in head else head


def summarise(
    records: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The numbers of `audit_summary.json`.

    Args:
        records: All records of the audit.
        rows: The rows of the studies that have both a mask and a reference.
    """
    compared = {row["study"] for row in rows}
    refused = [r for r in records if r["state"] == "refused"]
    refusals = Counter(
        (r["stopped_at"], group)
        for r in refused
        for group in {_reason_group(reason) for reason in r["reasons"]}
    )
    gate_refused = [r for r in rows if r["state"] == "refused" and r["stopped_at"] == "gatekeeper"]
    thickness = {}
    for name, thick in (("up to 3 mm", False), ("above 3 mm", True)):
        group = [
            r
            for r in rows
            if r["thickest_slice_mm"] is not None
            and (r["thickest_slice_mm"] > THICK_SLICE_MM) == thick
        ]
        thickness[name] = _two_questions(group)
    both = [r for r in rows if r["second_ref_vol_WT_ml"] is not None]
    first = [r["ref_vol_WT_ml"] for r in both]
    readers = None
    if both:
        readers = {"n": len(both)}
        for name, key in (("readers", "second_ref_vol_WT_ml"), ("tool", "vol_WT_ml")):
            gaps = [100 * abs(r[key] - v) / v for r, v in zip(both, first, strict=True)]
            readers[f"{name}_median_pct"] = float(np.median(gaps))
    return {
        "counts": {
            "read": len(records),
            "refused": len(refused),
            "failed": sum(r["state"] == "failed" for r in records),
            "outlined": len(rows),
            "not_outlined": [
                r["study"] for r in records if r["has_mask"] and r["study"] not in compared
            ],
        },
        "questions": _two_questions(rows),
        "refusals": [
            {"stopped_at": stage, "reason": reason, "studies": count}
            for (stage, reason), count in sorted(refusals.items(), key=str)
        ],
        "refused_by_gate": {
            "usable": sum(r["usable"] for r in gate_refused),
            "n": len(gate_refused),
        },
        "dice": {r: _quartiles([row[f"dice_{r}"] for row in rows]) for r in REGIONS},
        "volume_ratio": {r: _quartiles([row[f"ratio_{r}"] for row in rows]) for r in REGIONS},
        "by_thickest_slice": thickness,
        "outside_brain_over_10pct": [
            r["study"] for r in rows if (r["outside_brain_share"] or 0.0) > 0.10
        ],
        "second_reader": readers,
    }


def _share_cells(result: Mapping[str, Any]) -> str:
    """`n | k | share | interval | answer` as table cells."""
    share = interval = "-"
    if result["n"]:
        share = f"{100 * result['share']:.1f}%"
        interval = f"{100 * result['ci_lo']:.1f}% to {100 * result['ci_hi']:.1f}%"
    return f"{result['n']} | {result['k']} | {share} | {interval} | {result['verdict']}"


def render_report(summary: Mapping[str, Any], frozen: Mapping[str, Any], site_name: str) -> str:
    """The one-page report, in plain words."""
    last = frozen["changes"][-1] if frozen["changes"] else frozen
    code = last["code"]
    counts, questions = summary["counts"], summary["questions"]
    head = "| Accepted examinations | Outside / unusable | Share | 95% interval | Answer |"
    lines = [
        f"# Audit of NeuroVision-X on the examinations of {site_name}",
        "",
        f"Program: commit {code['revision'] or 'not recorded'}"
        f"{' with local changes' if code['modified'] else ''}, weights "
        f"{last['checkpoint_sha256'][:12]}. Audit started {frozen['started_utc']}.",
    ]
    if frozen["changes"]:
        lines.append(
            f"**The program changed {len(frozen['changes'])} time(s) during this audit, so the "
            "numbers below mix versions.**"
        )
    lines += [
        "",
        "## The two questions",
        "",
        f"| Question {head}",
        "|---|---|---|---|---|---|",
        "| 1. The range holds (whole-tumour volume inside it) | "
        f"{_share_cells(questions['range_WT'])} |",
        f"| 2. Few silent failures | {_share_cells(questions['silent_failures'])} |",
        "",
        "An answer is yes if the interval ends at or below 10%, no if it starts above 10%. "
        f"Unusable: Dice below {USABLE_DICE} for whole tumour or core.",
        "",
        "## Examinations",
        "",
        f"Read {counts['read']}, refused {counts['refused']}, failed {counts['failed']}, "
        f"outlined {counts['outlined']}, with a mask but not outlined "
        f"{len(counts['not_outlined'])}: {', '.join(counts['not_outlined']) or 'none'}.",
        "",
        "## Description (no verdict)",
        "",
        "| Region | Volume outside range: k of n | Dice, median (quartiles) "
        "| Program / radiologist volume |",
        "|---|---|---|---|",
    ]
    for region in REGIONS:
        cells = []
        for block in ("dice", "volume_ratio"):
            q = summary[block][region]
            cells.append(f"{q['median']:.2f} ({q['q1']:.2f} to {q['q3']:.2f})" if q else "-")
        outside = questions[f"range_{region}"]
        lines.append(
            f"| {_REGION_NAMES[region]} | {outside['k']} of {outside['n']} | "
            f"{cells[0]} | {cells[1]} |"
        )
    lines += ["", f"| Question, by thickest slice {head}", "|---|---|---|---|---|---|"]
    for group, result in summary["by_thickest_slice"].items():
        lines.append(f"| 1. Range, {group} | {_share_cells(result['range_WT'])} |")
        lines.append(f"| 2. Silent, {group} | {_share_cells(result['silent_failures'])} |")
    gate = summary["refused_by_gate"]
    lines += [
        "",
        f"Refused at the last check but usable: {gate['usable']} of {gate['n']}.",
        "Reasons on refused examinations (one can have several, warnings included):",
        "",
    ]
    lines += [
        f"- {r['studies']} at {r['stopped_at']}: {r['reason']}" for r in summary["refusals"]
    ] or ["- none"]
    outside_brain = summary["outside_brain_over_10pct"]
    lines += [
        "",
        "More than 10% of the outlined tumour outside the program's brain mask: "
        f"{', '.join(outside_brain) or 'none'}.",
    ]
    if readers := summary["second_reader"]:
        lines.append(
            f"Whole-tumour volume on {readers['n']} examinations outlined twice, median "
            f"difference: between the readers {readers['readers_median_pct']:.1f}%, between the "
            f"program and the first reader {readers['tool_median_pct']:.1f}%."
        )
    lines += [
        "",
        "The folder `jobs/` holds patient identifiers and must not leave the hospital.",
        "",
        "Research use only. This is not a clinical validation.",
    ]
    return "\n".join(lines) + "\n"
