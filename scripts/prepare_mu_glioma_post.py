"""Download, check and prepare the MU-Glioma-Post cohort (brain scans after treatment).

The cohort has 203 patients and 596 visits. Each visit is four MRI sequences and
one mask with four labels:

    1 non-enhancing tumour core    2 surrounding FLAIR abnormality
    3 enhancing tumour             4 resection cavity (the hole left by surgery)

Protocol: docs/research_docs/protocols/after_treatment_protocol.md.

The script does four things, in this order:

1. downloads the files listed in the committed SHA-256 manifest, from one pinned
   revision of a public copy, and verifies every byte;
2. checks every visit's geometry and labels, and compares the label voxel counts
   with the volume table the authors publish;
3. writes the calibration ("val") and test visits in this project's array format
   (`image.npy`, `label.npy`, `meta.json`, plus `cavity.npy`);
4. writes the training visits in nnU-Net's raw format.

It runs on CPU and can be restarted after being killed: verified downloads and
finished visits are not redone.

Example:

    python scripts/prepare_mu_glioma_post.py \\
        --download-root /kaggle/tmp/mu_raw --prep-out /kaggle/working/mu_post \\
        --nnunet-raw-out /kaggle/working/nnUNet_raw --report-dir /kaggle/working/mu_report
"""

from __future__ import annotations

import argparse
import csv
import email.utils
import hashlib
import http.client
import logging
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree

import nibabel as nib
import numpy as np

from neurovision.data.brats import BratsCase
from neurovision.data.preprocessing import preprocess_case, reorient_to_axcodes
from neurovision.utils.io import ensure_dir, read_json, read_yaml, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "docs" / "data_manifests" / "mu_glioma_post_sha256.txt"
DEFAULT_SPLITS = REPO_ROOT / "configs" / "data" / "splits_mu_post.yaml"
DEFAULT_REPO_ID = "sbandred/mu-glioma-post-raw"
DEFAULT_REVISION = "f6acd4d7d19d35304dc4317d9af4bd25094eb6b9"
# Deliberately says nothing about who is asking.
USER_AGENT = "python-urllib"

# The four sequences in model channel order: T1, T1 with contrast, T2, FLAIR.
SEQUENCES = ("brain_t1n", "brain_t1c", "brain_t2w", "brain_t2f")
MASK = "tumorMask"
ROLES = (*SEQUENCES, MASK)
LABELS = (1, 2, 3, 4)
CAVITY_LABEL = 4
SPLIT_NAMES = ("train", "val", "test")

# The grid every file of this cohort must sit on (1 mm voxels, the SRI24 atlas grid).
EXPECTED_SHAPE = (240, 240, 155)
EXPECTED_AFFINE = ((-1, 0, 0, 0), (0, -1, 0, 239), (0, 0, 1, 0), (0, 0, 0, 1))
# With the skull removed, most of the box is empty. A lower share of exact zeros
# means the scan was not skull-stripped, or its background is not exactly zero.
MIN_ZERO_FRACTION = 0.6
MAX_FAILED_VISITS = 5

DATASET_NAME = "Dataset902_NeuroVisionXPrePost"
# Our own labels -> the order nnU-Net expects (1 oedema, 2 non-enhancing core,
# 3 enhancing, 4 cavity). Only 1 and 2 swap places.
NNUNET_REMAP = {0: 0, 1: 2, 2: 1, 3: 3, 4: 4}

RETRIES = 5
BACKOFF_SECONDS = 5.0
MAX_RETRY_AFTER_SECONDS = 900.0

_NIFTI_PATH = re.compile(
    r"MU-Glioma-Post/PatientID_(\d{4})/Timepoint_(\d)/"
    r"PatientID_\1_Timepoint_\2_(brain_t1n|brain_t1c|brain_t2w|brain_t2f|tumorMask)\.nii\.gz"
)
_SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_VOLUME_FILE = "MU-Glioma-Post_Segmentation_Volumes.xlsx"
_CLINICAL_FILE = "MU-Glioma-Post_ClinicalData-July2025.xlsx"
_CLINICAL_SHEET = "MU Glioma Post"


@dataclass(frozen=True)
class ManifestEntry:
    """One line of the hash manifest: a relative path, its SHA-256 and its size."""

    path: str
    sha256: str
    size: int


@dataclass
class Visit:
    """One scan date of one patient, with the manifest entries of its files."""

    patient: str  # four digits, e.g. "0003"
    number: int  # the timepoint number, 1 to 6
    files: dict[str, ManifestEntry] = field(default_factory=dict)

    @property
    def id(self) -> str:
        """The case id used everywhere downstream, e.g. `MU-0003-1`."""
        return f"MU-{self.patient}-{self.number}"

    @property
    def missing(self) -> list[str]:
        """Roles (sequences or mask) the manifest does not list for this visit."""
        return [role for role in ROLES if role not in self.files]


# --- manifest and split -----------------------------------------------------


def parse_manifest(path: str | Path) -> list[ManifestEntry]:
    """Read the `<sha256>  <bytes>  <path>` manifest, skipping `#` comment lines.

    Args:
        path: The manifest file.

    Returns:
        One entry per file, in manifest order.

    Raises:
        ValueError: If a line is malformed, or a path is absolute or contains
            `..` (it would write outside the download folder).
    """
    entries: list[ManifestEntry] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(maxsplit=2)
        if len(parts) != 3 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]) or not parts[1].isdigit():
            raise ValueError(f"manifest line {number} is malformed: {line!r}")
        relative = PurePosixPath(parts[2])
        if relative.is_absolute() or ".." in relative.parts or "\\" in parts[2]:
            raise ValueError(f"manifest line {number} has an unsafe path: {parts[2]!r}")
        entries.append(ManifestEntry(path=parts[2], sha256=parts[0], size=int(parts[1])))
    return entries


def collect_visits(entries: Sequence[ManifestEntry]) -> list[Visit]:
    """Group the manifest's image files by visit.

    Args:
        entries: All manifest entries; non-image files are ignored.

    Returns:
        Visits sorted by patient, then timepoint number. Some may lack files
        (see `Visit.missing`).
    """
    visits: dict[tuple[str, int], Visit] = {}
    for entry in entries:
        match = _NIFTI_PATH.fullmatch(entry.path)
        if match is None:
            if entry.path.endswith(".nii.gz"):
                raise ValueError(f"manifest has an image with an unexpected name: {entry.path}")
            continue
        patient, number, role = match.group(1), int(match.group(2)), match.group(3)
        visits.setdefault((patient, number), Visit(patient, number)).files[role] = entry
    return [visits[key] for key in sorted(visits)]


def patient_split(
    complete_visits: Sequence[str], seed: int = 42, n_test: int = 40, n_val: int = 40
) -> dict[str, list[str]]:
    """Split visits by PATIENT, so no patient appears on two sides.

    Sorted patient numbers are shuffled with `numpy.random.default_rng(seed)`;
    the first `n_test` patients are the test set, the next `n_val` the
    calibration set ("val"), the rest train.

    Args:
        complete_visits: Ids `MU-<patient>-<visit>` of visits with all files.
        seed: Seed of the shuffle.
        n_test: Number of test patients.
        n_val: Number of calibration patients.

    Returns:
        `{"train": [...], "val": [...], "test": [...]}`, each sorted by patient
        then visit.
    """
    ordered = sorted(complete_visits)
    patients = sorted({visit.split("-")[1] for visit in ordered})
    shuffled = [str(p) for p in np.random.default_rng(seed).permutation(patients)]
    test = set(shuffled[:n_test])
    val = set(shuffled[n_test : n_test + n_val])

    split: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for visit in ordered:
        patient = visit.split("-")[1]
        name = "test" if patient in test else "val" if patient in val else "train"
        split[name].append(visit)
    return split


def check_splits(computed: dict[str, list[str]], committed: dict[str, Any]) -> None:
    """Stop if the committed split file is not what the split rule produces.

    Args:
        computed: Output of `patient_split`.
        committed: The parsed split yaml.

    Raises:
        ValueError: If any of the three lists differs.
    """
    for name in SPLIT_NAMES:
        if committed.get(name) != computed[name]:
            theirs = set(committed.get(name) or [])
            differing = sorted(theirs ^ set(computed[name]))
            raise ValueError(
                f"committed split {name!r} differs from the split rule "
                f"({len(differing)} ids differ, e.g. {differing[:5]}; or order)"
            )


# --- download ---------------------------------------------------------------


class DownloadMismatch(RuntimeError):
    """The bytes received do not have the manifest's size or SHA-256."""


def file_matches(path: Path, entry: ManifestEntry) -> bool:
    """True if `path` exists with exactly the manifest's size and SHA-256."""
    if not path.is_file() or path.stat().st_size != entry.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == entry.sha256


def _retry_after_seconds(error: urllib.error.HTTPError) -> float:
    """The server's requested wait in seconds (0 if it did not ask for one)."""
    value = error.headers.get("Retry-After") if error.headers else None
    if not value:
        return 0.0
    try:
        seconds = float(value)
    except ValueError:
        # The header may also be an HTTP date.
        try:
            seconds = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError):
            return 0.0
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)


def _fetch_once(url: str, part: Path, entry: ManifestEntry, opener: Callable[..., Any]) -> None:
    """Stream `url` into `part`, checking size and hash on the way."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    received = 0
    with opener(request, timeout=120) as response, part.open("wb") as handle:
        while chunk := response.read(1 << 20):
            received += len(chunk)
            if received > entry.size:  # stop early rather than fill the disk
                raise DownloadMismatch(f"{entry.path}: more than {entry.size} bytes")
            digest.update(chunk)
            handle.write(chunk)
    if received != entry.size or digest.hexdigest() != entry.sha256:
        raise DownloadMismatch(f"{entry.path}: size or SHA-256 differs from the manifest")


def download_file(
    url: str,
    dest: Path,
    entry: ManifestEntry,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    retries: int = RETRIES,
) -> bool:
    """Download one file unless a verified copy is already there.

    The data goes to `<dest>.part` and is renamed only once its size and hash
    are right, so `dest` is never a half-written file.

    Args:
        url: Source URL.
        dest: Final file path.
        entry: Expected size and hash.
        opener: `urllib.request.urlopen` or a test double.
        sleep: Waiting function (replaced in tests).
        retries: Attempts after the first one.

    Returns:
        True if the file was fetched, False if it was already there.

    Raises:
        urllib.error.HTTPError: On a non-retryable HTTP error (e.g. 404).
        RuntimeError: If every attempt fails.
    """
    if file_matches(dest, entry):
        return False
    ensure_dir(dest.parent)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries + 1):
        asked_wait = 0.0
        try:
            _fetch_once(url, part, entry, opener)
            os.replace(part, dest)
            return True
        except urllib.error.HTTPError as error:
            # 429 = "too many requests", 5xx = server trouble. Others will not improve.
            if error.code != 429 and error.code < 500:
                raise
            last_error: Exception = error
            asked_wait = _retry_after_seconds(error)
        except (OSError, http.client.HTTPException, DownloadMismatch) as error:
            last_error = error
        if attempt < retries:
            wait = max(BACKOFF_SECONDS * 2**attempt, asked_wait)
            logger.warning(
                "%s: attempt %d failed (%s); waiting %.0f s",
                entry.path,
                attempt + 1,
                last_error,
                wait,
            )
            sleep(wait)
    part.unlink(missing_ok=True)
    raise RuntimeError(
        f"download of {entry.path} failed after {retries + 1} attempts: {last_error}"
    ) from last_error


def download_all(
    entries: Sequence[ManifestEntry],
    download_root: Path,
    base_url: str,
    workers: int,
    skip_download: bool = False,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> int:
    """Fetch (or, with `skip_download`, only verify) every entry, in parallel.

    Args:
        entries: Files needed.
        download_root: Folder that mirrors the repository layout.
        base_url: URL prefix ending in the revision.
        workers: Number of threads.
        skip_download: Do not fetch; every file must already be there and right.
        opener: Passed to `download_file`.

    Returns:
        Number of bytes fetched in this run.

    Raises:
        RuntimeError: If a file cannot be fetched or verified.
    """

    def handle(entry: ManifestEntry) -> int:
        dest = download_root / entry.path
        if skip_download:
            if not file_matches(dest, entry):
                raise RuntimeError(f"--skip-download: {entry.path} is missing or has a wrong hash")
            return 0
        url = f"{base_url}/{urllib.parse.quote(entry.path)}"
        return entry.size if download_file(url, dest, entry, opener=opener) else 0

    fetched = 0
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [executor.submit(handle, entry) for entry in entries]
        for done, future in enumerate(as_completed(futures), start=1):
            fetched += future.result()
            if done % 100 == 0 or done == len(futures):
                logger.info("Files verified: %d / %d", done, len(futures))
    finally:
        # After one failure, do not keep downloading the thousands still queued.
        executor.shutdown(cancel_futures=True)
    return fetched


# --- checks and conversions -------------------------------------------------


def check_visit(
    files: dict[str, Path],
    expected_shape: tuple[int, ...] = EXPECTED_SHAPE,
    expected_affine: Any = EXPECTED_AFFINE,
) -> tuple[str, dict[int, int] | None]:
    """Check one visit's five files.

    Every file must have the expected shape and affine (so all five share one
    grid), the mask must hold only the integers 0 to 4, and every image must be
    finite, not constant, and at least 60% exact zeros.

    Args:
        files: Role (see `ROLES`) to file path.
        expected_shape: Required voxel shape.
        expected_affine: Required 4x4 voxel-to-millimetre matrix.

    Returns:
        `(reason, counts)`. `reason` is empty if the visit passes. `counts` maps
        label 1..4 to its voxel count, or is None if the mask is unusable.
    """
    missing = [role for role in ROLES if role not in files]
    if missing:
        return f"missing files: {', '.join(missing)}", None

    counts: dict[int, int] | None = None
    try:
        # The mask first: its counts are wanted even if an image then fails.
        for role in (MASK, *SEQUENCES):
            image = nib.load(str(files[role]))
            if image.shape != tuple(expected_shape):
                return f"{role}: shape {image.shape}, expected {tuple(expected_shape)}", counts
            if not np.allclose(image.affine, expected_affine, rtol=0, atol=1e-4):
                return f"{role}: affine differs from the expected grid", counts
            data = np.asanyarray(image.dataobj)
            if role == MASK:
                values = np.unique(data)
                if not np.isin(values, (0, *LABELS)).all():
                    return f"{role}: values outside 0..4: {values[:8].tolist()}", None
                counts = {label: int(np.count_nonzero(data == label)) for label in LABELS}
                continue
            if not np.isfinite(data).all():
                return f"{role}: has NaN or infinite values", counts
            if data.min() == data.max():
                return f"{role}: constant image", counts
            zero_fraction = float(np.mean(data == 0))
            if zero_fraction < MIN_ZERO_FRACTION:
                return f"{role}: only {zero_fraction:.0%} of voxels are exactly 0", counts
    except Exception as error:  # noqa: BLE001 - a broken file excludes this visit only
        return f"unreadable: {type(error).__name__}: {error}", counts
    return "", counts


def mask_without_cavity(mask: np.ndarray) -> np.ndarray:
    """Copy of the mask as uint8 with the resection cavity (label 4) set to 0.

    A cavity is a hole, not tumour, so it belongs to none of ET, TC or WT.

    Args:
        mask: `(D, H, W)` labels in 0..4.

    Returns:
        `(D, H, W)` uint8 labels in 0..3.
    """
    out = np.asarray(mask).astype(np.uint8)  # astype copies, the input is untouched
    out[out == CAVITY_LABEL] = 0
    return out


def remap_to_nnunet(mask: np.ndarray) -> np.ndarray:
    """Relabel to nnU-Net's order (see `NNUNET_REMAP`).

    Args:
        mask: `(D, H, W)` labels in 0..4.

    Returns:
        `(D, H, W)` uint8.
    """
    out = np.zeros(mask.shape, dtype=np.uint8)
    for source, target in NNUNET_REMAP.items():
        out[mask == source] = target
    return out


def write_our_format(case_id: str, files: dict[str, Path], preprocessed_dir: Path) -> int:
    """Write `image.npy`, `label.npy`, `meta.json` and `cavity.npy` for one visit.

    `cavity.npy` is written last, so its presence means the visit is finished.

    Args:
        case_id: e.g. `MU-0010-1`.
        files: Role to file path.
        preprocessed_dir: The `preprocessed/` folder.

    Returns:
        Number of cavity voxels that fell outside the crop (normally 0).
    """
    case_dir = preprocessed_dir / case_id
    cavity_path = case_dir / "cavity.npy"
    mask_image = nib.load(str(files[MASK]))
    mask = np.asanyarray(mask_image.dataobj)
    cavity_full = (mask == CAVITY_LABEL).astype(np.uint8)

    outputs = ("image.npy", "label.npy", "meta.json", "cavity.npy")
    if not all((case_dir / name).is_file() for name in outputs):
        cavity_path.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            seg_path = Path(tmp) / f"{case_id}_tumour.nii.gz"
            tumour = nib.Nifti1Image(mask_without_cavity(mask), mask_image.affine)
            nib.save(tumour, str(seg_path))
            t1, t1ce, t2, flair = (files[sequence] for sequence in SEQUENCES)
            case = BratsCase(case_id=case_id, t1=t1, t1ce=t1ce, t2=t2, flair=flair, seg=seg_path)
            preprocess_case(case, preprocessed_dir, overwrite=True, label_convention="brats2023")

        meta = read_json(case_dir / "meta.json")
        # The same reorientation and the same crop box as image and label.
        cavity, _ = reorient_to_axcodes(
            cavity_full, mask_image.affine, tuple(meta["target_axcodes"])
        )
        cavity = cavity[tuple(slice(start, end) for start, end in meta["bbox"])]
        label_shape = np.load(case_dir / "label.npy", mmap_mode="r").shape
        if cavity.shape != label_shape:
            raise RuntimeError(f"{case_id}: cavity {cavity.shape} != label {label_shape}")
        partial = case_dir / "cavity.partial.npy"
        np.save(partial, np.ascontiguousarray(cavity, dtype=np.uint8))
        os.replace(partial, cavity_path)

    lost = int(cavity_full.sum(dtype=np.int64)) - int(np.load(cavity_path).sum(dtype=np.int64))
    if lost:
        logger.warning("%s: %d cavity voxels lie outside the brain crop", case_id, lost)
    return lost


def write_nnunet_case(case_id: str, files: dict[str, Path], dataset_dir: Path) -> None:
    """Link one training visit's images and write its relabelled mask.

    Args:
        case_id: e.g. `MU-0003-1`.
        files: Role to file path.
        dataset_dir: The nnU-Net raw dataset folder.
    """
    images_dir = ensure_dir(dataset_dir / "imagesTr")
    labels_dir = ensure_dir(dataset_dir / "labelsTr")
    for channel, sequence in enumerate(SEQUENCES):
        link = images_dir / f"{case_id}_{channel:04d}.nii.gz"
        link.unlink(missing_ok=True)
        link.symlink_to(files[sequence].resolve())  # no copy, no re-encoding

    label_path = labels_dir / f"{case_id}.nii.gz"
    if label_path.is_file():
        return
    mask_image = nib.load(str(files[MASK]))
    data = remap_to_nnunet(np.asanyarray(mask_image.dataobj))
    label = nib.Nifti1Image(data, mask_image.affine, mask_image.header)
    label.set_data_dtype(np.uint8)
    # Written outside labelsTr first: a leftover half file there would look like a case.
    partial = dataset_dir / f"{case_id}.partial.nii.gz"
    nib.save(label, str(partial))
    os.replace(partial, label_path)


def build_dataset_json(num_training: int) -> dict[str, Any]:
    """nnU-Net's `dataset.json` for four overlapping output regions.

    The model predicts each region separately. nnU-Net then paints them in the
    order listed, writing `regions_class_order[i]` for region i, so later ones
    win: whole tumour 1, then core 2, then enhancing 3, then cavity 4.

    Args:
        num_training: Number of training cases in the folder.

    Returns:
        The JSON object. The order of `labels` matters and must be kept.
    """
    return {
        "channel_names": {"0": "T1", "1": "T1ce", "2": "T2", "3": "Flair"},
        "labels": {
            "background": 0,
            "whole tumor": [1, 2, 3],
            "tumor core": [2, 3],
            "enhancing tumor": [3],
            "resection cavity": [4],
        },
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        "regions_class_order": [1, 2, 3, 4],
        "name": DATASET_NAME,
    }


# --- spreadsheets -----------------------------------------------------------


def _parse_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    """Parse one XML part of an xlsx file, refusing document type declarations.

    A DTD is how XML attacks define external or exploding entities, and a
    genuine spreadsheet never contains one.
    """
    data = archive.read(name)
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError(f"spreadsheet part {name} declares a DTD; refusing to parse it")
    return ElementTree.fromstring(data)


def read_xlsx(path: str | Path) -> dict[str, list[dict[str, str]]]:
    """Read an xlsx file (a zip of XML files) without any spreadsheet library.

    Args:
        path: The `.xlsx` file.

    Returns:
        Sheet name to rows, in workbook order. A row maps column letters to cell
        text; empty cells are absent.
    """
    sheets: dict[str, list[dict[str, str]]] = {}
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            # Excel stores each distinct text once; cells point to it by index.
            for item in _parse_xml(archive, "xl/sharedStrings.xml").iter(f"{_SHEET_NS}si"):
                shared.append("".join(t.text or "" for t in item.iter(f"{_SHEET_NS}t")))
        relations = {
            rel.get("Id"): rel.get("Target")
            for rel in _parse_xml(archive, "xl/_rels/workbook.xml.rels")
        }
        for sheet in _parse_xml(archive, "xl/workbook.xml").iter(f"{_SHEET_NS}sheet"):
            target = relations[sheet.get(f"{_REL_NS}id")]
            part = (
                target.lstrip("/")
                if target.startswith("/")
                else posixpath.normpath(posixpath.join("xl", target))
            )
            rows: list[dict[str, str]] = []
            for row in _parse_xml(archive, part).iter(f"{_SHEET_NS}row"):
                cells: dict[str, str] = {}
                for cell in row.findall(f"{_SHEET_NS}c"):
                    column = re.match(r"[A-Z]+", cell.get("r", ""))
                    if column is None:
                        raise ValueError(f"{part}: a cell has no reference")
                    kind = cell.get("t")
                    value = cell.find(f"{_SHEET_NS}v")
                    if kind == "inlineStr":
                        text = "".join(t.text or "" for t in cell.iter(f"{_SHEET_NS}t"))
                    elif value is None or value.text is None:
                        continue
                    elif kind == "s":
                        text = shared[int(value.text)]
                    else:
                        text = value.text
                    cells[column.group()] = text
                rows.append(cells)
            sheets[sheet.get("name", "")] = rows
    return sheets


def read_volume_table(path: str | Path) -> dict[int, dict[str, set[int]]]:
    """Read the authors' volume table: one sheet per label, in label order.

    Rows mostly carry no visit number, so all counts of a patient are pooled.

    Args:
        path: The volume spreadsheet.

    Returns:
        `{label: {patient: {voxel counts}}}`, patient as four digits.
    """
    sheets = read_xlsx(path)
    if len(sheets) != len(LABELS):
        raise ValueError(f"expected {len(LABELS)} sheets in the volume table, got {len(sheets)}")
    table: dict[int, dict[str, set[int]]] = {}
    for label, rows in zip(LABELS, sheets.values()):
        table[label] = {}
        for row in rows[1:]:  # row 0 is the header
            # Some ids carry a suffix such as "-Post-treatment_2".
            patient = re.match(r"PatientID_(\d{4})", row.get("A", "").strip())
            if patient is None or "D" not in row:
                continue
            table[label].setdefault(patient.group(1), set()).add(int(float(row["D"])))
    return table


def match_volumes(
    counts_by_visit: dict[str, dict[int, int]], table: dict[int, dict[str, set[int]]]
) -> list[dict[str, Any]]:
    """Look up every non-zero mask count among that patient's table rows.

    Args:
        counts_by_visit: `{case id: {label: voxels}}` measured from the masks.
        table: Output of `read_volume_table`.

    Returns:
        One row per (visit, label present): id, patient, label, voxels, matched.
    """
    rows = []
    for case_id, counts in sorted(counts_by_visit.items()):
        patient = case_id.split("-")[1]
        for label, voxels in sorted(counts.items()):
            if voxels == 0:
                continue
            rows.append(
                {
                    "id": case_id,
                    "patient": f"PatientID_{patient}",
                    "label": label,
                    "voxels": voxels,
                    "matched": voxels in table.get(label, {}).get(patient, set()),
                }
            )
    return rows


def read_clinical(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read visit dates, age, grade and diagnosis per patient.

    Args:
        path: The clinical spreadsheet.

    Returns:
        `{patient: {"days": {visit number: days or None}, "age", "grade",
        "diagnosis"}}`. `NA` and empty cells become None or "".

    Raises:
        KeyError: If the sheet or a needed column header is absent.
    """
    rows = read_xlsx(path)[_CLINICAL_SHEET]
    header = {column: text.strip() for column, text in rows[0].items()}
    by_name = {text.lower(): column for column, text in header.items()}
    patient_column = by_name["patient_id"]
    extra = {
        "age": by_name["age at diagnosis"],
        "grade": by_name["grade of primary brain tumor"],
        "diagnosis": by_name["primary diagnosis"],
    }
    day_columns: dict[int, str] = {}
    for column, text in header.items():
        timepoint = re.search(r"\(Timepoint_(\d)\)", text)
        if timepoint:
            day_columns[int(timepoint.group(1))] = column
    if not day_columns:
        raise KeyError("no '(Timepoint_k)' columns in the clinical sheet")

    patients: dict[str, dict[str, Any]] = {}
    for row in rows[1:]:
        match = re.match(r"PatientID_(\d{4})", row.get(patient_column, "").strip())
        if match is None:  # the sheet ends in blank rows
            continue
        days: dict[int, int | None] = {}
        for number, column in day_columns.items():
            value = row.get(column, "").strip()
            days[number] = None if value.upper() in ("", "NA") else int(float(value))
        record: dict[str, Any] = {"days": days}
        for name, column in extra.items():
            value = row.get(column, "").strip()
            record[name] = "" if value.upper() == "NA" else value
        patients[match.group(1)] = record
    return patients


# --- the run ----------------------------------------------------------------


def _git_sha() -> str | None:
    """Commit of this checkout, or None (provenance is best effort)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - never a reason to fail the run
        return None


def process_visit(
    visit: Visit,
    split: str,
    download_root: Path,
    preprocessed_dir: Path,
    dataset_dir: Path,
) -> dict[str, Any]:
    """Check one visit and, if it passes, write its outputs.

    Args:
        visit: The visit.
        split: "train" (nnU-Net format), "val" or "test" (our array format).
        download_root: Where the downloaded files are.
        preprocessed_dir: Our `preprocessed/` folder.
        dataset_dir: nnU-Net raw dataset folder.

    Returns:
        `{"id", "split", "reason" (empty if it passed), "counts", "cavity_lost"}`.
    """
    files = {role: download_root / entry.path for role, entry in visit.files.items()}
    reason, counts = check_visit(files, EXPECTED_SHAPE, EXPECTED_AFFINE)
    lost = 0
    if reason:
        logger.warning("%s excluded: %s", visit.id, reason)
    elif split == "train":
        write_nnunet_case(visit.id, files, dataset_dir)
    else:
        lost = write_our_format(visit.id, files, preprocessed_dir)
    return {"id": visit.id, "split": split, "reason": reason, "counts": counts, "cavity_lost": lost}


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    """Write rows to a CSV file with a fixed column order."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _visit_row(
    visit: Visit, split: str, result: dict[str, Any] | None, clinical: dict[str, Any], reason: str
) -> dict[str, Any]:
    """One line of `visits.csv`."""
    record = clinical.get(visit.patient, {})
    days = record.get("days", {}).get(visit.number)
    counts = (result or {}).get("counts") or {}
    return {
        "id": visit.id,
        "patient": f"PatientID_{visit.patient}",
        "visit": visit.number,
        "split": split,
        "days_from_diagnosis": "" if days is None else days,
        "age": record.get("age", ""),
        "grade": record.get("grade", ""),
        "diagnosis": record.get("diagnosis", ""),
        **{f"voxels_label{label}": counts.get(label, "") for label in LABELS},
        "excluded": int(bool(reason)),
        "reason": reason,
    }


def run(args: argparse.Namespace, opener: Callable[..., Any] = urllib.request.urlopen) -> dict:
    """Run the whole preparation.

    Args:
        args: Parsed command line (see `parse_args`).
        opener: Used for downloads; replaced in tests.

    Returns:
        The summary also written to `prepare_summary.json`.

    Raises:
        ValueError: If the committed split differs from the split rule.
        RuntimeError: If a download fails or more than 5 visits fail the checks.
    """
    started = time.monotonic()
    download_root = Path(args.download_root)
    prep_out = Path(args.prep_out)
    preprocessed_dir = ensure_dir(prep_out / "preprocessed")
    dataset_dir = ensure_dir(Path(args.nnunet_raw_out) / DATASET_NAME)
    report_dir = ensure_dir(args.report_dir)
    summary_path = report_dir / "prepare_summary.json"
    summary_path.unlink(missing_ok=True)  # never leave an older run's verdict behind

    entries = parse_manifest(args.manifest)
    visits = collect_visits(entries)
    by_id = {visit.id: visit for visit in visits}
    incomplete = [visit for visit in visits if visit.missing]
    split = patient_split([visit.id for visit in visits if not visit.missing])
    check_splits(split, read_yaml(args.splits))

    limit = args.limit_visits
    selected = {name: split[name][:limit] for name in SPLIT_NAMES}
    spreadsheets = [entry for entry in entries if entry.path.endswith(".xlsx")]
    needed = spreadsheets + [
        entry
        for name in SPLIT_NAMES
        for case_id in selected[name]
        for entry in by_id[case_id].files.values()
    ]
    base_url = f"https://huggingface.co/datasets/{args.repo_id}/resolve/{urllib.parse.quote(args.revision)}"
    fetched = download_all(
        needed, download_root, base_url, args.workers, args.skip_download, opener=opener
    )

    # Read the spreadsheets before the long part, so a format surprise shows early.
    table = read_volume_table(download_root / _VOLUME_FILE)
    clinical = read_clinical(download_root / _CLINICAL_FILE)

    jobs = [(by_id[case_id], name) for name in SPLIT_NAMES for case_id in selected[name]]
    results: dict[str, dict[str, Any]] = {}
    # One visit per thread keeps memory bounded (a visit is a few hundred MB at most).
    executor = ThreadPoolExecutor(max_workers=args.prep_workers)
    try:
        futures = [
            executor.submit(
                process_visit, visit, name, download_root, preprocessed_dir, dataset_dir
            )
            for visit, name in jobs
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results[result["id"]] = result
            if done % 25 == 0 or done == len(futures):
                logger.info("Visits prepared: %d / %d", done, len(futures))
    finally:
        executor.shutdown(cancel_futures=True)

    excluded = {i: r["reason"] for i, r in sorted(results.items()) if r["reason"]}
    good = {
        name: [case_id for case_id in selected[name] if case_id not in excluded]
        for name in SPLIT_NAMES
    }
    write_json(build_dataset_json(len(good["train"])), dataset_dir / "dataset.json")
    shutil.copyfile(args.splits, prep_out / "splits.yaml")
    if any(case_id in excluded for case_id in selected["val"] + selected["test"]):
        logger.warning("splits.yaml still lists excluded visits; they have no preprocessed folder")

    visit_rows = [
        _visit_row(visit, name, results[visit.id], clinical, results[visit.id]["reason"])
        for visit, name in jobs
    ] + [
        _visit_row(
            visit, "", None, clinical, f"incomplete in manifest: no {', '.join(visit.missing)}"
        )
        for visit in incomplete
    ]
    visit_rows.sort(key=lambda row: row["id"])
    _write_csv(report_dir / "visits.csv", list(visit_rows[0]), visit_rows)

    matches = match_volumes(
        {i: r["counts"] for i, r in results.items() if r["counts"] is not None}, table
    )
    _write_csv(
        report_dir / "volume_table_check.csv",
        ("id", "patient", "label", "voxels", "matched"),
        matches,
    )
    per_label = {
        label: {
            "matched": sum(m["matched"] for m in matches if m["label"] == label),
            "unmatched": sum(not m["matched"] for m in matches if m["label"] == label),
        }
        for label in LABELS
    }
    unmatched = [m for m in matches if not m["matched"]]
    logger.info("Volume table check per label: %s", per_label)
    if unmatched:
        logger.warning(
            "%d of %d mask counts are not in the authors' volume table",
            len(unmatched),
            len(matches),
        )

    failed = len(excluded) > MAX_FAILED_VISITS
    summary = {
        "status": "FAIL" if failed else "OK",
        "repo_id": args.repo_id,
        "revision": args.revision,
        "git_sha": _git_sha(),
        "limit_visits": limit,
        "counts": {name: len(good[name]) for name in SPLIT_NAMES},
        "n_excluded": len(excluded),
        "excluded": excluded,
        "incomplete_in_manifest": [visit.id for visit in incomplete],
        "prepared_cases": sorted(good["val"] + good["test"]),
        "cavity_voxels_lost": {
            i: r["cavity_lost"] for i, r in sorted(results.items()) if r["cavity_lost"]
        },
        "volume_table": per_label,
        "volume_table_unmatched": unmatched,
        "n_files": len(needed),
        "bytes": sum(entry.size for entry in needed),
        "bytes_downloaded": fetched,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    write_json(summary, summary_path)
    if failed:
        raise RuntimeError(
            f"{len(excluded)} visits failed the checks (limit {MAX_FAILED_VISITS}); "
            f"see visits.csv in the report folder"
        )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name; None means `sys.argv`.

    Returns:
        The parsed `argparse.Namespace`.
    """

    def positive(text: str) -> int:
        value = int(text)
        if value < 1:
            raise argparse.ArgumentTypeError("must be at least 1")
        return value

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--splits", default=str(DEFAULT_SPLITS))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--download-root", required=True)
    parser.add_argument("--prep-out", required=True)
    parser.add_argument("--nnunet-raw-out", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--workers", type=positive, default=8, help="download threads")
    parser.add_argument("--prep-workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument(
        "--limit-visits", type=positive, default=None, help="smoke run: first N visits per split"
    )
    parser.add_argument("--skip-download", action="store_true", help="files are already there")
    parser.add_argument("--summary-json", default=None, help="extra copy of the summary")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Arguments without the program name; None means `sys.argv`.

    Returns:
        0 on success, 1 on failure.
    """
    args = parse_args(argv)
    setup_logging()
    try:
        summary = run(args)
    except Exception as error:  # noqa: BLE001 - the last line must always say what happened
        logger.exception("Preparation failed")
        if args.summary_json:
            write_json({"status": "FAIL", "reason": str(error)}, args.summary_json)
        print(f"NVX_MU_PREP: FAIL {error}")
        return 1
    if args.summary_json:
        write_json(summary, args.summary_json)
    counts = summary["counts"]
    print(
        f"NVX_MU_PREP: OK train={counts['train']} val={counts['val']} "
        f"test={counts['test']} excluded={summary['n_excluded']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
