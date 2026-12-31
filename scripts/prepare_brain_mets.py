"""Checks and prepares the brain-metastasis cohort (Pretreat-MetsToBrain-Masks, Yale, CC BY 4.0).

Protocol: docs/research_docs/protocols/other_disease_protocol.md ("Data" and amendment 1).

The archive's own download does not answer, so public copies are used. They count as the original
only if two copies by different people hold the same bytes, and if every patient's mask holds
exactly the volumes in the archive's own table (docs/data_manifests/pretreat_mets_patients.csv,
taken from Pretreat-MetsToBrain-Masks_clin_20240410.xlsx, SHA-256 9e6da8fa8a00...). A failure of
either check stops the run. A patient whose images fail a geometry check is left out and named.

Written for each patient: `image.npy`, `label.npy`, `meta.json` (the format of every cohort here)
and a small `labels/<id>.npz` for the lesion count. CPU only; can be restarted.

Example:

    python scripts/prepare_brain_mets.py --copies <copy 1> <copy 2> \\
        --reference-prep <prepared BraTS 2021> --prep-out <out>/preprocessed --report-dir <report>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from neurovision.data.brats import BratsCase
from neurovision.data.preprocessing import preprocess_case, reorient_to_axcodes
from neurovision.inference.postprocess import uncrop_to_original
from neurovision.utils.io import ensure_dir, read_json, write_json, write_yaml
from neurovision.utils.logging import setup_logging
from neurovision.utils.provenance import git_revision

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE = REPO_ROOT / "docs" / "data_manifests" / "pretreat_mets_patients.csv"
# Our sequence names -> the end of the file name. The mask comes last.
FILES = {"t1": "t1n", "t1ce": "t1c", "t2": "t2w", "flair": "t2f", "seg": "seg"}
# Label in the mask -> column of the archive's table.
VOLUMES = {1: "necrosis_ml", 2: "oedema_ml", 3: "enhancing_ml"}
GRID = (240, 240, 155)
AXES = ("L", "P", "S")  # how BraTS 2021 is stored
MIN_ZERO_SHARE = 0.6  # with the skull removed most of the box is empty
N_REFERENCE = 20  # prepared BraTS cases that make the average brain


def read_table(path: Path) -> dict[str, dict[str, str]]:
    """Patient id -> the patient's row of the archive's table."""
    with path.open(newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def patient_files(folder: Path, patient: str) -> dict[str, Path]:
    """Sequence name -> file of one patient.

    Raises:
        FileNotFoundError: A file is missing.
    """
    files = {}
    for name, ending in FILES.items():
        hits = [folder / patient / f"{patient}-{ending}{s}" for s in (".nii", ".nii.gz")]
        hits = [path for path in hits if path.is_file()]
        if not hits:
            raise FileNotFoundError(f"{folder}: {patient} has no {ending} file")
        files[name] = hits[0]
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def same_in_all_copies(copies: Sequence[dict[str, Path]]) -> dict[str, str]:
    """Hashes one patient's files in every copy.

    Returns:
        Sequence name -> SHA-256.

    Raises:
        ValueError: Two copies differ, so none of them can be trusted.
    """
    hashes = [{name: _sha256(path) for name, path in files.items()} for files in copies]
    for other in hashes[1:]:
        if other != hashes[0]:
            names = [name for name in FILES if other[name] != hashes[0][name]]
            raise ValueError(f"the copies differ in {copies[0][names[0]].name}")
    return hashes[0]


def check_volumes(label: np.ndarray, row: dict[str, str]) -> None:
    """Compares the mask with the archive's own table, to the last digit (1 voxel = 0.001 mL).

    Raises:
        ValueError: The mask holds other labels or other volumes than the archive says.
    """
    found = {int(v): int(n) for v, n in zip(*np.unique(label, return_counts=True), strict=True)}
    if not np.isin(np.unique(label), (0, 1, 2, 3)).all():
        raise ValueError(f"{row['id']}: the mask holds labels {sorted(found)}")
    for value, column in VOLUMES.items():
        expected = round(1000 * float(row[column]))
        if found.get(value, 0) != expected:
            raise ValueError(
                f"{row['id']}: {column} is {found.get(value, 0)} voxels in the mask, "
                f"{expected} in the archive's table"
            )


def geometry_problem(images: dict[str, Any]) -> str:
    """Why one patient cannot be used, or an empty string.

    Args:
        images: Sequence name (and `seg`) -> loaded NIfTI image.
    """
    first = next(iter(images.values()))
    axes = np.abs(first.affine[:3, :3])
    if any(image.shape != GRID for image in images.values()):
        return f"grid is not {GRID}"
    if any(not np.array_equal(image.affine, first.affine) for image in images.values()):
        return "the files lie on different grids"
    if not np.array_equal(np.sort(axes, axis=0), [[0, 0, 0], [0, 0, 0], [1, 1, 1]]):
        return "voxels are not 1 mm along the axes"
    for name, image in images.items():
        if name == "seg":
            continue
        values = np.asanyarray(image.dataobj)
        if not np.isfinite(values).all():
            return f"{name} holds values that are not numbers"
        share = float((values == 0).mean())
        if not MIN_ZERO_SHARE <= share < 1:
            return f"{name}: {share:.2f} of the box is empty"
    return ""


def average_brain(prep_dir: Path, n: int = N_REFERENCE) -> np.ndarray:
    """Voxels that lie in the brain of at least half of the first `n` prepared BraTS cases."""
    cases = sorted(p.parent for p in prep_dir.glob("BraTS2021_*/image.npy"))[:n]
    if len(cases) < n:
        raise ValueError(f"{prep_dir} holds {len(cases)} prepared BraTS cases, {n} are needed")
    total = np.zeros(GRID, dtype=np.int32)
    for case in cases:
        meta = read_json(case / "meta.json")
        brain = (np.load(case / "image.npy", mmap_mode="r") != 0).any(axis=0)
        total += uncrop_to_original(brain, meta["bbox"], meta["original_shape"])
    return total * 2 >= n


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * float((a & b).sum()) / float(a.sum() + b.sum())


def prepare_patient(
    patient: str, files: dict[str, Path], row: dict[str, str], brain: np.ndarray, prep_out: Path
) -> dict[str, Any]:
    """Checks one patient and writes the prepared arrays.

    Args:
        patient: Patient id.
        files: The five files.
        row: The patient's row of the archive's table.
        brain: `average_brain`, stored left, back, up.
        prep_out: Folder that gets `<patient>/`.

    Returns:
        `id`, `reason` (empty if the patient is kept), and how well the brain fits the average
        brain as it is and turned front to back.
    """
    images = {name: nib.load(path) for name, path in files.items()}
    check_volumes(np.asanyarray(images["seg"].dataobj), row)
    result = {"id": patient, "reason": geometry_problem(images), "fit": None, "fit_mirrored": None}
    if result["reason"]:
        return result
    t1ce = images["t1ce"]
    turned, _ = reorient_to_axcodes(np.asanyarray(t1ce.dataobj), t1ce.affine, AXES)
    head = turned != 0
    result["fit"] = round(_dice(head, brain), 4)
    result["fit_mirrored"] = round(_dice(head[:, ::-1], brain), 4)
    if result["fit"] <= result["fit_mirrored"]:
        result["reason"] = "front and back are the wrong way round"
        return result
    case = BratsCase(case_id=patient, **files)
    preprocess_case(case, prep_out, label_convention="brats2023", target_axcodes=AXES)
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Prepares every patient of the table and writes the report."""
    table = read_table(args.table)
    patients = sorted(table)[: args.limit]
    brain = average_brain(args.reference_prep)
    ensure_dir(args.prep_out)
    ensure_dir(args.report_dir / "labels")
    rows, hashes, seen = [], [], {}
    for index, patient in enumerate(patients, start=1):
        copies = [patient_files(folder, patient) for folder in args.copies]
        sha = same_in_all_copies(copies)
        for name, path in copies[0].items():
            hashes.append(f"{sha[name]}  {path.stat().st_size}  {patient}/{path.name}")
        result = prepare_patient(patient, copies[0], table[patient], brain, args.prep_out)
        twin = seen.setdefault(sha["t1ce"], patient)
        if twin != patient:
            result["reason"] = f"the same T1CE file as {twin}"
        if not result["reason"]:
            meta = read_json(args.prep_out / patient / "meta.json")
            np.savez_compressed(
                args.report_dir / "labels" / f"{patient}.npz",
                label=np.load(args.prep_out / patient / "label.npy"),
                bbox=np.asarray(meta["bbox"]),
            )
        rows.append(result)
        if result["reason"] or index % 20 == 0:
            logger.info("%d/%d %s %s", index, len(patients), patient, result["reason"])

    kept = [row["id"] for row in rows if not row["reason"]]
    with (args.report_dir / "prepared.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["id", "reason", "fit", "fit_mirrored"])
        writer.writeheader()
        writer.writerows(rows)
    (args.report_dir / "sha256.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    write_yaml({"train": [], "val": [], "test": kept}, args.report_dir / "splits.yaml")
    summary = {
        "code": git_revision(REPO_ROOT)[0],
        "patients": len(rows),
        "copies_compared": len(args.copies),
        "files_compared": len(hashes),
        "volumes_compared": len(rows) * len(VOLUMES),
        "prepared": len(kept),
        "left_out": [row for row in rows if row["reason"]],
        "lowest_fit": min((row["fit"] for row in rows if row["fit"]), default=None),
        "highest_fit_mirrored": max(
            (row["fit_mirrored"] for row in rows if row["fit"]), default=None
        ),
    }
    write_json(summary, args.report_dir / "summary.json")
    logger.info("prepared %d of %d", len(kept), len(rows))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command line of the script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copies", type=Path, nargs="+", required=True, help="two or more")
    parser.add_argument("--reference-prep", type=Path, required=True, help="prepared BraTS 2021")
    parser.add_argument("--prep-out", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--limit", type=int, default=None, help="first N patients only")
    args = parser.parse_args(argv)
    if len(args.copies) < 2:
        parser.error("--copies needs at least two folders: one copy alone proves nothing")
    return args


if __name__ == "__main__":
    setup_logging(level="INFO")
    sys.exit(0 if run(parse_args()) else 1)
