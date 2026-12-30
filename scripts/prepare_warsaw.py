"""Prepare the sealed Warsaw cohort for its one scoring pass.

Protocol: docs/research_docs/preregistrations/preregistration_warsaw.md. The cohort stays closed
until that file is deposited, so this script asks for the deposit's DOI and stops without one.

It checks the four archives against the committed hashes, unpacks one examination at a time, applies
the checks and the conversion of the after-treatment cohort (`prepare_mu_glioma_post.py`: same grid,
same labels, 4 = the hole left by surgery), compares the label counts with the committed table, and
writes `image.npy`, `label.npy`, `meta.json` and `cavity.npy`. An examination that fails a check is
left out and reported with its reason; nothing else is decided here. CPU only; can be restarted,
finished examinations are not redone.

Example:

    python scripts/prepare_warsaw.py --registration-id 10.5281/zenodo.123 \\
        --archives /kaggle/input/neurovision-warsaw-fetch/warsaw \\
        --prep-out /kaggle/working/warsaw --report-dir /kaggle/working/warsaw_report
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import logging
import re
import shutil
import sys
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HASHES = REPO_ROOT / "docs" / "data_manifests" / "warsaw_sha256.txt"
DEFAULT_EXAMS = REPO_ROOT / "results" / "warsaw" / "exams.csv"
_DOI = re.compile(r"10\.5281/zenodo\.\d+")
# Part of the cohort -> its image archive, the folder inside it, its mask archive.
_ARCHIVES = {
    "before": ("2_1_preop_scans_coreg.zip", "gliomai_preop_scans_renamed", "3_1_preop_masks.zip"),
    "after": ("2_2_postop_scans_coreg.zip", "gliomai_postop_scans_renamed", "3_2_postop_masks.zip"),
}


def _load_mu() -> Any:
    """The sibling script whose checks and conversion are reused unchanged."""
    path = Path(__file__).with_name("prepare_mu_glioma_post.py")
    spec = importlib.util.spec_from_file_location("prepare_mu_glioma_post", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


_MU = _load_mu()


def read_hashes(path: Path) -> dict[str, str]:
    """File name -> SHA-256 from the committed manifest (`sha256  bytes  name  md5`)."""
    lines = [ln.split() for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    return {fields[2]: fields[0] for fields in lines}


def check_archive(path: Path, expected: str) -> None:
    """Raises `ValueError` unless the file has the committed SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name}: SHA-256 differs from the committed one")


def _unpack(archive: zipfile.ZipFile, member: str, folder: Path) -> Path:
    """Writes one archive member into `folder` under its base name."""
    target = folder / Path(member).name
    with archive.open(member) as source, target.open("wb") as out:
        shutil.copyfileobj(source, out)
    return target


def prepare_exam(
    row: dict[str, str], images: zipfile.ZipFile, masks: zipfile.ZipFile, prep_out: Path
) -> str:
    """Checks one examination and writes it in our format.

    Args:
        row: Its line of `exams.csv`.
        images: The image archive of its part.
        masks: The mask archive of its part.
        prep_out: Folder that gets `<id>/`.

    Returns:
        Why it was left out, or an empty string.
    """
    if (prep_out / row["id"] / "cavity.npy").is_file():  # written last, so it is finished
        return ""
    name = f"{row['patient']}_{row['exam']}"
    root = f"{_ARCHIVES[row['part']][1]}/{row['patient']}/{name}"
    with tempfile.TemporaryDirectory() as tmp:
        files = {
            sequence: _unpack(images, f"{root}_{sequence}.nii.gz", Path(tmp))
            for sequence in _MU.SEQUENCES
        }
        files[_MU.MASK] = _unpack(masks, row["file"], Path(tmp))
        reason, counts = _MU.check_visit(files, _MU.EXPECTED_SHAPE, _MU.EXPECTED_AFFINE)
        expected = {label: int(row[f"voxels_label{label}"]) for label in _MU.LABELS}
        if not reason and counts != expected:
            reason = f"label counts {counts} differ from the committed table {expected}"
        if not reason:
            _MU.write_our_format(row["id"], files, prep_out)
    return reason


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Prepares every examination of the committed table and writes the report."""
    if not _DOI.fullmatch(args.registration_id or ""):
        raise SystemExit(
            "The cohort is sealed: pass --registration-id with the DOI of the deposited protocol."
        )
    with open(args.exams, newline="") as handle:
        rows = list(csv.DictReader(handle))
    hashes = read_hashes(args.hashes)
    for part_files in _ARCHIVES.values():
        for name in (part_files[0], part_files[2]):
            check_archive(args.archives / name, hashes[name])
    if args.limit:
        rows = [r for p in _ARCHIVES for r in [r for r in rows if r["part"] == p][: args.limit]]

    ensure_dir(args.prep_out)
    report = []
    for part, (image_zip, _, mask_zip) in _ARCHIVES.items():
        with (
            zipfile.ZipFile(args.archives / image_zip) as images,
            zipfile.ZipFile(args.archives / mask_zip) as masks,
        ):
            for row in (r for r in rows if r["part"] == part):
                reason = prepare_exam(row, images, masks, args.prep_out)
                if reason:
                    logger.warning("%s left out: %s", row["id"], reason)
                report.append({"id": row["id"], "part": part, "reason": reason})

    ensure_dir(args.report_dir)
    with open(args.report_dir / "prepared.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ["id", "part", "reason"])
        writer.writeheader()
        writer.writerows(report)
    summary = {
        "registration_id": args.registration_id,
        "code": _MU._git_sha(),
        "n": len(report),
        "prepared": {p: sum(r["part"] == p and not r["reason"] for r in report) for p in _ARCHIVES},
        "left_out": [r for r in report if r["reason"]],
    }
    write_json(summary, args.report_dir / "summary.json")
    logger.info("prepared %s, left out %d", summary["prepared"], len(summary["left_out"]))
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command line of the script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registration-id", help="DOI of the deposited protocol")
    parser.add_argument("--archives", type=Path, required=True, help="folder with the four zips")
    parser.add_argument("--prep-out", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--exams", type=Path, default=DEFAULT_EXAMS)
    parser.add_argument("--hashes", type=Path, default=DEFAULT_HASHES)
    parser.add_argument("--limit", type=int, default=None, help="first N examinations of each part")
    return parser.parse_args(argv)


if __name__ == "__main__":
    setup_logging(level="INFO")
    run(parse_args())
