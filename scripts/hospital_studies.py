"""Whole hospital studies with the skull on, through the tool's own front end.

Why: every "real DICOM" number of this project came from files whose skull the challenge had already
removed. This script takes complete examinations of patients whose reference we have, as a hospital
would send them: diffusion and perfusion included, nothing named by hand.

Protocol: docs/research_docs/protocols/hospital_studies_protocol.md (binding).

For every patient, in one go:

  1. fetch     the examination from the public mirror (docs/data_manifests/upenn_dicom_series.csv);
  2. ingest    the tool's own choice of the four sequences, and its first input check;
  3. register  the tool's own registration, deployed settings, WITHOUT removing the skull;
  4. carry     the challenge's label, brain and four images into the tool's frame. The four images
               are the answer key for step 2: the series chosen as T2 must look most like the
               challenge's T2, and so on;
  5. masks     every brain mask candidate (same code and format as scripts/skull_strip_study.py).

Nothing is judged here; scripts/hospital_studies_score.py reads the saved files. Finished patients
are skipped, so a stopped run can be started again.

    .venv-clinical/bin/python scripts/hospital_studies.py --split val --shard 0/5
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import shutil
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from neurovision.data.brain_mask import (  # noqa: E402
    CANDIDATES,
    SEQUENCES,
    signal_outside_ml,
)
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from skull_strip_study import candidate_masks, save_masks  # noqa: E402

logger = logging.getLogger(__name__)

MIRROR = "https://idc-open-data.s3.amazonaws.com"
# Order of the channels in the benchmark's image.npy (configs/data/brats.yaml).
CHANNELS: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")
_DONE = "DONE"


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------


def read_examinations(manifest: Path, split: str) -> dict[str, list[dict[str, str]]]:
    """Case id -> its series, for one split of the manifest, sorted by case id."""
    out: dict[str, list[dict[str, str]]] = {}
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split:
                out.setdefault(row["case_id"], []).append(row)
    return dict(sorted(out.items()))


def _get(url: str, tries: int = 5) -> bytes:
    """One GET with a few patient retries."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def list_files(folder: str, mirror: str = MIRROR) -> list[str]:
    """All object names of one series folder; the mirror lists at most 1,000 at a time."""
    keys: list[str] = []
    token = ""
    while True:
        url = f"{mirror}?list-type=2&prefix={urllib.parse.quote(folder)}/"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        page = _get(url).decode("utf-8")
        keys += re.findall(r"<Key>([^<]+)</Key>", page)
        following = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", page)
        if following is None:
            return keys
        token = following.group(1)


def fetch_examination(series: Sequence[Mapping[str, str]], out: Path, threads: int = 16) -> int:
    """Downloads every series into its own neutral folder (`series_1`, ...).

    The folder names say nothing about the content: the tool must find out by itself.

    Returns:
        Number of files written.

    Raises:
        RuntimeError: If a series does not have the number of images the manifest lists.
    """
    written = 0
    with ThreadPoolExecutor(threads) as pool:
        for n, row in enumerate(series, start=1):
            keys = list_files(row["folder"])
            if len(keys) != int(row["images"]):
                raise RuntimeError(f"{row['folder']}: {len(keys)} files, {row['images']} expected")
            target = ensure_dir(out / f"series_{n}")
            for index, content in enumerate(pool.map(lambda k: _get(f"{MIRROR}/{k}"), keys)):
                (target / f"{index:05d}.dcm").write_bytes(content)
                written += 1
    return written


# ---------------------------------------------------------------------------
# 4. The answer key
# ---------------------------------------------------------------------------


def likeness(
    tool: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray], brain: np.ndarray
) -> dict[str, dict[str, float]]:
    """Correlation of each tool volume with each benchmark image, inside the brain.

    Returns:
        `{tool sequence: {benchmark sequence: Pearson r}}`; NaN where an image is constant.
    """
    out: dict[str, dict[str, float]] = {}
    for name, volume in tool.items():
        a = np.asarray(volume, dtype=np.float64)[brain]
        out[name] = {}
        for other, image in reference.items():
            b = np.asarray(image, dtype=np.float64)[brain]
            flat = a.size == 0 or a.std() == 0 or b.std() == 0
            out[name][other] = float("nan") if flat else float(np.corrcoef(a, b)[0, 1])
    return out


def carry_benchmark(case_dir: Path, tool_t1ce: np.ndarray, seed: int) -> dict[str, Any]:
    """The benchmark's label, brain and four images in the tool's frame (rigid, T1CE to T1CE)."""
    from neurovision.analysis.carried_reference import brats_reference_on_grid, carry_label

    volumes, label = {}, None
    for index, name in enumerate(CHANNELS):
        volumes[name], label = brats_reference_on_grid(case_dir, modality_index=index)
    carried = carry_label(volumes["t1ce"], label, tool_t1ce, seed=seed, also=volumes)
    return {
        "label": carried.carried_label.astype(np.uint8),
        "brain": carried.carried_brain_mask,
        "images": carried.carried_images,
        "translation_mm": [float(v) for v in carried.translation_mm],
        "rotation_deg": float(carried.rotation_deg),
    }


# ---------------------------------------------------------------------------
# One patient
# ---------------------------------------------------------------------------


def _config(extra: Sequence[str] = ()) -> Any:
    """The deployed clinical config; only the skull removal is switched off."""
    import hydra

    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        return hydra.compose(
            config_name="config",
            overrides=["device=cpu", "clinical.preprocess.brain_extraction=false", *extra],
        )


def _atlas_brain() -> np.ndarray:
    from brainles_preprocessing.constants import Atlas

    from neurovision.data.clinical_preprocess import resolve_atlas_image

    image = nib.load(str(resolve_atlas_image(Atlas.BRATS_SRI24_SKULLSTRIPPED)))
    return np.squeeze(np.asarray(image.dataobj)) > 0


def run_patient(
    case_id: str,
    series: Sequence[Mapping[str, str]],
    gt_root: Path,
    out: Path,
    names: Sequence[str],
    seed: int = 42,
    source: Path | None = None,
) -> dict[str, Any]:
    """All five steps for one patient: `<out>/registered/<case>/` and `<out>/masks/<case>.npz`.

    A study in which the tool misses a sequence stops after step 2: that is a result, not an error.

    Args:
        case_id: BraTS id.
        series: The patient's rows of the manifest.
        gt_root: Folder of the preprocessed benchmark cases.
        out: Output folder.
        names: Brain mask candidates.
        seed: Seed of the carry.
        source: Folder of an examination that is already on disk, instead of downloading it.

    Returns:
        The content of `info.json`.
    """
    from neurovision.data.clinical_preprocess import preprocess_clinical_study
    from neurovision.data.dicom_ingest import ingest_study, read_series_headers
    from neurovision.inference.input_qc import load_volume_infos, run_input_qc

    case_dir = out / "registered" / case_id
    shutil.rmtree(case_dir, ignore_errors=True)
    ensure_dir(case_dir)
    clock = {}
    started = time.monotonic()

    def lap(name: str) -> None:
        clock[name] = round(time.monotonic() - started - sum(clock.values()), 1)

    cfg = _config()
    info: dict[str, Any] = {"case_id": case_id, "n_series": len(series)}
    with tempfile.TemporaryDirectory(prefix="hospital_") as tmp_text:
        tmp = Path(tmp_text)
        root = source if source is not None else tmp / "dicom"
        if source is None:
            fetch_examination(series, root)
        lap("fetch")
        headers = {h.series_uid: h for h in read_series_headers(root)}
        result = ingest_study(cfg, root, tmp / "ingest")
        info["picked"] = {
            a.role: {
                "description": headers[uid].series_description,
                "echo_time": headers[uid].echo_time,
                "repetition_time": headers[uid].repetition_time,
                "score": a.score,
            }
            for uid, a in result.assignments.items()
            if a.role in result.paths
        }
        info["missing"] = [r for r in SEQUENCES if r not in result.paths]
        info["ingest_warnings"] = list(result.warnings)
        volumes, _ = load_volume_infos(result.paths)
        report = run_input_qc(cfg, volumes, brain_mask=None, stage="pre_registration")
        info["input_check"] = report.to_dict()
        lap("ingest")
        if info["missing"]:
            info["seconds"] = clock
            write_json(info, case_dir / "info.json")
            (case_dir / _DONE).write_text("incomplete\n", encoding="utf-8")
            return info
        preprocess_clinical_study(cfg, result.paths, out_dir=tmp / "prep")
        stage = tmp / "prep" / "_brainles_tmp" / "atlas-correction"
        for sequence in SEQUENCES:
            suffix = "" if sequence == "t1ce" else f"__{sequence}"
            shutil.copyfile(
                stage / f"atlas_corrected__t1ce{suffix}.nii.gz", case_dir / f"{sequence}.nii.gz"
            )
        lap("register")

    affine = nib.load(str(case_dir / "t1ce.nii.gz")).affine
    volumes = {
        s: np.asarray(nib.load(str(case_dir / f"{s}.nii.gz")).dataobj, dtype=np.float32)
        for s in SEQUENCES
    }
    grid = read_json(gt_root / case_id / "meta.json")
    if volumes["t1ce"].shape != tuple(grid["original_shape"]) or not np.allclose(
        affine, np.asarray(grid["affine"]), atol=1e-3
    ):
        raise RuntimeError(f"{case_id}: registered grid differs from the benchmark grid")
    atlas_brain = _atlas_brain()
    info["signal_outside_ml"] = {
        s: round(signal_outside_ml(v, atlas_brain), 1) for s, v in volumes.items()
    }
    carried = carry_benchmark(gt_root / case_id, volumes["t1ce"], seed)
    info["likeness"] = likeness(volumes, carried["images"], carried["brain"])
    info["translation_mm"], info["rotation_deg"] = (
        carried["translation_mm"],
        carried["rotation_deg"],
    )
    for name in ("label", "brain"):
        array = np.asarray(carried[name], dtype=np.uint8)
        nib.save(nib.Nifti1Image(array, affine), str(case_dir / f"carried_{name}.nii.gz"))
    lap("carry")

    masks = candidate_masks({s: case_dir / f"{s}.nii.gz" for s in SEQUENCES}, names, "cpu")
    save_masks(ensure_dir(out / "masks") / f"{case_id}.npz", masks)
    lap("masks")
    info["seconds"] = clock
    write_json(info, case_dir / "info.json")
    (case_dir / _DONE).write_text("done\n", encoding="utf-8")
    return info


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point; one patient's failure does not stop the others."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--shard", default="0/1", help="index/total")
    parser.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "docs/data_manifests/upenn_dicom_series.csv"
    )
    parser.add_argument("--gt-root", type=Path, default=REPO_ROOT / "data/preprocessed/brats")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/hospital_studies")
    parser.add_argument(
        "--candidates",
        nargs="+",
        choices=sorted(CANDIDATES),
        default=[*(f"B{i}" for i in range(1, 8)), *(f"T{i}" for i in range(1, 7))],
    )
    parser.add_argument(
        "--max-hours", type=float, default=1e9, help="start no new patient after this time"
    )
    parser.add_argument("--source", type=Path, default=None, help="one examination on disk")
    args = parser.parse_args(argv)
    setup_logging()
    started = time.monotonic()
    index, total = (int(v) for v in args.shard.split("/"))
    patients = list(read_examinations(args.manifest, args.split).items())[index::total]
    failed, left = 0, 0
    for n, (case_id, series) in enumerate(patients, start=1):
        if (args.out / "registered" / case_id / _DONE).is_file():
            continue
        if time.monotonic() - started > args.max_hours * 3600:
            left += 1
            continue
        try:
            info = run_patient(
                case_id, series, args.gt_root, args.out, args.candidates, source=args.source
            )
            logger.info(
                "%d/%d %s: missing %s, seconds %s",
                n, len(patients), case_id, info["missing"], info["seconds"],
            )  # fmt: skip
        except Exception:  # noqa: BLE001 - recorded, the other patients go on
            failed += 1
            logger.exception("%s failed", case_id)
    print(f"NVX_HOSPITAL {args.split} {args.shard}: {len(patients)} patients, {failed} failed, "
          f"{left} not started")  # fmt: skip
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
