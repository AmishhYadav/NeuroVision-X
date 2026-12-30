"""Builds a folder of DICOM study zips the author can upload by hand at /clinical.

Why: the tool takes a zipped DICOM study, and the author had never tried one.
This script turns real RSNA-MICCAI studies that belong to OUR TEST SPLIT (never
trained on) into six zips, one that is not a scan at all, an answer key (volumes
plus a picture per case) and a README that says what to expect from each file.

Run it under `.venv-clinical` (pydicom and matplotlib live only there):

    .venv-clinical/bin/python scripts/make_test_uploads.py

Everything comes from `cfg.clinical.test_uploads` (configs/clinical/default.yaml).
The output folder is under data/, which is gitignored: RSNA-MICCAI data may not
be redistributed, so these files must never be committed or shared.

The work is split into small pure functions so each can be tested alone.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# scripts/make_test_uploads.py -> scripts -> repo root. Config paths are relative to it.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")

# Project colours (colour-blind safe): core, whole tumour / oedema, enhancing.
_COLOR_CORE = "#56B4E9"
_COLOR_WT = "#009E73"
_COLOR_ET = "#D55E00"

# The atlas grid is 240 voxels wide, so its left-right midline sits between
# index 119 and 120.
_MIDLINE_AXIS0 = 119.5

_NOT_A_SCAN_NAME = "7_not_a_scan"
_NOT_A_SCAN_TEXT = (
    "This is not a DICOM study. It is a plain text file, included to check that the tool "
    "says 'No DICOM images were found' instead of crashing.\n"
)


def _import_pydicom() -> Any:
    """Imports pydicom lazily so this module can be collected in `.venv`."""
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "make_test_uploads needs pydicom, which is installed only in .venv-clinical. "
            "Run it as .venv-clinical/bin/python scripts/make_test_uploads.py"
        ) from exc
    return pydicom


# --- small helpers ------------------------------------------------------------


def _digest(*parts: object) -> int:
    """A stable integer from the parts. Python's hash() changes every run, so use sha256."""
    text = "|".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def new_uid(seed: int, name: str, *parts: object) -> str:
    """Makes a DICOM UID that is the same on every run for the same inputs.

    Args:
        seed: Config seed.
        name: Study name (so two zips built from one source study get different UIDs).
        *parts: What the UID replaces (old UID, folder, ...).

    Returns:
        A valid UID string.
    """
    pydicom = _import_pydicom()
    return str(pydicom.uid.generate_uid(entropy_srcs=[str(seed), name, *[str(p) for p in parts]]))


def check_in_test_split(source_id: str, splits_path: Path) -> None:
    """Refuses any study that is not in the test split.

    This is the safety check that no training patient is ever handed out as a test.

    Raises:
        ValueError: If `BraTS2021_<source_id>` is not in the `test` list.
    """
    splits = OmegaConf.load(splits_path)
    test_ids = {str(s) for s in splits["test"]}
    if f"BraTS2021_{source_id}" not in test_ids:
        raise ValueError(
            f"Study {source_id} is not in the test split of {splits_path}; "
            "refusing to hand out a possibly-trained-on patient."
        )


# --- DICOM header rewriting ---------------------------------------------------


def rewrite_header(
    ds: Any,
    *,
    name: str,
    age_years: int | None,
    seed: int,
    series_key: str,
    description: str | None,
    contrast: bool,
) -> None:
    """Replaces patient identity, all UIDs and (optionally) the series description, in place.

    Args:
        ds: A pydicom Dataset (one slice).
        name: The study's name, e.g. "1_clear_case".
        age_years: Age in years, or None to leave PatientAge out entirely.
        seed: Config seed, so UIDs are reproducible.
        series_key: The source folder (FLAIR, T1w, ...). Keeps series UIDs distinct per folder.
        description: New SeriesDescription, or None to keep the original.
        contrast: If True (and description is not None) also write ContrastBolusAgent.
    """
    ds.PatientName = f"NVX^{name.upper()}"
    ds.PatientID = f"NVX-{name}"
    if "PatientAge" in ds:
        del ds.PatientAge
    if age_years is not None:
        ds.PatientAge = f"{int(age_years):03d}Y"  # DICOM AS format: 3 digits + unit

    # One study UID for the whole zip: it depends only on the OLD study UID.
    ds.StudyInstanceUID = new_uid(seed, name, "study", ds.StudyInstanceUID)
    ds.SeriesInstanceUID = new_uid(seed, name, "series", series_key, ds.SeriesInstanceUID)
    old_sop = ds.SOPInstanceUID
    ds.SOPInstanceUID = new_uid(seed, name, "sop", series_key, old_sop)
    if hasattr(ds, "file_meta") and "MediaStorageSOPInstanceUID" in ds.file_meta:
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    if "FrameOfReferenceUID" in ds:
        # Same old frame -> same new frame, so series that shared a frame still share one.
        ds.FrameOfReferenceUID = new_uid(seed, name, "frame", ds.FrameOfReferenceUID)

    if description is not None:
        ds.SeriesDescription = description
        if contrast:
            ds.ContrastBolusAgent = "Gadolinium"


def mirror_geometry(ds: Any) -> None:
    """Reflects the patient across the sagittal plane without touching any pixel, in place.

    Negating the x component of the slice position and of both direction vectors
    makes every voxel's world x become exactly -x, in every series, so series stay
    aligned with each other. Applying it twice restores the original.
    """
    ipp = [float(v) for v in ds.ImagePositionPatient]
    ipp[0] = -ipp[0]
    ds.ImagePositionPatient = ipp
    iop = [float(v) for v in ds.ImageOrientationPatient]
    iop[0] = -iop[0]  # x of the row direction
    iop[3] = -iop[3]  # x of the column direction
    ds.ImageOrientationPatient = iop


def _pixel_dtype(ds: Any) -> np.dtype:
    kind = "i" if int(ds.PixelRepresentation) == 1 else "u"
    return np.dtype(f"{kind}{int(ds.BitsAllocated) // 8}")


def _slice_order(slices: list[Any]) -> list[int]:
    """Indices that sort slices along the slice normal (the direction through the stack)."""
    iop = np.array(slices[0].ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    pos = [float(np.dot(np.array(s.ImagePositionPatient, dtype=float), normal)) for s in slices]
    return list(np.argsort(pos))


def augment_volume(
    slices: list[Any],
    *,
    noise_frac: float,
    bias_strength: float,
    rng: np.random.Generator,
) -> None:
    """Adds smooth intensity shading and Gaussian noise to one series, in place.

    With both strengths 0 nothing is touched (PixelData bytes stay identical).
    Only voxels that were > 0 change, so the background stays exactly 0.

    Args:
        slices: All slices of ONE series (any order).
        noise_frac: Noise sd as a fraction of the series' 99th percentile.
        bias_strength: Peak of |log field|, e.g. 0.15 = about +-15% shading.
        rng: Random generator (deterministic per study and series).
    """
    if noise_frac == 0 and bias_strength == 0:
        return
    order = _slice_order(slices)
    ordered = [slices[i] for i in order]
    dtype = _pixel_dtype(ordered[0])
    rows, cols = int(ordered[0].Rows), int(ordered[0].Columns)
    vol = np.stack(
        [np.frombuffer(s.PixelData, dtype=dtype).reshape(rows, cols) for s in ordered]
    ).astype(np.float64)
    original = vol.copy()

    if bias_strength:
        # b(x,y,z) is a polynomial of degree <= 2 in coordinates scaled to [-1, 1]:
        # smooth, so it looks like the slow shading of a real scanner coil.
        axes = [np.linspace(-1, 1, n) for n in vol.shape]
        zz, yy, xx = np.meshgrid(*axes, indexing="ij")
        b = np.zeros_like(vol)
        for i in range(3):
            for j in range(3 - i):
                for k in range(3 - i - j):
                    b += rng.normal() * zz**i * yy**j * xx**k
        peak = float(np.abs(b).max())
        if peak > 0:
            b *= bias_strength / peak  # now max|b| == bias_strength
        vol *= np.exp(b)
    if noise_frac:
        sd = noise_frac * float(np.percentile(original, 99))
        vol += rng.normal(0.0, sd, size=vol.shape)

    vol[original <= 0] = 0  # keep the background exactly zero
    bits = int(ordered[0].BitsStored)
    if dtype.kind == "u":
        lo, hi = 0, (1 << bits) - 1
    else:
        lo, hi = 0, (1 << (bits - 1)) - 1  # never below 0 either way
    out = np.clip(np.rint(vol), lo, hi).astype(dtype)
    for s, plane in zip(ordered, out):
        s.PixelData = plane.tobytes()
        # Stored min/max would now be stale; they are optional, so drop them.
        for tag in ("SmallestImagePixelValue", "LargestImagePixelValue"):
            if tag in s:
                delattr(s, tag)


# --- reading and writing zips ---------------------------------------------------


def read_study(zip_path: Path, drop: list[str]) -> dict[str, list[Any]]:
    """Reads every .dcm in a zip into memory, grouped by series folder.

    Args:
        zip_path: A `<id>.zip` with `<id>/<FOLDER>/Image-*.dcm`.
        drop: Folder names to leave out.

    Returns:
        Mapping folder name -> list of pydicom Datasets.
    """
    pydicom = _import_pydicom()
    series: dict[str, list[Any]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for member in sorted(zf.namelist()):
            parts = Path(member).parts
            if member.endswith("/") or "__MACOSX" in parts or not member.endswith(".dcm"):
                continue
            folder = parts[-2]
            if folder in drop:
                continue
            series.setdefault(folder, []).append(pydicom.dcmread(io.BytesIO(zf.read(member))))
    return series


def series_folder_name(description: str) -> str:
    """Folder name inside the zip: lowercase description, spaces as underscores."""
    return description.lower().replace(" ", "_")


def write_zip(series: dict[str, list[Any]], name: str, out_path: Path) -> int:
    """Writes `<name>/<series folder>/IM0001.dcm ...` into a deflated zip, atomically.

    Args:
        series: Folder -> slices (already rewritten).
        name: Study name, the top folder inside the zip.
        out_path: Destination zip.

    Returns:
        Number of DICOM files written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".zip.tmp", dir=out_path.parent)
    n_files = 0
    try:
        with os.fdopen(fd, "wb") as fh, zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as zf:
            for slices in series.values():
                folder = series_folder_name(str(slices[0].SeriesDescription))
                for i, idx in enumerate(_slice_order(slices), start=1):
                    buf = io.BytesIO()
                    slices[idx].save_as(buf)
                    zf.writestr(f"{name}/{folder}/IM{i:04d}.dcm", buf.getvalue())
                    n_files += 1
        os.replace(tmp, out_path)  # atomic: no half-written zip is ever visible
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return n_files


def write_not_a_scan(out_dir: Path) -> Path:
    """Writes the zip holding one text file (expected: a clear refusal, not a crash)."""
    path = out_dir / f"{_NOT_A_SCAN_NAME}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{_NOT_A_SCAN_NAME}/readme.txt", _NOT_A_SCAN_TEXT)
    return path


# --- answer key -----------------------------------------------------------------


def answer_key(label: np.ndarray, bbox: list[list[int]], mirror: bool) -> dict[str, Any]:
    """Reference volumes and tumour side from a BraTS label volume.

    Args:
        label: Integer `(D, H, W)` labels: 0 background, 1 necrotic, 2 oedema,
            3 enhancing. Axis 0 increases toward the patient's LEFT; 1 mm voxels.
        bbox: `[[start, stop], ...]` of the crop in the 240x240x155 atlas grid.
        mirror: True if the study was reflected left-right (flips the side).

    Returns:
        Dict with whole/core/enhancing volumes in cm3, `side` and `side_pct`.
    """
    wt = label > 0
    core = (label == 1) | (label == 3)
    et = label == 3
    # Cropped axis-0 index -> full atlas index, then compare to the midline.
    idx0 = np.nonzero(wt)[0] + int(bbox[0][0])
    n_left = int((idx0 > _MIDLINE_AXIS0).sum())
    n_right = int(idx0.size - n_left)
    left_side = n_left >= n_right
    if mirror:
        left_side = not left_side
    total = max(n_left + n_right, 1)
    return {
        "whole_cm3": float(wt.sum()) / 1000.0,
        "core_cm3": float(core.sum()) / 1000.0,
        "enhancing_cm3": float(et.sum()) / 1000.0,
        "side": "left" if left_side else "right",
        "side_pct": 100.0 * max(n_left, n_right) / total,
    }


def render_answer_png(
    image: np.ndarray, label: np.ndarray, mirror: bool, title: str, out_path: Path
) -> None:
    """Saves the most tumour-heavy axial slice, T1CE and FLAIR, with reference outlines.

    Display convention is radiological: patient LEFT on the RIGHT of the picture,
    anterior at the TOP. With axes (left, posterior, superior) that is simply
    `slice.T`: rows = posterior (0 = front), columns = left (increasing to the right).

    Args:
        image: `(C, D, H, W)`, channel order t1, t1ce, t2, flair.
        label: `(D, H, W)` BraTS labels.
        mirror: Flip left-right to match the mirrored upload.
        title: Figure title.
        out_path: PNG destination.
    """
    import matplotlib

    matplotlib.use("Agg")  # no window: we only write files
    import matplotlib.pyplot as plt

    z = int(np.argmax((label > 0).sum(axis=(0, 1))))
    masks = {
        _COLOR_WT: label[:, :, z] > 0,
        _COLOR_CORE: (label[:, :, z] == 1) | (label[:, :, z] == 3),
        _COLOR_ET: label[:, :, z] == 3,
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, chan, panel in zip(axes, (1, 3), ("T1CE", "FLAIR")):
        pic = np.asarray(image[chan][:, :, z], dtype=float).T
        pic_masks = {c: m.T for c, m in masks.items()}
        if mirror:
            pic = pic[:, ::-1]
            pic_masks = {c: m[:, ::-1] for c, m in pic_masks.items()}
        ax.imshow(pic, cmap="gray", vmin=0, vmax=max(float(np.percentile(pic, 99.5)), 1e-6))
        for color, m in pic_masks.items():
            if m.any():
                # Core is drawn thick and enhancing thin on top, so the blue core outline
                # stays visible where the two nearly coincide.
                width = 2.6 if color == _COLOR_CORE else 1.2
                ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=width)
        ax.set_title(panel)
        ax.axis("off")
        ax.text(0.02, 0.5, "R", transform=ax.transAxes, color="yellow", fontsize=14)
        ax.text(0.94, 0.5, "L", transform=ax.transAxes, color="yellow", fontsize=14)
    fig.suptitle(
        f"{title}\nwhole tumour (green), core (blue), enhancing (orange); axial slice {z}",
        fontsize=10,
        y=1.04,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- README ---------------------------------------------------------------------


def build_readme(rows: list[dict[str, Any]]) -> str:
    """Plain-English README for the output folder.

    Args:
        rows: One dict per zip with `file`, `what`, `expect` and optionally
            `whole_cm3`, `core_cm3`, `enhancing_cm3`, `side`, `side_pct`.

    Returns:
        Markdown text.
    """
    lines = [
        "# Test uploads for the NeuroVision-X clinical page",
        "",
        "WARNING: these files are made from RSNA-MICCAI competition data. Use them on this",
        "computer only. Do not upload them anywhere, share them, or commit them to git.",
        "",
        "## How to try one",
        "",
        "1. In a terminal, in the project folder, run: app/start.sh",
        "2. Open http://localhost:8000/clinical in your browser.",
        "3. Drop ONE of the zip files below onto the upload box.",
        "4. Leave the age box empty (the age is inside each file, except in file 3).",
        "5. Answer No to the question about earlier surgery or radiotherapy. With Not sure the",
        "   best possible verdict is an amber CAUTION; with Yes the study is refused.",
        "6. Press Start pipeline and wait about 6-10 minutes for a full run. Refusals can come",
        "   much sooner.",
        "",
        "## What each file is",
        "",
        "| File | What it is | What you should see | Whole tumour (cm3) | Core (cm3) "
        "| Enhancing (cm3) | Side |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "whole_cm3" in r:
            vols = (
                f"{r['whole_cm3']:.1f} | {r['core_cm3']:.1f} | {r['enhancing_cm3']:.1f} | "
                f"{r['side']} ({r['side_pct']:.0f}%)"
            )
        else:
            vols = "- | - | - | -"
        lines.append(
            f"| {r['file']} | {r['what']} | {' '.join(str(r['expect']).split())} | {vols} |"
        )
    lines += [
        "",
        "The tool's own volumes will not match these numbers exactly: the BraTS reference was",
        "drawn on differently registered images. Expect the same ballpark and the same side.",
        "",
        "Pictures with the reference outline are in the `answer_key` folder, one per zip.",
        "",
    ]
    return "\n".join(lines)


def _describe(entry: dict[str, Any]) -> str:
    """One short phrase on how a zip was built, for the README table."""
    bits = [f"RSNA study {entry['source_id']}"]
    if entry.get("mirror"):
        bits.append("mirrored left-right")
    if entry.get("noise_frac"):
        bits.append("added noise")
    if entry.get("bias_strength"):
        bits.append("added shading")
    if entry.get("keep_descriptions"):
        bits.append("original series names")
    if entry.get("drop"):
        bits.append("missing " + ", ".join(entry["drop"]))
    if entry.get("age_years") is None:
        bits.append("no age")
    else:
        bits.append(f"age {entry['age_years']}")
    return ", ".join(bits)


# --- one study, end to end --------------------------------------------------------


def build_study(entry: dict[str, Any], tu: Any, root: Path) -> dict[str, Any]:
    """Builds one zip (and its answer key) from one config entry.

    Args:
        entry: One item of `test_uploads.studies`.
        tu: The `test_uploads` config block.
        root: Repo root (config paths are relative to it).

    Returns:
        The README row for this zip.
    """
    name = str(entry["name"])
    source_id = str(entry["source_id"])
    seed = int(tu.seed)
    out_dir = root / tu.out_dir
    check_in_test_split(source_id, root / tu.splits_path)

    drop = list(entry.get("drop") or [])
    series = read_study(root / tu.source_dir / f"{source_id}.zip", drop)
    keep = bool(entry.get("keep_descriptions", False))
    mirror = bool(entry.get("mirror", False))
    descriptions = dict(tu.series_descriptions)
    for folder, slices in series.items():
        for ds in slices:
            rewrite_header(
                ds,
                name=name,
                age_years=entry.get("age_years"),
                seed=seed,
                series_key=folder,
                description=None if keep else descriptions[folder],
                contrast=folder == "T1wCE",
            )
            if mirror:
                mirror_geometry(ds)
        rng = np.random.default_rng(_digest(seed, name, folder))
        augment_volume(
            slices,
            noise_frac=float(entry.get("noise_frac", 0) or 0),
            bias_strength=float(entry.get("bias_strength", 0) or 0),
            rng=rng,
        )

    zip_path = out_dir / f"{name}.zip"
    n_files = write_zip(series, name, zip_path)
    logger.info("%s: %d files, %.1f MB", zip_path.name, n_files, zip_path.stat().st_size / 1e6)

    row: dict[str, Any] = {
        "file": zip_path.name,
        "what": _describe(entry),
        "expect": entry["expect"],
    }
    prep = root / tu.prep_dir / f"BraTS2021_{source_id}"
    label = np.load(prep / "label.npy")
    meta = json.loads((prep / "meta.json").read_text())
    row.update(answer_key(label, meta["bbox"], mirror))
    if not drop:  # a study refused before segmentation has no tumour picture to compare
        image = np.load(prep / "image.npy", mmap_mode="r")
        render_answer_png(image, label, mirror, name, out_dir / "answer_key" / f"{name}.png")
    return row


@hydra.main(config_path=_CONFIG_DIR, config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Builds every zip, the answer key and the README from `cfg.clinical.test_uploads`."""
    setup_logging(level="INFO")
    tu = cfg.clinical.test_uploads
    root = _REPO_ROOT
    out_dir = root / tu.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        build_study(OmegaConf.to_container(entry, resolve=True), tu, root)  # type: ignore[arg-type]
        for entry in tu.studies
    ]
    path = write_not_a_scan(out_dir)
    rows.append(
        {
            "file": path.name,
            "what": "a text file inside a zip",
            "expect": "The message 'No DICOM images were found in this .zip', not a crash.",
        }
    )
    (out_dir / "README.md").write_text(build_readme(rows))
    logger.info("Wrote %d zips and README.md to %s", len(rows), out_dir)


if __name__ == "__main__":
    sys.exit(main())
