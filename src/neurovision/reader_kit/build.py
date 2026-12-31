"""Builds the reading kit: a folder a radiologist opens in a browser, without any installation.

For every case the page shows the same slice twice, with outline A on the left and outline B on the
right. One of them comes from the tool, the other is the reference; which is which stands only in
the key, a file that is written OUTSIDE the reader's folder. Before the outlines appear, the reader
measures the two diameters of the enhancing tumour; the key holds those of both outlines.

    <out>/kit/index.html            the page
    <out>/kit/cases.js              list of cases (numbers only, no patient names)
    <out>/kit/cases/01/t1ce.webp    all slices of one sequence, side by side in one picture
    <out>/kit/cases/01/outlines.js  outlines A and B as polygons, slice by slice
    <out>/key.csv                   case number -> patient, which letter is the tool, its verdict

Protocol (draft): docs/research/reader_study_protocol_draft.md.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel import orientations
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import approximate_polygon, find_contours

from neurovision.analysis.real_dicom_scoring import region_masks
from neurovision.anatomy.diameters import measure_region
from neurovision.utils.io import ensure_dir

logger = logging.getLogger(__name__)

SEQUENCES: tuple[str, ...] = ("t1ce", "flair", "t2", "t1")
REGIONS: tuple[str, ...] = ("WT", "TC", "ET")
COLUMNS = 12  # slices per row in the picture file
PAGE = Path(__file__).with_name("page.html")


def load_axial(path: Path) -> np.ndarray:
    """Loads a NIfTI as `(slices, rows, columns)`, the way a radiologist looks at it.

    Slice 0 is the lowest one. Within a slice the nose points up and the patient's RIGHT side is on
    the LEFT of the picture, whatever orientation the file has.
    """
    image = nib.load(path)
    to_lps = orientations.ornt_transform(
        orientations.io_orientation(image.affine), orientations.axcodes2ornt(("L", "P", "S"))
    )
    volume = orientations.apply_orientation(np.asarray(image.dataobj), to_lps)
    return np.ascontiguousarray(volume.transpose(2, 1, 0))


def axial_spacing(path: Path) -> tuple[float, float, float]:
    """Voxel size in mm in the axis order of `load_axial`: slice, row, column.

    Raises:
        ValueError: The pixels are not square. The page measures lengths with one number per pixel.
    """
    affine = nib.load(path).affine
    size = dict(zip(nib.aff2axcodes(affine), nib.affines.voxel_sizes(affine), strict=True))
    slices, rows, columns = (
        float(next(size[c] for c in pair if c in size)) for pair in ("SI", "PA", "LR")
    )
    if abs(rows - columns) > 1e-3:
        raise ValueError(f"{path}: pixels of {rows} x {columns} mm are not square")
    return slices, rows, columns


def to_gray(volume: np.ndarray) -> np.ndarray:
    """Scales a volume to 0..255 between the 0.5th and 99.5th percentile of its non-zero voxels."""
    signal = volume[volume > 0]
    if signal.size == 0:
        return np.zeros(volume.shape, dtype=np.uint8)
    low, high = np.percentile(signal, [0.5, 99.5])
    scaled = (volume.astype(np.float32) - low) / max(float(high - low), 1e-6)
    return (np.clip(scaled, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def mosaic(volume: np.ndarray, columns: int = COLUMNS) -> np.ndarray:
    """Puts all slices `(S, H, W)` into one picture, row by row; empty places stay black."""
    n, height, width = volume.shape
    rows = -(-n // columns)
    picture = np.zeros((rows * height, columns * width), dtype=volume.dtype)
    for index, image in enumerate(volume):
        top, left = divmod(index, columns)
        picture[top * height : (top + 1) * height, left * width : (left + 1) * width] = image
    return picture


def outlines(mask: np.ndarray) -> list[list[list[int]]]:
    """Traces a mask `(S, H, W)`: per slice a list of closed lines `[x0, y0, x1, y1, ...]`.

    Coordinates are tenths of a pixel, measured from the centre of the first pixel.

    Both outlines get the same light rounding within the slice. The reference was moved into the
    tool's frame, which leaves small steps at its border; without rounding they would tell the
    reader which outline is which. A single marked pixel survives it.
    """
    traced: list[list[list[int]]] = []
    for image in mask:
        if not image.any():
            traced.append([])
            continue
        # Two pixels of padding close the lines of a mask that touches the border.
        soft = gaussian_filter(np.pad(image.astype(np.float32), 2), sigma=0.5)
        lines = [approximate_polygon(line, 0.05) - 2.0 for line in find_contours(soft, 0.5)]
        traced.append(
            [(10.0 * line[:, ::-1]).round().astype(int).ravel().tolist() for line in lines]
        )
    return traced


def visible_box(gray: np.ndarray, masks: np.ndarray, margin: int = 3) -> tuple[slice, ...]:
    """The part of the volume worth showing: where the head or an outline is.

    Args:
        gray: `(M, S, H, W)`, all sequences on the 0..255 scale. Air is noisy, so only values above
            25 count, and only planes where they fill at least 1%.
        masks: `(K, S, H, W)`, everything an outline may touch.
        margin: Voxels added on every side.
    """
    head, drawn = (gray > 25).any(axis=0), masks.any(axis=0)
    box = []
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        used = np.flatnonzero((head.mean(axis=others) >= 0.01) | drawn.any(axis=others))
        if used.size == 0:
            raise ValueError("neither the images nor the outlines show anything")
        box.append(slice(max(int(used[0]) - margin, 0), int(used[-1]) + 1 + margin))
    return tuple(box)


def assign_letters(n_cases: int, seed: int) -> list[str]:
    """Which letter is the tool, per case: half of them "A", half "B", in random order."""
    letters = np.array(["A", "B"] * ((n_cases + 1) // 2))[:n_cases]
    return np.random.default_rng(seed).permutation(letters).tolist()


def _write_js(path: Path, name: str, value: Any) -> None:
    """A page opened from a folder may not read data files, but it may load scripts."""
    path.write_text(f"{name} = {json.dumps(value, separators=(',', ':'))};\n")


def diameters(mask: Path) -> tuple[float, float]:
    """The two diameters of the enhancing tumour of a label volume in mm, 0 if there is none."""
    found = measure_region(load_axial(mask).astype(np.uint8), "ET", axial_spacing(mask), 0).largest
    return (0.0, 0.0) if found is None else (found.long_mm, found.perpendicular_mm)


def write_case(folder: Path, images: Mapping[str, Path], a: Path, b: Path) -> dict[str, Any]:
    """Writes the pictures and outlines of one case and returns its line for `cases.js`."""
    ensure_dir(folder)
    volumes = {name: load_axial(images[name]) for name in SEQUENCES}
    masks = {"A": load_axial(a), "B": load_axial(b)}
    shapes = {v.shape for v in (*volumes.values(), *masks.values())}
    if len(shapes) != 1:
        raise ValueError(f"{folder.name}: images and outlines have different sizes: {shapes}")

    gray = {name: to_gray(volume) for name, volume in volumes.items()}
    box = visible_box(np.stack(list(gray.values())), np.stack([m > 0 for m in masks.values()]))
    for name, volume in gray.items():
        picture = Image.fromarray(mosaic(volume[box]))
        picture.save(folder / f"{name}.webp", quality=88, method=4)
    regions = {letter: region_masks(mask[box]) for letter, mask in masks.items()}
    _write_js(
        folder / "outlines.js",
        f'window.OUTLINES["{folder.name}"]',
        {x: {r: outlines(regions[x][r]) for r in REGIONS} for x in ("A", "B")},
    )
    # Start where the two outlines together are largest: that says nothing about either of them.
    area = (regions["A"]["WT"] | regions["B"]["WT"]).sum(axis=(1, 2))
    slices, height, width = regions["A"]["WT"].shape
    return {
        "id": folder.name,
        "slices": slices,
        "size": [width, height],
        "mm": round(axial_spacing(images[SEQUENCES[0]])[1], 4),
        "start": int(area.argmax()),
    }


def build_kit(
    cases: pd.DataFrame, out: Path, *, title: str, credit: str, seed: int, overwrite: bool = False
) -> pd.DataFrame:
    """Builds the whole kit.

    Args:
        cases: One row per patient: `case_id`; `images`, a folder holding `t1ce.nii.gz`,
            `flair.nii.gz`, `t2.nii.gz` and `t1.nii.gz`; `tool` and `reference`, label volumes on
            the same grid (1 necrosis, 2 oedema, 3 enhancing). Further columns, such as the tool's
            verdict, go into the key.
        out: Target folder.
        title: Heading of the page.
        credit: Source and licence of the images; the page prints it.
        seed: Seed for the order of the cases and for the letters.
        overwrite: Replaces an existing kit.

    Returns:
        The key, also written to `<out>/key.csv`.
    """
    if cases["case_id"].duplicated().any():
        raise ValueError("a patient appears twice in the list of cases")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty; pass overwrite to replace the kit")
        shutil.rmtree(out)
    kit = ensure_dir(out / "kit")

    # The number on the page must not lead back to a patient, so the cases are shuffled first.
    cases = cases.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    letters = assign_letters(len(cases), seed + 1)
    digits = max(2, len(str(len(cases))))
    listed, key = [], []
    for index, (row, letter) in enumerate(zip(cases.to_dict("records"), letters, strict=True)):
        number = str(index + 1).zfill(digits)
        images = {name: Path(row["images"]) / f"{name}.nii.gz" for name in SEQUENCES}
        tool, reference = Path(row["tool"]), Path(row["reference"])
        a, b = (tool, reference) if letter == "A" else (reference, tool)
        listed.append(write_case(kit / "cases" / number, images, a, b))
        extra = {k: v for k, v in row.items() if k not in ("images", "tool", "reference")}
        measured = {}
        for who, mask in (("tool", tool), ("reference", reference)):
            measured[f"{who}_long_mm"], measured[f"{who}_across_mm"] = diameters(mask)
        key.append({"case": number, "tool_is": letter, **extra, **measured})
        logger.info("case %s of %d written", number, len(cases))

    table = pd.DataFrame(key)
    # The name of the kit ties answers to their key without giving the seed away.
    name = hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()[:8]
    table.insert(0, "kit", name)
    table.to_csv(out / "key.csv", index=False)
    head = {"kit": name, "title": title, "credit": credit, "columns": COLUMNS}
    _write_js(
        kit / "cases.js", "window.KIT", {**head, "sequences": list(SEQUENCES), "cases": listed}
    )
    shutil.copyfile(PAGE, kit / "index.html")
    return table


def read_case_list(path: Path) -> pd.DataFrame:
    """Reads the list of cases (columns as in `build_kit`) and checks that every file is there."""
    cases = pd.read_csv(path, dtype={"case_id": str})
    missing = [c for c in ("case_id", "images", "tool", "reference") if c not in cases]
    if missing:
        raise ValueError(f"{path} has no column {missing}")
    for row in cases.itertuples():
        files = [Path(row.images) / f"{name}.nii.gz" for name in SEQUENCES]
        for file in (*files, Path(row.tool), Path(row.reference)):
            if not file.is_file():
                raise FileNotFoundError(f"{row.case_id}: {file}")
    return cases
