"""The two diameters of the enhancing tumour, on the scanner's own T1 with contrast.

A doctor checks a tumour with two lines on one slice. This module takes the tool's
outline on the scanner's own image grid, measures that pair (all of the measuring is
done by `neurovision.anatomy.diameters`), says which image of the series shows it, and
draws one picture with both lines, so the doctor can open the same image and check it
with the ruler of their viewer.

Class maps: 0 background, 1 necrosis, 2 oedema, 3 enhancing tumour. A value of 4
(resection cavity) counts as background here.

Both public functions look at the volume in the same "display" orientation,
`(slice, row, column)`, with the index growing towards:

- axial: head, back of the head, patient's left (so the right is left in the picture);
- coronal: front, feet, patient's left;
- sagittal: patient's left, feet, back of the head.

Only flips and swaps are used to get there, never resampling.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel import orientations
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from neurovision.anatomy.diameters import (
    MIN_DIAMETER_MM,
    LesionDiameters,
    measure_region,
    slice_axis_of,
)
from neurovision.utils.io import ensure_dir

__all__ = ["ScanDiameters", "draw_diameters", "measure_on_scan"]

logger = logging.getLogger(__name__)

Point = tuple[float, float]  # (row_mm, column_mm) in the display slice
Line = tuple[Point, Point]

_ENHANCING = 3
_CAVITY = 4

_PLANE_OF_AXIS_CODE = {
    "S": "axial",
    "I": "axial",
    "A": "coronal",
    "P": "coronal",
    "L": "sagittal",
    "R": "sagittal",
}
# Where the index of each display axis (slice, row, column) grows towards, as nibabel codes.
_TOWARDS = {"axial": ("S", "P", "L"), "coronal": ("A", "I", "L"), "sagittal": ("L", "I", "P")}
# Letters at the left, right and top edge of the picture.
_LETTERS = {"axial": ("R", "L", "A"), "coronal": ("R", "L", "H"), "sagittal": ("A", "P", "H")}

# A slice counts as one of the scanner's images if the directions agree this well (cosine)
# and the image lies within this share of the slice distance.
_PARALLEL = 0.999
_SLICE_SHARE = 0.25

_BORDER_COLOUR = (255, 200, 90)
_WHITE = (255, 255, 255)
_DARK = (15, 15, 15)
_BORDER_PX = 2


@dataclass(frozen=True)
class ScanDiameters:
    """The pair of diameters of one scan, and where to find it.

    Attributes:
        status: `"measurable"` (RANO 2.0 counts at least one lesion), `"below_limit"`
            (enhancing tumour, but no lesion counts) or `"none"` (no enhancing voxel).
        long_mm: Longest diameter; 0.0 when `status` is `"none"`.
        across_mm: Longest diameter at right angles to it; 0.0 when `status` is `"none"`.
        n_measurable: Number of measurable lesions.
        sum_of_products_mm2: Sum of the products of up to three largest measurable lesions.
        limit_mm: Smallest diameter that counts: max(10, 2 x slice distance).
        plane: `"axial"`, `"coronal"` or `"sagittal"`.
        slice_index: 0-based slice in the display volume; None when `status` is `"none"`.
        n_slices: Number of slices of the display volume.
        image_number: The scanner's InstanceNumber of that slice, if it is one of its images.
        long_line: The long diameter's two end points, `(row_mm, column_mm)`.
        across_line: The two end points of the diameter at right angles.
    """

    status: str
    long_mm: float
    across_mm: float
    n_measurable: int
    sum_of_products_mm2: float
    limit_mm: float
    plane: str
    slice_index: int | None
    n_slices: int
    image_number: int | None
    long_line: Line | None
    across_line: Line | None


def _checked(classes: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validates a class map and its affine and returns both as arrays."""
    classes = np.asarray(classes)
    if classes.ndim != 3:
        raise ValueError(f"classes must be a 3-D array (X, Y, Z), got shape {classes.shape}.")
    if not np.isin(classes, np.arange(_CAVITY + 1)).all():
        raise ValueError("classes may only hold the whole numbers 0 to 4.")
    affine = np.asarray(affine, dtype=float)
    if affine.shape != (4, 4):
        raise ValueError(f"affine must have shape (4, 4), got {affine.shape}.")
    sizes = nib.affines.voxel_sizes(affine)
    if not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError(f"affine gives voxel sizes that are not positive: {sizes}.")
    return classes, affine


def _display_orientation(
    shape: tuple[int, ...], affine: np.ndarray
) -> tuple[str, np.ndarray, np.ndarray]:
    """Decides the plane and how to turn the volume into `(slice, row, column)`.

    Returns:
        The plane, the nibabel orientation transform (flips and swaps) and the affine of
        the turned volume.
    """
    # The slice direction is chosen on the grid as stored, where the thick axis is known.
    axis = slice_axis_of(affine, nib.affines.voxel_sizes(affine))
    plane = _PLANE_OF_AXIS_CODE[nib.aff2axcodes(affine)[axis]]
    transform = orientations.ornt_transform(
        orientations.io_orientation(affine), orientations.axcodes2ornt(_TOWARDS[plane])
    )
    display_affine = affine @ orientations.inv_ornt_aff(transform, shape)
    return plane, transform, display_affine


def _lines(lesion: LesionDiameters, in_plane_mm: np.ndarray) -> tuple[Line, Line]:
    """Turns the end voxels of a lesion into two lines of exactly the printed lengths."""

    def centre(voxel: tuple[int, int, int]) -> np.ndarray:
        return np.array(voxel[1:]) * in_plane_mm  # drop the slice index

    def as_point(point: np.ndarray) -> Point:
        return float(point[0]), float(point[1])

    # The same "one voxel width" that the measure adds to the distance between centres.
    width = float(in_plane_mm.mean())

    start, end = centre(lesion.long_ends[0]), centre(lesion.long_ends[1])
    distance = float(np.linalg.norm(end - start))
    along = (end - start) / distance if distance > 0 else np.array([1.0, 0.0])
    long_line = (as_point(start - along * width / 2), as_point(end + along * width / 2))

    first, second = (centre(v) for v in lesion.perpendicular_ends)
    normal = np.array([-along[1], along[0]])  # exactly at right angles to the long line
    if (second - first) @ normal < -1e-6:
        normal = -normal
    across_line = (
        as_point(first - normal * width / 2),
        as_point(first + normal * (lesion.perpendicular_mm - width / 2)),
    )
    return long_line, across_line


def _image_number(
    datasets: Sequence[Any],
    display_affine: np.ndarray,
    in_plane_shape: tuple[int, int],
    slice_index: int,
) -> int | None:
    """The InstanceNumber of the scanner's image that shows a display slice, or None."""
    if not datasets:
        return None
    # DICOM positions are LPS, NIfTI is RAS: the first two signs differ.
    to_lps = np.array([-1.0, -1.0, 1.0])
    slice_step = display_affine[:3, 0] * to_lps
    slice_mm = float(np.linalg.norm(slice_step))
    rows, columns = in_plane_shape
    middle = np.array([slice_index, (rows - 1) / 2, (columns - 1) / 2, 1.0])
    position = (display_affine @ middle)[:3] * to_lps

    # The headers come from outside. A bad one must cost the image number, not the result.
    try:
        # One file holding many frames has no InstanceNumber per slice.
        if any(int(getattr(d, "NumberOfFrames", 1)) > 1 for d in datasets):
            return None
        cosines = np.array(datasets[0].ImageOrientationPatient, dtype=float)
        normal = np.cross(cosines[:3], cosines[3:])
        normal = normal / np.linalg.norm(normal)
        # "not >=" rather than "<", so that a NaN also gives None.
        if not abs(float(slice_step @ normal)) / slice_mm >= _PARALLEL:
            return None
        along_normal = np.array([d.ImagePositionPatient for d in datasets], dtype=float) @ normal
        distance = np.abs(along_normal - position @ normal)
        here = np.flatnonzero(distance <= _SLICE_SHARE * slice_mm)
        # Two images at one position (two echoes, two phases): no telling which one is meant.
        if len(here) != 1:
            return None
        return int(datasets[here[0]].InstanceNumber)
    except Exception:
        logger.debug("No image number: the DICOM headers could not be read.", exc_info=True)
        return None


def measure_on_scan(
    classes: np.ndarray,
    affine: np.ndarray,
    datasets: Sequence[Any] = (),
    *,
    stay_inside: bool = False,
) -> ScanDiameters:
    """Measures the two diameters of the enhancing tumour on the scanner's grid.

    Args:
        classes: Integer class map, `(X, Y, Z)`, values 0 to 4.
        affine: `(4, 4)` matrix from voxel indices to world mm (RAS).
        datasets: DICOM headers of the series, in any order; may be empty.
        stay_inside: Whether both lines must stay inside the lesion and cross each other,
            see `neurovision.anatomy.diameters.lesion_diameters`.

    Returns:
        A `ScanDiameters`.

    Raises:
        ValueError: If `classes` is not 3-D or holds other values, or `affine` is not a
            usable `(4, 4)` matrix.
    """
    classes, affine = _checked(classes, affine)
    plane, transform, display_affine = _display_orientation(classes.shape, affine)
    spacing = nib.affines.voxel_sizes(display_affine)
    display = orientations.apply_orientation(classes, transform)
    display = np.where(display == _CAVITY, 0, display).astype(np.uint8)

    region = measure_region(display, "ET", spacing, slice_axis=0, stay_inside=stay_inside)
    limit_mm = float(max(MIN_DIAMETER_MM, 2.0 * spacing[0]))
    lesion = region.largest
    if lesion is None:
        return ScanDiameters(
            status="none",
            long_mm=0.0,
            across_mm=0.0,
            n_measurable=0,
            sum_of_products_mm2=0.0,
            limit_mm=limit_mm,
            plane=plane,
            slice_index=None,
            n_slices=display.shape[0],
            image_number=None,
            long_line=None,
            across_line=None,
        )

    long_line, across_line = _lines(lesion, spacing[1:])
    return ScanDiameters(
        status="measurable" if region.measurable else "below_limit",
        long_mm=float(lesion.long_mm),
        across_mm=float(lesion.perpendicular_mm),
        n_measurable=region.n_measurable,
        sum_of_products_mm2=region.sum_of_products_mm2,
        limit_mm=limit_mm,
        plane=plane,
        slice_index=lesion.slice_index,
        n_slices=display.shape[0],
        image_number=_image_number(datasets, display_affine, display.shape[1:], lesion.slice_index),
        long_line=long_line,
        across_line=across_line,
    )


def _gray_slice(volume: np.ndarray, index: int) -> np.ndarray:
    """One slice scaled to 0..255, with the window taken from the whole volume.

    The window runs from the 0.5th to the 99.5th percentile of the non-zero voxels, as in
    `neurovision.reader_kit.build.to_gray` (not imported: that module loads torch).
    """
    signal = volume[volume > 0]
    if signal.size == 0:
        return np.zeros(volume.shape[1:], dtype=np.uint8)
    low, high = np.percentile(signal, [0.5, 99.5])
    scaled = (volume[index].astype(np.float32) - low) / max(float(high - low), 1e-6)
    return (np.clip(scaled, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def draw_diameters(
    image: np.ndarray,
    classes: np.ndarray,
    affine: np.ndarray,
    found: ScanDiameters,
    path: str | Path,
    longest_side: int = 900,
) -> None:
    """Writes a PNG of the measured slice with the outline and both diameters.

    Args:
        image: The T1 with contrast, `(X, Y, Z)`.
        classes: Integer class map on the same grid, `(X, Y, Z)`.
        affine: `(4, 4)` matrix from voxel indices to world mm (RAS).
        found: What `measure_on_scan` returned for these `classes` and `affine`.
        path: PNG file to write.
        longest_side: Pixels of the longer side of the picture.

    Raises:
        ValueError: If there is nothing to draw (`found.status` is `"none"`), the inputs
            are invalid, or `image` and `classes` differ in shape.
    """
    if found.status == "none":
        raise ValueError("draw_diameters: there is no enhancing tumour, so nothing to draw.")
    classes, affine = _checked(classes, affine)
    image = np.asarray(image)
    if image.shape != classes.shape:
        raise ValueError(
            f"draw_diameters: image {image.shape} and classes {classes.shape} differ in shape."
        )

    _, transform, display_affine = _display_orientation(classes.shape, affine)
    _, row_mm, column_mm = nib.affines.voxel_sizes(display_affine)
    gray = _gray_slice(orientations.apply_orientation(image, transform), found.slice_index)
    tumour = orientations.apply_orientation(classes, transform)[found.slice_index] == _ENHANCING

    # Square pixels: the picture has the slice's shape in mm, not in voxels.
    rows, columns = gray.shape
    pixels_per_mm = longest_side / max(rows * row_mm, columns * column_mm)
    width = max(1, round(columns * column_mm * pixels_per_mm))
    height = max(1, round(rows * row_mm * pixels_per_mm))
    picture = Image.fromarray(gray).resize((width, height), Image.Resampling.LANCZOS)

    # The outline: the outermost picture pixels of the enlarged tumour mask.
    enlarged = Image.fromarray(tumour.astype(np.uint8) * 255).resize(
        (width, height), Image.Resampling.NEAREST
    )
    enlarged = np.asarray(enlarged) > 0
    border = enlarged & ~ndimage.binary_erosion(enlarged, iterations=_BORDER_PX)
    pixels = np.array(picture.convert("RGB"))
    pixels[border] = _BORDER_COLOUR
    picture = Image.fromarray(pixels)
    draw = ImageDraw.Draw(picture)

    def to_picture(point: Point) -> np.ndarray:
        # A voxel covers a whole patch of the picture, so its centre is at index + 0.5.
        x = (point[1] / column_mm + 0.5) * width / columns
        y = (point[0] / row_mm + 0.5) * height / rows
        return np.array([x, y])

    lines = [(to_picture(a), to_picture(b)) for a, b in (found.long_line, found.across_line)]
    # All dark first, then all white, so that one line's dark edge never cuts the other line.
    for colour, thickness, half_bar in ((_DARK, 7, 8), (_WHITE, 3, 6)):
        for start, end in lines:
            direction = (end - start) / np.linalg.norm(end - start)
            bar = half_bar * np.array([-direction[1], direction[0]])
            for a, b in ((start, end), (start - bar, start + bar), (end - bar, end + bar)):
                draw.line([tuple(a), tuple(b)], fill=colour, width=thickness)

    size = max(10, longest_side // 30)
    font = ImageFont.load_default(size=size)
    places = ((size, height / 2), (width - size, height / 2), (width / 2, size))
    for letter, place in zip(_LETTERS[found.plane], places, strict=True):
        draw.text(
            place,
            letter,
            font=font,
            fill=_WHITE,
            anchor="mm",
            stroke_width=2,
            stroke_fill=_DARK,
        )

    path = Path(path)
    ensure_dir(path.parent)
    # Written under another name first, so a reader never sees half a file.
    unfinished = path.with_name(f".{path.name}.unfinished")
    picture.save(unfinished, format="PNG")
    unfinished.replace(path)
