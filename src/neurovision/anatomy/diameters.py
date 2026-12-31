"""The two diameters of RANO 2.0, measured on a segmentation.

On one slice: the longest diameter of a lesion, and the longest diameter at right angles
to it. Pure geometry on arrays (NumPy and SciPy only, no file IO, no model, no torch).
The binding definition is "The measure" in
`docs/research_docs/protocols/two_diameters_protocol.md`.

Class maps follow `neurovision.anatomy.burden`: 0 background, 1 necrosis, 2 oedema,
3 enhancing tumour, with ET = {3}, TC = {1, 3}, WT = {1, 2, 3}.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from neurovision.anatomy.burden import REGION_ORDER, region_mask

__all__ = [
    "MAX_TARGETS",
    "MIN_APART_MM",
    "MIN_DIAMETER_MM",
    "LesionDiameters",
    "RegionMeasure",
    "is_measurable",
    "lesion_diameters",
    "measure_region",
]

MIN_DIAMETER_MM = 10.0
MIN_APART_MM = 4.0
MAX_TARGETS = 3

_TOLERANCE_MM = 1e-6
# Values that agree to this many decimals are a tie, so that floating point noise
# never decides which pair, strip or slice wins.
_DECIMALS = 9

Voxel = tuple[int, int, int]


@dataclass(frozen=True)
class LesionDiameters:
    """The two diameters of one lesion, on the slice where their product is largest.

    Attributes:
        long_mm: Longest diameter on that slice.
        perpendicular_mm: Longest diameter at right angles to it.
        slice_index: Index of that slice along the slice axis.
        long_ends: The two voxels the long diameter joins, as full array indices.
        perpendicular_ends: The two voxels the perpendicular diameter joins.
        first_to_last_mm: Distance between the centres of the lesion's first and last slice.
    """

    long_mm: float
    perpendicular_mm: float
    slice_index: int
    long_ends: tuple[Voxel, Voxel]
    perpendicular_ends: tuple[Voxel, Voxel]
    first_to_last_mm: float

    @property
    def product_mm2(self) -> float:
        """The product of the two diameters, in mm^2."""
        return self.long_mm * self.perpendicular_mm


@dataclass(frozen=True)
class RegionMeasure:
    """The RANO measurement of one region of one case.

    Attributes:
        largest: The measurable lesion with the largest product; if none is measurable,
            the lesion with the largest product. None when the region is empty.
        measurable: Whether at least one lesion is measurable.
        n_measurable: Number of measurable lesions.
        sum_of_products_mm2: Sum of the products of the largest measurable lesions (SPD).
    """

    largest: LesionDiameters | None
    measurable: bool
    n_measurable: int
    sum_of_products_mm2: float


def _slice_diameters(
    plane: np.ndarray, in_plane_mm: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Measures both diameters on one non-empty 2-D mask.

    Args:
        plane: Boolean mask of one slice, `(rows, columns)`.
        in_plane_mm: The two in-plane spacings in mm, `(2,)`.

    Returns:
        `(long_mm, perpendicular_mm, long_ends, perpendicular_ends)`; each `ends` is a
        `(2, 2)` integer array of two in-plane voxel indices.
    """
    index = np.argwhere(plane)  # (n, 2), in row-major order
    points = index * in_plane_mm
    # A voxel is a point, but it covers one voxel width: two voxel centres that are n
    # voxels apart belong to an object n + 1 voxels long. So one width is added.
    width = float(in_plane_mm.mean())

    # Along a straight line, the distance to any other point is largest at one of the
    # line's two ends. So only the first and last voxel of each row can be in the pair.
    new_row = np.diff(index[:, 0]) != 0
    line_end = np.r_[True, new_row] | np.r_[new_row, True]
    candidates = points[line_end]
    squared = ((candidates[:, None, :] - candidates[None, :, :]) ** 2).sum(axis=-1)
    # argmax returns the first maximum in row-major order, which settles ties.
    first, second = np.unravel_index(np.argmax(squared.round(_DECIMALS)), squared.shape)
    start, end = candidates[first], candidates[second]
    distance = float(np.linalg.norm(end - start))
    long_ends = np.rint(np.stack([start, end]) / in_plane_mm).astype(int)

    # `along` points down the long diameter, `across` is at right angles to it.
    along = (end - start) / distance if distance > 0 else np.array([1.0, 0.0])
    across = np.array([-along[1], along[0]])
    u = (points - start) @ along
    v = ((points - start) @ across).round(_DECIMALS)

    # Both ends of the perpendicular diameter must lie in one strip, one voxel wide,
    # across the long diameter. The 1e-9 keeps a voxel on a strip border from jumping.
    strip = np.floor(u / width + 0.5 + 1e-9).astype(int)
    order = np.lexsort((v, strip))  # by strip, and by v inside each strip
    new_strip = np.diff(strip[order]) != 0
    lowest = order[np.r_[True, new_strip]]
    highest = order[np.r_[new_strip, True]]
    extent = (v[highest] - v[lowest]).round(_DECIMALS)
    best = int(np.argmax(extent))  # first maximum = lowest strip number
    perpendicular_ends = index[[lowest[best], highest[best]]]

    return distance + width, float(extent[best]) + width, long_ends, perpendicular_ends


def lesion_diameters(
    region: np.ndarray,
    lesion: np.ndarray,
    spacing: Sequence[float],
    slice_axis: int = 2,
) -> list[LesionDiameters]:
    """Measures the two diameters of every lesion.

    Args:
        region: Boolean mask of the voxels to measure, `(D, H, W)`.
        lesion: Boolean mask containing `region` that says what belongs together,
            `(D, H, W)`: each 26-connected piece of it holding a `region` voxel is one
            lesion.
        spacing: Voxel spacing in mm, in array axis order.
        slice_axis: Array axis that steps from slice to slice.

    Returns:
        One `LesionDiameters` per lesion, largest product first (ties: lower slice
        index first). Empty when `region` is empty.

    Raises:
        ValueError: If the masks are not 3-D or differ in shape, `region` has voxels
            outside `lesion`, `spacing` is not three finite positive numbers, or
            `slice_axis` is not 0, 1 or 2.
    """
    region = np.asarray(region, dtype=bool)
    lesion = np.asarray(lesion, dtype=bool)
    if region.ndim != 3 or region.shape != lesion.shape:
        raise ValueError(
            "lesion_diameters: region and lesion must be (D, H, W) arrays of one shape, "
            f"got {region.shape} and {lesion.shape}."
        )
    if np.any(region & ~lesion):
        raise ValueError("lesion_diameters: region has voxels outside lesion.")
    spacing_mm = np.asarray(spacing, dtype=float)
    if spacing_mm.shape != (3,) or not np.all(np.isfinite(spacing_mm) & (spacing_mm > 0)):
        raise ValueError(
            f"lesion_diameters: spacing must be three finite positive numbers, got {spacing}."
        )
    if slice_axis not in (0, 1, 2):
        raise ValueError(f"lesion_diameters: slice_axis must be 0, 1 or 2, got {slice_axis}.")

    in_plane_mm = np.delete(spacing_mm, slice_axis)
    labels, _ = ndimage.label(lesion, structure=np.ones((3, 3, 3)))

    results = []
    # Each lesion is measured inside its own bounding box, for speed.
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        voxels = region[box] & (labels[box] == label)
        planes = np.moveaxis(voxels, slice_axis, 0)  # (slices, rows, columns)
        filled = np.flatnonzero(planes.any(axis=(1, 2)))
        if filled.size == 0:
            continue  # no region voxel here, for example a core that does not enhance

        best_product = -1.0
        for k in filled:  # ascending, so a tie keeps the lowest slice
            measured = _slice_diameters(planes[k], in_plane_mm)
            product = round(measured[0] * measured[1], _DECIMALS)
            if product > best_product:
                best_product, best_k, best = product, int(k), measured

        long_mm, perpendicular_mm, long_ends, perpendicular_ends = best
        offset = [axis.start for axis in box]
        slice_index = offset[slice_axis] + best_k

        # Turn (row, column) inside the box back into (i, j, k) of the whole array.
        def full(point: np.ndarray) -> Voxel:
            voxel = [int(point[0]), int(point[1])]
            voxel.insert(slice_axis, best_k)
            return tuple(v + o for v, o in zip(voxel, offset))

        results.append(
            LesionDiameters(
                long_mm=long_mm,
                perpendicular_mm=perpendicular_mm,
                slice_index=slice_index,
                long_ends=(full(long_ends[0]), full(long_ends[1])),
                perpendicular_ends=(full(perpendicular_ends[0]), full(perpendicular_ends[1])),
                first_to_last_mm=float((filled[-1] - filled[0]) * spacing_mm[slice_axis]),
            )
        )
    return sorted(results, key=lambda r: (-round(r.product_mm2, _DECIMALS), r.slice_index))


def is_measurable(lesion: LesionDiameters, slice_spacing_mm: float) -> bool:
    """Whether RANO 2.0 counts a lesion as measurable.

    Args:
        lesion: The lesion's diameters.
        slice_spacing_mm: Distance between neighbouring slices in mm.

    Returns:
        True if both diameters reach 10 mm (or twice the slice distance, if that is
        more) and the lesion is seen on two slices at least 4 mm apart.
    """
    minimum = max(MIN_DIAMETER_MM, 2.0 * slice_spacing_mm) - _TOLERANCE_MM
    return (
        lesion.long_mm >= minimum
        and lesion.perpendicular_mm >= minimum
        and lesion.first_to_last_mm >= MIN_APART_MM - _TOLERANCE_MM
    )


def measure_region(
    classes: np.ndarray,
    region: str,
    spacing: Sequence[float],
    slice_axis: int = 2,
    max_targets: int = MAX_TARGETS,
) -> RegionMeasure:
    """The RANO measurement of one region of a class map.

    Args:
        classes: Integer class map, `(D, H, W)`, values in `{0, 1, 2, 3}`.
        region: `"ET"`, `"TC"` or `"WT"`.
        spacing: Voxel spacing in mm, in array axis order.
        slice_axis: Array axis that steps from slice to slice.
        max_targets: Largest number of measurable lesions added into the sum of products.

    Returns:
        A `RegionMeasure`.

    Raises:
        ValueError: If `region` is unknown, `max_targets` is below 1, or the class map,
            `spacing` or `slice_axis` is invalid.
    """
    if region not in REGION_ORDER:
        raise ValueError(f"measure_region: region must be one of {REGION_ORDER}, got '{region}'.")
    if max_targets < 1:
        raise ValueError(f"measure_region: max_targets must be at least 1, got {max_targets}.")

    # A ring of enhancing tumour and its necrotic centre are one lesion, even where the
    # ring is broken: the core (which holds the necrosis) binds the pieces together.
    together = "WT" if region == "WT" else "TC"
    lesions = lesion_diameters(
        region_mask(classes, region), region_mask(classes, together), spacing, slice_axis
    )
    measurable = [x for x in lesions if is_measurable(x, float(spacing[slice_axis]))]
    # `lesions` is sorted by product, so the first entry of each list is its largest.
    ranked = measurable or lesions
    return RegionMeasure(
        largest=ranked[0] if ranked else None,
        measurable=bool(measurable),
        n_measurable=len(measurable),
        sum_of_products_mm2=float(sum(x.product_mm2 for x in measurable[:max_targets])),
    )
