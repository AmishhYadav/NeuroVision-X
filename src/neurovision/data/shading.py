"""Estimate and remove uneven brightness (the "bias field") of an MRI scan.

A receive coil is not equally sensitive everywhere, so the scanner multiplies the
true brightness by a smooth field. N4 (Tustison et al., 2010) estimates that
field; dividing by it undoes the shading. Method fixed by
`docs/research_docs/protocols/shading_protocol.md`. This module runs no model.

Image layout: `(C, H, W, D)` with channels T1, T1CE, T2, FLAIR, z-scored inside
the brain and exactly 0 outside (see `neurovision.data.corruptions`).

The field is handled as its natural logarithm, so "divide by the field" is
"multiply by exp(-log field)" and a flat field is exactly 0.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neurovision.data.corruptions import _zscore_in_mask, brain_mask

logger = logging.getLogger(__name__)

STEP = 4  # the field is estimated on, and kept at, every 4th voxel

_MIN_VOXELS = 100  # fewer voxels than this (after shrinking) cannot support a field


@dataclass(frozen=True)
class Shading:
    """The estimated brightness field of one scan.

    Attributes:
        log_field: `(C, ceil(H/4), ceil(W/4), ceil(D/4))` float32, natural log of
            the field at voxels 0, 4, 8, ... of each axis.
        shape: `(H, W, D)` of the image.
        strength: Per channel, the standard deviation of the log field over the
            brain, taken from the full-resolution field.
    """

    log_field: np.ndarray
    shape: tuple[int, int, int]
    strength: tuple[float, ...]

    @property
    def scan_strength(self) -> float:
        """Strength of the scan: that of its most shaded channel."""
        return max(self.strength)


def _channel_log_field(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """N4's log field of one channel at full resolution, mean 0 over the brain.

    Args:
        x: One channel `(H, W, D)`, float32.
        mask: Boolean brain mask `(H, W, D)`.

    Returns:
        Float32 `(H, W, D)`. All zeros if there is nothing to estimate from
        (empty brain, constant channel, too few voxels).
    """
    no_field = np.zeros(x.shape, dtype=np.float32)
    if not mask.any():
        return no_field

    # Brightness counted from the darkest brain voxel, as the severity ladder does.
    m = np.zeros_like(x)
    m[mask] = x[mask] - x[mask].min()
    usable = mask & (m > 0)  # N4 takes a logarithm, so zero brightness is left out
    if not usable.any():
        return no_field

    import SimpleITK as sitk  # imported here so the package imports without it

    # SimpleITK reads an array as (z, y, x). We use that convention both ways, so the
    # field comes back in the array's own axis order and nothing needs transposing.
    image = sitk.GetImageFromArray(m)
    small_image = sitk.Shrink(image, [STEP] * 3)
    small_mask = sitk.Shrink(sitk.GetImageFromArray(usable.astype(np.uint8)), [STEP] * 3)
    voxels_left = int(sitk.GetArrayViewFromImage(small_mask).sum())
    # An axis shrunk to a single voxel makes ITK raise, so it counts as too little data.
    if voxels_left < _MIN_VOXELS or min(small_image.GetSize()) < 2:
        return no_field

    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([50, 50, 50, 50])
    n4.SetConvergenceThreshold(0.001)
    # Several threads change the last digit. ITK's inner filters have their own setting: a run
    # that must repeat exactly also sets ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1.
    n4.SetNumberOfThreads(1)
    n4.Execute(small_image, small_mask)
    # N4 fits a smooth spline, so the field can be read off on the full-size grid.
    log_field = sitk.GetArrayFromImage(n4.GetLogBiasFieldAsImage(image)).astype(np.float32)
    if not np.isfinite(log_field).all():
        logger.warning("N4 returned a field with NaN or infinity; no field is used")
        return no_field

    # A constant factor is not shading (normalisation removes it): centre on the brain.
    log_field -= log_field[mask].mean()
    return log_field


def estimate_shading(image: np.ndarray, mask: np.ndarray | None = None) -> Shading:
    """Estimates the brightness field of every channel of a scan.

    Args:
        image: Array `(C, H, W, D)`.
        mask: Boolean brain mask `(H, W, D)`; defaults to `brain_mask(image)`.

    Returns:
        The fields at every 4th voxel and their strength per channel.
    """
    image = np.asarray(image)
    mask = brain_mask(image) if mask is None else np.asarray(mask, dtype=bool)

    kept, strength = [], []
    for channel in image:
        log_field = _channel_log_field(channel.astype(np.float32), mask)
        strength.append(float(log_field[mask].std()) if mask.any() else 0.0)
        kept.append(log_field[::STEP, ::STEP, ::STEP])

    height, width, depth = image.shape[1:]
    return Shading(
        log_field=np.stack(kept).astype(np.float32),
        shape=(height, width, depth),
        strength=tuple(strength),
    )


def _interpolate_axis(values: np.ndarray, length: int, axis: int) -> np.ndarray:
    """Linear interpolation along one axis, from every 4th voxel back to every voxel.

    Args:
        values: Array whose entry `i` along `axis` belongs to voxel `4 * i`.
        length: Number of voxels wanted along `axis`.
        axis: Axis to fill in.

    Returns:
        Float32 array with `length` entries along `axis`; constant beyond the last
        kept voxel.
    """
    last = values.shape[axis] - 1
    position = np.arange(length) / STEP  # where each voxel lies on the kept grid
    lower = np.minimum(np.floor(position).astype(int), last)
    upper = np.minimum(lower + 1, last)  # lower == upper past the end: value held constant
    weight = (position - lower).astype(np.float32)  # share of the upper neighbour

    weight_shape = [1] * values.ndim
    weight_shape[axis] = length
    weight = weight.reshape(weight_shape)

    below = np.take(values, lower, axis=axis)
    above = np.take(values, upper, axis=axis)
    return (below * (1.0 - weight) + above * weight).astype(np.float32)


def full_log_field(shading: Shading) -> np.ndarray:
    """The log field at every voxel.

    Args:
        shading: Fields kept at every 4th voxel.

    Returns:
        Float32 array `(C, H, W, D)`.
    """
    field = shading.log_field.astype(np.float32)
    # Axis 0 is the channel; H, W and D are filled in one after the other.
    for axis, length in enumerate(shading.shape, start=1):
        field = _interpolate_axis(field, length, axis)
    return field


def remove_shading(
    image: np.ndarray, shading: Shading, mask: np.ndarray | None = None
) -> np.ndarray:
    """Divides each channel by its brightness field and normalises it again.

    Args:
        image: Array `(C, H, W, D)`.
        shading: Fields estimated for this scan.
        mask: Boolean brain mask `(H, W, D)`; defaults to `brain_mask(image)`.

    Returns:
        Float32 array `(C, H, W, D)`: z-scored over the brain, 0 outside.

    Raises:
        ValueError: If the image does not have the size the fields were made for.
    """
    image = np.asarray(image)
    expected = (shading.log_field.shape[0], *shading.shape)
    if image.shape != expected:
        raise ValueError(f"image has shape {image.shape}, the fields are for {expected}")
    mask = brain_mask(image) if mask is None else np.asarray(mask, dtype=bool)

    log_field = full_log_field(shading)
    out = np.zeros(image.shape, dtype=np.float32)
    if not mask.any():
        return out
    for c, channel in enumerate(image):
        x = channel.astype(np.float32)
        m = np.zeros_like(x)
        m[mask] = x[mask] - x[mask].min()
        out[c] = _zscore_in_mask(m * np.exp(-log_field[c]), mask)
    return out


def save_shading(path: str | Path, shading: Shading) -> None:
    """Writes one scan's fields to an `.npz` file, under exactly the name given.

    Args:
        path: Output file.
        shading: What to save. The field is stored as float16 to keep files small.
    """
    # An open file, because given a name numpy would append ".npz" to a temporary one.
    with Path(path).open("wb") as handle:
        np.savez_compressed(
            handle,
            log_field=shading.log_field.astype(np.float16),
            shape=np.asarray(shading.shape),
            strength=np.asarray(shading.strength),
        )


def load_shading(path: str | Path) -> Shading:
    """Reads a file written by `save_shading`.

    Args:
        path: The `.npz` file.

    Returns:
        The fields, with `log_field` as float32 again.
    """
    with np.load(path) as data:
        return Shading(
            log_field=data["log_field"].astype(np.float32),
            shape=tuple(int(n) for n in data["shape"]),
            strength=tuple(float(s) for s in data["strength"]),
        )
