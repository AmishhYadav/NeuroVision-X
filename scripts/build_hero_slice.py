"""Builds the landing-page hero MRI slice from the healthy SRI24 T1 template.

The old hero slice was a real BraTS patient plus its ground-truth label, which
the BraTS data terms do not let us redistribute. This script reads ONLY the
SRI24 healthy-adult atlas (CC BY-SA, Rohlfing et al. 2010) and draws a clearly
SYNTHETIC lesion on it: three nested, organically wobbly regions
(oedema / enhancing rim / necrotic core) with a matching contrast-enhanced
look. Nothing patient-derived is read.

Writes the three files `app/frontend/src/pages/landing/heroSliceImages.ts`
reads: `hero-image.bin` (uint8 gray), `hero-label.bin` (uint8 labels
0 background, 1 necrotic, 2 oedema, 3 enhancing) and `hero-meta.json`, plus a
side-by-side preview PNG.

Example usage:

    python scripts/build_hero_slice.py
    python scripts/build_hero_slice.py hero_slice.slice_index=75 hero_slice.seed=3
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import hydra
import matplotlib.image as mpimg
import nibabel as nib
import numpy as np
from omegaconf import DictConfig, OmegaConf
from scipy import ndimage

from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# Relative to this file, so the script works from any working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")

CASE_ID = "SRI24 atlas · synthetic lesion"
MODALITY = "T1 template (SRI24 spgr) with synthetic enhancement"
SOURCE = (
    "SRI24 healthy-adult T1 template slice; the lesion and its label are SYNTHETIC, "
    "drawn by scripts/build_hero_slice.py — not a patient, not a model output"
)
LICENCE = "CC BY-SA (SRI24 derivative)"
CITATION = (
    "Rohlfing T, Zahr NM, Sullivan EV, Pfefferbaum A. The SRI24 multichannel atlas "
    "of normal adult human brain structure. Hum Brain Mapp. 2010;31(5):798-819."
)

# Label codes and colours: app/frontend/src/lib/colors.ts CLASS_COLORS.
_CLASS_HEX = {1: "#56B4E9", 2: "#009E73", 3: "#D55E00"}
_OVERLAY_OPACITY = 0.55  # same as heroSliceImages.ts


def extract_axial_slice(volume: np.ndarray, slice_index: int) -> np.ndarray:
    """Takes one axial slice and orients it radiologically.

    SRI24 spgr.nii has affine diag(-1, 1, 1): voxel axis 0 increases toward the
    patient's Left, axis 1 toward Anterior, axis 2 toward Superior. For the
    standard radiological view we want anterior at the TOP of the image and the
    patient's right on the viewer's LEFT. Patient's right = low axis 0, so
    columns follow axis 0 as-is; rows must run posterior -> anterior downwards
    reversed, i.e. axis 1 flipped.

    Args:
        volume: Template volume `(I0, I1, I2)` (a trailing singleton axis is squeezed).
        slice_index: Index along voxel axis 2.

    Returns:
        float32 array `(I1, I0)`: row 0 = anterior edge, column 0 = patient's right.
    """
    vol = np.squeeze(np.asarray(volume))
    if vol.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape {vol.shape}")
    plane = vol[:, :, slice_index].astype(np.float32)  # (i0, i1)
    # .T -> (i1, i0); flipud puts the highest i1 (anterior) in row 0.
    return np.ascontiguousarray(np.flipud(plane.T))


def brain_bbox_crop(
    image: np.ndarray, threshold: float, margin: int
) -> tuple[np.ndarray, np.ndarray]:
    """Crops an image to the bounding box of its brain mask plus a margin.

    Args:
        image: 2D intensity image `(H, W)`.
        threshold: Pixels brighter than this count as brain.
        margin: Extra pixels kept on every side (clipped to the image).

    Returns:
        `(cropped_image, brain_mask)`, both `(h, w)`; the mask is boolean with
        holes filled so ventricles stay inside the brain.
    """
    mask = ndimage.binary_fill_holes(image > threshold)
    if not mask.any():
        raise ValueError("no pixel above mask_threshold on this slice")
    rows, cols = np.where(mask)
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + margin + 1, image.shape[0])
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + margin + 1, image.shape[1])
    return image[r0:r1, c0:c1], mask[r0:r1, c0:c1]


def normalise_slice(
    image: np.ndarray, brain: np.ndarray, low_pct: float, high_pct: float
) -> np.ndarray:
    """Scales brain intensities to 0-1 with percentile clipping; background is 0.

    Args:
        image: 2D intensity image `(H, W)`.
        brain: Boolean brain mask `(H, W)`.
        low_pct: Lower percentile (of brain pixels) mapped to 0.
        high_pct: Upper percentile (of brain pixels) mapped to 1.

    Returns:
        float32 `(H, W)` in [0, 1].
    """
    lo, hi = np.percentile(image[brain], [low_pct, high_pct])
    scaled = np.clip((image - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    return np.where(brain, scaled, 0.0).astype(np.float32)


def _wobbly_radius(
    theta: np.ndarray, mean_radius: float, noise: float, n_harmonics: int, rng: np.random.Generator
) -> np.ndarray:
    """Radius as a function of angle: a mean plus random-phase low-frequency sinusoids."""
    wobble = np.zeros_like(theta)
    for k in range(2, 2 + n_harmonics):  # harmonics 2.. : lumpy, not just off-centre
        amp = rng.uniform(0.5, 1.0) / n_harmonics
        wobble += amp * np.sin(k * theta + rng.uniform(0.0, 2 * np.pi))
    return mean_radius * (1.0 + noise * wobble)


def make_lesion_labels(
    brain: np.ndarray,
    centre_frac: tuple[float, float],
    radii: tuple[float, float, float],
    noise: float,
    n_harmonics: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draws three nested irregular regions as a label map.

    Each region is `distance < r(angle)` where `r(angle)` is a mean radius
    perturbed by a few random-phase sinusoids in angle, so the boundary looks
    organic. The inner radii are capped by the outer ones so the regions always
    nest. Everything is clipped to the brain mask.

    Args:
        brain: Boolean brain mask `(H, W)`.
        centre_frac: Lesion centre `(row, col)` as fractions of the image size.
        radii: Mean radii in pixels `(oedema, enhancing, necrotic)`.
        noise: Relative boundary wobble.
        n_harmonics: Number of sinusoids per boundary.
        rng: Seeded numpy generator.

    Returns:
        uint8 `(H, W)` with 0 background, 1 necrotic core, 2 oedema, 3 enhancing.
    """
    h, w = brain.shape
    rr, cc = np.mgrid[0:h, 0:w].astype(np.float32)
    dy, dx = rr - centre_frac[0] * (h - 1), cc - centre_frac[1] * (w - 1)
    dist, theta = np.hypot(dy, dx), np.arctan2(dy, dx)

    r_out = _wobbly_radius(theta, radii[0], noise, n_harmonics, rng)
    r_mid = np.minimum(_wobbly_radius(theta, radii[1], noise, n_harmonics, rng), r_out)
    r_core = np.minimum(_wobbly_radius(theta, radii[2], noise, n_harmonics, rng), r_mid)

    labels = np.zeros((h, w), dtype=np.uint8)
    labels[dist < r_out] = 2  # oedema (outermost)
    labels[dist < r_mid] = 3  # enhancing rim
    labels[dist < r_core] = 1  # necrotic core (innermost)
    labels[~brain] = 0
    return labels


def edit_intensities(
    gray: np.ndarray,
    labels: np.ndarray,
    brain: np.ndarray,
    sigma: float,
    enhancing_level: float,
    necrotic_level: float,
    oedema_factor: float,
) -> np.ndarray:
    """Makes the lesion look like a contrast-enhanced T1.

    Each region is pulled toward its target brightness by a Gaussian-softened
    mask, so edges blend instead of looking cut out.

    Args:
        gray: Normalised slice `(H, W)` in [0, 1].
        labels: Label map `(H, W)` from `make_lesion_labels`.
        brain: Boolean brain mask `(H, W)`.
        sigma: Gaussian blur width (pixels) for the soft masks.
        enhancing_level: Brightness the enhancing rim moves toward.
        necrotic_level: Brightness the necrotic core moves toward.
        oedema_factor: Oedema keeps this fraction of the original brightness.

    Returns:
        float32 `(H, W)` in [0, 1].
    """

    def soft(code: int) -> np.ndarray:
        m = ndimage.gaussian_filter((labels == code).astype(np.float32), sigma)
        return m * brain  # never paint outside the brain

    # "Whole lesion" soft mask for oedema; the inner regions are applied after,
    # so they overwrite it where they overlap.
    whole = ndimage.gaussian_filter((labels > 0).astype(np.float32), sigma) * brain
    out = gray * (1.0 - whole) + gray * oedema_factor * whole
    for code, level in ((3, enhancing_level), (1, necrotic_level)):
        m = soft(code)
        out = out * (1.0 - m) + level * m
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def write_hero_files(
    out_dir: Path, gray: np.ndarray, labels: np.ndarray, meta: dict[str, Any]
) -> dict[str, Path]:
    """Writes `hero-image.bin`, `hero-label.bin` and `hero-meta.json`.

    Args:
        out_dir: Output directory (created if missing).
        gray: Float image `(H, W)` in [0, 1]; stored as uint8 0-255, row-major.
        labels: uint8 label map `(H, W)`.
        meta: Extra meta entries; `width` and `height` are added from the shape.

    Returns:
        Mapping of `image`, `label`, `meta` to written paths.
    """
    out = ensure_dir(out_dir)
    paths = {
        "image": out / "hero-image.bin",
        "label": out / "hero-label.bin",
        "meta": out / "hero-meta.json",
    }
    height, width = gray.shape
    np.ascontiguousarray(np.rint(gray * 255.0), dtype=np.uint8).tofile(paths["image"])
    np.ascontiguousarray(labels, dtype=np.uint8).tofile(paths["label"])
    write_json({**meta, "width": int(width), "height": int(height)}, paths["meta"])
    return paths


def write_preview(path: Path, gray: np.ndarray, labels: np.ndarray) -> None:
    """Writes a side-by-side PNG: plain gray | gray with the label overlay.

    Args:
        path: Output PNG path (parent directories are created).
        gray: Float image `(H, W)` in [0, 1].
        labels: uint8 label map `(H, W)`.
    """
    base = np.repeat(gray[..., None], 3, axis=2)
    over = base.copy()
    for code, hexcol in _CLASS_HEX.items():
        rgb = np.array([int(hexcol[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
        m = labels == code
        over[m] = base[m] * (1 - _OVERLAY_OPACITY) + rgb * _OVERLAY_OPACITY
    ensure_dir(path.parent)
    mpimg.imsave(str(path), np.concatenate([base, over], axis=1).clip(0, 1))


def _resolve(path: str) -> Path:
    """Resolves a config path against the repo root unless it is absolute."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def build(cfg: DictConfig) -> dict[str, Path]:
    """Runs the full pipeline for a `cfg.hero_slice` config block.

    Args:
        cfg: The `hero_slice` config sub-tree (see `configs/hero_slice/default.yaml`).

    Returns:
        Paths of the written files (plus `preview`).
    """
    volume = np.asarray(nib.load(str(_resolve(cfg.template_path))).dataobj)
    plane = extract_axial_slice(volume, int(cfg.slice_index))
    plane, brain = brain_bbox_crop(plane, float(cfg.mask_threshold), int(cfg.crop_margin))
    gray = normalise_slice(
        plane, brain, float(cfg.clip_low_percentile), float(cfg.clip_high_percentile)
    )

    les = cfg.lesion
    rng = np.random.default_rng(int(cfg.seed))  # local generator, not the global RNG
    labels = make_lesion_labels(
        brain,
        (float(les.centre_frac[0]), float(les.centre_frac[1])),
        (float(les.radius_oedema), float(les.radius_enhancing), float(les.radius_necrotic)),
        float(les.boundary_noise),
        int(les.noise_harmonics),
        rng,
    )
    gray = edit_intensities(
        gray,
        labels,
        brain,
        float(les.blend_sigma),
        float(les.enhancing_level),
        float(les.necrotic_level),
        float(les.oedema_factor),
    )

    meta = {
        "case_id": CASE_ID,
        "modality": MODALITY,
        "plane": "axial",
        "slice_index": int(cfg.slice_index),
        "source": SOURCE,
        "licence": LICENCE,
        "citation": CITATION,
        "seed": int(cfg.seed),
        "lesion": OmegaConf.to_container(les, resolve=True),
    }
    paths = write_hero_files(_resolve(cfg.out_dir), gray, labels, meta)
    preview = _resolve(cfg.preview_path)
    write_preview(preview, gray, labels)
    paths["preview"] = preview

    height, width = gray.shape
    counts = {code: int((labels == code).sum()) for code in (1, 2, 3)}
    logger.info(
        "hero slice %dx%d (WxH), slice_index=%d, label voxels: necrotic=%d oedema=%d enhancing=%d",
        width,
        height,
        int(cfg.slice_index),
        counts[1],
        counts[2],
        counts[3],
    )
    for key, path in paths.items():
        logger.info("wrote %s (%d bytes)", path, path.stat().st_size)
    return paths


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Builds the hero slice described by `cfg.hero_slice`."""
    setup_logging(level="INFO")
    build(cfg.hero_slice)


if __name__ == "__main__":
    main()
