"""Tests for scripts/build_hero_slice.py (tiny synthetic NIfTI only)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from omegaconf import OmegaConf

_REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "build_hero_slice", _REPO / "scripts/build_hero_slice.py"
)
hs = importlib.util.module_from_spec(_spec)
sys.modules["build_hero_slice"] = hs
_spec.loader.exec_module(hs)

SLICE = 6


def _volume() -> np.ndarray:
    """24x24x12 'head': a block of ~500-intensity tissue with some texture."""
    vol = np.zeros((24, 24, 12), dtype=np.float32)
    rng = np.random.default_rng(0)
    vol[2:22, 2:22, 2:10] = 500.0 + rng.uniform(0, 200, size=(20, 20, 8))
    return vol


def _write_nifti(path: Path, vol: np.ndarray) -> None:
    # Same affine as SRI24 spgr: i0 -> Left, i1 -> Anterior, i2 -> Superior.
    nib.save(nib.Nifti1Image(vol, np.diag([-1.0, 1.0, 1.0, 1.0])), str(path))


def _cfg(tmp_path: Path, seed: int = 1) -> OmegaConf:
    vol_path = tmp_path / "t.nii.gz"
    if not vol_path.exists():
        _write_nifti(vol_path, _volume())
    return OmegaConf.create(
        {
            "template_path": str(vol_path),
            "out_dir": str(tmp_path / "out"),
            "preview_path": str(tmp_path / "prev" / "p.png"),
            "slice_index": SLICE,
            "mask_threshold": 100.0,
            "crop_margin": 2,
            "clip_low_percentile": 1.0,
            "clip_high_percentile": 99.5,
            "seed": seed,
            "lesion": {
                "centre_frac": [0.5, 0.4],
                "radius_oedema": 7.0,
                "radius_enhancing": 4.5,
                "radius_necrotic": 2.0,
                "boundary_noise": 0.15,
                "noise_harmonics": 3,
                "blend_sigma": 0.8,
                "enhancing_level": 0.9,
                "necrotic_level": 0.25,
                "oedema_factor": 0.8,
            },
        }
    )


def test_orientation_anterior_top_patient_right_left(tmp_path):
    vol = _volume()
    vol[3, 20, SLICE] = 5000.0  # low i0 (patient right), high i1 (anterior)
    plane = hs.extract_axial_slice(vol, SLICE)
    assert plane.shape == (24, 24)  # (i1, i0)
    row, col = np.unravel_index(np.argmax(plane), plane.shape)
    assert row < 12  # anterior -> top
    assert col < 12  # patient's right -> viewer's left
    assert (row, col) == (24 - 1 - 20, 3)

    # And through the full pipeline (crop keeps the same relative placement).
    vol_path = tmp_path / "o.nii.gz"
    _write_nifti(vol_path, vol)
    cfg = _cfg(tmp_path)
    cfg.template_path = str(vol_path)
    cfg.lesion.radius_oedema = 0.0  # no lesion: image is just the slice
    cfg.lesion.radius_enhancing = 0.0
    cfg.lesion.radius_necrotic = 0.0
    paths = hs.build(cfg)
    meta = json.loads(paths["meta"].read_text())
    img = np.fromfile(paths["image"], dtype=np.uint8).reshape(meta["height"], meta["width"])
    r, c = np.unravel_index(np.argmax(img), img.shape)
    assert r < img.shape[0] / 2 and c < img.shape[1] / 2


def test_crop_normalise():
    plane = np.zeros((20, 30), dtype=np.float32)
    plane[5:10, 8:20] = 400.0
    crop, brain = hs.brain_bbox_crop(plane, 100.0, margin=2)
    assert crop.shape == (9, 16) and brain.sum() == 5 * 12
    gray = hs.normalise_slice(crop, brain, 1.0, 99.5)
    assert gray.min() == 0.0 and gray.max() <= 1.0 and gray[~brain].max() == 0.0


def test_outputs_sizes_values_and_meta(tmp_path):
    paths = hs.build(_cfg(tmp_path))
    meta = json.loads(paths["meta"].read_text())
    w, h = meta["width"], meta["height"]
    assert (w, h) == (24, 24)  # 20 + 2*2 margin
    assert paths["image"].stat().st_size == w * h
    assert paths["label"].stat().st_size == w * h
    labels = np.fromfile(paths["label"], dtype=np.uint8)
    assert set(np.unique(labels)) <= {0, 1, 2, 3}
    assert (labels > 0).any()
    for key in (
        "case_id",
        "modality",
        "plane",
        "slice_index",
        "width",
        "height",
        "source",
        "licence",
        "citation",
        "seed",
        "lesion",
    ):
        assert key in meta
    assert "SYNTHETIC" in meta["source"]
    assert meta["slice_index"] == SLICE
    assert paths["preview"].exists()


def test_lesion_inside_brain_and_nested():
    brain = np.zeros((40, 40), dtype=bool)
    brain[:, 10:] = True  # left strip of the image is NOT brain
    rng = np.random.default_rng(0)
    labels = hs.make_lesion_labels(brain, (0.5, 0.5), (12.0, 8.0, 4.0), 0.2, 3, rng)
    assert not labels[~brain].any()  # clipped to the brain mask
    necrotic, enhancing = labels == 1, labels == 3
    region3 = necrotic | enhancing  # enhancing-or-necrotic
    whole = labels > 0
    assert necrotic.any() and enhancing.any() and (labels == 2).any()
    assert (region3 <= whole).all() and (necrotic <= region3).all()
    # Nesting in space: the oedema band surrounds the rim, which surrounds the core.
    # Every necrotic pixel's 4-neighbours are lesion pixels (core is interior).
    pad = np.pad(whole, 1)
    interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    assert interior[necrotic].all()


def test_intensity_edit_directions():
    brain = np.ones((40, 40), dtype=bool)
    labels = hs.make_lesion_labels(
        brain, (0.5, 0.5), (14.0, 9.0, 4.0), 0.0, 3, np.random.default_rng(0)
    )
    gray = np.full((40, 40), 0.6, dtype=np.float32)
    out = hs.edit_intensities(gray, labels, brain, 0.8, 0.9, 0.25, 0.8)
    assert out[labels == 1].mean() < 0.6 < out[labels == 3].mean()
    assert out[labels == 2].mean() < 0.6
    assert np.allclose(out[:4, :4], 0.6)  # far corner: untouched
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_seed_determinism(tmp_path):
    a = hs.build(_cfg(tmp_path, seed=1))
    bytes_a = (a["image"].read_bytes(), a["label"].read_bytes())
    b = hs.build(_cfg(tmp_path, seed=1))
    assert (b["image"].read_bytes(), b["label"].read_bytes()) == bytes_a
    c = hs.build(_cfg(tmp_path, seed=2))
    assert c["label"].read_bytes() != bytes_a[1]


def test_empty_slice_raises():
    with pytest.raises(ValueError):
        hs.brain_bbox_crop(np.zeros((5, 5), dtype=np.float32), 100.0, 1)
