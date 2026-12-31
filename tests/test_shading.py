"""Tests for neurovision.data.shading and scripts/shading_fields.py (synthetic volumes, CPU)."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from neurovision.data.corruptions import brain_mask, case_seed, corrupt_image
from neurovision.data.shading import (
    Shading,
    _channel_log_field,
    estimate_shading,
    full_log_field,
    load_shading,
    remove_shading,
    save_shading,
)
from tests.script_loader import load_script

SHAPE = (46, 43, 39)  # not divisible by 4 on any axis


def _grid(shape: tuple[int, int, int]) -> list[np.ndarray]:
    return np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")


def _zscore(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape, dtype=np.float32)
    out[mask] = (x[mask] - x[mask].mean()) / x[mask].std()
    return out


def make_scan(shape: tuple[int, int, int] = SHAPE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An ellipsoid "brain" of two tissues plus noise, and a known smooth log field.

    Returns:
        `(brightness, mask, true_log_field)`, each `(H, W, D)`. The field has SD 0.4 and
        mean 0 in the brain, with a different slope along each axis.
    """
    g = _grid(shape)
    mask = g[0] ** 2 + g[1] ** 2 + g[2] ** 2 < 0.95
    tissue = np.tanh(6 * np.sin(11 * g[0]) * np.sin(11 * g[1]) * np.sin(11 * g[2]))
    brightness = 100 + 20 * tissue + np.random.default_rng(0).normal(0, 2, shape)
    brightness[shape[0] // 2, shape[1] // 2, shape[2] // 2] = 0.0  # the darkest brain voxel
    brightness = np.where(mask, brightness, 0.0).astype(np.float32)

    u, v, w = [(axis + 1) / 2 for axis in g]
    field = np.cos(np.pi * (0.9 * u + 0.5 * v + 0.2 * w))
    field = field - field[mask].mean()
    field = field * (0.4 / field[mask].std())
    return brightness, mask, field.astype(np.float32)


def shade(brightness: np.ndarray, mask: np.ndarray, log_field: np.ndarray) -> np.ndarray:
    """One z-scored channel of the brightness multiplied by the field."""
    return _zscore(brightness * np.exp(log_field), mask)


def hand_shading(log_field: np.ndarray, shape: tuple[int, int, int]) -> Shading:
    return Shading(
        log_field=log_field.astype(np.float32),
        shape=shape,
        strength=tuple(0.0 for _ in log_field),
    )


# --------------------------------------------------------------------------
# estimate_shading
# --------------------------------------------------------------------------


def test_known_field_is_mostly_removed():
    brightness, mask, truth = make_scan()
    clean = _zscore(brightness, mask)[None]
    shaded = shade(brightness, mask, truth)[None]

    shading = estimate_shading(shaded, mask)
    estimate = full_log_field(shading)[0]
    repaired = remove_shading(shaded, shading, mask)

    assert shading.shape == SHAPE
    assert shading.log_field.shape == (1, 12, 11, 10)  # ceil(size / 4)
    assert shading.log_field.dtype == np.float32
    # What is kept is the full-resolution field at voxels 0, 4, 8, ... of each axis.
    np.testing.assert_array_equal(
        shading.log_field[0], _channel_log_field(shaded[0], mask)[::4, ::4, ::4]
    )
    # Above 0.95: with any two axes of the truth swapped the correlation is below 0.9.
    assert np.corrcoef(estimate[mask], truth[mask])[0, 1] > 0.95
    before = np.abs(shaded - clean)[:, mask].mean()
    after = np.abs(repaired - clean)[:, mask].mean()
    assert after * 2 < before
    # Mean 0 in the brain, and the strength is the SD there (up to the 4-voxel grid).
    assert abs(estimate[mask].mean()) < 0.02
    assert shading.strength[0] == pytest.approx(float(estimate[mask].std()), abs=0.02)


def test_strength_grows_with_the_field_and_scan_strength_is_the_largest():
    brightness, mask, truth = make_scan((40, 36, 32))
    image = np.stack([_zscore(brightness, mask), shade(brightness, mask, truth)])

    shading = estimate_shading(image, mask)

    unshaded, shaded = shading.strength
    assert shaded > 2 * unshaded
    assert shading.scan_strength == shaded
    by_hand = Shading(shading.log_field, shading.shape, strength=(0.1, 0.4, 0.2, 0.3))
    assert by_hand.scan_strength == 0.4


def test_same_input_gives_the_same_output():
    brightness, mask, truth = make_scan((32, 28, 24))
    image = shade(brightness, mask, truth)[None]

    first = estimate_shading(image, mask)
    second = estimate_shading(image, mask)

    np.testing.assert_array_equal(first.log_field, second.log_field)
    assert first.strength == second.strength
    assert first.strength[0] > 0.1  # otherwise two empty fields would pass


# --------------------------------------------------------------------------
# full_log_field and remove_shading
# --------------------------------------------------------------------------


def test_full_log_field_by_hand():
    # Kept values at voxels 0, 4, 8 of H (10 voxels) and W (9), and at 0, 4 of D (6).
    a = np.array([0.0, 4.0, 2.0])
    b = np.array([0.0, 8.0, 0.0])
    c = np.array([10.0, 14.0])
    kept = a[:, None, None] + b[None, :, None] + c[None, None, :]
    shading = hand_shading(np.stack([kept, -kept]), (10, 9, 6))

    full = full_log_field(shading)

    full_a = np.array([0, 1, 2, 3, 4, 3.5, 3, 2.5, 2, 2])  # voxel 9: held at the last value
    full_b = np.array([0, 2, 4, 6, 8, 6, 4, 2, 0])
    full_c = np.array([10, 11, 12, 13, 14, 14])
    expected = full_a[:, None, None] + full_b[None, :, None] + full_c[None, None, :]
    assert full.dtype == np.float32
    np.testing.assert_allclose(full[0], expected, atol=1e-6)
    np.testing.assert_allclose(full[1], -expected, atol=1e-6)


def test_remove_shading_divides_by_the_field():
    # One line of 5 voxels; the field rises from 1 to 2 and the first voxel is background.
    image = np.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=np.float32).reshape(1, 5, 1, 1)
    mask = np.array([False, True, True, True, True]).reshape(5, 1, 1)
    log_field = np.array([0.0, math.log(2.0)]).reshape(1, 2, 1, 1)

    out = remove_shading(image, hand_shading(log_field, (5, 1, 1)), mask)

    # brightness from the darkest brain voxel: 0, 1, 2, 4; divided by 2 ** (voxel / 4)
    divided = np.array([0 / 2**0.25, 1 / 2**0.5, 2 / 2**0.75, 4 / 2.0])
    expected = (divided - divided.mean()) / divided.std()
    assert out.dtype == np.float32
    assert out[0, 0, 0, 0] == 0.0
    np.testing.assert_allclose(out[0, 1:, 0, 0], expected, atol=1e-6)


def test_repaired_image_is_normalised_in_the_brain_and_zero_outside():
    brightness, mask, truth = make_scan((24, 20, 16))
    image = np.stack([shade(brightness, mask, truth * k) for k in (0.2, 0.5, 1.0, -1.0)])
    log_field = np.stack([truth[::4, ::4, ::4] * k for k in (1.0, 0.5, -0.5, 2.0)])

    out = remove_shading(image, hand_shading(log_field, (24, 20, 16)))  # mask from the image

    assert out.shape == image.shape
    assert np.all(out[:, ~mask] == 0)
    for channel in out:
        assert abs(channel[mask].mean()) < 1e-5
        assert channel[mask].std() == pytest.approx(1.0, abs=1e-5)


def test_wrong_shape_raises():
    shading = hand_shading(np.zeros((4, 2, 2, 2)), (8, 8, 8))
    with pytest.raises(ValueError, match="shape"):
        remove_shading(np.zeros((4, 8, 8, 9), dtype=np.float32), shading)
    with pytest.raises(ValueError, match="shape"):
        remove_shading(np.zeros((1, 8, 8, 8), dtype=np.float32), shading)


def test_save_and_load(tmp_path):
    log_field = np.random.default_rng(1).normal(0, 0.3, (4, 3, 2, 2)).astype(np.float32)
    shading = Shading(log_field, (10, 7, 5), (0.1, 0.25, 0.3, 0.05))
    path = tmp_path / "case.npz.tmp"

    save_shading(path, shading)
    loaded = load_shading(path)

    assert [p.name for p in tmp_path.iterdir()] == ["case.npz.tmp"]  # no ".npz" appended
    with np.load(path) as data:
        assert data["log_field"].dtype == np.float16
    assert loaded.log_field.dtype == np.float32
    np.testing.assert_array_equal(loaded.log_field, log_field.astype(np.float16))
    assert loaded.shape == (10, 7, 5)
    assert loaded.strength == (0.1, 0.25, 0.3, 0.05)


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------


def _assert_no_field(shading: Shading, channel: int) -> None:
    assert shading.strength[channel] == 0.0
    assert np.all(shading.log_field[channel] == 0)


def test_empty_brain():
    image = np.zeros((4, 16, 16, 16), dtype=np.float32)

    shading = estimate_shading(image)
    out = remove_shading(image, shading)

    for channel in range(4):
        _assert_no_field(shading, channel)
    np.testing.assert_array_equal(out, image)


def test_constant_channel():
    brightness, mask, truth = make_scan((24, 20, 16))
    image = np.stack([shade(brightness, mask, truth), np.where(mask, 1.5, 0.0)]).astype(np.float32)

    shading = estimate_shading(image, mask)
    out = remove_shading(image, shading, mask)

    _assert_no_field(shading, 1)
    assert np.isfinite(out).all()
    assert np.all(out[1] == 0)


@pytest.mark.parametrize(
    "shape",
    [
        (16, 16, 16),  # 4 x 4 x 4 = 64 voxels after shrinking, fewer than 100
        (48, 48, 4),  # 144 voxels, but only one voxel thick: ITK cannot take it
    ],
)
def test_too_little_data_gives_no_field(shape):
    ramp = np.linspace(1.0, 3.0, shape[0], dtype=np.float32)[:, None, None]
    noise = np.random.default_rng(2).normal(0, 0.1, shape)
    mask = np.ones(shape, dtype=bool)
    image = _zscore((ramp + noise).astype(np.float32), mask)[None]

    shading = estimate_shading(image, mask)

    _assert_no_field(shading, 0)
    np.testing.assert_allclose(remove_shading(image, shading, mask), image, atol=1e-5)


# --------------------------------------------------------------------------
# scripts/shading_fields.py
# --------------------------------------------------------------------------


@pytest.fixture
def script(monkeypatch):
    """The script with N4 replaced by a recorder: fast, and shows what N4 would be given."""
    module = load_script("shading_fields")
    module.calls = []

    def fake_estimate(image, mask):
        module.calls.append((image.copy(), mask.copy()))
        return Shading(np.zeros((4, 2, 2, 2), np.float32), (8, 8, 8), (0.1, 0.4, 0.2, 0.3))

    monkeypatch.setattr(module, "estimate_shading", fake_estimate)
    return module


def _write_cases(root, case_ids, splits_ids):
    images = {}
    for index, case_id in enumerate(case_ids):
        rng = np.random.default_rng(index)
        image = np.zeros((4, 8, 8, 8), dtype=np.float32)
        image[:, 1:7, 1:7, 1:7] = rng.normal(0, 1, (4, 6, 6, 6))
        (root / "prep" / case_id).mkdir(parents=True)
        np.save(root / "prep" / case_id / "image.npy", image)
        images[case_id] = image
    (root / "splits.yaml").write_text(yaml.safe_dump({"test": splits_ids}))
    return images


def _argv(root, *extra):
    return [
        "--prep",
        str(root / "prep"),
        "--splits",
        str(root / "splits.yaml"),
        "--out",
        str(root / "out"),
        "--conditions",
        "none:0",
        "bias:4",
        "--workers",
        "1",
        *extra,
    ]


def test_script_files_table_restart_and_ladder_image(tmp_path, script):
    images = _write_cases(tmp_path, ["case_b", "case_a"], ["case_b", "case_a"])
    out = tmp_path / "out"

    assert script.run(script.parse_args(_argv(tmp_path))) == 4

    for kind, level in (("none", 0), ("bias", 4)):
        for case_id in images:
            assert (out / kind / f"level{level}" / f"{case_id}.npz").is_file()
    assert not list(out.rglob("*.tmp"))
    with (out / "strength.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["kind"], r["level"], r["case_id"]) for r in rows] == [
        ("bias", "4", "case_a"),
        ("bias", "4", "case_b"),
        ("none", "0", "case_a"),
        ("none", "0", "case_b"),
    ]
    assert list(rows[0]) == ["case_id", "kind", "level", "t1", "t1ce", "t2", "flair", "strength"]
    assert [float(rows[0][k]) for k in ("t1", "t1ce", "t2", "flair")] == [0.1, 0.4, 0.2, 0.3]
    assert float(rows[0]["strength"]) == 0.4

    # What N4 was given: the clean image, then the ladder's bias:4 image, both with the clean mask.
    ladder = OmegaConf.load(script.LADDER_CONFIG).severity_ladder
    clean = images["case_b"]
    shaded = corrupt_image(
        clean,
        "bias",
        float(ladder.kinds.bias[3]),
        case_seed(int(ladder.base_seed), "case_b", "bias", 4),
    )
    assert len(script.calls) == 4
    np.testing.assert_array_equal(script.calls[0][0], clean)
    np.testing.assert_array_equal(script.calls[1][0], shaded)
    assert not np.allclose(shaded, clean, atol=0.05)
    np.testing.assert_array_equal(script.calls[1][1], brain_mask(clean))

    # A second call finds everything there.
    assert script.run(script.parse_args(_argv(tmp_path))) == 0
    assert len(script.calls) == 4

    # A cut-off file is made again, and only that one.
    damaged = out / "bias" / "level4" / "case_a.npz"
    damaged.write_bytes(damaged.read_bytes()[:40])
    assert script.run(script.parse_args(_argv(tmp_path))) == 1
    assert load_shading(damaged).scan_strength == 0.4


def test_script_finishes_the_other_cases_before_raising(tmp_path, script):
    _write_cases(tmp_path, ["case_a"], ["case_missing", "case_a"])

    with pytest.raises(RuntimeError, match="case_missing"):
        script.run(script.parse_args(_argv(tmp_path)))

    assert (tmp_path / "out" / "bias" / "level4" / "case_a.npz").is_file()
    assert (tmp_path / "out" / "strength.csv").is_file()


def test_script_limit_and_unknown_condition(tmp_path, script):
    _write_cases(tmp_path, ["case_b", "case_a"], ["case_b", "case_a"])
    assert script.run(script.parse_args(_argv(tmp_path, "--limit", "1"))) == 2
    assert not (tmp_path / "out" / "none" / "level0" / "case_a.npz").exists()

    for bad in ("bias:5", "bias:0", "none:1", "blur:2"):
        args = script.parse_args(_argv(tmp_path))
        args.conditions = [script.parse_condition(bad)]
        with pytest.raises(ValueError, match="no condition"):
            script.run(args)
