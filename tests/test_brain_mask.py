"""Tests for neurovision.data.brain_mask on tiny arrays. HD-BET itself is replaced by a stand-in."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from neurovision.data import brain_mask as bm


def _box(shape: tuple[int, ...], *spans: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    out[tuple(slice(a, b) for a, b in spans)] = True
    return out


def test_union_fills_holes_and_keeps_the_largest_piece() -> None:
    shape = (9, 9, 9)
    shell = _box(shape, (1, 7), (1, 7), (1, 7)) & ~_box(shape, (3, 5), (3, 5), (3, 5))
    crumb = _box(shape, (8, 9), (8, 9), (8, 9))
    out = bm.clean_union([shell, crumb])
    np.testing.assert_array_equal(out, _box(shape, (1, 7), (1, 7), (1, 7)))
    assert not bm.clean_union([np.zeros(shape, dtype=bool)]).any()


def test_methods_follow_the_protocol() -> None:
    shape = (6, 6, 6)
    parts = {
        "t1ce_0": _box(shape, (0, 2), (0, 6), (0, 6)),
        "t1_0": _box(shape, (0, 3), (0, 6), (0, 6)),
        "flair_0": _box(shape, (0, 4), (0, 6), (0, 6)),
        "t2_0": _box(shape, (0, 5), (0, 6), (0, 6)),
    }
    average = _box(shape, (0, 1), (0, 6), (0, 6))
    depth = {
        name: int(bm.combine(method, parts, average).sum()) // 36
        for name, method in bm.CANDIDATES.items()
    }
    assert depth == {"B1": 2, "B2": 3, "B3": 4, "B4": 3, "B5": 4, "B6": 5, "B7": 1}
    assert bm.CANDIDATES["B1"] == "t1ce"  # today's mask
    with pytest.raises(ValueError, match="unknown brain mask method"):
        bm.combine("t9", parts, average)


def test_strip_and_normalise() -> None:
    image = np.array([[[2.0, 4.0, 8.0]]])
    brain = np.array([[[False, True, True]]])
    np.testing.assert_allclose(bm.strip_and_normalise(image, brain), [[[0.0, 0.5, 1.0]]])
    assert not bm.strip_and_normalise(image, np.zeros_like(brain)).any()


def test_inner_brain_and_what_a_mask_leaves_out() -> None:
    tissue = np.zeros((21, 21, 21), dtype=np.uint8)
    tissue[2:19, 2:19, 2:19] = 2
    tissue[10, 10, 10] = 0  # a hole in the atlas labels is still brain
    inner = bm.inner_brain(tissue, depth_mm=5.0)
    # Voxel 2 is 1 mm from the outside, so depth over 5 mm starts at voxel 7: 7..13, 7 a side.
    np.testing.assert_array_equal(inner, _box(tissue.shape, (7, 14), (7, 14), (7, 14)))
    mask = _box(tissue.shape, (0, 21), (0, 21), (8, 21))  # loses one of the seven layers
    assert bm.inner_brain_missing(mask, inner) == pytest.approx(1 / 7)
    assert bm.inner_brain_missing(np.ones_like(mask), inner) == 0.0
    with pytest.raises(ValueError, match="atlas region"):
        bm.inner_brain_missing(mask[:5], inner)


def _fake_hd_bet(monkeypatch: pytest.MonkeyPatch, volumes: dict[str, np.ndarray]) -> list[tuple]:
    """HD-BET whose "network k" calls brain what is above k; records every pass."""
    passes: list[tuple[str, int]] = []
    state = {"network": -1}

    class _Net:
        def cpu(self) -> _Net:
            return self

        def load_state_dict(self, weights: int) -> None:
            state["network"] = weights

        def eval(self) -> None: ...

        def apply(self, _: object) -> None: ...

    def _predict(net: object, data: tuple[str, np.ndarray], *_: object) -> tuple:
        sequence, volume = data
        passes.append((sequence, state["network"]))
        above = np.clip(volume - state["network"], 0, 1)
        return None, None, np.stack([1 - above, above]), None

    config = SimpleNamespace(
        val_use_train_mode=False, val_num_repeats=1, val_batch_size=1, val_min_size=None,
        net_input_must_be_divisible_by=1, da_mirror_axes=(), get_network=lambda *_: (_Net(), None),
    )  # fmt: skip
    monkeypatch.setattr(bm, "_load_hd_bet", lambda device: (config, _Net(), device))

    def _load(path: str) -> tuple:
        volume = volumes[Path(path).stem]
        return (Path(path).stem, volume.transpose(2, 1, 0)), {"size": volume.shape}

    modules = {
        "brainles_hd_bet": {},
        "brainles_hd_bet.data_loading": {
            "load_and_preprocess": _load,
            "resize_segmentation": lambda *a, **k: pytest.fail("the grids are equal"),
        },
        "brainles_hd_bet.predict_case": {"predict_case_3D_net": _predict},
        "brainles_hd_bet.utils": {
            "SetNetworkToVal": lambda *_: None,
            "get_params_fname": lambda k: k,
            "maybe_download_parameters": lambda k: None,
        },
    }
    for name, content in modules.items():
        module = ModuleType(name)
        module.__dict__.update(content)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("torch.load", lambda k, map_location=None: k)
    return passes


def test_brain_masks_runs_only_the_passes_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    shape = (4, 5, 6)
    volumes = {s: np.zeros(shape) for s in bm.SEQUENCES}
    volumes["t1ce"][:2] = 1.0
    volumes["t1"][:3] = 1.0
    passes = _fake_hd_bet(monkeypatch, volumes)
    files = {s: Path(f"/x/{s}.nii") for s in bm.SEQUENCES}

    out = bm.brain_masks(files, ["t1ce"])
    np.testing.assert_array_equal(out["t1ce"], volumes["t1ce"] > 0)  # axes come back in file order
    assert passes == [("t1ce", 0)]

    passes.clear()
    both = bm.brain_masks(files, ["t1ce", "t1ce+t1"])["t1ce+t1"]
    np.testing.assert_array_equal(both, volumes["t1"] > 0)
    assert sorted(passes) == [("t1", 0), ("t1ce", 0)]  # the shared pass ran once

    passes.clear()
    with pytest.raises(ValueError, match="unknown brain mask method"):
        bm.brain_masks(files, ["t1ce", "nope"])
    assert passes == []


def test_five_networks_are_averaged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Network k says brain where the volume is above k: 2.4 convinces networks 0 and 1 fully and
    # network 2 by 0.4, so the mean is 0.48 (not brain); 2.6 gives 0.52 (brain).
    volume = np.array([[[2.4, 2.6]]])
    passes = _fake_hd_bet(monkeypatch, {"t1ce": volume})
    out = bm.brain_masks({"t1ce": Path("/x/t1ce.nii")}, ["t1ce_five_networks"])
    assert out["t1ce_five_networks"].tolist() == [[[False, True]]]
    assert passes == [("t1ce", k) for k in range(5)]
