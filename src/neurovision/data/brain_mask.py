"""Brain masks for the clinical front end: one HD-BET pass, or several put together.

The front end removes the skull before the segmentation model sees a study. With one HD-BET
network on one sequence, that step also removed part of the tumour in about a quarter of 90 real
studies: a tumour that touches the brain surface looks like "not brain" on some sequences and like
brain on others. This module holds the ways of building the mask that were compared in
docs/research_docs/protocols/skull_strip_protocol.md. The study script and the tool both call it,
so the tool runs the code that was measured.

HD-BET is used through its own functions, one pass at a time. Its authors ask for heads in the
orientation of the MNI152 template (stored from back to front); the front end's volumes are stored
from front to back and nobody had turned them, so both ways can be asked for here.
`brainles_hd_bet` and `torch` are imported inside the functions that need them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEQUENCES: tuple[str, ...] = ("t1", "t1ce", "t2", "flair")

# Method -> the network passes it needs, as (sequence, HD-BET network 0..4).
METHOD_PASSES: dict[str, tuple[tuple[str, int], ...]] = {
    "t1ce": (("t1ce", 0),),
    "t1": (("t1", 0),),
    "flair": (("flair", 0),),
    "t1ce+t1": (("t1ce", 0), ("t1", 0)),
    "t1ce+flair": (("t1ce", 0), ("flair", 0)),
    "all_sequences": tuple((s, 0) for s in SEQUENCES),
    "t1ce_five_networks": tuple(("t1ce", k) for k in range(5)),
}


@dataclass(frozen=True)
class Candidate:
    """One way of making the mask that the study compares.

    Attributes:
        method: A key of `METHOD_PASSES`.
        to_template: Turn the head to the orientation of the MNI152 template for the network.
        mirroring: Average each network over the head and its seven mirror images, HD-BET's own
            default; eight times the work.
    """

    method: str
    to_template: bool = False
    mirroring: bool = False

    @property
    def n_passes(self) -> int:
        """How often a network looks at a head."""
        return len(METHOD_PASSES[self.method]) * (8 if self.mirroring else 1)


# The names used in the protocol and in its result tables: B1 to B7 as first written, T1 to T6 (the
# first six, turned) and B8 (what brainles does by default) from its Amendment 1.
CANDIDATES: dict[str, Candidate] = {
    **{f"B{i}": Candidate(m) for i, m in enumerate(METHOD_PASSES, start=1)},
    **{f"T{i}": Candidate(m, to_template=True) for i, m in enumerate([*METHOD_PASSES][:6], 1)},
    "B8": Candidate("t1ce_five_networks", mirroring=True),
}


def clean_union(masks: Sequence[np.ndarray]) -> np.ndarray:
    """Union of brain masks, holes filled, largest connected piece kept.

    Args:
        masks: Boolean arrays `(D, H, W)`.

    Returns:
        Boolean `(D, H, W)`.
    """
    from scipy import ndimage

    union = np.logical_or.reduce([np.asarray(m, dtype=bool) for m in masks])
    if not union.any():
        return union
    union = ndimage.binary_fill_holes(union)
    labels, n = ndimage.label(union)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0  # background
        union = labels == int(sizes.argmax())
    return union


def combine(method: str, passes: Mapping[str, np.ndarray], average: np.ndarray) -> np.ndarray:
    """The mask of one method, from the masks of its passes.

    Args:
        method: A key of `METHOD_PASSES`.
        passes: `{"t1ce_0": bool (D, H, W), ...}`, one mask per network pass.
        average: Mask from the averaged output of the T1CE passes; used only by
            `"t1ce_five_networks"`.

    Returns:
        Boolean `(D, H, W)`. A single pass is returned as HD-BET made it, without cleaning.

    Raises:
        ValueError: If `method` is unknown.
    """
    if method not in METHOD_PASSES:
        raise ValueError(f"unknown brain mask method {method!r}; known: {sorted(METHOD_PASSES)}")
    if method == "t1ce_five_networks":
        return average
    parts = [passes[f"{sequence}_{network}"] for sequence, network in METHOD_PASSES[method]]
    return parts[0] if len(parts) == 1 else clean_union(parts)


def _load_hd_bet(device: str) -> tuple[Any, Any, Any]:
    """HD-BET's own network and settings, as `brainles_hd_bet.run.run_hd_bet` builds them."""
    import importlib.util

    from brainles_hd_bet import run as hd

    from neurovision.inference.slab_conv import use_slab_convolutions

    spec = importlib.util.spec_from_file_location("cf", Path(hd.__file__).parent / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cf = module.config()
    net, _ = cf.get_network(cf.val_use_train_mode, None)
    if device == "cpu":
        # The whole head goes through the network at once. In slabs that takes 8 seconds and 3 GiB
        # on an M4, without them about 4 minutes of swapping; the output is bit-identical.
        use_slab_convolutions(net)
        return cf, net.cpu(), "cpu"
    return cf, net.cuda(0), 0


def _mask_on_file_grid(segmentation: np.ndarray, properties: dict[str, Any]) -> np.ndarray:
    """HD-BET's own export step without the file: resample, then NIfTI axis order (x, y, z)."""
    from brainles_hd_bet.data_loading import resize_segmentation

    size = np.array(properties["size"])[[2, 1, 0]]
    if np.any(np.array(segmentation.shape) != size):
        segmentation = resize_segmentation(segmentation, size, order=1)
    return np.asarray(segmentation).transpose(2, 1, 0) > 0


def _front_to_back(properties: Mapping[str, Any]) -> bool:
    """Whether a volume's second axis runs from the front of the head to its back.

    SimpleITK's direction matrix is row by row in LPS coordinates: entry 4 is the step along the
    patient's front-to-back axis when the second index grows. The template runs the other way.
    """
    return float(properties["direction"][4]) > 0


def brain_masks(
    files: Mapping[str, Path],
    methods: Sequence[str],
    device: str = "cpu",
    *,
    to_template: bool = False,
    mirroring: bool = False,
) -> dict[str, np.ndarray]:
    """Brain masks by one or more methods; a pass that several methods share runs once.

    Args:
        files: `{"t1": path, ...}`: volumes on one common grid, with their skull. Only the
            sequences that the methods use are read.
        methods: Keys of `METHOD_PASSES`.
        device: "cpu" or "cuda".
        to_template: See `Candidate`. A volume that is stored that way already is not turned.
        mirroring: See `Candidate`.

    Returns:
        method -> boolean mask on the files' grid, NIfTI axis order.

    Raises:
        ValueError: If a method is unknown.
    """
    unknown = [m for m in methods if m not in METHOD_PASSES]
    if unknown:
        raise ValueError(f"unknown brain mask method(s) {unknown}; known: {sorted(METHOD_PASSES)}")

    import torch
    from brainles_hd_bet.data_loading import load_and_preprocess
    from brainles_hd_bet.predict_case import predict_case_3D_net
    from brainles_hd_bet.utils import SetNetworkToVal, get_params_fname, maybe_download_parameters

    wanted = {p for m in methods for p in METHOD_PASSES[m]}
    cf, net, target = _load_hd_bet(device)
    loaded = {s: load_and_preprocess(str(files[s])) for s in sorted({s for s, _ in wanted})}
    masks: dict[str, np.ndarray] = {}
    total: np.ndarray | None = None  # softmax of the T1CE passes, summed
    for network in sorted({k for _, k in wanted}):
        maybe_download_parameters(network)
        net.load_state_dict(torch.load(get_params_fname(network), map_location="cpu"))
        net.eval()
        net.apply(SetNetworkToVal(False, False))
        for sequence in (s for s in SEQUENCES if (s, network) in wanted):
            data, properties = loaded[sequence]
            turn = to_template and _front_to_back(properties)
            _, _, softmax, _ = predict_case_3D_net(
                net, data[:, :, ::-1] if turn else data, mirroring, cf.val_num_repeats,
                cf.val_batch_size, cf.net_input_must_be_divisible_by, cf.val_min_size, target,
                cf.da_mirror_axes,
            )  # fmt: skip
            if turn:  # both arrays are (channel, z, y, x)
                softmax = softmax[:, :, ::-1]
            masks[f"{sequence}_{network}"] = _mask_on_file_grid(np.argmax(softmax, 0), properties)
            if sequence == "t1ce":
                total = softmax if total is None else total + softmax
    average = (
        np.zeros(0, dtype=bool)
        if total is None
        else _mask_on_file_grid(np.argmax(total, 0), loaded["t1ce"][1])
    )
    return {method: combine(method, masks, average) for method in methods}


def strip_and_normalise(image: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """What the front end does with one volume once it has a brain mask.

    brainles sets everything outside the mask to 0 and then maps the volume's minimum to 0 and its
    maximum to 1. (If interpolation left a negative value inside the brain, that moves the zero
    background up a little; the project's preprocessing then sees it as signal. Kept as it is,
    because every result was measured with it.)

    Args:
        image: One volume `(D, H, W)`.
        brain: Boolean mask of the same shape.

    Returns:
        float32 `(D, H, W)` in [0, 1]; all zeros if the masked volume is constant.
    """
    out = np.where(brain, image, 0).astype(np.float64)
    lo, hi = float(out.min()), float(out.max())
    if hi <= lo:
        return np.zeros(out.shape, dtype=np.float32)
    return np.clip((out - lo) / (hi - lo), 0, 1).astype(np.float32)


def inner_brain(tissue: np.ndarray, depth_mm: float) -> np.ndarray:
    """Atlas voxels that lie more than `depth_mm` inside the atlas brain.

    A registered study fills this region whatever its anatomy, so a brain mask that leaves part of
    it out has lost brain, tumour included.

    Args:
        tissue: Atlas tissue labels `(D, H, W)`, 0 outside the brain, 1 mm voxels.
        depth_mm: Distance from the atlas brain's surface.

    Returns:
        Boolean `(D, H, W)`.
    """
    from scipy import ndimage

    brain = ndimage.binary_fill_holes(np.asarray(tissue) > 0)
    return ndimage.distance_transform_edt(brain) > depth_mm


def inner_brain_missing(mask: np.ndarray, inner: np.ndarray) -> float:
    """Share of the atlas's inner brain that a brain mask leaves out, 0..1."""
    if mask.shape != inner.shape:
        raise ValueError(f"brain mask is {mask.shape}, atlas region is {inner.shape}")
    return float((inner & ~np.asarray(mask, dtype=bool)).sum() / inner.sum())


def signal_outside_ml(volume: np.ndarray, atlas_brain: np.ndarray, margin_mm: float = 5.0) -> float:
    """How much signal a registered volume has outside the atlas brain, in millilitres.

    A head has skin, fat, eyes and neck there, hundreds of millilitres. A study whose skull was
    already removed has next to nothing, and running HD-BET on it would cut into the brain.

    Args:
        volume: One registered volume `(D, H, W)` on the atlas grid, 1 mm voxels.
        atlas_brain: Boolean `(D, H, W)`, the atlas's brain.
        margin_mm: Signal this close to the atlas brain does not count: anatomies differ.

    Returns:
        Volume of the voxels brighter than 5% of the median brain voxel, outside the margin.

    Raises:
        ValueError: If the shapes differ.
    """
    from scipy import ndimage

    if volume.shape != atlas_brain.shape:
        raise ValueError(f"volume is {volume.shape}, atlas brain is {atlas_brain.shape}")
    brain = np.asarray(atlas_brain, dtype=bool)
    outside = ndimage.distance_transform_edt(~brain) > margin_mm
    return float((outside & _has_signal(volume, brain)).sum() / 1000.0)


def _has_signal(volume: np.ndarray, brain: np.ndarray | None = None) -> np.ndarray:
    """Voxels brighter than 5% of the median non-zero voxel (of `brain`, if given)."""
    positive = volume > 0
    inside = volume[positive if brain is None else positive & brain]
    if inside.size == 0:
        return np.zeros(volume.shape, dtype=bool)
    return volume > 0.05 * np.median(inside)


def own_outline(volumes: Mapping[str, np.ndarray]) -> np.ndarray:
    """Brain mask of a study whose skull is already gone: where any sequence has signal.

    Args:
        volumes: The registered sequences, all `(D, H, W)` on one grid, without a skull.

    Returns:
        Boolean `(D, H, W)`, holes filled, largest piece kept.
    """
    return clean_union([_has_signal(np.asarray(v)) for v in volumes.values()])
