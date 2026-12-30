"""Runs a trained nnU-Net on one preprocessed study inside this process, on a CPU if need be.

The evaluations ran nnU-Net's own command on a GPU, with files in between. The clinical tool has the
study in memory and often no GPU. Both use nnU-Net's own predictor (same windows, same weighting,
same mirroring), so the result is the same: on one BraTS case the largest probability difference to
the Kaggle GPU run was 0.002, and at most 3 voxels per region changed sides (2026-12-31).

nnunetv2 is imported only when a model is loaded; it is part of `requirements-clinical.txt` already,
through brainles-hd-bet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurovision.inference.slab_conv import use_slab_convolutions
from neurovision.utils.io import read_json

logger = logging.getLogger(__name__)

# The only label sets these models are trained with, in nnU-Net's channel order.
_REGIONS = ([1, 2, 3], [2, 3], [3])  # whole tumour, tumour core, enhancing tumour
_CAVITY = ([4], 4)  # a fourth region: the hole left by surgery
_TO_OURS = (2, 1, 0)  # nnU-Net's (WT, TC, ET) to this project's (ET, TC, WT)
_EPS = 1.0e-6


@dataclass(frozen=True)
class NnunetModel:
    """A loaded nnU-Net.

    Attributes:
        predictor: nnU-Net's `nnUNetPredictor`, initialised.
        n_channels: 3 (ET, TC, WT), or 4 with the resection cavity last.
    """

    predictor: Any
    n_channels: int


def count_channels(dataset_json: dict[str, Any]) -> int:
    """Checks that the model's outputs mean what this project assumes.

    Args:
        dataset_json: The model folder's parsed `dataset.json`.

    Returns:
        3 for whole tumour, core and enhancing tumour; 4 if a resection cavity follows.

    Raises:
        ValueError: For any other set or order of labels.
    """
    labels = dict(dataset_json.get("labels") or {})
    if labels.pop("background", None) != 0:
        raise ValueError(f"dataset.json: background must be label 0, got {labels}")
    regions = [list(v) if isinstance(v, (list, tuple)) else v for v in labels.values()]
    order = list(dataset_json.get("regions_class_order") or [])
    if regions[:3] == list(_REGIONS):
        if len(regions) == 3 and order == [1, 2, 3]:
            return 3
        if len(regions) == 4 and regions[3] in _CAVITY and order == [1, 2, 3, 4]:
            return 4
    raise ValueError(f"dataset.json: unknown regions {regions} painted in the order {order}")


def load_nnunet(
    model_folder: Path,
    device: torch.device,
    checkpoint_name: str = "checkpoint_final.pth",
    fold: str = "all",
    mirroring: bool = True,
) -> NnunetModel:
    """Loads a trained nnU-Net for `predict_logits`.

    Args:
        model_folder: The folder holding `plans.json`, `dataset.json` and `fold_<fold>/`.
        device: Where to run. On a CPU the 3D convolutions are computed in slabs, because a 128^3
            window otherwise needs more memory than a 16 GB computer has.
        checkpoint_name: File inside the fold's folder.
        fold: Which fold.
        mirroring: Average over mirrored copies, as in every evaluation of this project. It takes
            eight times as long (201 s against 24 s for one study on an M4).

    Returns:
        The model.

    Raises:
        FileNotFoundError: If the checkpoint is missing.
        ValueError: If the outputs are not the regions this project uses.
    """
    checkpoint = model_folder / f"fold_{fold}" / checkpoint_name
    if not checkpoint.is_file():
        raise FileNotFoundError(f"no nnU-Net checkpoint at {checkpoint}")
    n_channels = count_channels(read_json(model_folder / "dataset.json"))

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=mirroring,
        perform_everything_on_device=device.type == "cuda",
        device=device,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_folder), use_folds=(fold,), checkpoint_name=checkpoint_name
    )
    if device.type == "cpu":
        use_slab_convolutions(predictor.network)
    logger.info("loaded nnU-Net %s (%d outputs, mirroring %s)", checkpoint, n_channels, mirroring)
    return NnunetModel(predictor=predictor, n_channels=n_channels)


def predict_logits(model: NnunetModel, image: np.ndarray) -> np.ndarray:
    """Segments one study.

    Args:
        model: From `load_nnunet`.
        image: The preprocessed study at 1 mm, `(4, D, H, W)`, channels (T1, T1CE, T2, FLAIR).

    Returns:
        Logits on the same grid, float16, `(3 or 4, D, H, W)`, channels (ET, TC, WT) and then the
        cavity if the model has one: the form in which every model's result is saved here.

    Raises:
        ValueError: If the image has another shape, or the result is not finite.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError(f"expected (4, D, H, W), got {image.shape}")
    # nnU-Net was trained on arrays in SimpleITK's axis order, which is ours reversed.
    _, probabilities = model.predictor.predict_single_npy_array(
        image.transpose(0, 3, 2, 1), {"spacing": [1.0, 1.0, 1.0]}, None, None, True
    )
    probabilities = np.asarray(probabilities, dtype=np.float32).transpose(0, 3, 2, 1)
    expected = (model.n_channels, *image.shape[1:])
    if probabilities.shape != expected:
        raise ValueError(f"nnU-Net returned {probabilities.shape}, expected {expected}")
    order = [*_TO_OURS, *range(3, model.n_channels)]
    p = np.clip(probabilities[order], np.float32(_EPS), np.float32(1.0) - np.float32(_EPS))
    logits = (np.log(p) - np.log1p(-p)).astype(np.float16)  # cast last: 1 - 1e-6 is 1.0 in fp16
    if not np.isfinite(logits).all():
        raise ValueError("nnU-Net returned values that are not finite")
    return logits
