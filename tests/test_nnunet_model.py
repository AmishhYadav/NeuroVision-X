"""Tests for neurovision.inference.nnunet_model: axis and channel order, and one real network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from neurovision.inference.nnunet_model import (
    NnunetModel,
    count_channels,
    load_nnunet,
    predict_logits,
)

LABELS = {
    "background": 0,
    "whole tumor": [1, 2, 3],
    "tumor core": [2, 3],
    "enhancing tumor": [3],
}


def dataset(cavity: bool = False) -> dict:
    labels = {**LABELS, "resection cavity": [4]} if cavity else dict(LABELS)
    return {
        "channel_names": {"0": "T1", "1": "T1ce", "2": "T2", "3": "Flair"},
        "labels": labels,
        "regions_class_order": [1, 2, 3, 4] if cavity else [1, 2, 3],
        "file_ending": ".nii",
        "numTraining": 1,
    }


def test_count_channels_accepts_only_the_two_known_models() -> None:
    assert (count_channels(dataset()), count_channels(dataset(cavity=True))) == (3, 4)
    swapped = dataset()
    swapped["labels"]["tumor core"] = [1, 3]  # BraTS's own numbering, not ours
    wrong_order = dataset() | {"regions_class_order": [2, 1, 3]}
    no_background = dataset()
    del no_background["labels"]["background"]
    for bad in (swapped, wrong_order, no_background, {}):
        with pytest.raises(ValueError, match="dataset.json"):
            count_channels(bad)


class EchoPredictor:
    """Returns, per output channel, a probability taken from the image it was given."""

    def __init__(self, n_channels: int) -> None:
        self.n_channels = n_channels

    def predict_single_npy_array(self, image, properties, *_):
        assert properties == {"spacing": [1.0, 1.0, 1.0]} and image.dtype == np.float32
        return None, np.stack([image[c] for c in range(self.n_channels)])


@pytest.mark.parametrize("n_channels", [3, 4])
def test_axes_and_channels_come_back_in_our_order(n_channels: int) -> None:
    rng = np.random.default_rng(0)
    image = rng.uniform(0.1, 0.9, size=(4, 3, 4, 5))
    logits = predict_logits(NnunetModel(EchoPredictor(n_channels), n_channels), image)
    assert logits.shape == (n_channels, 3, 4, 5) and logits.dtype == np.float16
    back = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    # nnU-Net's channel 0 is whole tumour, which is our channel 2; every voxel stays in place.
    for ours, theirs in {0: 2, 1: 1, 2: 0, 3: 3}.items():
        if ours < n_channels:
            np.testing.assert_allclose(back[ours], image[theirs], atol=1e-3)


def test_certain_probabilities_stay_finite_and_bad_ones_raise() -> None:
    image = np.zeros((4, 2, 2, 2))
    image[0] = 1.0  # probability exactly 1 for one channel, 0 for the others
    logits = predict_logits(NnunetModel(EchoPredictor(3), 3), image)
    assert np.isfinite(logits).all() and logits.max() > 13 and logits.min() < -13
    with pytest.raises(ValueError, match="not finite"):
        predict_logits(NnunetModel(EchoPredictor(3), 3), np.full((4, 2, 2, 2), np.nan))
    with pytest.raises(ValueError, match="expected"):
        predict_logits(NnunetModel(EchoPredictor(3), 3), np.zeros((3, 2, 2, 2)))


def tiny_model_folder(root: Path) -> Path:
    """A real, untrained nnU-Net folder with a two-stage network and 16^3 windows."""
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    norm = "torch.nn.modules.instancenorm.InstanceNorm3d"
    arch = {
        "n_stages": 2,
        "features_per_stage": [4, 8],
        "conv_op": "torch.nn.modules.conv.Conv3d",
        "kernel_sizes": [[3, 3, 3], [3, 3, 3]],
        "strides": [[1, 1, 1], [2, 2, 2]],
        "n_conv_per_stage": [1, 1],
        "n_conv_per_stage_decoder": [1],
        "conv_bias": True,
        "norm_op": norm,
        "norm_op_kwargs": {"eps": 1e-5, "affine": True},
        "dropout_op": None,
        "dropout_op_kwargs": None,
        "nonlin": "torch.nn.LeakyReLU",
        "nonlin_kwargs": {"inplace": True},
    }
    name = "dynamic_network_architectures.architectures.unet.PlainConvUNet"
    needs_import = ["conv_op", "norm_op", "dropout_op", "nonlin"]
    resample = {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None}
    configuration = {
        "data_identifier": "tiny",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 2,
        "patch_size": [16, 16, 16],
        "spacing": [1.0, 1.0, 1.0],
        "normalization_schemes": ["ZScoreNormalization"] * 4,
        "use_mask_for_norm": [True] * 4,
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_seg": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": resample,
        "resampling_fn_seg_kwargs": {**resample, "is_seg": True, "order": 1},
        "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
        "resampling_fn_probabilities_kwargs": {**resample, "order": 1},
        "architecture": {
            "network_class_name": name,
            "arch_kwargs": arch,
            "_kw_requires_import": needs_import,
        },
        "batch_dice": False,
    }
    plans = {
        "dataset_name": "Dataset999_Tiny",
        "plans_name": "nnUNetPlans",
        "transpose_forward": [0, 1, 2],
        "transpose_backward": [0, 1, 2],
        "image_reader_writer": "SimpleITKIO",
        "configurations": {"3d_fullres": configuration},
        "foreground_intensity_properties_per_channel": {str(c): {} for c in range(4)},
        "label_manager": "LabelManager",
    }
    torch.manual_seed(0)
    network = get_network_from_plans(
        name, arch, needs_import, 4, 3, allow_init=False, deep_supervision=True
    )
    (root / "fold_all").mkdir(parents=True)
    (root / "plans.json").write_text(json.dumps(plans))
    (root / "dataset.json").write_text(json.dumps(dataset()))
    torch.save(
        {
            "network_weights": network.state_dict(),
            "trainer_name": "nnUNetTrainer",
            "init_args": {"configuration": "3d_fullres"},
            "inference_allowed_mirroring_axes": (0, 1, 2),
        },
        root / "fold_all" / "checkpoint_final.pth",
    )
    return root


def test_a_real_network_runs_on_the_cpu(tmp_path: Path) -> None:
    pytest.importorskip("nnunetv2")
    with pytest.raises(FileNotFoundError):
        load_nnunet(tmp_path / "nothing", torch.device("cpu"))
    folder = tiny_model_folder(tmp_path / "model")
    image = np.random.default_rng(1).normal(size=(4, 18, 20, 23)).astype(np.float32)
    plain = predict_logits(load_nnunet(folder, torch.device("cpu"), mirroring=False), image)
    mirrored = predict_logits(load_nnunet(folder, torch.device("cpu")), image)
    assert plain.shape == mirrored.shape == (3, 18, 20, 23)
    assert not np.array_equal(plain, mirrored)
    # A study of exactly one window: averaging over all mirrorings makes the result follow a
    # mirrored study. (With several windows it would not: nnU-Net's weighting is off-centre. Near
    # the corners its half-precision weights are too small to divide by, so only the middle counts.)
    one = image[:, :16, :16, :16]
    model = load_nnunet(folder, torch.device("cpu"))
    middle = (slice(None), *[slice(4, 12)] * 3)
    flipped = predict_logits(model, one[:, ::-1].copy())[:, ::-1]
    np.testing.assert_allclose(flipped[middle], predict_logits(model, one)[middle], atol=2e-2)
