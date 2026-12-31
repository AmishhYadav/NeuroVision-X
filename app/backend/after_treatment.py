"""The second model: an nnU-Net for scans taken after surgery or radiotherapy.

The deployed `neurovision` model learned only from scans before surgery, so a study marked as
already treated is refused. With `clinical.after_treatment.enabled` such a study goes to a
second model instead. This module holds what is different for it: whether it can be run, what
the gate may consult, its volume ranges and its resection cavity. `clinical_jobs.py` calls
these from the ordinary pipeline.

Nothing about the second model's accuracy is written here: none of it is known yet.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import logging
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from neurovision.inference.gatekeeper import Decision, GateDecision, SignalVerdict
from neurovision.inference.nnunet_model import count_channels
from neurovision.reporting.clinical_block import (
    ADULTS_AGE_UNKNOWN_REASON,
    ADULTS_ONLY_REASON,
    VolumeIntervals,
    ratio_volume_intervals,
)
from neurovision.utils.io import read_json
from neurovision.utils.provenance import file_sha256

from . import inference
from .config import REPO_ROOT, Settings

logger = logging.getLogger(__name__)

# nnU-Net's own window overlap (`nnunet_model.load_nnunet` uses tile_step_size 0.5).
NNUNET_OVERLAP = 0.5

NOT_AVAILABLE_MESSAGE = "Not available for scans after treatment."

_NO_RANGE_YET_REASON = "No volume range has been set for scans after treatment yet."

# Signals measured or fitted for `neurovision` only, and the treatment question,
# which this model is here to take.
_NOT_FOR_THIS_MODEL = (
    "predicted_dice",
    "conformal_band",
    "ood_score",
    "uneven_brightness",
    "prior_treatment",
)


def resolve_path(value: object) -> Path:
    """A path from the config; a relative one is taken from the repository."""
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def _nnunet_installed() -> bool:
    return importlib.util.find_spec("nnunetv2") is not None


def unusable_reason(at_cfg: Any, reserved_name: str) -> str | None:
    """Why the configured second model cannot be run, or `None` if it can.

    Args:
        at_cfg: `cfg.clinical.after_treatment`.
        reserved_name: The other model's name, which this one must not take: both
            write their results under their own name.

    Returns:
        A few plain words for the end of a sentence. Never a path: the text is shown
        to the user and goes into the export.
    """
    name = str(at_cfg.model)
    if name == reserved_name or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        return "its name in the configuration cannot be used"
    if not _nnunet_installed():
        return "the nnunetv2 package is not installed"
    folder = resolve_path(at_cfg.model_folder)
    if not folder.is_dir():
        return "its folder is missing"
    if not (folder / "plans.json").is_file() or not (folder / "dataset.json").is_file():
        return "its folder is incomplete"
    checkpoint = inference.nnunet_checkpoint_path(folder)
    if not checkpoint.is_file():
        return "its weights file is missing"
    expected = str(at_cfg.checkpoint_sha256 or "").strip().lower()
    if not expected:
        return "no checksum is set for its weights"
    try:
        if file_sha256(checkpoint) != expected:
            return "its weights file is not the one named in the configuration"
        count_channels(read_json(folder / "dataset.json"))
    except (OSError, ValueError):
        logger.warning("The model folder %s could not be read.", folder, exc_info=True)
        return "its files cannot be read or do not describe the expected outputs"
    return None


def gate_config(cfg: Any) -> Any:
    """A copy of the config in which the gate consults only what holds for this model.

    A numeric signal that is enabled but not measured REFUSES the study
    (`gatekeeper._judge_region_signal`), so the signals that do not exist for this
    model have to be switched off, not just left empty.

    Args:
        cfg: The composed clinical config. Not changed.

    Returns:
        The copy.
    """
    changed = copy.deepcopy(cfg)
    gate = changed.clinical.gatekeeper
    gate.enabled_signals = [s for s in gate.enabled_signals if s not in _NOT_FOR_THIS_MODEL]
    gate.thresholds = None  # no numeric signal is left to compare with one
    return changed


def with_notice(decision: GateDecision, notice: str) -> GateDecision:
    """Adds the after-treatment notice to a decision made under `gate_config`.

    Args:
        decision: The gate's decision on the remaining signals.
        notice: `cfg.clinical.after_treatment.notice`.

    Returns:
        The decision with the notice as the `prior_treatment` caution. It is never
        better than caution, and a refusal stays a refusal.
    """

    def _reword(verdict: SignalVerdict) -> SignalVerdict:
        if verdict.signal == "prior_treatment":
            return SignalVerdict(
                signal="prior_treatment",
                decision=Decision.PROCEED_WITH_CAUTION,
                available=True,
                enabled=True,
                message=" ".join(str(notice).split()),
                detail={"answer": "yes"},
            )
        if verdict.signal in _NOT_FOR_THIS_MODEL:
            return dataclasses.replace(verdict, message=NOT_AVAILABLE_MESSAGE)
        return verdict

    overall = decision.decision
    if overall is not Decision.REFUSE:
        overall = Decision.PROCEED_WITH_CAUTION
    return GateDecision(decision=overall, verdicts=tuple(_reword(v) for v in decision.verdicts))


def volume_ranges(
    at_cfg: Any,
    settings: Settings,
    reported_mm3: Mapping[str, float],
    age_years: float | None,
    adult_age: float,
) -> tuple[VolumeIntervals | None, str | None]:
    """This model's volume ranges, or the reason there are none.

    Independent of `clinical.volume_interval`, which belongs to `neurovision`.

    Args:
        at_cfg: `cfg.clinical.after_treatment`.
        settings: The job's segmentation settings (model name, weights, overlap).
        reported_mm3: region -> reported volume.
        age_years: The age the gate judged, or `None`.
        adult_age: The youngest age the tool accepts.

    Returns:
        `(intervals, None)` or `(None, reason)`.

    Raises:
        OSError, KeyError, ValueError: If the fits file is there but malformed.
    """
    if age_years is None:
        return None, ADULTS_AGE_UNKNOWN_REASON
    if age_years < adult_age:
        return None, ADULTS_ONLY_REASON
    path = None if at_cfg.fits is None else resolve_path(at_cfg.fits)
    if path is None or not path.is_file():
        logger.warning("No volume-range file for the after-treatment model at %s.", path)
        return None, _NO_RANGE_YET_REASON
    fits = json.loads(path.read_text(encoding="utf-8"))
    matches = (
        fits["model"] == settings.experiment
        and fits["checkpoint_sha256"] == file_sha256(settings.checkpoint)
        and math.isclose(float(fits["window_overlap"]), float(settings.demo_overlap))
        # The ranges were set on mirrored predictions; without mirroring the masks differ.
        and bool(at_cfg.mirroring)
    )
    if not matches:
        return None, "The volume range was set for another version or setting of the model."
    return ratio_volume_intervals(reported_mm3, fits), None


def cavity_volume_mm3(settings: Settings, case_id: str, voxel_mm3: float) -> float | None:
    """The resection cavity's volume, or `None` if the model gave no cavity mask."""
    path = inference.cached_cavity_path(settings, case_id)
    if not path.is_file():
        return None
    return float(np.count_nonzero(np.load(path))) * voxel_mm3
