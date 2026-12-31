"""Severity-ladder driver (MasterPlan W3.2): graded image corruptions, three models, small outputs.

Protocol: `docs/research_docs/preregistrations/preregistration_severity_ladder.md` (binding; read it
first). The 189 BraTS test cases get one of five deterministic corruptions (`thick_slice`,
`rician`, `bias`, `gamma`, `motion`) at four severities, plus the clean image (level 0). Each
(model, corruption, level) condition is segmented and only SMALL per-case results are saved --
never a volume. Corrupted volumes are regenerated from `case_seed(base_seed, case_id, kind,
level)` every time; the only corrupted voxels that ever touch disk are the transient inputs
nnU-Net needs, deleted before the shard ends.

Work unit = SHARD = (model, kind, level). Level 0 (clean) is run once per model as kind "none".
Shard order: every model's level-0 shard first (the bridge), then by kind, level, model. A shard
writes, under `<out_dir>/<model>/<kind>/level<k>/`:

    per_case.csv         metrics, volumes, entropy, gate signals, seconds per case
    curves.npz           per-case |G \\ M(tau)|, |G|, |M(tau)| on the conformal v2 grid, in
    curves_manifest.json exactly the format `conformal.load_curves_npz` reads
    ood_features.csv     the 46 input-statistics features of the (corrupted) image
    shard_meta.json      what was run (case ids, seed, severity, hash of the weights)
    masks/<case>.npz     only with save_masks=true: the class map as shown, and before small
                         pieces are removed (`shown`, `raw`; uint8, the prepared case's frame)
    DONE                 written last

A shard is built in `<shard>.partial/` and renamed into place only when complete, so a session
kill at any moment leaves either a finished shard or no shard. A shard with `DONE` is skipped on
the next run (resume). `max_hours` is checked between chunks of cases; when it is exhausted the
shard in progress is discarded (never half-written), the run logs it and exits 0.

Bridge: after a model's level-0 shard, its per-case Dice is compared with the reference per-case
metrics of the clean test evaluation. A mean absolute difference above `bridge_tol` in any region
logs `NVX_BRIDGE: FAIL` and no corrupted shard runs for that model.

Gate signals saved per case (the gate's DECISION is applied offline, never here):
`predicted_dice_<R>` (QC model, on the model's own deployed mask and the CORRUPTED image channel),
`conformal_band_<R>` (mask inflation at the model's fitted conformal threshold), and mean
foreground entropy. Not computed here: `input_qc` (needs DICOM-stage volume info), `intended_use`
(needs patient age), and the OOD score (needs the frozen OOD model; features are saved instead).

Another cohort, uncorrupted: with `clean_only=true` only the level-0 shards run, on whatever
`prep_dir` and `splits_path` name, and a model may have `reference_metrics: null` (nothing exists
yet to compare a new cohort with; the log then says `NVX_BRIDGE: NONE`). If a case folder holds
`cavity.npy` (resection cavity, 0/1, scans after surgery), the row also says how many of its
voxels the model calls tumour. A model with a fourth output predicts the cavity itself.

Uneven brightness removed first (`shading_protocol.md`): with `shading_dir` set, every image is
divided by the field that `scripts/shading_fields.py` saved for it before a model sees it. These
are not the published clean runs, so a model may have `reference_metrics: null` here too.

Machine-greppable log lines: `NVX_SHARD_DONE model kind level n s_per_case`,
`NVX_BRIDGE: PASS|FAIL|NONE`, `NVX_BUDGET_EXHAUSTED`, `NVX_RUN_COMPLETE`.

Example:

    python scripts/severity_ladder.py analysis.severity_ladder.probe=true
    python scripts/severity_ladder.py analysis.severity_ladder.models_to_run=[neurovision]
"""

from __future__ import annotations

import functools
import importlib.util
import logging
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from neurovision.analysis.detection import case_entropy_scalars
from neurovision.analysis.gatekeeper_calibration import (
    case_conformal_band_widths,
    resolve_fitted_thresholds,
)
from neurovision.analysis.ood import extract_features
from neurovision.analysis.qc_inference import CaseArrays, entropy_from_logits, pack_sample
from neurovision.data.corruptions import KINDS, brain_mask, case_seed, corrupt_image
from neurovision.data.dataset import load_splits
from neurovision.data.shading import load_shading, remove_shading
from neurovision.data.transforms import REGION_NAMES
from neurovision.inference.postprocess import postprocess_logits, regions_to_classes
from neurovision.inference.sliding_window import sliding_window_predict
from neurovision.metrics.segmentation import classes_to_regions, compute_case_metrics
from neurovision.models.qc import build_segqc, predicted_dice
from neurovision.training.checkpoint import load_checkpoint
from neurovision.uncertainty.conformal import EXTENDED_THRESHOLDS, case_loss_curve
from neurovision.utils.device import get_device
from neurovision.utils.io import ensure_dir, read_json, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.provenance import file_sha256
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_SCRIPTS_DIR = Path(__file__).resolve().parent
# Relative to this file so the script works from any cwd and on any machine.
_CONFIG_DIR = str(_SCRIPTS_DIR.parent / "configs")

_N_CHANNELS = 4  # image.npy channels: t1, t1ce, t2, flair
# log(1e-6 / (1 - 1e-6)): the lowest logit the nnU-Net export writes, "certainly not tumour".
_NO_TUMOUR_LOGIT = -13.8155
DONE_MARKER = "DONE"
_PARTIAL_SUFFIX = ".partial"


def _load_sibling(name: str) -> ModuleType:
    """Loads `scripts/<name>.py` by path (scripts/ is not a package), reusing a loaded copy.

    Registered as `<name>_script`, the same key `tests/script_loader.load_script` uses, so the
    script and its tests share ONE module object.
    """
    key = f"{name}_script"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _SCRIPTS_DIR / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError(f"severity_ladder: cannot import scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


# Reused, not re-implemented: model building + checkpoint loading (evaluate.py), the curves.npz
# writer / manifest (conformal.py), and the nnU-Net glue (nnunet_predict_probs.py).
_EVAL = _load_sibling("evaluate")
_CONFORMAL = _load_sibling("conformal")
_NNUNET = _load_sibling("nnunet_predict_probs")


class BudgetExhausted(Exception):
    """Raised between chunks when the wall-clock budget (`max_hours`) has run out."""


# ---------------------------------------------------------------------------
# Plan: which shards, in which order
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Shard:
    """One (model, kind, level) work unit.

    Attributes:
        model: Model name (key of `severity_ladder.models`).
        kind: Corruption kind, or `"none"` for the clean level 0.
        level_index: 0 for clean, else 1..N (position in the kind's severity list; this is the
            number fed to `case_seed`, so it must not change when a level is skipped).
        severity: Kind-specific severity (see `corrupt_image`); 0.0 for clean.
    """

    model: str
    kind: str
    level_index: int
    severity: float

    @property
    def rel_dir(self) -> Path:
        """`<model>/<kind>/level<k>`, relative to the output root."""
        return Path(self.model) / self.kind / f"level{self.level_index}"


def plan_shards(sl_cfg: Mapping[str, Any], models: Sequence[str]) -> list[Shard]:
    """Lists every shard in run order: all level-0 shards first, then kind -> level -> model.

    Level 0 goes first for every model because it is the bridge: a model whose clean numbers do
    not reproduce must be caught before any corrupted number is produced.

    Args:
        sl_cfg: The `severity_ladder` config block (reads `kinds`, `skip_levels`,
            `skip_model_kinds`, `clean_only`).
        models: Model names to plan for, in order.

    Returns:
        Shards in run order.

    Raises:
        ValueError: A configured kind is not a known corruption.
    """
    shards = [Shard(m, "none", 0, 0.0) for m in models]
    if sl_cfg.get("clean_only", False):
        return shards
    skip_levels = {int(k) for k in sl_cfg.get("skip_levels") or []}
    skip_model_kinds = {m: set(v) for m, v in (sl_cfg.get("skip_model_kinds") or {}).items()}
    for kind, severities in sl_cfg["kinds"].items():
        if kind not in KINDS or kind == "none":
            raise ValueError(f"severity_ladder.kinds has unknown kind {kind!r}; valid: {KINDS}.")
        for i, severity in enumerate(severities, start=1):
            if i in skip_levels:
                continue
            for m in models:
                if kind in skip_model_kinds.get(m, set()):
                    continue
                shards.append(Shard(m, kind, i, float(severity)))
    return shards


# ---------------------------------------------------------------------------
# Backends: corrupted image(s) in, logits out
# ---------------------------------------------------------------------------


# Keys of the reference eval config that decide what the network is and how logits are made.
_REF_DATA_KEYS = ("patch_size", "in_channels", "num_classes", "regions", "modalities")
# Sliding-window settings that change the OUTPUT (sw_batch_size only changes memory, so it is
# not here and stays whatever the run says).
_REF_SW_OUTPUT_KEYS = ("roi_size", "overlap", "mode")


def build_inhouse_cfg(cfg: DictConfig, eval_config: Path) -> DictConfig:
    """Returns `cfg` with the network and inference path taken from a reference eval config.

    WHY: the two in-house models were trained and evaluated at 64^3 patches (their experiment
    config sets `data.patch_size: [64, 64, 64]`), but the base `configs/config.yaml` says 96^3
    and `inference.sliding_window.roi_size` is `${data.patch_size}`. Building the model from the
    base config silently re-ran inference with a 96^3 window, so level-0 logits did not match the
    saved clean evaluation and the bridge failed. The fix is to build from the config that
    actually produced the reference numbers: the tracked, fully resolved `eval_config.yaml`.

    Taken from `eval_config`: the whole `model` group, `training.loss` (`build_model` cross-checks
    deep-supervision levels against it), `data.{patch_size, in_channels, num_classes, regions,
    modalities}`, and `inference.{sliding_window, postprocess}`. Everything else (device, paths,
    the driver's own `analysis` block) and `sliding_window.sw_batch_size` come from `cfg`.
    `evaluation.checkpoint` is never read; the checkpoint is `models.<m>.checkpoint`.

    Args:
        cfg: The run's composed config.
        eval_config: Tracked `eval_config.yaml` of the model's reference evaluation.

    Returns:
        A resolved copy of `cfg`.
    """
    ref = OmegaConf.to_container(OmegaConf.load(eval_config), resolve=True)
    assert isinstance(ref, dict)
    container = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(container, dict)
    container["model"] = ref["model"]  # replaced wholesale: no stale keys from the base model
    container.setdefault("training", {})["loss"] = ref["training"]["loss"]
    data = container.setdefault("data", {})
    for key in _REF_DATA_KEYS:
        if key in ref["data"]:
            data[key] = ref["data"][key]
    inference = container.setdefault("inference", {})
    run_sw = inference.get("sliding_window") or {}
    sliding_window = dict(ref["inference"]["sliding_window"])
    if "sw_batch_size" in run_sw:  # a memory setting: the run may choose it freely
        sliding_window["sw_batch_size"] = run_sw["sw_batch_size"]
    inference["sliding_window"] = sliding_window
    deployed_pp = OmegaConf.to_container(OmegaConf.create(inference.get("postprocess") or {}))
    inference["postprocess"] = ref["inference"]["postprocess"]
    differing = sorted(
        k
        for k in set(deployed_pp) | set(inference["postprocess"])  # type: ignore[arg-type]
        if deployed_pp.get(k) != inference["postprocess"].get(k)  # type: ignore[union-attr]
    )
    if differing:
        logger.warning(
            "severity_ladder: reference postprocess differs from the run config in %s; "
            "using the reference's (it produced the saved clean numbers).",
            differing,
        )
    merged = OmegaConf.create(container)
    OmegaConf.resolve(merged)
    check_inference_matches_reference(merged, eval_config)
    other_overlap = OmegaConf.select(merged, "analysis.severity_ladder.window_overlap")
    if other_overlap is not None:
        # Asked for by name, and only ever to measure what that setting changes.
        logger.warning(
            "severity_ladder: window overlap %s instead of the reference's %s",
            other_overlap,
            merged.inference.sliding_window.overlap,
        )
        merged.inference.sliding_window.overlap = float(other_overlap)
    return merged


def _plain(value: Any) -> Any:
    """Lists and tuples compare equal; everything else is left alone."""
    return list(value) if isinstance(value, (list, tuple)) else value


def check_inference_matches_reference(cfg: DictConfig, eval_config: Path) -> None:
    """Raises `ValueError` if roi_size / overlap / mode differ from the reference eval config.

    A cheap, loud check of the exact failure that once shipped (96^3 window vs the 64^3 the
    reference used). Also logs the resolved settings.
    """
    ref = OmegaConf.to_container(OmegaConf.load(eval_config), resolve=True)
    assert isinstance(ref, dict)
    have = OmegaConf.to_container(cfg.inference.sliding_window, resolve=True)
    assert isinstance(have, dict)
    want = ref["inference"]["sliding_window"]
    logger.info(
        "severity_ladder: sliding window roi_size=%s overlap=%s mode=%s sigma_scale=%s "
        "(sw_batch_size=%s, memory only)",
        have.get("roi_size"),
        have.get("overlap"),
        have.get("mode"),
        have.get("sigma_scale"),
        have.get("sw_batch_size"),
    )
    # roi_size may be a list or a tuple; compare as plain lists.
    bad = {
        k: (have.get(k), want.get(k))
        for k in _REF_SW_OUTPUT_KEYS
        if _plain(have.get(k)) != _plain(want.get(k))
    }
    if bad:
        raise ValueError(
            f"severity_ladder: inference settings differ from the reference eval {eval_config} "
            f"(key: (resolved, reference)): {bad}. Level-0 would not reproduce the saved run."
        )


class InhouseBackend:
    """An in-house model (`neurovision`, `baseline_unet3d`) run with the evaluation path."""

    chunk_size = 1  # whole volumes are large; one case at a time on the GPU

    def __init__(
        self,
        cfg: DictConfig,
        eval_config: Path,
        checkpoint: Path,
        device: torch.device,
    ) -> None:
        """Builds the model and loads its checkpoint via `scripts/evaluate.py::load_eval_model`.

        Args:
            cfg: The full composed config.
            eval_config: Tracked `eval_config.yaml` of the reference evaluation
                (see `build_inhouse_cfg`).
            checkpoint: Checkpoint file.
            device: Resolved device.
        """
        self.cfg = build_inhouse_cfg(cfg, eval_config)
        self.device = device
        if not checkpoint.is_file():
            raise FileNotFoundError(f"severity_ladder: no checkpoint at {checkpoint}.")
        self.model, _ = _EVAL.load_eval_model(self.cfg, checkpoint, device)
        self.checkpoint = checkpoint  # its hash is written beside the results

    def predict(self, images: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Sliding-window logits for each `(4, D, H, W)` image.

        Returns:
            `{case_id: float32 logits (3, D, H, W)}` on CPU. AMP follows the device (on for CUDA,
            off for CPU), exactly as in `scripts/evaluate.py`.
        """
        out: dict[str, np.ndarray] = {}
        for case_id, image in images.items():
            batch = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0)
            # sliding_window_predict calls model.eval() and torch.no_grad() itself.
            logits = sliding_window_predict(self.model, batch, self.cfg, self.device)
            out[case_id] = logits[0].float().cpu().numpy()
        return out


def resolve_nnunet_model(nn_cfg: Mapping[str, Any], device: str) -> tuple[Path, str, int]:
    """Runs the same preflight checks as `scripts/nnunet_predict_probs.py` on the model folder.

    Returns:
        `(model_folder, file_ending, n_channels)`; 4 channels means a cavity output.
    """
    root = nn_cfg.get("model_search_root")
    if root is None:
        raise ValueError(
            "severity_ladder.nnunet.model_search_root is not set. Example: '/kaggle/input'."
        )
    checkpoint_name = str(nn_cfg["checkpoint_name"])
    if checkpoint_name != _NNUNET._ALLOWED_CHECKPOINT:
        raise ValueError(f"nnunet.checkpoint_name must be {_NNUNET._ALLOWED_CHECKPOINT!r}.")
    # Absent keys mean Gate A's trainer, so older configs keep their meaning.
    search = {
        k: str(nn_cfg[k]) for k in ("trainer_dir_name",) if nn_cfg.get("trainer_dir_name")
    }  # fmt: skip
    model_folder = _NNUNET.find_model_folder(Path(str(root)), **search)
    meta = _NNUNET.read_checkpoint_meta(model_folder / "fold_all" / checkpoint_name)
    identity = (
        {"expect_trainer": str(nn_cfg["expect_trainer"])} if nn_cfg.get("expect_trainer") else {}
    )
    _NNUNET.check_checkpoint_identity(meta, int(nn_cfg["expect_epoch"]), **identity)
    file_ending = _NNUNET.read_file_ending(model_folder)
    n_channels = _NNUNET.check_region_mode(
        read_json(model_folder / "dataset.json"), allow_cavity=bool(nn_cfg.get("allow_cavity"))
    )
    _NNUNET.check_reader_writer(model_folder)
    if device == "cuda":
        _NNUNET._require_cuda_or_raise()
    return model_folder, file_ending, n_channels


class NnunetBackend:
    """The Gate A nnU-Net via the existing glue; TTA on/off follows `disable_tta` (config)."""

    def __init__(
        self,
        model_folder: Path,
        file_ending: str,
        prep_dir: Path,
        work_dir: Path,
        device: str,
        chunk_size: int,
        label_check_tol: float,
        *,
        disable_tta: bool,
        n_channels: int = 3,
        checkpoint: Path | None = None,
    ) -> None:
        """Stores what one batched prediction needs.

        Args:
            model_folder: nnU-Net trainer folder (`-m`).
            file_ending: `.nii` or `.nii.gz`, from the model's dataset.json.
            prep_dir: Preprocessed tree (only `meta.json` is read from it here).
            work_dir: Scratch root for the transient inputs and raw outputs.
            device: `"cuda"` or `"cpu"` for nnU-Net's `-device`.
            chunk_size: Cases per nnU-Net call (bounds transient disk: ~50 MB/case/copy).
            label_check_tol: Largest allowed per-region mismatch with nnU-Net's own label map.
            disable_tta: True passes `--disable_tta` (faster, but differs from the TTA-on
                reference the bridge and frozen conformal fit were made with).
            n_channels: Outputs of the model: 3 regions, or 4 with the resection cavity.
            checkpoint: The weights file, so that its hash can be written beside the results.
        """
        self.checkpoint = checkpoint
        self.model_folder = model_folder
        self.file_ending = file_ending
        self.prep_dir = prep_dir
        self.work_dir = work_dir
        self.device = device
        self.chunk_size = chunk_size
        self.label_check_tol = label_check_tol
        self.disable_tta = disable_tta
        self.n_channels = n_channels

    def predict(self, images: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """One batched nnU-Net call over this chunk's corrupted images.

        The corrupted images are written to a TEMPORARY prep tree (image.npy + a copy of
        meta.json) so `write_nnunet_inputs` can be reused unchanged; that tree, the NIfTI inputs
        and nnU-Net's raw outputs are all deleted before returning.

        Returns:
            `{case_id: float32 logits (n_channels, D, H, W)}`; fp16-rounded probabilities
            converted by `convert_case` (channel order and axis order handled there).
        """
        case_ids = list(images)
        tmp_prep = self.work_dir / "tmp_prep"
        input_dir = self.work_dir / "input"
        raw_dir = self.work_dir / "raw_out"
        for scratch in (tmp_prep, input_dir, raw_dir):
            shutil.rmtree(scratch, ignore_errors=True)
            ensure_dir(scratch)
        try:
            for case_id in case_ids:
                case_dir = ensure_dir(tmp_prep / case_id)
                np.save(case_dir / "image.npy", np.asarray(images[case_id], dtype=np.float32))
                shutil.copyfile(
                    self.prep_dir / case_id / "meta.json", case_dir / "meta.json"
                )  # affine + bbox for the NIfTI header
            _NNUNET.write_nnunet_inputs(tmp_prep, case_ids, input_dir, self.file_ending)
            shutil.rmtree(tmp_prep)  # corrupted volumes live on disk only until here

            cmd = _NNUNET.build_predict_command(
                input_dir, raw_dir, self.model_folder, self.device, self.disable_tta
            )
            cmd.append("--save_probabilities")
            _NNUNET.run_prediction(cmd)

            out: dict[str, np.ndarray] = {}
            for case_id in case_ids:
                shape = tuple(images[case_id].shape[1:])
                logits, _ = _NNUNET.convert_case(
                    case_id, raw_dir, shape, self.file_ending, self.label_check_tol, self.n_channels
                )
                out[case_id] = logits.astype(np.float32)
            return out
        finally:
            for scratch in (tmp_prep, input_dir, raw_dir):
                shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------------------
# Gate signals computed from logits
# ---------------------------------------------------------------------------


class GateSignalComputer:
    """Computes the deployed gate's logit-derived signals for one case.

    The QC model and the conformal-band calculation are the project's own functions; this class
    only wires them to in-memory arrays instead of saved eval directories.
    """

    def __init__(
        self,
        regions: Sequence[str],
        fitted_thresholds: Mapping[str, float] | None,
        qc_model: torch.nn.Module | None,
        qc_target_shape: tuple[int, int, int],
        qc_modality_index: int,
        device: torch.device,
    ) -> None:
        """Args:
        regions: Gate regions (`cfg.clinical.gatekeeper.regions`), e.g. `("WT", "TC")`.
        fitted_thresholds: `{region: tau}` conformal thresholds for the deployed alpha, or
            `None` (the band columns are then NaN).
        qc_model: Loaded `SegQC` in eval mode, or `None` (predicted-Dice columns are NaN).
        qc_target_shape: Packed volume size the QC model was trained at.
        qc_modality_index: Which image channel the QC model reads.
        device: Device for the QC forward pass.
        """
        self.regions = tuple(regions)
        self.fitted = fitted_thresholds
        self.qc_model = qc_model
        self.qc_target_shape = qc_target_shape
        self.qc_modality_index = qc_modality_index
        self.device = device

    def predicted_dice(
        self, image: np.ndarray, mask: np.ndarray, label: np.ndarray, entropy: np.ndarray
    ) -> dict[str, float]:
        """QC-model Dice estimate per gate region for the model's own deployed mask.

        Args:
            image: The (corrupted) `(4, D, H, W)` image the segmentation model saw.
            mask: Deployed post-processed mask `(3, D, H, W)`.
            label: Class map `(D, H, W)` (carried by `CaseArrays`, never read by the QC model).
            entropy: Per-voxel entropy `(3, D, H, W)` in nats.
        """
        if self.qc_model is None:
            return {f"predicted_dice_{r}": float("nan") for r in self.regions}
        arrays = CaseArrays(
            pred_mask=mask.astype(np.uint8),
            label=label,
            image_modality=image[self.qc_modality_index].astype(np.float32),
            entropy=entropy,
        )
        out: dict[str, float] = {}
        with torch.no_grad():
            for region in self.regions:
                channel = REGION_NAMES.index(region)
                sample = pack_sample(arrays, arrays.pred_mask, channel, self.qc_target_shape)
                logit = self.qc_model(sample.unsqueeze(0).to(self.device))
                out[f"predicted_dice_{region}"] = float(predicted_dice(logit).item())
        return out

    def conformal_band(self, curves: Mapping[str, Any]) -> dict[str, float]:
        """Mask inflation at each region's fitted conformal threshold (the gate's band width)."""
        if self.fitted is None:
            return {f"conformal_band_{r}": float("nan") for r in self.regions}
        widths = case_conformal_band_widths(
            {r: [curves[r]] for r in self.regions}, self.fitted, reference_threshold=0.5
        )
        return {f"conformal_band_{r}": next(iter(widths[r].values())) for r in self.regions}


def build_gate_signals(
    sl_cfg: Mapping[str, Any],
    cfg: DictConfig,
    model_entry: Mapping[str, Any],
    repo_root: Path,
    device: torch.device,
) -> GateSignalComputer:
    """Builds the gate-signal computer for one model from config (missing pieces become NaN)."""
    regions = [str(r) for r in sl_cfg["gate"]["regions"]]
    alpha = float(sl_cfg["gate"]["conformal_alpha"])

    fitted: dict[str, float] | None = None
    fit_path = model_entry.get("conformal_fit")
    if fit_path is None:
        logger.warning("severity_ladder: no conformal_fit configured; conformal_band is NaN.")
    else:
        fitted = resolve_fitted_thresholds(read_json(_resolve(repo_root, fit_path)), regions, alpha)

    qc_model: torch.nn.Module | None = None
    qc_cfg = sl_cfg["qc"]
    if qc_cfg.get("enabled", False):
        if qc_cfg.get("checkpoint") is None:
            logger.warning("severity_ladder: qc.enabled but no checkpoint; predicted_dice is NaN.")
        else:
            model_cfg = OmegaConf.create(
                {"model": OmegaConf.load(_resolve(repo_root, qc_cfg["model_config"]))}
            )
            qc_model = build_segqc(model_cfg).to(device)
            load_checkpoint(
                _resolve(repo_root, qc_cfg["checkpoint"]),
                qc_model,
                optimizer=None,
                map_location=str(device),
                restore_rng=False,
            )
            qc_model.eval()
    else:
        logger.warning("severity_ladder: qc.enabled is false; predicted_dice is NaN.")

    return GateSignalComputer(
        regions,
        fitted,
        qc_model,
        tuple(int(v) for v in cfg.analysis.qc.target_shape),
        int(cfg.analysis.qc.modality_index),
        device,
    )


# ---------------------------------------------------------------------------
# Scoring one case
# ---------------------------------------------------------------------------


def cavity_counts(
    regions: np.ndarray, reference: np.ndarray | None, predicted: np.ndarray | None
) -> dict[str, float]:
    """What a model does with the resection cavity; empty when neither mask exists.

    Args:
        regions: Deployed tumour masks `(3, D, H, W)` bool, order `REGION_NAMES`.
        reference: Reference cavity `(D, H, W)`, 0/1, or None.
        predicted: The model's own cavity mask `(D, H, W)` bool, or None (three-output model).

    Returns:
        `cavity_voxels` and `cavity_called_<R>` (reference cavity voxels drawn as region R) if
        there is a reference; `pred_voxels_cavity` if there is a prediction; `dice_cavity` if
        both (1.0 when both are empty, the convention used for the tumour regions).
    """
    row: dict[str, float] = {}
    if reference is not None:
        ref = reference > 0
        row["cavity_voxels"] = float(ref.sum())
        for i, name in enumerate(REGION_NAMES):
            row[f"cavity_called_{name}"] = float((regions[i] & ref).sum())
    if predicted is not None:
        row["pred_voxels_cavity"] = float(predicted.sum())
        if reference is not None:
            total = float(ref.sum() + predicted.sum())
            row["dice_cavity"] = 2.0 * float((ref & predicted).sum()) / total if total else 1.0
    return row


def save_masks(path: Path, logits: torch.Tensor, regions: torch.Tensor, cfg: DictConfig) -> None:
    """Keeps one case's class maps: as shown, and before small pieces are removed.

    Args:
        path: Target `.npz`.
        logits: `(1, 3, D, H, W)` raw logits.
        regions: The post-processed regions made from them.
        cfg: Full config (`inference.postprocess` is read).
    """
    settings = OmegaConf.to_container(cfg.inference.postprocess, resolve=True)
    settings["min_component_size"] = 0  # keep every piece, however small
    raw = postprocess_logits(logits, OmegaConf.create({"inference": {"postprocess": settings}}))
    ensure_dir(path.parent)
    np.savez_compressed(
        path,
        shown=regions_to_classes(regions)[0].numpy().astype(np.uint8),
        raw=regions_to_classes(raw)[0].numpy().astype(np.uint8),
    )


def score_case(
    case_id: str,
    logits: np.ndarray,
    image: np.ndarray,
    label: np.ndarray,
    spacing: Sequence[float],
    cfg: DictConfig,
    gate: GateSignalComputer,
    cavity: np.ndarray | None = None,
    mask_out: Path | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Turns one case's logits into a metrics row and per-region conformal loss curves.

    Metrics are computed on the deployed post-processed mask (`postprocess_logits`). Curves,
    entropy and the QC input use logits rounded through fp16, the precision every saved-logit
    analysis in this project works at, so numbers are comparable with the clean results.

    Args:
        case_id: Case identifier.
        logits: Raw logits `(3, D, H, W)` float32, channels (ET, TC, WT), or `(4, D, H, W)` with
            the resection cavity last. Where the model says cavity, no tumour region is drawn:
            that is how nnU-Net paints its own label map, and a cavity is not tumour.
        image: The corrupted `(4, D, H, W)` image the model saw.
        label: Class map `(D, H, W)` with values 0..3.
        spacing: Voxel spacing in mm (for HD95).
        cfg: Full config (`inference.postprocess` is read).
        gate: Gate-signal computer.
        cavity: Reference resection cavity `(D, H, W)`, 0/1, or None if the cohort has none.
        mask_out: Where to keep the masks of this case (`.npz`), or None.

    Returns:
        `(row, curves)`: a flat dict of scalars and `{region: CaseLossCurve}`.
    """
    predicted_cavity: np.ndarray | None = None
    if logits.shape[0] == 4:
        predicted_cavity = logits[3] >= 0.0  # probability >= 0.5
        logits = np.where(predicted_cavity, np.float32(_NO_TUMOUR_LOGIT), logits[:3])
    logits_t = torch.from_numpy(np.ascontiguousarray(logits, dtype=np.float32)).unsqueeze(0)
    regions = postprocess_logits(logits_t, cfg)  # (1, 3, D, H, W), CPU
    if mask_out is not None:
        save_masks(mask_out, logits_t, regions, cfg)
    target = classes_to_regions(torch.from_numpy(label))  # (1, 3, D, H, W)
    # Everything is on CPU: never hand CUDA tensors to MONAI's HD95 (it routes through CuPy).
    metrics = compute_case_metrics(regions, target, spacing=spacing)

    row: dict[str, float] = {}
    for name in REGION_NAMES:
        row[f"dice_{name}"] = float(metrics[f"dice_{name}"])
        row[f"hd95_{name}"] = float(metrics[f"hd95_{name}"])
        row[f"gt_empty_{name}"] = float(metrics[f"gt_empty_{name}"])
    voxel_mm3 = float(np.prod([float(s) for s in spacing]))
    row["voxel_mm3"] = voxel_mm3
    for i, name in enumerate(REGION_NAMES):
        row[f"pred_voxels_{name}"] = float(regions[0, i].sum().item())
    row.update(cavity_counts(regions[0].numpy() > 0, cavity, predicted_cavity))

    logits_q = logits_t.half().float()  # fp16 round trip (saved-logit precision), done in fp32
    prob = torch.sigmoid(logits_q)[0].numpy()
    target_np = target[0].numpy()
    curves = {
        name: case_loss_curve(
            prob[i],
            target_np[i],
            case_id=case_id,
            region=name,
            thresholds=EXTENDED_THRESHOLDS,
        )
        for i, name in enumerate(REGION_NAMES)
    }
    for name in REGION_NAMES:
        row[f"gt_voxels_{name}"] = float(curves[name].gt_voxels)

    entropy_scalars = case_entropy_scalars(logits_q[0].numpy())
    for name in REGION_NAMES:
        row[f"ent_mean_fg_{name}"] = entropy_scalars[f"ent_mean_fg_{name}"]
    row["ent_mean_fg_mean"] = entropy_scalars["ent_mean_fg_mean"]

    entropy = entropy_from_logits(logits_q[0]).numpy()
    row.update(
        gate.predicted_dice(image, regions[0].numpy(), label, entropy)  # the QC model's estimate
    )
    row.update(gate.conformal_band(curves))
    return row, curves


# ---------------------------------------------------------------------------
# One shard
# ---------------------------------------------------------------------------


def _resolve(repo_root: Path, path: str | Path) -> Path:
    """Relative config paths resolve against the repo root; absolute ones are kept."""
    p = Path(str(path))
    return p if p.is_absolute() else Path(repo_root) / p


def _check_deadline(deadline: float | None) -> None:
    """Raises `BudgetExhausted` if the wall-clock deadline has passed."""
    if deadline is not None and time.monotonic() >= deadline:
        raise BudgetExhausted()


def _prepare_chunk(
    chunk: Sequence[str],
    *,
    prep_dir: Path,
    shard: Shard,
    base_seed: int,
    shading_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Loads one chunk's clean images and corrupts them (CPU only, no model involved).

    Args:
        chunk: Case ids.
        prep_dir: Preprocessed tree.
        shard: The work unit.
        base_seed: Base seed for `case_seed`.
        shading_dir: If given, the brightness field saved for each image is divided out.

    Returns:
        `(images, seeds)`: `{case_id: (4, D, H, W) float32}` and `{case_id: seed}`.
    """
    images: dict[str, np.ndarray] = {}
    seeds: dict[str, int] = {}
    for case_id in chunk:
        clean = np.load(prep_dir / case_id / "image.npy").astype(np.float32)
        # Level 0 is "none": corrupt_image returns the image unchanged.
        seeds[case_id] = case_seed(base_seed, case_id, shard.kind, shard.level_index)
        images[case_id] = corrupt_image(clean, shard.kind, shard.severity, seeds[case_id])
        if shading_dir is not None:
            field = shading_dir / shard.kind / f"level{shard.level_index}" / f"{case_id}.npz"
            images[case_id] = remove_shading(
                images[case_id], load_shading(field), brain_mask(clean)
            )
    return images, seeds


def _score_chunk(
    chunk: Sequence[str],
    logits_by_case: Mapping[str, np.ndarray],
    images: Mapping[str, np.ndarray],
    seeds: Mapping[str, int],
    *,
    shard: Shard,
    prep_dir: Path,
    cfg: DictConfig,
    gate: GateSignalComputer,
    masks_dir: Path | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Scores one chunk's predictions (CPU only), in chunk order.

    Returns:
        One `(row, ood_row, curves)` per case. `row` has no `seconds` yet.
    """
    out: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for case_id in chunk:
        label = np.load(prep_dir / case_id / "label.npy")
        spacing = read_json(prep_dir / case_id / "meta.json")["spacing"]
        cavity_path = prep_dir / case_id / "cavity.npy"
        cavity = np.load(cavity_path) if cavity_path.is_file() else None
        mask_out = None if masks_dir is None else masks_dir / f"{case_id}.npz"
        row, curves = score_case(
            case_id, logits_by_case[case_id], images[case_id], label, spacing, cfg, gate, cavity,
            mask_out,
        )  # fmt: skip
        row = {
            "case_id": case_id,
            "model": shard.model,
            "kind": shard.kind,
            "level_index": shard.level_index,
            "severity": shard.severity,
            "seed": seeds[case_id],
            **row,
        }
        ood = {"case_id": case_id, **extract_features(images[case_id])}
        out.append((row, ood, curves))
    return out


def run_shard(
    shard: Shard,
    *,
    out_dir: Path,
    case_ids: Sequence[str],
    prep_dir: Path,
    cfg: DictConfig,
    backend: Any,
    gate: GateSignalComputer,
    base_seed: int,
    deadline: float | None,
    shading_dir: Path | None = None,
) -> float | None:
    """Runs one shard, or skips it if it is already DONE.

    Args:
        shard: The work unit.
        out_dir: Output root.
        case_ids: Cases to run, in order.
        prep_dir: Preprocessed tree.
        cfg: Full config.
        backend: `InhouseBackend` or `NnunetBackend` (anything with `chunk_size` and `predict`).
        gate: Gate-signal computer for this model.
        base_seed: Base seed for `case_seed`.
        deadline: `time.monotonic()` value after which to stop, or `None`.
        shading_dir: See `_prepare_chunk`.

    Returns:
        Wall-clock seconds per case for the whole shard (total shard time / n_cases), or `None`
        if the shard was already DONE (skipped).

    The CPU work (loading + corrupting the next chunk, scoring the previous chunk) is hidden
    behind the backend's forward pass when `analysis.severity_ladder.pipeline_cpu` is true
    (default); false runs the strictly serial path. Outputs are identical either way. The
    per-row `seconds` column is the wall time of the chunk's pipeline stage divided by chunk
    size: serial = prepare + predict + score; pipelined = one loop iteration, in which stages
    of neighbouring chunks overlap. It is a timing column, not a result.

    Raises:
        BudgetExhausted: Deadline passed mid-shard; the partial shard has been discarded.
        RuntimeError: An existing DONE shard was made for a different case list.
    """
    final_dir = Path(out_dir) / shard.rel_dir
    partial_dir = final_dir.with_name(final_dir.name + _PARTIAL_SUFFIX)

    if (final_dir / DONE_MARKER).is_file():
        recorded = read_json(final_dir / "shard_meta.json")["case_ids"]
        if list(recorded) != list(case_ids):
            raise RuntimeError(
                f"{final_dir} is DONE but for a different case list ({len(recorded)} cases vs "
                f"{len(case_ids)} now). Probe/limited runs belong in their own out_dir."
            )
        logger.info("severity_ladder: skipping DONE shard %s", shard.rel_dir)
        return None

    _check_deadline(deadline)
    shutil.rmtree(partial_dir, ignore_errors=True)  # debris from a killed run
    shutil.rmtree(final_dir, ignore_errors=True)  # a final dir without DONE is not a result
    ensure_dir(partial_dir)

    rows: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []
    curves_by_region: dict[str, list[Any]] = {name: [] for name in REGION_NAMES}
    chunk_size = max(1, int(backend.chunk_size))
    chunks = [list(case_ids[i : i + chunk_size]) for i in range(0, len(case_ids), chunk_size)]
    pipelined = bool(cfg.analysis.severity_ladder.get("pipeline_cpu", True))
    keep_masks = bool(cfg.analysis.severity_ladder.get("save_masks", False))
    masks_dir = partial_dir / "masks" if keep_masks else None
    prepare = functools.partial(
        _prepare_chunk,
        prep_dir=prep_dir,
        shard=shard,
        base_seed=base_seed,
        shading_dir=shading_dir,
    )
    shard_start = time.monotonic()

    def collect(scored: list[Any], per_case_s: float) -> None:
        # Always called in chunk order, so rows / curves keep the original case order.
        for row, ood, curves in scored:
            row["seconds"] = per_case_s
            rows.append(row)
            ood_rows.append(ood)
            for name in REGION_NAMES:
                curves_by_region[name].append(curves[name])
        logger.info("severity_ladder: %s %d/%d cases", shard.rel_dir, len(rows), len(case_ids))

    def score(chunk: list[str], logits: Any, images: Any, seeds: Any) -> list[Any]:
        return _score_chunk(
            chunk, logits, images, seeds, shard=shard, prep_dir=prep_dir, cfg=cfg, gate=gate,
            masks_dir=masks_dir,
        )  # fmt: skip

    pool: ThreadPoolExecutor | None = None
    try:
        if not pipelined:
            for chunk in chunks:
                _check_deadline(deadline)
                start = time.monotonic()
                images, seeds = prepare(chunk)
                logits_by_case = backend.predict(images)
                scored = score(chunk, logits_by_case, images, seeds)
                collect(scored, (time.monotonic() - start) / len(chunk))
        else:
            # Depth-1 pipeline. While the main thread runs the backend on chunk k, worker
            # threads (a) load + corrupt chunk k+1 and (b) score chunk k-1. numpy, scipy and
            # torch-CPU release the GIL in their heavy loops, so this overlaps for real. Futures
            # are consumed strictly in chunk order, which is what keeps the output order (and
            # every random draw: seeds come from case_seed, not from thread timing) unchanged.
            pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sl_cpu")
            prep_next: Future[Any] | None = pool.submit(prepare, chunks[0])
            pending: tuple[Future[Any], float] | None = None  # (score future, stage seconds)
            stage_start = time.monotonic()
            for k, chunk in enumerate(chunks):
                _check_deadline(deadline)
                assert prep_next is not None
                images, seeds = prep_next.result()
                prep_next = pool.submit(prepare, chunks[k + 1]) if k + 1 < len(chunks) else None
                logits_by_case = backend.predict(images)  # the only GPU work; main thread
                score_fut = pool.submit(score, chunk, logits_by_case, images, seeds)
                if pending is not None:  # chunk k-1 was being scored during this predict
                    collect(pending[0].result(), pending[1])
                now = time.monotonic()
                pending = (score_fut, (now - stage_start) / len(chunk))
                stage_start = now
            if (
                pending is not None
            ):  # drain the last chunk's scoring (nothing left to hide it behind)
                last_fut, stage_s = pending
                scored_last = last_fut.result()
                drain_s = (time.monotonic() - stage_start) / len(chunks[-1])
                collect(scored_last, stage_s + drain_s)
    except BaseException:
        if pool is not None:
            # Drop queued work and wait for running workers: no thread outlives the shard.
            pool.shutdown(wait=True, cancel_futures=True)
            pool = None
        shutil.rmtree(partial_dir, ignore_errors=True)  # never leave a half-written shard
        raise
    if pool is not None:
        pool.shutdown(wait=True)

    per_case = pd.DataFrame(rows)
    per_case.to_csv(partial_dir / "per_case.csv", index=False)
    pd.DataFrame(ood_rows).to_csv(partial_dir / "ood_features.csv", index=False)
    _CONFORMAL._write_curves_npz(curves_by_region, EXTENDED_THRESHOLDS, partial_dir / "curves.npz")
    manifest = {
        **_CONFORMAL._manifest_request(
            final_dir, prep_dir, list(REGION_NAMES), EXTENDED_THRESHOLDS
        ),
        "n_cases": len(case_ids),
        "gt_voxels": {
            c.case_id: {name: curves_by_region[name][i].gt_voxels for name in REGION_NAMES}
            for i, c in enumerate(curves_by_region[REGION_NAMES[0]])
        },
    }
    write_json(manifest, partial_dir / "curves_manifest.json")
    # True wall time per case for the whole shard (the per-row column is only a stage time).
    s_per_case = (time.monotonic() - shard_start) / len(case_ids)
    shard_meta: dict[str, Any] = {
        "model": shard.model,
        "kind": shard.kind,
        "level_index": shard.level_index,
        "severity": shard.severity,
        "base_seed": base_seed,
        "case_ids": list(case_ids),
        "s_per_case": s_per_case,
        "brightness_repaired": shading_dir is not None,
    }
    if isinstance(backend, NnunetBackend):
        shard_meta["nnunet_disable_tta"] = backend.disable_tta  # key absent for in-house shards
    checkpoint = getattr(backend, "checkpoint", None)
    if checkpoint is not None:  # the proof of which weights made these numbers
        shard_meta["checkpoint_sha256"] = file_sha256(checkpoint)
    write_json(shard_meta, partial_dir / "shard_meta.json")
    (partial_dir / DONE_MARKER).write_text("done\n", encoding="utf-8")
    partial_dir.rename(final_dir)  # the atomic step: DONE only ever appears with a full shard

    logger.info(
        "NVX_SHARD_DONE %s %s %d %d %.3f",
        shard.model,
        shard.kind,
        shard.level_index,
        len(case_ids),
        s_per_case,
    )
    return s_per_case


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


def bridge_check(
    level0_csv: Path, reference_csv: Path, tol: float
) -> tuple[bool, dict[str, float]]:
    """Compares re-inferred clean per-case Dice with the saved clean evaluation.

    Args:
        level0_csv: This run's level-0 `per_case.csv`.
        reference_csv: The saved clean test `per_case_metrics.csv` (indexed by `case_id`).
        tol: Largest allowed mean absolute difference per region.

    Returns:
        `(passed, {region: mean absolute Dice difference})`. A case missing from the reference,
        or a NaN difference, fails the bridge (never a silent pass).
    """
    ours = pd.read_csv(level0_csv).set_index("case_id")
    ref = pd.read_csv(reference_csv).set_index("case_id")
    missing = [c for c in ours.index if c not in ref.index]
    diffs: dict[str, float] = {}
    passed = not missing
    for name in REGION_NAMES:
        if missing:
            diffs[name] = float("nan")
            continue
        d = (ours[f"dice_{name}"] - ref.loc[ours.index, f"dice_{name}"]).abs()
        diffs[name] = float(d.mean())
        passed = passed and bool(np.isfinite(diffs[name])) and diffs[name] <= tol
    return passed, diffs


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def select_case_ids(sl_cfg: Mapping[str, Any], splits_path: Path) -> list[str]:
    """The case list: the configured split, cut to `probe_cases` (probe) or `case_limit`."""
    splits = load_splits(str(splits_path))
    split = str(sl_cfg["split"])
    if split not in splits:
        raise ValueError(f"severity_ladder.split={split!r} not in {sorted(splits)}.")
    case_ids = list(splits[split])
    limit = int(sl_cfg["probe_cases"]) if sl_cfg["probe"] else sl_cfg.get("case_limit")
    if limit is not None:
        case_ids = case_ids[: int(limit)]
    if not case_ids:
        raise ValueError(f"Split {split!r} has no cases.")
    return case_ids


def build_backend(
    name: str,
    entry: Mapping[str, Any],
    sl_cfg: Mapping[str, Any],
    cfg: DictConfig,
    prep_dir: Path,
    repo_root: Path,
    device: torch.device,
) -> Any:
    """Builds the backend named by `entry["backend"]` (`inhouse` or `nnunet`)."""
    backend = entry["backend"]
    if backend == "inhouse":
        return InhouseBackend(
            cfg,
            _resolve(repo_root, entry["eval_config"]),
            _resolve(repo_root, entry["checkpoint"]),
            device,
        )
    if backend == "nnunet":
        # A model entry may override single settings (another trainer, another epoch count).
        nn_cfg = {**sl_cfg["nnunet"], **(entry.get("nnunet") or {})}
        if nn_cfg.get("work_dir") is None:
            raise ValueError("severity_ladder.nnunet.work_dir is not set.")
        device_str = device.type if device.type in ("cuda", "cpu") else "cpu"
        model_folder, file_ending, n_channels = resolve_nnunet_model(nn_cfg, device_str)
        return NnunetBackend(
            model_folder,
            file_ending,
            prep_dir,
            Path(str(nn_cfg["work_dir"])),
            device_str,
            int(nn_cfg["chunk_size"]),
            float(nn_cfg["label_check_tol"]),
            disable_tta=bool(nn_cfg.get("disable_tta", False)),
            n_channels=n_channels,
            checkpoint=model_folder / "fold_all" / str(nn_cfg["checkpoint_name"]),
        )
    raise ValueError(f"model {name!r}: backend must be 'inhouse' or 'nnunet', got {backend!r}.")


def run_severity_ladder(cfg: DictConfig, repo_root: Path) -> dict[str, Any]:
    """Runs every planned shard (resuming finished ones) within the time budget.

    Args:
        cfg: The full composed config (`cfg.analysis.severity_ladder` is the block).
        repo_root: Root against which relative config paths resolve.

    Returns:
        `{"completed": [...], "skipped": [...], "bridge": {model: bool}, "stopped_models":
        [...], "budget_exhausted": bool}` (shard names are relative dir strings).
    """
    sl_cfg = cfg.analysis.severity_ladder
    out_root = _resolve(repo_root, sl_cfg["out_dir"])
    if sl_cfg["probe"]:
        # A 5-case probe must never leave DONE markers the main run would mistake for real shards.
        out_root = out_root / "probe"
    ensure_dir(out_root)

    prep_dir = _resolve(repo_root, sl_cfg["prep_dir"])
    case_ids = select_case_ids(sl_cfg, _resolve(repo_root, sl_cfg["splits_path"]))
    models = [str(m) for m in sl_cfg["models_to_run"]]
    unknown = [m for m in models if m not in sl_cfg["models"]]
    if unknown:
        raise ValueError(f"models_to_run names unconfigured model(s) {unknown}.")
    clean_only = bool(sl_cfg.get("clean_only", False))
    shading_dir = sl_cfg.get("shading_dir")
    shading_dir = None if shading_dir is None else _resolve(repo_root, shading_dir)
    if sl_cfg.get("window_overlap") is not None:
        fixed = [m for m in models if sl_cfg["models"][m].get("backend") == "nnunet"]
        if fixed or not clean_only:
            raise ValueError(
                "window_overlap needs clean_only=true and in-house models only"
                + (f"; nnU-Net sets its own window ({fixed})." if fixed else ".")
            )
    for m in models:  # fail early, before any shard: a bridge needs its reference
        ref = sl_cfg["models"][m].get("reference_metrics")
        if ref is None and (clean_only or shading_dir is not None):
            continue  # a new cohort or repaired images: no earlier run to compare with
        if ref is None or not _resolve(repo_root, ref).is_file():
            raise FileNotFoundError(f"model {m!r}: reference_metrics {ref!r} not found.")

    device = get_device(cfg)
    max_hours = sl_cfg.get("max_hours")
    deadline = None if max_hours is None else time.monotonic() + float(max_hours) * 3600.0
    base_seed = int(sl_cfg["base_seed"])
    tol = float(sl_cfg["bridge_tol"])
    shards = plan_shards(OmegaConf.to_container(sl_cfg, resolve=True), models)
    logger.info(
        "severity_ladder: %d shard(s), %d case(s), device=%s, probe=%s",
        len(shards),
        len(case_ids),
        device,
        bool(sl_cfg["probe"]),
    )

    backends: dict[str, Any] = {}
    gates: dict[str, GateSignalComputer] = {}
    bridge: dict[str, bool] = {}
    stopped: set[str] = set()
    completed: list[str] = []
    skipped: list[str] = []
    timings: dict[str, float] = {}
    exhausted = False

    for shard in shards:
        if shard.model in stopped:
            continue
        if shard.kind != "none" and shard.model not in bridge and shading_dir is None:
            continue  # unreachable by plan order; guards a model whose level 0 never ran
        entry = sl_cfg["models"][shard.model]
        try:
            _check_deadline(deadline)
            if shard.model not in backends:
                backends[shard.model] = build_backend(
                    shard.model, entry, sl_cfg, cfg, prep_dir, repo_root, device
                )
                gates[shard.model] = build_gate_signals(sl_cfg, cfg, entry, repo_root, device)
            s_per_case = run_shard(
                shard,
                out_dir=out_root,
                case_ids=case_ids,
                prep_dir=prep_dir,
                cfg=cfg,
                backend=backends[shard.model],
                gate=gates[shard.model],
                base_seed=base_seed,
                deadline=deadline,
                shading_dir=shading_dir,
            )
        except BudgetExhausted:
            logger.warning(
                "NVX_BUDGET_EXHAUSTED: max_hours=%s reached before finishing %s; nothing partial "
                "was kept. Re-run to resume.",
                max_hours,
                shard.rel_dir,
            )
            exhausted = True
            break
        (skipped if s_per_case is None else completed).append(str(shard.rel_dir))
        if s_per_case is not None:
            timings[str(shard.rel_dir)] = s_per_case

        if shard.kind == "none" and entry.get("reference_metrics") is None:
            logger.info("NVX_BRIDGE: NONE model=%s (no reference for this cohort)", shard.model)
        elif shard.kind == "none":
            passed, diffs = bridge_check(
                out_root / shard.rel_dir / "per_case.csv",
                _resolve(repo_root, entry["reference_metrics"]),
                tol,
            )
            bridge[shard.model] = passed
            detail = " ".join(f"{k}={v:.5f}" for k, v in diffs.items())
            write_json(
                {"passed": passed, "tol": tol, "mean_abs_dice_diff": diffs},
                out_root / shard.model / "bridge.json",
            )
            if passed:
                logger.info("NVX_BRIDGE: PASS model=%s tol=%s %s", shard.model, tol, detail)
            else:
                logger.error(
                    "NVX_BRIDGE: FAIL model=%s tol=%s %s -- no corrupted shard will run for "
                    "this model.",
                    shard.model,
                    tol,
                    detail,
                )
                stopped.add(shard.model)

    write_json({"s_per_case": timings}, out_root / "run_summary.json")
    logger.info("NVX_RUN_COMPLETE completed=%d skipped=%d", len(completed), len(skipped))
    return {
        "completed": completed,
        "skipped": skipped,
        "bridge": bridge,
        "stopped_models": sorted(stopped),
        "budget_exhausted": exhausted,
    }


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Runs the severity ladder per `cfg.analysis.severity_ladder`.

    Args:
        cfg: The config Hydra composed from configs/ plus any CLI overrides.
    """
    setup_logging(level="INFO")
    set_seed(cfg.seed)
    run_severity_ladder(cfg, _SCRIPTS_DIR.parent)


if __name__ == "__main__":
    main()
