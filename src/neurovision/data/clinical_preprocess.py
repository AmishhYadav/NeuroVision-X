"""Clinical preprocessing: co-registration, atlas registration, skull-stripping.

Milestone 4, Phase E, task E2. `data/preprocessing.py`'s `preprocess_case`
(reorient to LPS, per-channel nonzero z-score, crop to the nonzero bbox) is
the RESEARCH path -- it assumes its input already lives in BraTS 2021's own
space: co-registered, atlas-aligned, skull-stripped. A real clinical scan is
none of those things. Feeding it straight into `preprocess_case` produces a
confident and completely wrong mask with nothing raising.

This module is what runs BEFORE that, not instead of it: it wraps
`brainles-preprocessing`'s `AtlasCentricPreprocessor` (co-registration ->
SRI24 atlas registration -> optional N4 -> HD-BET skull-stripping) so its
output lands in the same space BraTS 2021 already lives in, and the
unmodified research path then consumes it exactly as it always has.

**The central design constraint.** `brainles-preprocessing`, `antspyx` and
`HD-BET` live only in `.venv-clinical` (see `requirements-clinical.txt`);
the project's main test suite runs in `.venv` and must stay green there. So
this file is split cleanly in two, the same shape as `dicom_ingest.py`:

- The **planning layer** (`resolve_atlas_name`, `resolve_use_gpu`,
  `build_plan`) is pure: it validates inputs, resolves the atlas name and
  the device, decides which stages run, and computes every output path --
  all without importing `brainles_preprocessing` and without touching the
  filesystem beyond checking that input files exist. It is fully testable
  in `.venv`.
- The **execution layer** (`run_plan`, `preprocess_clinical_study`) is thin:
  it builds the brainles objects the plan describes and calls `.run()`.
  Every function here imports `brainles_preprocessing` *inside its body*,
  never at module scope, so importing this module never requires
  `.venv-clinical`.

**A dependency default this module exists to override.**
`AtlasCentricPreprocessor.__init__` defaults `use_gpu=True`, and
`HDBetExtractor.extract`'s own `device` parameter defaults to `0` (GPU 0).
Read against `brainles_preprocessing==0.6.13`'s own source
(`preprocessor/preprocessor.py`, `modality.py`): `AtlasCentricPreprocessor`
stores `self.use_gpu` and `CenterModality.extract_brain_region` computes
`device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else
"cpu")` and passes that explicit `device=` into `HDBetExtractor.extract`,
overriding its own `device=0` default. So the propagation genuinely works --
passing `use_gpu=False` does stop HD-BET from touching a GPU -- but nothing
in the dependency stops `use_gpu=True` being silently the default on a Mac
with no CUDA build. `resolve_use_gpu` exists purely to make sure this
module's caller can never inherit that default by omission (hard
constraint 3: no CUDA-only assumptions, device resolved once from config).

**A second dependency default this module exists to override.**
`HDBetExtractor.extract`'s own signature defaults to `mode="accurate"`
(a 5-fold ensemble) and `do_tta=True` (8 mirror passes) -- and
`CenterModality.extract_brain_region` (the only brainles call site that
reaches it) never passes either keyword, so those silent defaults are what
actually runs: 40 full sliding-window network passes per study. Measured
2026-09-18 on the first real DICOM study on this 16 GB Mac: 2 h 10 min
wall, 16 GB resident, swapping, killed before finishing. HD-BET's own
README documents `mode="fast"` with `do_tta=False` as the CPU setting (one
fold, no mirroring, "only slightly worse"). `run_plan` wraps
`HDBetExtractor` in `_ConfiguredHDBetExtractor` so `cfg.clinical.preprocess
.hd_bet_mode` / `.hd_bet_tta` reach HD-BET the way brainles itself never
forwards them, defaulting to the CPU-safe setting rather than the
dependency's GPU-shaped one.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from neurovision.data.brain_mask import (
    METHOD_PASSES,
    brain_masks,
    inner_brain,
    inner_brain_missing,
    own_outline,
    signal_outside_ml,
    strip_and_normalise,
)
from neurovision.data.dicom_ingest import ROLES
from neurovision.data.parallel_registration import (
    make_child_registrator,
    make_parallel_preprocessor_class,
)
from neurovision.utils.ants_determinism import ants_seed, itk_threads
from neurovision.utils.device import get_device
from neurovision.utils.io import ensure_dir, write_json

logger = logging.getLogger(__name__)

# Mirrors `brainles_preprocessing.constants.Atlas`'s member names, measured
# against brainles-preprocessing==0.6.13 on 2026-08-24. Kept as a plain
# tuple, not imported from the dependency, so `resolve_atlas_name` can run
# with no heavy import at module scope. The guarded test
# `test_atlas_member_names_match_the_dependency` is the tripwire: it asserts
# this tuple equals `[a.name for a in Atlas]` in the real installed package,
# so a brainles upgrade that adds or renames an atlas is caught immediately
# instead of `resolve_atlas_name` silently accepting or rejecting the wrong
# set of names.
_ATLAS_NAMES: tuple[str, ...] = (
    "BRATS_SRI24",
    "BRATS_SRI24_SKULLSTRIPPED",
    "SRI24",
    "SRI24_SKULLSTRIPPED",
    "BRATS_MNI152",
    "MNI152",
)

# Every stage `AtlasCentricPreprocessor.run` can save an intermediate
# directory for, mapped to the keyword argument name `run_plan` passes it
# under. Order matches the pipeline's own execution order (see that
# method's docstring in brainles' source).
# Valid values of `HDBetExtractor.extract`'s own `mode` parameter (see
# brainles_preprocessing.brain_extraction.hd_bet.Mode). Kept as a plain
# tuple, not imported, for the same reason `_ATLAS_NAMES` is: `build_plan`
# must validate `hd_bet_mode` with no heavy import at module scope.
_HD_BET_MODES: tuple[str, ...] = ("fast", "accurate")

# The one method of `brain_mask.METHOD_PASSES` that brainles can also run by itself: HD-BET, once,
# on the centre modality. See `_uses_own_mask` for who does it.
_BRAINLES_MASK_METHOD = "t1ce"
# Where brainles leaves the registered, not yet normalised volumes inside its temp folder.
_REGISTERED_STAGE = ("_brainles_tmp", "atlas-correction")
# How the brain mask of a study was made, written next to it.
BRAIN_MASK_RECORD = "brain_mask.json"
# Atlas -> the same atlas without its skull, on the same grid. Needed to tell a head from a study
# whose skull is already gone; an atlas that is not listed here cannot be used for that check.
_STRIPPED_ATLAS = {"BRATS_SRI24": "BRATS_SRI24_SKULLSTRIPPED", "SRI24": "SRI24_SKULLSTRIPPED"}
# A sequence counts as skull-stripped only if its outline also covers nearly the whole inner brain
# (deeper than 10 mm). Otherwise it is a partial scan, whose outline is not a brain mask. The 90
# stripped studies of note 88 leave out at most 4.1%.
_MIN_INNER_COVERAGE = 0.9
NO_SKULL_WARNING = (
    "The skull had already been removed from these images, so the tool did not remove it again. "
    "If tumour was cut away before the images were sent, the tool cannot see that."
)
_INNER_DEPTH_MM = 10.0

# The atlas version every real-DICOM result in this project was measured with
# (experiments.md notes 55 and 75). Pinned on purpose and never "latest": the
# library's own lookup asks Zenodo for the newest version and would delete our
# local copy if a newer one appeared, silently changing the reference space.
_ATLAS_VERSION = "2.0.0"
# Version 2.0.0 has its own record number on Zenodo, so this address cannot move to a newer one.
_ATLAS_FILE_URL = "https://zenodo.org/records/15927391/files/{name}?download=1"
# SHA-256 of every file in that version, taken from the copy all results were measured with.
_ATLAS_SHA256: dict[str, str] = {
    "brats_MNI152lin_T1_1mm.nii.gz": (
        "bcd5833e172b6554ec60ca80a5aaa3bf53faefe3511eea21b9312790355e1fe5"
    ),
    "brats_sri24.nii": "50ceb5c1f1b727bf578110bea92d80ed801cf6d3207e08b619db548a27023b1b",
    "brats_sri24_skullstripped.nii": (
        "411d00a3bad7dbce3dcd133b7b41e1c4da80476c8bc98256b0b756a98d05f100"
    ),
    "mni_icbm152_t1_tal_nlin_sym_09c.nii": (
        "93359ab97c1c027376397612a9b6c30e95406c15bf8695bd4a8efcb2064eaa34"
    ),
    "sri24.nii": "1e43bd8cc81407f4989ded7cf735afb8c83d8259a55fca543b40215b9f6c9f3d",
    "sri24_skullstripped.nii": "b6a90a8896eb66fc05e9819a8a6554e8c8a788568b0c949603a2cc0f8722417c",
}

_SAVE_DIR_KWARG_BY_STAGE: dict[str, str] = {
    "coregistration": "save_dir_coregistration",
    "atlas_registration": "save_dir_atlas_registration",
    "atlas_correction": "save_dir_atlas_correction",
    "n4_bias_correction": "save_dir_n4_bias_correction",
    "brain_extraction": "save_dir_brain_extraction",
    "defacing": "save_dir_defacing",
    "transformations": "save_dir_transformations",
}


@dataclass(frozen=True)
class PreprocessPlan:
    """Everything decided before any heavy work starts. Pure data.

    Attributes:
        inputs: role -> input NIfTI path, keys a subset of `ROLES`.
        center_role: The role every other modality is co-registered to.
        moving_roles: The other supplied roles, in `ROLES` order.
        atlas: A validated `Atlas` member NAME (e.g. `"BRATS_SRI24"`).
        use_gpu: Resolved GPU flag (see `resolve_use_gpu`).
        run_n4: Whether N4 bias correction runs.
        run_brain_extraction: Whether HD-BET skull-stripping runs.
        hd_bet_mode: `"fast"` or `"accurate"`, forwarded to
            `HDBetExtractor.extract`'s `mode` (see module docstring's
            second dependency-default note). Only meaningful when
            `run_brain_extraction` is True.
        hd_bet_tta: Forwarded to `HDBetExtractor.extract`'s `do_tta`. Only
            meaningful when `run_brain_extraction` is True.
        brain_mask_method: How the brain mask is made, a key of
            `neurovision.data.brain_mask.METHOD_PASSES`. `"t1ce"` is brainles'
            own run; any other method is built from separate HD-BET passes.
        brain_mask_to_template: Turn the head to the orientation of the MNI152 template for
            HD-BET, as its authors ask, and the mask back.
        no_skull_max_ml: A registered sequence with less signal than this outside the atlas brain
            arrived without a skull; HD-BET is then skipped. `None` switches the check off.
        run_defacing: Whether defacing runs.
        registration_seed: Seed set on `ants.config._random_seed` during the run, or `None`
            for unseeded (the old, non-reproducible behaviour).
        registration_threads: Value set for
            `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` while brainles runs, or
            `None` to leave the environment alone.
        registration_workers: How many registrations of one group (co-registration,
            or atlas correction) run side by side, each in its own process. 1 runs
            them one after the other in this process. The results are the same.
        out_dir: Root directory every output path below lives under.
        outputs: role -> final normalised volume path,
            `<out_dir>/<role>.nii.gz`. Skull-stripped when
            `run_brain_extraction` is True; otherwise normalised but still
            skulled (see `run_plan`'s docstring for exactly which brainles
            output path each case wires to).
        brain_mask_path: `<out_dir>/brain_mask.nii.gz`. Only produced when
            `run_brain_extraction` is True.
        intermediate_dirs: stage name -> directory, one entry per stage
            that will actually run, populated only when
            `cfg.clinical.preprocess.keep_intermediate` is true.
        log_file: `<out_dir>/preprocess.log`.
    """

    inputs: dict[str, Path]
    center_role: str
    moving_roles: tuple[str, ...]
    atlas: str
    use_gpu: bool
    run_n4: bool
    run_brain_extraction: bool
    hd_bet_mode: str
    hd_bet_tta: bool
    run_defacing: bool
    registration_seed: int | None
    registration_threads: int | None
    out_dir: Path
    outputs: dict[str, Path]
    brain_mask_path: Path
    intermediate_dirs: dict[str, Path]
    log_file: Path
    brain_mask_method: str = _BRAINLES_MASK_METHOD
    brain_mask_to_template: bool = False
    no_skull_max_ml: float | None = None
    registration_workers: int = 1


@dataclass(frozen=True)
class PreprocessResult:
    """The outcome of executing a `PreprocessPlan`.

    Attributes:
        plan: The plan that was executed.
        outputs: role -> the final volume path actually written (same
            paths as `plan.outputs`, returned here too so a caller does not
            have to reach back into `plan`).
        brain_mask: `plan.brain_mask_path`, whether or not it was produced
            (only produced when `plan.run_brain_extraction` is True).
        stages_run: Names of the stages that actually ran, regardless of
            whether their intermediates were kept.
        warnings: Non-fatal notes -- missing roles, no moving modalities,
            an `out_dir` that already held a previous run's output.
        transformations_dir: `plan.intermediate_dirs["transformations"]`,
            the directory `AtlasCentricPreprocessor.run` was told to write
            every modality's fitted registration transforms into (one
            subdirectory per role, named after that role's own
            `modality_name` -- see
            `neurovision.data.clinical_resample.resample_mask_to_source`,
            which reads this directory back to resample a predicted mask
            from atlas space into a modality's native geometry). `None`
            when the "transformations" stage was not kept -- today that
            only happens if `cfg.clinical.preprocess.keep_intermediate` is
            `False`, since `_stage_flags` always requests this stage, but
            the type stays honest rather than assuming the config can never
            change.
        skull_already_removed: Whether the study arrived without a skull, so that HD-BET was
            skipped and the images' own outline became the brain mask.
    """

    plan: PreprocessPlan
    outputs: dict[str, Path]
    brain_mask: Path
    stages_run: tuple[str, ...]
    warnings: tuple[str, ...]
    # Defaults to None (rather than being a required positional field) so
    # existing call sites that build a PreprocessResult by hand (fakes in
    # tests, e.g. test_app_clinical_jobs.py's _fake_preprocess_clinical_study)
    # do not have to be touched just because this field was added.
    transformations_dir: Path | None = None
    skull_already_removed: bool = False


def resolve_atlas_name(name: str) -> str:
    """Validate a configured atlas name against `brainles_preprocessing.constants.Atlas`.

    Deliberately does not import brainles to do this -- see the module
    docstring. `test_atlas_member_names_match_the_dependency` is the
    tripwire that keeps `_ATLAS_NAMES` honest against the installed
    package.

    Args:
        name: A candidate `Atlas` member name, e.g. `"BRATS_SRI24"`.

    Returns:
        `name`, unchanged, once validated.

    Raises:
        ValueError: If `name` is not one of `_ATLAS_NAMES`, listing the
            valid names.
    """
    if name not in _ATLAS_NAMES:
        raise ValueError(
            f"resolve_atlas_name: unknown atlas {name!r}; expected one of {_ATLAS_NAMES}."
        )
    return name


def resolve_use_gpu(cfg: Any) -> bool:
    """Resolve whether clinical preprocessing should use a GPU.

    Reads `cfg.clinical.preprocess.use_gpu`. When it is a real `bool`, that
    value is honoured outright. When it is `None`, the flag is derived from
    `get_device(cfg).type == "cuda"` -- the same device every other module
    in this project resolves against, so preprocessing can never disagree
    with the rest of the run.

    This function exists because `AtlasCentricPreprocessor.__init__`
    defaults `use_gpu=True` regardless of what hardware is actually
    present. A `None` config value must never fall through to that
    default -- this function is the one and only place that "not
    configured" gets turned into an actual boolean, and it never returns
    `True` unless `get_device` itself resolved to `"cuda"`.

    Args:
        cfg: The root config, exposing `cfg.clinical.preprocess.use_gpu`
            and (when that is `None`) `cfg.device`.

    Returns:
        Whether to request GPU execution from brainles-preprocessing.
    """
    configured = cfg.clinical.preprocess.use_gpu
    if isinstance(configured, bool):
        return configured

    device = get_device(cfg)
    return device.type == "cuda"


def _read_optional_int(preprocess_cfg: Any, key: str, *, minimum: int) -> int | None:
    """Read an optional int config key; absent or null -> None. Rejects bool/other types."""
    value = getattr(preprocess_cfg, key, None)
    if value is None:
        return None
    # bool is a subclass of int; `True` as a seed is almost certainly a config typo.
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"build_plan: {key} must be an int >= {minimum} or null; got {value!r}.")
    return int(value)


def _stage_flags(
    *,
    moving_roles: tuple[str, ...],
    run_n4: bool,
    run_brain_extraction: bool,
    run_defacing: bool,
) -> dict[str, bool]:
    """Which pipeline stages will actually run, given a plan's flags.

    Pure function of the flags rather than of a `PreprocessPlan`, so
    `build_plan` can call it before the plan itself is constructed, and
    `run_plan` can call it again from the plan's own fields -- the two are
    guaranteed to agree because they compute from the same inputs.

    Atlas registration and atlas correction always run: this preprocessor
    is atlas-CENTRIC, that is the entire point of using it. Transformations
    are always saved (when intermediates are kept) because they are the
    provenance record for how the study was moved into atlas space.
    Co-registration only genuinely runs when there is something to
    co-register.
    """
    return {
        "coregistration": bool(moving_roles),
        "atlas_registration": True,
        "atlas_correction": True,
        "n4_bias_correction": run_n4,
        "brain_extraction": run_brain_extraction,
        "defacing": run_defacing,
        "transformations": True,
    }


def _plan_warnings(plan: PreprocessPlan) -> tuple[str, ...]:
    """Structural warnings derivable purely from a built `PreprocessPlan`.

    Shared by `build_plan` (which only logs them -- `PreprocessPlan` itself
    carries no warnings field) and `run_plan` (which also returns them in
    `PreprocessResult.warnings`), so the two can never disagree about what
    was worth warning about.
    """
    warnings: list[str] = []

    missing_roles = tuple(role for role in ROLES if role not in plan.inputs)
    if missing_roles:
        warnings.append(
            f"missing modality role(s) {missing_roles}; only "
            f"{tuple(plan.inputs)} will be preprocessed. Refusing an "
            "incomplete study is a separate, later step (E4), not this one."
        )

    if not plan.moving_roles:
        warnings.append("only the center modality was supplied; there is nothing to co-register.")

    if plan.out_dir.exists() and any(plan.out_dir.iterdir()):
        warnings.append(
            f"out_dir {plan.out_dir} already contains output from a previous run; "
            "it will be overwritten."
        )

    return tuple(warnings)


def build_plan(
    cfg: Any,
    inputs: Mapping[str, Path],
    out_dir: Path | None = None,
) -> PreprocessPlan:
    """Decide every path and every stage flag, without doing any heavy work.

    Touches no heavy dependency and creates no directories -- the only
    filesystem access is checking that each input file exists (and, for
    the overwrite warning, whether `out_dir` already has contents). That is
    what makes this function fully testable in `.venv`.

    Args:
        cfg: The root config, exposing `cfg.clinical.preprocess` (see
            `configs/clinical/default.yaml`) and `cfg.device`.
        inputs: role -> input NIfTI path. Keys must be a subset of
            `ROLES`; need not be all four (see module docstring's edge
            cases -- an incomplete study is legitimate here).
        out_dir: Root output directory. Defaults to
            `cfg.clinical.preprocess.out_dir` when `None`.

    Returns:
        The fully decided `PreprocessPlan`.

    Raises:
        ValueError: If `inputs` is empty, if `cfg.clinical.preprocess
            .center_modality` is not a key of `inputs`, or if `inputs`
            contains a role outside `ROLES`.
        FileNotFoundError: If any input path does not exist -- all missing
            paths are listed together in one error, not one at a time.
    """
    preprocess_cfg = cfg.clinical.preprocess

    if not inputs:
        raise ValueError("build_plan: inputs is empty; at least the center modality is required.")

    unknown_roles = sorted(role for role in inputs if role not in ROLES)
    if unknown_roles:
        raise ValueError(
            f"build_plan: unknown role key(s) {unknown_roles} in inputs; "
            f"expected roles from {ROLES}."
        )

    center_role = preprocess_cfg.center_modality
    if center_role not in inputs:
        raise ValueError(
            f"build_plan: center_modality {center_role!r} (from config) is not a key of "
            f"the supplied inputs {sorted(inputs)}."
        )

    inputs = {role: Path(path) for role, path in inputs.items()}
    missing_files = sorted(str(path) for path in inputs.values() if not path.is_file())
    if missing_files:
        raise FileNotFoundError(f"build_plan: input file(s) not found: {missing_files}")

    # `ROLES` order, never dict-insertion order -- see the class docstring.
    moving_roles = tuple(role for role in ROLES if role in inputs and role != center_role)

    atlas = resolve_atlas_name(str(preprocess_cfg.atlas))
    use_gpu = resolve_use_gpu(cfg)
    run_n4 = bool(preprocess_cfg.n4_bias_correction)
    run_brain_extraction = bool(preprocess_cfg.brain_extraction)
    # No `getattr(..., default)` here, deliberately: a config missing this
    # key must raise the same way it already does for every other required
    # preprocess key, not silently fall back to a Python-side default that
    # config readers cannot see.
    hd_bet_mode = str(preprocess_cfg.hd_bet_mode)
    if hd_bet_mode not in _HD_BET_MODES:
        raise ValueError(
            f"build_plan: unknown hd_bet_mode {hd_bet_mode!r}; expected one of {_HD_BET_MODES}."
        )
    hd_bet_tta = bool(preprocess_cfg.hd_bet_tta)
    run_defacing = bool(preprocess_cfg.defacing)
    # Optional key: configs from before 2026-12-31 mean brainles' own mask.
    brain_mask_method = str(getattr(preprocess_cfg, "brain_mask_method", _BRAINLES_MASK_METHOD))
    brain_mask_to_template = bool(getattr(preprocess_cfg, "brain_mask_to_template", False))
    no_skull_max_ml = getattr(preprocess_cfg, "no_skull_max_ml", None)
    if run_brain_extraction:
        _check_brain_mask_method(
            brain_mask_method, brain_mask_to_template, center_role, tuple(inputs), hd_bet_mode,
            hd_bet_tta, run_n4,
        )  # fmt: skip
    keep_intermediate = bool(preprocess_cfg.keep_intermediate)
    # Optional keys: old configs without them keep working (unseeded).
    registration_seed = _read_optional_int(preprocess_cfg, "registration_seed", minimum=0)
    registration_threads = _read_optional_int(preprocess_cfg, "registration_threads", minimum=1)
    # Absent or null means 1: one registration after the other.
    registration_workers = (
        _read_optional_int(preprocess_cfg, "registration_workers", minimum=1) or 1
    )
    if registration_seed is None:
        logger.warning(
            "registration_seed is null: ANTs registration is unseeded, so the same "
            "study can register differently on every run."
        )

    resolved_out_dir = Path(out_dir) if out_dir is not None else Path(preprocess_cfg.out_dir)

    outputs = {role: resolved_out_dir / f"{role}.nii.gz" for role in inputs}
    brain_mask_path = resolved_out_dir / "brain_mask.nii.gz"
    log_file = resolved_out_dir / "preprocess.log"

    stage_flags = _stage_flags(
        moving_roles=moving_roles,
        run_n4=run_n4,
        run_brain_extraction=run_brain_extraction,
        run_defacing=run_defacing,
    )
    intermediate_dirs: dict[str, Path] = {}
    if keep_intermediate:
        intermediate_dirs = {
            stage: resolved_out_dir / "intermediate" / stage
            for stage, runs in stage_flags.items()
            if runs
        }

    plan = PreprocessPlan(
        inputs=inputs,
        center_role=center_role,
        moving_roles=moving_roles,
        atlas=atlas,
        use_gpu=use_gpu,
        run_n4=run_n4,
        run_brain_extraction=run_brain_extraction,
        hd_bet_mode=hd_bet_mode,
        hd_bet_tta=hd_bet_tta,
        run_defacing=run_defacing,
        registration_seed=registration_seed,
        registration_threads=registration_threads,
        out_dir=resolved_out_dir,
        outputs=outputs,
        brain_mask_path=brain_mask_path,
        intermediate_dirs=intermediate_dirs,
        log_file=log_file,
        brain_mask_method=brain_mask_method,
        brain_mask_to_template=brain_mask_to_template,
        no_skull_max_ml=None if no_skull_max_ml is None else float(no_skull_max_ml),
        registration_workers=registration_workers,
    )

    for warning in _plan_warnings(plan):
        logger.warning(warning)

    return plan


def _check_brain_mask_method(
    method: str,
    to_template: bool,
    center_role: str,
    roles: tuple[str, ...],
    hd_bet_mode: str,
    hd_bet_tta: bool,
    run_n4: bool,
) -> None:
    """Refuses a brain mask setting that would not do what it says.

    Args:
        method: `cfg.clinical.preprocess.brain_mask_method`.
        to_template: `cfg.clinical.preprocess.brain_mask_to_template`.
        center_role: The centre modality.
        roles: The sequences this study has.
        hd_bet_mode: The configured HD-BET mode.
        hd_bet_tta: The configured test-time augmentation.
        run_n4: Whether N4 runs.

    Raises:
        ValueError: If the method is unknown, needs a sequence the study lacks, or is combined
            with settings that only brainles' own run reads.
    """
    if method not in METHOD_PASSES:
        raise ValueError(
            f"build_plan: unknown brain_mask_method {method!r}; expected one of "
            f"{sorted(METHOD_PASSES)}."
        )
    if method == _BRAINLES_MASK_METHOD and not to_template:
        return
    if center_role != "t1ce" or hd_bet_mode != "fast" or hd_bet_tta or run_n4:
        raise ValueError(
            f"build_plan: brain_mask_method {method!r} (brain_mask_to_template {to_template}) was "
            "measured with center_modality t1ce, hd_bet_mode fast, no test-time augmentation and "
            f"no N4; set those, or use {_BRAINLES_MASK_METHOD!r} without turning."
        )
    missing = sorted({sequence for sequence, _ in METHOD_PASSES[method]} - set(roles))
    if missing:
        raise ValueError(f"build_plan: brain_mask_method {method!r} needs {missing}.")


def _uses_own_mask(plan: PreprocessPlan) -> bool:
    """Whether this module makes the brain mask itself instead of leaving it to brainles.

    For the method both know ("t1ce") the results are the same: on a real study (2026-12-31) the
    masks were identical and the volumes differed by at most 3e-8 of their range. Ours takes 8
    seconds and 3 GiB on a CPU, because it computes the convolutions in slabs; brainles' own run
    makes a 16 GB computer swap for minutes. brainles keeps the settings ours was not checked with.
    """
    if not plan.run_brain_extraction:
        return False
    standard = (
        plan.center_role == "t1ce"
        and plan.hd_bet_mode == "fast"
        and not plan.hd_bet_tta
        and not plan.run_n4
    )
    own = plan.brain_mask_method != _BRAINLES_MASK_METHOD or plan.brain_mask_to_template
    return standard or own


def _sequences_without_skull(
    plan: PreprocessPlan, volumes: dict[str, np.ndarray]
) -> tuple[list[str], dict[str, float]]:
    """Which registered sequences arrived with their skull already removed.

    HD-BET was made for whole heads. On a bare brain it cuts into the brain: in the 90 studies of
    the RSNA-MICCAI challenge, whose skull had been removed before publication, it took part of
    the tumour away in 24 (note 88). Research archives often hold such studies.

    Returns:
        The sequences without a skull (empty if the check is off or impossible), and the signal
        outside the atlas brain of every sequence, in mL.
    """
    if plan.no_skull_max_ml is None:
        return [], {}
    if plan.atlas not in _STRIPPED_ATLAS:
        logger.warning("No stripped version of atlas %s: skull check skipped.", plan.atlas)
        return [], {}
    from brainles_preprocessing.constants import Atlas

    atlas = nib.load(str(resolve_atlas_image(Atlas[_STRIPPED_ATLAS[plan.atlas]])))
    atlas_brain = np.squeeze(np.asarray(atlas.dataobj)) > 0
    outside = {role: signal_outside_ml(v, atlas_brain) for role, v in volumes.items()}
    inner = inner_brain(atlas_brain, _INNER_DEPTH_MM)
    bare = [
        role
        for role, ml in outside.items()
        if ml < plan.no_skull_max_ml
        and inner_brain_missing(own_outline({role: volumes[role]}), inner)
        <= 1 - _MIN_INNER_COVERAGE
    ]
    return bare, outside


def _apply_own_brain_mask(plan: PreprocessPlan) -> bool:
    """Makes the brain mask and removes the skull with it.

    brainles has registered the study by now, with the skull still on. The mask comes from
    separate HD-BET passes, or, if a sequence arrived without a skull, from the outline of the
    stripped sequences. The mask, the masked volumes and their scaling are written to the paths
    brainles would have used, so nothing downstream can tell the two routes apart;
    `BRAIN_MASK_RECORD` says what was done.

    Args:
        plan: The executed plan, `brain_mask_method` other than brainles' own.

    Returns:
        Whether the study arrived without a skull.

    Raises:
        RuntimeError: If brainles left no registered volume for a sequence, or HD-BET found no
            brain at all.
    """
    folder = plan.out_dir.joinpath(*_REGISTERED_STAGE)
    center = plan.center_role
    files = {
        role: folder
        / (
            f"atlas_corrected__{center}.nii.gz"
            if role == center
            else f"atlas_corrected__{center}__{role}.nii.gz"
        )
        for role in plan.outputs
    }
    absent = [str(path) for path in files.values() if not path.is_file()]
    if absent:
        raise RuntimeError(f"run_plan: brainles left no registered volume at {absent}.")

    images = {role: nib.load(str(path)) for role, path in files.items()}
    volumes = {role: np.asarray(i.dataobj, dtype=np.float32) for role, i in images.items()}
    bare, outside = _sequences_without_skull(plan, volumes)
    method = plan.brain_mask_method
    turned = plan.brain_mask_to_template
    record = {
        "method": "own outline" if bare else method,
        "to_template": turned and not bare,
        "sequences_without_skull": bare,
        "signal_outside_brain_ml": {role: round(ml, 1) for role, ml in outside.items()},
    }
    if bare:
        logger.info("No skull in %s: HD-BET is skipped.", ", ".join(bare))
        brain = own_outline({role: volumes[role] for role in bare})
    else:
        brain = _hd_bet_mask(plan, files)
    if not brain.any():
        raise RuntimeError(f"run_plan: brain mask method {record['method']!r} found no brain.")
    for role, image in images.items():
        stripped = strip_and_normalise(volumes[role], brain)
        nib.save(nib.Nifti1Image(stripped, image.affine), str(plan.outputs[role]))
    affine = images[center].affine
    nib.save(nib.Nifti1Image(brain.astype(np.uint8), affine), str(plan.brain_mask_path))
    write_json(record, plan.brain_mask_path.with_name(BRAIN_MASK_RECORD))
    return bool(bare)


def _hd_bet_mask(plan: PreprocessPlan, files: dict[str, Path]) -> np.ndarray:
    """The plan's brain mask from HD-BET."""
    method = plan.brain_mask_method
    turned = plan.brain_mask_to_template
    logger.info(
        "Brain mask by %r%s: %d HD-BET passes",
        method, ", head turned to the template" if turned else "", len(METHOD_PASSES[method]),
    )  # fmt: skip
    device = "cuda" if plan.use_gpu else "cpu"
    return brain_masks(files, [method], device, to_template=turned)[method]


def _make_brain_extractor(plan: PreprocessPlan) -> Any:
    """Build the `HDBetExtractor` HD-BET will actually run with.

    `CenterModality.extract_brain_region` (brainles' only call site that
    reaches `HDBetExtractor.extract`) never passes `mode=`/`do_tta=`, so
    the extractor's own defaults (`"accurate"`, `True`) are what silently
    runs unless this wrapper intercepts them -- see the module docstring's
    second "dependency default this module exists to override" note.

    Imports `brainles_preprocessing` inside this function's body, not at
    module scope, matching the rest of this module's execution layer (see
    the "central design constraint" in the module docstring).

    Args:
        plan: A `PreprocessPlan`; only `hd_bet_mode` and `hd_bet_tta` are
            read.

    Returns:
        An `HDBetExtractor` subclass instance whose `extract` defaults to
        `plan.hd_bet_mode` / `plan.hd_bet_tta` whenever a caller (i.e.
        brainles itself) does not pass `mode=`/`do_tta=` explicitly. An
        explicit `mode=`/`do_tta=` from a caller still wins.
    """
    from brainles_preprocessing.brain_extraction import HDBetExtractor

    class _ConfiguredHDBetExtractor(HDBetExtractor):
        """HDBetExtractor whose mode/TTA come from the plan.

        Needed because brainles never forwards either setting itself.
        """

        def __init__(self, mode: str, do_tta: bool) -> None:
            self._mode = mode
            self._do_tta = do_tta

        def extract(
            self,
            input_image_path: Any,
            masked_image_path: Any,
            brain_mask_path: Any,
            mode: Any = None,
            device: Any = 0,
            do_tta: Any = None,
            **kwargs: Any,
        ) -> None:
            return super().extract(
                input_image_path,
                masked_image_path,
                brain_mask_path,
                mode=self._mode if mode is None else mode,
                device=device,
                do_tta=self._do_tta if do_tta is None else do_tta,
                **kwargs,
            )

    return _ConfiguredHDBetExtractor(mode=plan.hd_bet_mode, do_tta=plan.hd_bet_tta)


def run_plan(plan: PreprocessPlan) -> PreprocessResult:
    """Execute a `PreprocessPlan`: co-registration, atlas registration, skull-stripping.

    Creates `plan.out_dir` and its intermediate directories, builds the
    `AtlasCentricPreprocessor` and its modalities exactly as `plan`
    describes, calls `.run(...)` with the plan's save directories, and then
    verifies every promised output file actually exists on disk --
    `brainles-preprocessing` is never trusted to have written what it was
    asked for (see `CLAUDE.md`'s trap 9: a glob that matched nothing has
    already shipped past a green test here).

    Which brainles output path each role is wired to depends on
    `plan.run_brain_extraction`: when True, `plan.outputs[role]` is
    `normalized_bet_output_path` (skull-stripped); when False, it is
    `normalized_skull_output_path` (normalised, atlas-registered, but still
    skulled) -- `plan.outputs[role]` is always written to, either way.

    Every modality is given a `PercentileNormalizer`. This is NOT about
    matching BraTS's training intensity distribution -- `preprocessing.py`'s
    `preprocess_case` does the real (nonzero z-score) normalisation
    afterwards, on the output this function writes. It is about making
    ANTs' registration cost function well-conditioned: registration
    similarity metrics assume roughly comparable intensity ranges across
    the images being aligned, and a raw clinical scan's intensities are on
    an arbitrary, scanner-dependent scale.

    Args:
        plan: A `PreprocessPlan` from `build_plan`.

    Returns:
        A `PreprocessResult` describing what was written.

    Raises:
        RuntimeError: If, after `.run()` returns, any promised output file
            (or the brain mask, when `plan.run_brain_extraction` is True)
            is missing -- names every missing path.
    """
    if plan.registration_threads is not None and "ants" in sys.modules:
        logger.warning(
            "registration_threads=%s requested but ants is already imported in this "
            "process; ITK ignores the thread variable once ants is loaded. Set "
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS in the launching shell instead.",
            plan.registration_threads,
        )
    # The thread variable must be set before brainles imports ants, so it wraps
    # the whole of `_run_plan`, not just `.run()`.
    with itk_threads(plan.registration_threads):
        return _run_plan(plan)


def _download_atlas_file(name: str, target: Path) -> None:
    """Downloads one file of the pinned atlas version; keeps it only if its bytes are right.

    The library's own download is not used: it needs an "archive" link that Zenodo's reply no
    longer contains (seen 2026-12-30), so it fails on every new machine. It would also accept a
    newer atlas version.

    Args:
        name: File name inside the record, e.g. `"brats_sri24.nii"`.
        target: Where the finished file goes. Nothing appears there unless the check passes.

    Raises:
        KeyError: If the pinned version has no file of this name.
        OSError: If the download fails.
        ValueError: If the downloaded bytes are not the pinned ones.
    """
    expected = _ATLAS_SHA256[name]
    url = _ATLAS_FILE_URL.format(name=name)
    ensure_dir(target.parent)
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{url} did not return the pinned file (checksum differs)")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def resolve_atlas_image(atlas_member: Any) -> Path:
    """Return the path of the pinned atlas file, without any network call if it is on disk.

    Args:
        atlas_member: A `brainles_preprocessing.constants.Atlas` member; its
            `.value` is the atlas file name.

    Returns:
        Path to `<atlases folder>/<record>_v<_ATLAS_VERSION>/<file>`.

    Raises:
        RuntimeError: If the file is absent and cannot be downloaded (e.g. offline).
    """
    # Lazy import, like every other brainles use in this module.
    from brainles_preprocessing.utils.zenodo import ATLASES_FOLDER, ATLASES_RECORD_ID

    folder = Path(ATLASES_FOLDER) / f"{ATLASES_RECORD_ID}_v{_ATLAS_VERSION}"
    local = folder / atlas_member.value
    if local.is_file():
        return local

    logger.info("Atlas file %s not found locally; downloading the pinned version.", local)
    error: Exception | None = None
    try:
        _download_atlas_file(atlas_member.value, local)
        return local
    except Exception as exc:  # noqa: BLE001 - any failure gets the same actionable message
        error = exc

    raise RuntimeError(
        f"Atlas file {atlas_member.value!r} is missing and could not be downloaded "
        f"({error!r}). Place it in the folder {folder} -- it is Zenodo record "
        f"{ATLASES_RECORD_ID} version {_ATLAS_VERSION} (https://zenodo.org/records/"
        f"{ATLASES_RECORD_ID}); the pinned version is the one all results were measured with."
    ) from error


def _run_plan(plan: PreprocessPlan) -> PreprocessResult:
    """Body of `run_plan`; see that function."""
    from brainles_preprocessing.constants import Atlas
    from brainles_preprocessing.modality import CenterModality, Modality
    from brainles_preprocessing.n4_bias_correction import SitkN4BiasCorrector
    from brainles_preprocessing.normalization import PercentileNormalizer
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor
    from brainles_preprocessing.registration import ANTsRegistrator

    # The tripwire: a brainles upgrade that adds or renames an Atlas member
    # must fail loudly here, not let `resolve_atlas_name` silently validate
    # against a stale hardcoded tuple.
    live_atlas_names = tuple(member.name for member in Atlas)
    assert live_atlas_names == _ATLAS_NAMES, (
        "clinical_preprocess._ATLAS_NAMES is out of sync with the installed "
        f"brainles_preprocessing.constants.Atlas: this module has {_ATLAS_NAMES}, "
        f"the installed package has {live_atlas_names}. Update _ATLAS_NAMES."
    )

    warnings = _plan_warnings(plan)
    for warning in warnings:
        logger.warning(warning)

    ensure_dir(plan.out_dir)
    for stage_dir in plan.intermediate_dirs.values():
        ensure_dir(stage_dir)

    normalizer = PercentileNormalizer()
    # Our own mask needs the registered volumes with their skull, so brainles then only registers.
    own_mask = _uses_own_mask(plan)
    brainles_strips = plan.run_brain_extraction and not own_mask

    def _output_kwargs(role: str) -> dict[str, Path]:
        if brainles_strips:
            return {"normalized_bet_output_path": plan.outputs[role]}
        return {"normalized_skull_output_path": plan.outputs[role]}

    center_kwargs: dict[str, Any] = {
        "modality_name": plan.center_role,
        "input_path": plan.inputs[plan.center_role],
        "normalizer": normalizer,
        "n4_bias_correction": plan.run_n4,
        **_output_kwargs(plan.center_role),
    }
    if brainles_strips:
        center_kwargs["bet_mask_output_path"] = plan.brain_mask_path
    center_modality = CenterModality(**center_kwargs)

    moving_modalities = [
        Modality(
            modality_name=role,
            input_path=plan.inputs[role],
            normalizer=normalizer,
            n4_bias_correction=plan.run_n4,
            **_output_kwargs(role),
        )
        for role in plan.moving_roles
    ]

    brain_extractor = None
    if brainles_strips:
        brain_extractor = _make_brain_extractor(plan)
        # INFO, once: this is the number that mattered on 2026-09-18 -- the
        # default (accurate + TTA) ran 2h10m on a 16GB Mac and was killed.
        logger.info(
            "HD-BET will run with mode=%r, do_tta=%r",
            plan.hd_bet_mode,
            plan.hd_bet_tta,
        )

    preprocessor_class: type = AtlasCentricPreprocessor
    if plan.registration_workers > 1:
        # Bit-identical results; see parallel_registration.
        preprocessor_class = make_parallel_preprocessor_class(plan.registration_workers)
        registrator = make_child_registrator(plan.registration_seed, plan.registration_threads)
    else:
        registrator = ANTsRegistrator()

    preprocessor = preprocessor_class(
        center_modality=center_modality,
        moving_modalities=moving_modalities,
        registrator=registrator,
        brain_extractor=brain_extractor,
        atlas_image_path=resolve_atlas_image(Atlas[plan.atlas]),
        n4_bias_corrector=SitkN4BiasCorrector() if plan.run_n4 else None,
        temp_folder=plan.out_dir / "_brainles_tmp",
        # This is exactly the guard resolve_use_gpu exists for --
        # AtlasCentricPreprocessor's own default is use_gpu=True.
        use_gpu=plan.use_gpu,
    )

    run_kwargs: dict[str, Path] = {"log_file": plan.log_file}
    for stage, save_dir in plan.intermediate_dirs.items():
        if stage == "brain_extraction" and own_mask:
            continue  # brainles has nothing to save for this stage
        run_kwargs[_SAVE_DIR_KWARG_BY_STAGE[stage]] = save_dir
    with ants_seed(plan.registration_seed):
        preprocessor.run(**run_kwargs)
    skull_already_removed = False
    if own_mask:
        skull_already_removed = _apply_own_brain_mask(plan)
    if skull_already_removed:
        warnings = (*warnings, NO_SKULL_WARNING)
        logger.warning(NO_SKULL_WARNING)

    expected_files = list(plan.outputs.values())
    if plan.run_brain_extraction:
        expected_files.append(plan.brain_mask_path)

    missing = [str(path) for path in expected_files if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"run_plan: brainles-preprocessing did not produce the following expected "
            f"output(s): {missing}. Check {plan.log_file} for what actually ran."
        )

    stage_flags = _stage_flags(
        moving_roles=plan.moving_roles,
        run_n4=plan.run_n4,
        run_brain_extraction=plan.run_brain_extraction,
        run_defacing=plan.run_defacing,
    )
    stages_run = tuple(stage for stage, runs in stage_flags.items() if runs)

    return PreprocessResult(
        plan=plan,
        outputs=dict(plan.outputs),
        brain_mask=plan.brain_mask_path,
        stages_run=stages_run,
        warnings=warnings,
        transformations_dir=plan.intermediate_dirs.get("transformations"),
        skull_already_removed=skull_already_removed,
    )


def preprocess_clinical_study(
    cfg: Any,
    inputs: Mapping[str, Path],
    out_dir: Path | None = None,
) -> PreprocessResult:
    """Plan and run clinical preprocessing for one study in a single call.

    Args:
        cfg: The root config, exposing `cfg.clinical.preprocess` and
            `cfg.device`.
        inputs: role -> input NIfTI path, keys a subset of `ROLES`.
        out_dir: Root output directory. Defaults to
            `cfg.clinical.preprocess.out_dir` when `None`.

    Returns:
        The `PreprocessResult` from executing the built plan.
    """
    plan = build_plan(cfg, inputs, out_dir=out_dir)
    return run_plan(plan)
