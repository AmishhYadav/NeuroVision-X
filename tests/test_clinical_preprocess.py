"""Tests for `neurovision.data.clinical_preprocess`.

Split the same way the module is split. Tests 1-12 exercise the planning
layer (`resolve_use_gpu`, `resolve_atlas_name`, `build_plan`) -- pure, no
heavy dependency, must run in `.venv`. Tests 13-14 exercise the execution
layer and are guarded with `pytest.importorskip("brainles_preprocessing")`,
following the idiom already used in `tests/test_dicom_ingest.py`: the
`importorskip` call lives inside each guarded test's body, not at module
scope, so every unguarded test above still runs in the main suite.

No real patient data, no real BraTS data, no real ANTs/HD-BET run -- both
need weight downloads and minutes of CPU, which is exactly what CLAUDE.md's
testing rules forbid. Tiny synthetic NIfTIs are written with `nibabel`
wherever a file must exist on disk.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np
import pytest

from neurovision.data import clinical_preprocess
from neurovision.data.clinical_preprocess import (
    PreprocessPlan,
    build_plan,
    resolve_atlas_name,
    resolve_use_gpu,
)
from neurovision.data.dicom_ingest import ROLES

# Real configs/ directory, resolved relative to this file -- same pattern as
# tests/test_train_qc.py's _CONFIG_DIR, so the "reachable at the composed
# path" test composes the PROJECT's actual config, not a hand-built stand-in.
_CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


def _write_tiny_nifti(path: Path) -> Path:
    """Write a trivial 4x4x4 NIfTI volume, for tests that only need a file to exist."""
    data = np.ones((4, 4, 4), dtype=np.float32)
    nib.save(nib.Nifti1Image(data, affine=np.eye(4)), str(path))
    return path


def _make_cfg(tmp_path: Path, **preprocess_overrides: object) -> SimpleNamespace:
    """Build a minimal fake config matching configs/clinical/default.yaml's shape.

    Plain `SimpleNamespace` rather than `OmegaConf.create`, deliberately:
    `omegaconf` (like `hydra`) lives only in `.venv`, and this fixture is
    used by tests that must also collect and run under `.venv-clinical`
    (tests 13-14). `resolve_use_gpu` / `build_plan` only ever do attribute
    access on `cfg`, which `SimpleNamespace` supports identically.

    Only the keys `resolve_use_gpu` / `build_plan` actually read, so a stray
    real key being renamed upstream would NOT be caught here -- that is
    exactly what `test_config_block_is_reachable_at_the_composed_path`
    exists to catch, against the real composed config.
    """
    preprocess = {
        "center_modality": "t1ce",
        "atlas": "BRATS_SRI24",
        "n4_bias_correction": False,
        "brain_extraction": True,
        "hd_bet_mode": "fast",
        "hd_bet_tta": False,
        "defacing": False,
        "use_gpu": None,
        "keep_intermediate": True,
        "out_dir": str(tmp_path / "clinical_preprocess"),
    }
    preprocess.update(preprocess_overrides)
    return SimpleNamespace(
        device="cpu",
        clinical=SimpleNamespace(preprocess=SimpleNamespace(**preprocess)),
    )


# ---------------------------------------------------------------------------
# 1-2. resolve_use_gpu
# ---------------------------------------------------------------------------


def test_resolve_use_gpu_none_derives_from_device(tmp_path: Path) -> None:
    cfg_cpu = _make_cfg(tmp_path, use_gpu=None)
    assert resolve_use_gpu(cfg_cpu) is False

    cfg_forced_true = _make_cfg(tmp_path, use_gpu=True)
    assert resolve_use_gpu(cfg_forced_true) is True

    cfg_forced_false = _make_cfg(tmp_path, use_gpu=False)
    assert resolve_use_gpu(cfg_forced_false) is False


def test_resolve_use_gpu_never_defaults_to_true(tmp_path: Path) -> None:
    """The whole point of this function.

    `AtlasCentricPreprocessor.__init__` (brainles_preprocessing==0.6.13)
    defaults `use_gpu=True` no matter what hardware is present. With
    `use_gpu=None` in config and `cfg.device="cpu"`, `resolve_use_gpu` must
    resolve to False -- never silently inherit that dependency default.
    """
    cfg = _make_cfg(tmp_path, use_gpu=None)
    assert cfg.device == "cpu"
    assert resolve_use_gpu(cfg) is False


# ---------------------------------------------------------------------------
# 3. resolve_atlas_name
# ---------------------------------------------------------------------------


def test_resolve_atlas_name_accepts_valid_and_rejects_invalid() -> None:
    assert resolve_atlas_name("BRATS_SRI24") == "BRATS_SRI24"

    with pytest.raises(ValueError, match="BRATS_SRI24") as excinfo:
        resolve_atlas_name("NOT_A_REAL_ATLAS")
    # The error message must list every valid name, not just the one that
    # happened to match the regex above.
    message = str(excinfo.value)
    for valid_name in ("BRATS_SRI24", "SRI24", "BRATS_MNI152", "MNI152"):
        assert valid_name in message


# ---------------------------------------------------------------------------
# 4-8, 11. build_plan
# ---------------------------------------------------------------------------


def _four_role_inputs(tmp_path: Path) -> dict[str, Path]:
    return {role: _write_tiny_nifti(tmp_path / f"{role}.nii.gz") for role in ROLES}


def test_build_plan_moving_roles_are_in_canonical_order(tmp_path: Path) -> None:
    files = _four_role_inputs(tmp_path)
    cfg = _make_cfg(tmp_path, center_modality="t1ce")

    scrambled = {
        "flair": files["flair"],
        "t1": files["t1"],
        "t2": files["t2"],
        "t1ce": files["t1ce"],
    }
    plan_a = build_plan(cfg, scrambled, out_dir=tmp_path / "out_a")
    assert plan_a.moving_roles == ("t1", "t2", "flair")

    # Rebuilt in the OPPOSITE dict order -- if moving_roles ever leaked dict
    # insertion order, only one of these two orderings would trip it.
    reversed_dict = {
        "t1ce": files["t1ce"],
        "t2": files["t2"],
        "t1": files["t1"],
        "flair": files["flair"],
    }
    plan_b = build_plan(cfg, reversed_dict, out_dir=tmp_path / "out_b")
    assert plan_b.moving_roles == ("t1", "t2", "flair")


def test_build_plan_rejects_missing_center_role(tmp_path: Path) -> None:
    inputs = {"t1": _write_tiny_nifti(tmp_path / "t1.nii.gz")}
    cfg = _make_cfg(tmp_path, center_modality="t1ce")

    with pytest.raises(ValueError, match="t1ce"):
        build_plan(cfg, inputs, out_dir=tmp_path / "out")


def test_build_plan_reports_all_missing_files_at_once(tmp_path: Path) -> None:
    inputs = {
        "t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz"),
        "t1": tmp_path / "does_not_exist_t1.nii.gz",
        "t2": tmp_path / "does_not_exist_t2.nii.gz",
    }
    cfg = _make_cfg(tmp_path, center_modality="t1ce")

    with pytest.raises(FileNotFoundError) as excinfo:
        build_plan(cfg, inputs, out_dir=tmp_path / "out")
    message = str(excinfo.value)
    assert "does_not_exist_t1.nii.gz" in message
    assert "does_not_exist_t2.nii.gz" in message


def test_build_plan_rejects_unknown_role_key(tmp_path: Path) -> None:
    inputs = {
        "t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz"),
        "dwi": _write_tiny_nifti(tmp_path / "dwi.nii.gz"),
    }
    cfg = _make_cfg(tmp_path, center_modality="t1ce")

    with pytest.raises(ValueError, match="dwi"):
        build_plan(cfg, inputs, out_dir=tmp_path / "out")


def test_build_plan_allows_three_modalities_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = {
        role: _write_tiny_nifti(tmp_path / f"{role}.nii.gz") for role in ("t1", "t1ce", "flair")
    }
    cfg = _make_cfg(tmp_path, center_modality="t1ce")

    with caplog.at_level(logging.WARNING):
        plan = build_plan(cfg, inputs, out_dir=tmp_path / "out")

    assert set(plan.inputs) == {"t1", "t1ce", "flair"}
    assert plan.moving_roles == ("t1", "flair")
    assert any("t2" in record.message for record in caplog.records)


def test_build_plan_creates_no_directories(tmp_path: Path) -> None:
    inputs = _four_role_inputs(tmp_path)
    cfg = _make_cfg(tmp_path, center_modality="t1ce")
    out_dir = tmp_path / "out_not_yet_created"

    build_plan(cfg, inputs, out_dir=out_dir)

    assert not out_dir.exists()


def test_build_plan_output_paths(tmp_path: Path) -> None:
    inputs = _four_role_inputs(tmp_path)
    cfg = _make_cfg(tmp_path, center_modality="t1ce")
    out_dir = tmp_path / "out"

    plan = build_plan(cfg, inputs, out_dir=out_dir)

    for role in ROLES:
        assert plan.outputs[role] == out_dir / f"{role}.nii.gz"
    assert plan.brain_mask_path == out_dir / "brain_mask.nii.gz"
    assert plan.log_file == out_dir / "preprocess.log"


def test_build_plan_intermediate_dirs_follow_keep_intermediate(tmp_path: Path) -> None:
    inputs = _four_role_inputs(tmp_path)

    cfg_kept = _make_cfg(tmp_path, center_modality="t1ce", keep_intermediate=True)
    plan_kept = build_plan(cfg_kept, inputs, out_dir=tmp_path / "out_kept")
    # brain_extraction on, n4/defacing off (config defaults), 4 modalities
    # supplied -> coregistration has something to do.
    assert set(plan_kept.intermediate_dirs) == {
        "coregistration",
        "atlas_registration",
        "atlas_correction",
        "brain_extraction",
        "transformations",
    }
    for stage, directory in plan_kept.intermediate_dirs.items():
        assert directory == plan_kept.out_dir / "intermediate" / stage

    cfg_not_kept = _make_cfg(tmp_path, center_modality="t1ce", keep_intermediate=False)
    plan_not_kept = build_plan(cfg_not_kept, inputs, out_dir=tmp_path / "out_not_kept")
    assert plan_not_kept.intermediate_dirs == {}


def test_build_plan_out_dir_with_existing_contents_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = _four_role_inputs(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "t1ce.nii.gz").write_bytes(b"stale")
    cfg = _make_cfg(tmp_path, center_modality="t1ce")

    with caplog.at_level(logging.WARNING):
        build_plan(cfg, inputs, out_dir=out_dir)

    assert any("overwritten" in record.message for record in caplog.records)


def test_build_plan_reads_hd_bet_mode_and_tta(tmp_path: Path) -> None:
    inputs = _four_role_inputs(tmp_path)

    cfg = _make_cfg(tmp_path, hd_bet_mode="accurate", hd_bet_tta=True)
    plan = build_plan(cfg, inputs, out_dir=tmp_path / "out_accurate")
    assert plan.hd_bet_mode == "accurate"
    assert plan.hd_bet_tta is True

    cfg_default = _make_cfg(tmp_path, hd_bet_mode="fast", hd_bet_tta=False)
    plan_default = build_plan(cfg_default, inputs, out_dir=tmp_path / "out_fast")
    assert plan_default.hd_bet_mode == "fast"
    assert plan_default.hd_bet_tta is False


def test_build_plan_rejects_unknown_hd_bet_mode(tmp_path: Path) -> None:
    inputs = _four_role_inputs(tmp_path)
    cfg = _make_cfg(tmp_path, hd_bet_mode="ultra")

    with pytest.raises(ValueError, match="ultra") as excinfo:
        build_plan(cfg, inputs, out_dir=tmp_path / "out")
    message = str(excinfo.value)
    assert "fast" in message
    assert "accurate" in message


def test_build_plan_missing_hd_bet_mode_key_raises(tmp_path: Path) -> None:
    """`build_plan` must not invent a default for a config missing this key.

    Built as a raw `SimpleNamespace` with the key genuinely absent (rather
    than via `_make_cfg`, which always supplies it) -- same style as the
    other required preprocess keys, none of which fall back silently either.
    """
    inputs = _four_role_inputs(tmp_path)
    preprocess = SimpleNamespace(
        center_modality="t1ce",
        atlas="BRATS_SRI24",
        n4_bias_correction=False,
        brain_extraction=True,
        hd_bet_tta=False,
        # hd_bet_mode deliberately omitted.
        defacing=False,
        use_gpu=None,
        keep_intermediate=True,
        out_dir=str(tmp_path / "clinical_preprocess"),
    )
    cfg = SimpleNamespace(device="cpu", clinical=SimpleNamespace(preprocess=preprocess))

    with pytest.raises(AttributeError):
        build_plan(cfg, inputs, out_dir=tmp_path / "out")


def test_build_plan_is_frozen_dataclass(tmp_path: Path) -> None:
    inputs = _four_role_inputs(tmp_path)
    cfg = _make_cfg(tmp_path, center_modality="t1ce")
    plan = build_plan(cfg, inputs, out_dir=tmp_path / "out")

    assert isinstance(plan, PreprocessPlan)
    with pytest.raises(Exception):  # noqa: B017 - frozen dataclass raises FrozenInstanceError
        plan.center_role = "t1"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 12. Real composed config
# ---------------------------------------------------------------------------


def test_config_block_is_reachable_at_the_composed_path() -> None:
    """The REAL project config, composed through Hydra, must expose the
    clinical preprocessing block at `cfg.clinical.preprocess` -- the exact
    path `build_plan` and `resolve_use_gpu` read.

    Same regression shape as
    tests/test_train_qc.py::test_config_block_is_reachable_at_the_composed_path:
    a hand-built OmegaConf fixture that puts "preprocess" at the wrong
    nesting level would pass every other test in this file while the real
    composed config never produces that shape.

    `hydra` lives only in `.venv` (the main training stack), not
    `.venv-clinical`, hence the `importorskip` -- unlike the module's own
    `pytest.importorskip("brainles_preprocessing")` guards below, this one
    is about test-environment availability, not about the code under test.
    """
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(version_base="1.3", config_dir=_CONFIG_DIR):
        cfg = hydra.compose(config_name="config")

    assert "clinical" in cfg
    assert "preprocess" in cfg.clinical
    assert "preprocess" not in cfg  # NOT cfg.preprocess

    preprocess_cfg = cfg.clinical.preprocess
    expected_keys = {
        "center_modality",
        "atlas",
        "n4_bias_correction",
        "brain_extraction",
        "hd_bet_mode",
        "hd_bet_tta",
        "defacing",
        "use_gpu",
        "keep_intermediate",
        "out_dir",
        "registration_workers",
    }
    assert expected_keys <= set(preprocess_cfg.keys())
    assert preprocess_cfg.registration_workers == 3


# ---------------------------------------------------------------------------
# 13-14. Execution layer -- guarded, needs .venv-clinical.
# ---------------------------------------------------------------------------


def test_atlas_member_names_match_the_dependency() -> None:
    """The upgrade tripwire: our hardcoded `_ATLAS_NAMES` must equal the
    installed brainles_preprocessing.constants.Atlas's own member names.
    """
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.constants import Atlas

    from neurovision.data.clinical_preprocess import _ATLAS_NAMES

    assert _ATLAS_NAMES == tuple(member.name for member in Atlas)


def test_make_brain_extractor_forwards_plan_mode_and_tta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan's `hd_bet_mode`/`hd_bet_tta` must reach `HDBetExtractor.extract`.

    `HDBetExtractor.extract` (the base class, real package) is monkeypatched
    to record its kwargs instead of running real HD-BET -- no weight
    download, no network call. Same idiom `test_run_plan_raises_when_outputs
    _are_missing` below already uses: import the real dependency under
    `pytest.importorskip`, monkeypatch just the method that would otherwise
    do heavy work.
    """
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.brain_extraction import HDBetExtractor

    from neurovision.data.clinical_preprocess import _make_brain_extractor, build_plan

    captured: dict[str, Any] = {}

    def _fake_extract(
        self: Any,
        input_image_path: Any,
        masked_image_path: Any,
        brain_mask_path: Any,
        mode: Any = None,
        device: Any = 0,
        do_tta: Any = None,
        **kwargs: Any,
    ) -> None:
        captured["mode"] = mode
        captured["do_tta"] = do_tta

    monkeypatch.setattr(HDBetExtractor, "extract", _fake_extract)

    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}

    # Plan says fast + no TTA: the extractor must default to that when the
    # (fake) caller passes neither mode= nor do_tta=.
    cfg = _make_cfg(tmp_path, hd_bet_mode="fast", hd_bet_tta=False)
    plan = build_plan(cfg, inputs, out_dir=tmp_path / "out_fast")
    extractor = _make_brain_extractor(plan)
    extractor.extract("in.nii.gz", "masked.nii.gz", "mask.nii.gz")
    assert captured["mode"] == "fast"
    assert captured["do_tta"] is False

    # An explicit mode=/do_tta= from a caller still wins over the plan.
    extractor.extract("in.nii.gz", "masked.nii.gz", "mask.nii.gz", mode="accurate", do_tta=True)
    assert captured["mode"] == "accurate"
    assert captured["do_tta"] is True

    # Plan says accurate + TTA: the extractor must default to that instead.
    cfg_accurate = _make_cfg(tmp_path, hd_bet_mode="accurate", hd_bet_tta=True)
    plan_accurate = build_plan(cfg_accurate, inputs, out_dir=tmp_path / "out_accurate")
    extractor_accurate = _make_brain_extractor(plan_accurate)
    extractor_accurate.extract("in.nii.gz", "masked.nii.gz", "mask.nii.gz")
    assert captured["mode"] == "accurate"
    assert captured["do_tta"] is True


def test_run_plan_raises_when_outputs_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`.run()` is monkeypatched to a no-op -- no real ANTs, no real HD-BET,
    no weight download, no network call for the atlas fetch either. This
    only checks that `run_plan` refuses to trust brainles silently produced
    nothing.
    """
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor
    from brainles_preprocessing.preprocessor import atlas_centric_preprocessor as acp_module

    from neurovision.data.clinical_preprocess import build_plan, run_plan

    # AtlasCentricPreprocessor.__init__ fetches the real atlas file over the
    # network when given an Atlas enum member -- avoid that entirely.
    monkeypatch.setattr(acp_module, "fetch_atlases", lambda: tmp_path)
    monkeypatch.setattr(clinical_preprocess, "resolve_atlas_image", lambda member: tmp_path)
    monkeypatch.setattr(AtlasCentricPreprocessor, "run", lambda self, **kwargs: None)

    inputs = {
        "t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz"),
        "t1": _write_tiny_nifti(tmp_path / "t1.nii.gz"),
    }
    # "accurate" leaves the brain extraction to brainles itself.
    cfg = _make_cfg(tmp_path, center_modality="t1ce", hd_bet_mode="accurate")
    out_dir = tmp_path / "out"
    plan = build_plan(cfg, inputs, out_dir=out_dir)

    with pytest.raises(RuntimeError) as excinfo:
        run_plan(plan)

    message = str(excinfo.value)
    assert str(plan.outputs["t1ce"]) in message
    assert str(plan.outputs["t1"]) in message
    assert str(plan.brain_mask_path) in message


# ---------------------------------------------------------------------------
# Registration determinism: seed + thread pinning
# ---------------------------------------------------------------------------

_THREADS_ENV = "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"


def test_build_plan_reads_registration_keys(tmp_path: Path) -> None:
    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    cfg = _make_cfg(tmp_path, registration_seed=7, registration_threads=2)
    plan = build_plan(cfg, inputs, out_dir=tmp_path / "out")
    assert plan.registration_seed == 7
    assert plan.registration_threads == 2


def test_build_plan_absent_registration_keys_are_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    cfg = _make_cfg(tmp_path)  # fixture has neither key
    with caplog.at_level(logging.WARNING):
        plan = build_plan(cfg, inputs, out_dir=tmp_path / "out")
    assert plan.registration_seed is None
    assert plan.registration_threads is None
    assert "unseeded" in caplog.text


@pytest.mark.parametrize(
    "overrides",
    [
        {"registration_seed": -1},
        {"registration_seed": "x"},
        {"registration_seed": True},
        {"registration_threads": 0},
        {"registration_threads": -2},
        {"registration_threads": "x"},
    ],
)
def test_build_plan_rejects_bad_registration_values(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    cfg = _make_cfg(tmp_path, **overrides)
    with pytest.raises(ValueError):
        build_plan(cfg, inputs, out_dir=tmp_path / "out")


def test_run_plan_passes_seed_and_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ANTs is seeded and the thread env var set during `.run()`; both restored after."""
    pytest.importorskip("brainles_preprocessing")
    pytest.importorskip("ants")
    import os

    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor
    from brainles_preprocessing.preprocessor import atlas_centric_preprocessor as acp_module

    from neurovision.data.clinical_preprocess import run_plan

    monkeypatch.setattr(acp_module, "fetch_atlases", lambda: tmp_path)
    monkeypatch.setattr(clinical_preprocess, "resolve_atlas_image", lambda member: tmp_path)
    monkeypatch.delenv(_THREADS_ENV, raising=False)
    seen: dict[str, Any] = {}

    def _fake_run(self: Any, **kwargs: Any) -> None:
        import ants.config as ants_config

        seen["seed"] = ants_config._random_seed
        seen["threads"] = os.environ.get(_THREADS_ENV)

    monkeypatch.setattr(AtlasCentricPreprocessor, "run", _fake_run)

    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    cfg = _make_cfg(tmp_path, registration_seed=42, registration_threads=1)
    plan = build_plan(cfg, inputs, out_dir=tmp_path / "out")
    with pytest.raises(RuntimeError):  # outputs are not written; irrelevant here
        run_plan(plan)

    import ants.config as ants_config

    assert seen["seed"] == 42
    assert ants_config._random_seed is None
    assert seen["threads"] == "1"
    assert _THREADS_ENV not in os.environ


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [({}, 1), ({"registration_workers": None}, 1), ({"registration_workers": 3}, 3)],
)
def test_build_plan_reads_registration_workers(
    tmp_path: Path, overrides: dict[str, Any], expected: int
) -> None:
    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    plan = build_plan(_make_cfg(tmp_path, **overrides), inputs, out_dir=tmp_path / "out")
    assert plan.registration_workers == expected


@pytest.mark.parametrize("value", [0, -1, "3", True])
def test_build_plan_rejects_bad_registration_workers(tmp_path: Path, value: object) -> None:
    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    cfg = _make_cfg(tmp_path, registration_workers=value)
    with pytest.raises(ValueError, match="registration_workers"):
        build_plan(cfg, inputs, out_dir=tmp_path / "out")


@pytest.mark.parametrize("workers", [1, 3])
def test_run_plan_uses_child_processes_only_with_several_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """One worker is exactly the library's preprocessor and registrator, as before."""
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor
    from brainles_preprocessing.registration import ANTsRegistrator

    monkeypatch.setattr(clinical_preprocess, "resolve_atlas_image", lambda member: tmp_path)
    seen: dict[str, Any] = {}

    def _fake_run(self: Any, **kwargs: Any) -> None:
        seen["preprocessor"] = type(self)
        seen["registrator"] = self.registrator

    monkeypatch.setattr(AtlasCentricPreprocessor, "run", _fake_run)
    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    cfg = _make_cfg(
        tmp_path, registration_seed=42, registration_threads=1, registration_workers=workers
    )
    with pytest.raises(RuntimeError):  # outputs are not written; irrelevant here
        clinical_preprocess.run_plan(build_plan(cfg, inputs, out_dir=tmp_path / "out"))

    assert issubclass(seen["preprocessor"], AtlasCentricPreprocessor)
    assert (seen["preprocessor"] is AtlasCentricPreprocessor) == (workers == 1)
    assert (type(seen["registrator"]) is ANTsRegistrator) == (workers == 1)
    if workers > 1:
        assert (seen["registrator"].seed, seen["registrator"].threads) == (42, 1)


# ---------------------------------------------------------------------------
# Pinned atlas resolution: no network when the file is on disk
# ---------------------------------------------------------------------------


def _fake_zenodo(monkeypatch: pytest.MonkeyPatch, atlases_folder: Path) -> SimpleNamespace:
    """Inject a fake `brainles_preprocessing.utils.zenodo` and return a fake atlas member."""
    import sys
    import types

    def _never_fetch() -> Path:
        raise AssertionError("the library's own download must never be used")

    zenodo = types.ModuleType("brainles_preprocessing.utils.zenodo")
    zenodo.ATLASES_FOLDER = atlases_folder  # type: ignore[attr-defined]
    zenodo.ATLASES_RECORD_ID = "15236131"  # type: ignore[attr-defined]
    zenodo.fetch_atlases = _never_fetch  # type: ignore[attr-defined]
    for name in ("brainles_preprocessing", "brainles_preprocessing.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "brainles_preprocessing.utils.zenodo", zenodo)
    return SimpleNamespace(value="brats_sri24.nii")


def _fake_download(monkeypatch: pytest.MonkeyPatch, answer: bytes | Exception) -> list[str]:
    """Replaces the network: every request gets `answer`. Returns the list of asked addresses."""
    import io

    asked: list[str] = []

    def _urlopen(url: str, timeout: float) -> io.BytesIO:
        asked.append(url)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(clinical_preprocess.urllib.request, "urlopen", _urlopen)
    return asked


def test_resolve_atlas_image_uses_local_file_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = tmp_path / "15236131_v2.0.0" / "brats_sri24.nii"
    newer = tmp_path / "15236131_v3.0.0" / "brats_sri24.nii"
    for f in (pinned, newer):
        f.parent.mkdir()
        f.write_bytes(b"x")
    member = _fake_zenodo(monkeypatch, tmp_path)
    asked = _fake_download(monkeypatch, AssertionError("no network when the file is on disk"))
    assert clinical_preprocess.resolve_atlas_image(member) == pinned
    assert asked == []


def test_resolve_atlas_image_downloads_the_pinned_file_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    member = _fake_zenodo(monkeypatch, tmp_path)
    asked = _fake_download(monkeypatch, b"atlas")
    monkeypatch.setitem(
        clinical_preprocess._ATLAS_SHA256, "brats_sri24.nii", hashlib.sha256(b"atlas").hexdigest()
    )
    path = clinical_preprocess.resolve_atlas_image(member)
    assert path == tmp_path / "15236131_v2.0.0" / "brats_sri24.nii"
    assert path.read_bytes() == b"atlas"
    assert asked == ["https://zenodo.org/records/15927391/files/brats_sri24.nii?download=1"]
    assert [p.name for p in path.parent.iterdir()] == ["brats_sri24.nii"]


@pytest.mark.parametrize(
    ("answer", "cause"), [(b"an error page", ValueError), (OSError("offline"), OSError)]
)
def test_resolve_atlas_image_refuses_wrong_bytes_and_explains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: bytes | Exception,
    cause: type[Exception],
) -> None:
    member = _fake_zenodo(monkeypatch, tmp_path)
    _fake_download(monkeypatch, answer)
    with pytest.raises(RuntimeError) as excinfo:
        clinical_preprocess.resolve_atlas_image(member)
    folder = tmp_path / "15236131_v2.0.0"
    assert str(folder) in str(excinfo.value) and "2.0.0" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, cause)
    assert list(folder.iterdir()) == []  # neither the file nor a partial download is left behind


def test_atlas_checksums_match_the_committed_manifest() -> None:
    manifest = Path(__file__).parents[1] / "docs/data_manifests/public_tool_files.sha256"
    rows = [ln.split() for ln in manifest.read_text().splitlines() if not ln.startswith("#")]
    committed = {row[1]: row[0] for row in rows if row}
    assert clinical_preprocess._ATLAS_SHA256["brats_sri24.nii"] == committed["brats_sri24.nii"]


def test_run_plan_passes_a_path_not_an_enum_as_atlas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preprocessor must receive a file Path (no network), not an `Atlas` member."""
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor

    seen: dict[str, Any] = {}

    def _fake_init(self: Any, **kwargs: Any) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(AtlasCentricPreprocessor, "__init__", _fake_init)
    monkeypatch.setattr(AtlasCentricPreprocessor, "run", lambda self, **kwargs: None)
    fake_atlas = tmp_path / "atlas.nii"
    monkeypatch.setattr(clinical_preprocess, "resolve_atlas_image", lambda member: fake_atlas)

    inputs = {"t1ce": _write_tiny_nifti(tmp_path / "t1ce.nii.gz")}
    plan = build_plan(_make_cfg(tmp_path), inputs, out_dir=tmp_path / "out")
    with pytest.raises(RuntimeError):  # outputs are not written; irrelevant here
        clinical_preprocess.run_plan(plan)

    assert seen["atlas_image_path"] == fake_atlas
    assert isinstance(seen["atlas_image_path"], Path)


# ---------------------------------------------------------------------------
# A brain mask of our own
# ---------------------------------------------------------------------------


def _four_inputs(tmp_path: Path) -> dict[str, Path]:
    return {
        r: _write_tiny_nifti(tmp_path / f"in_{r}.nii.gz") for r in ("t1", "t1ce", "t2", "flair")
    }


def test_which_settings_leave_the_brain_mask_to_brainles(tmp_path: Path) -> None:
    def own(**overrides: Any) -> bool:
        cfg = _make_cfg(tmp_path, **overrides)
        plan = build_plan(cfg, _four_inputs(tmp_path), out_dir=tmp_path / "out")
        return clinical_preprocess._uses_own_mask(plan)

    assert own() and own(brain_mask_method="t1ce+t1")  # the default is t1ce: ours, same result
    assert own(brain_mask_to_template=True)
    assert not own(brain_extraction=False)
    assert not own(hd_bet_mode="accurate")
    assert not own(hd_bet_tta=True)
    assert not own(n4_bias_correction=True)
    assert not own(center_modality="t1")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"brain_mask_method": "t9"}, "unknown brain_mask_method"),
        ({"brain_mask_method": "t1ce+t1", "hd_bet_tta": True}, "was measured with"),
        ({"brain_mask_method": "t1ce+t1", "hd_bet_mode": "accurate"}, "was measured with"),
        ({"brain_mask_method": "t1ce+t1", "n4_bias_correction": True}, "was measured with"),
        ({"brain_mask_to_template": True, "hd_bet_mode": "accurate"}, "without turning"),
    ],
)
def test_brain_mask_method_refuses_settings_it_would_ignore(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_plan(_make_cfg(tmp_path, **overrides), _four_inputs(tmp_path), tmp_path / "out")


def test_brain_mask_method_needs_its_sequences(tmp_path: Path) -> None:
    inputs = _four_inputs(tmp_path)
    del inputs["flair"]
    cfg = _make_cfg(tmp_path, brain_mask_method="t1ce+flair")
    with pytest.raises(ValueError, match="needs .'flair'."):
        build_plan(cfg, inputs, out_dir=tmp_path / "out")


def _registered_volumes(plan: Any) -> np.ndarray:
    """What brainles leaves behind: four registered volumes with values 1..n."""
    folder = plan.out_dir / "_brainles_tmp" / "atlas-correction"
    folder.mkdir(parents=True)
    values = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
    for role in plan.outputs:
        name = "atlas_corrected__t1ce" + ("" if role == "t1ce" else f"__{role}")
        nib.save(nib.Nifti1Image(values, np.diag([2.0, 2, 2, 1])), str(folder / f"{name}.nii.gz"))
    return values


@pytest.mark.parametrize("turned", [False, True])
def test_own_brain_mask_is_applied_to_every_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turned: bool
) -> None:
    cfg = _make_cfg(tmp_path, brain_mask_method="t1ce+t1", brain_mask_to_template=turned)
    plan = build_plan(cfg, _four_inputs(tmp_path), out_dir=tmp_path / "out")
    values = _registered_volumes(plan)
    brain = values > 9  # drops the first of three layers
    asked: list[tuple] = []

    def _fake_masks(
        files: dict[str, Path], methods: list[str], device: str, *, to_template: bool
    ) -> dict:
        asked.append((sorted(files), methods, device, to_template))
        return {methods[0]: brain}

    monkeypatch.setattr(clinical_preprocess, "brain_masks", _fake_masks)
    clinical_preprocess._apply_own_brain_mask(plan)

    assert asked == [(["flair", "t1", "t1ce", "t2"], ["t1ce+t1"], "cpu", turned)]
    mask = nib.load(str(plan.brain_mask_path))
    np.testing.assert_array_equal(np.asarray(mask.dataobj), brain)
    np.testing.assert_allclose(mask.affine, np.diag([2.0, 2, 2, 1]))
    for path in plan.outputs.values():
        out = nib.load(str(path))
        np.testing.assert_allclose(np.asarray(out.dataobj), np.where(brain, values, 0) / 27.0)
        np.testing.assert_allclose(out.affine, np.diag([2.0, 2, 2, 1]))

    monkeypatch.setattr(
        clinical_preprocess, "brain_masks", lambda f, m, d, to_template: {m[0]: brain & False}
    )
    with pytest.raises(RuntimeError, match="found no brain"):
        clinical_preprocess._apply_own_brain_mask(plan)


def _registered_study(plan: Any, volumes: dict[str, np.ndarray]) -> None:
    folder = plan.out_dir / "_brainles_tmp" / "atlas-correction"
    folder.mkdir(parents=True)
    for role, values in volumes.items():
        name = "atlas_corrected__t1ce" + ("" if role == "t1ce" else f"__{role}")
        nib.save(nib.Nifti1Image(values, np.eye(4)), str(folder / f"{name}.nii.gz"))


@pytest.fixture
def small_atlas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> np.ndarray:
    """A 40 mm cube of brain in a 60 mm box stands in for the stripped atlas."""
    pytest.importorskip("brainles_preprocessing")
    brain = np.zeros((60, 60, 60), dtype=np.float32)
    brain[10:50, 10:50, 10:50] = 1.0
    path = tmp_path / "atlas.nii"
    nib.save(nib.Nifti1Image(brain[..., None], np.eye(4)), str(path))  # the real file is 4D too
    monkeypatch.setattr(clinical_preprocess, "resolve_atlas_image", lambda member: path)
    return brain > 0


@pytest.mark.parametrize(
    ("t1ce_has_skull", "others_have_skull", "bare"),
    [(False, False, True), (False, True, True), (True, True, False)],
)
def test_a_study_without_a_skull_is_not_stripped_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_atlas: np.ndarray,
    t1ce_has_skull: bool,
    others_have_skull: bool,
    bare: bool,
) -> None:
    brain = small_atlas
    head = np.where(brain, 100.0, 60.0).astype(np.float32)
    stripped = np.where(brain, 100.0, 0.0).astype(np.float32)
    cfg = _make_cfg(tmp_path, no_skull_max_ml=20.0)
    plan = build_plan(cfg, _four_inputs(tmp_path), out_dir=tmp_path / "out")
    _registered_study(
        plan,
        {r: head if (t1ce_has_skull if r == "t1ce" else others_have_skull) else stripped
         for r in plan.outputs},
    )  # fmt: skip
    cut = brain.copy()
    cut[10:30] = False  # HD-BET on a bare brain: half of it gone
    asked: list[Any] = []

    def _fake_masks(files: Any, methods: Any, device: str, *, to_template: bool) -> dict:
        asked.append(methods)
        return {methods[0]: cut}

    monkeypatch.setattr(clinical_preprocess, "brain_masks", _fake_masks)
    assert clinical_preprocess._apply_own_brain_mask(plan) is bare
    mask = np.asarray(nib.load(str(plan.brain_mask_path)).dataobj) > 0
    np.testing.assert_array_equal(mask, brain if bare else cut)
    assert bool(asked) is not bare
    record = json.loads((plan.out_dir / clinical_preprocess.BRAIN_MASK_RECORD).read_text())
    assert record["method"] == ("own outline" if bare else "t1ce")
    assert ("t1ce" in record["sequences_without_skull"]) is bare
    if others_have_skull:
        assert record["signal_outside_brain_ml"]["flair"] > 20.0


def test_a_partial_scan_is_not_taken_for_a_stripped_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_atlas: np.ndarray
) -> None:
    """Little signal outside the brain, but the outline covers only a slab of it."""
    slab = np.where(small_atlas, 100.0, 0.0).astype(np.float32)
    slab[:, :, :35] = 0.0
    cfg = _make_cfg(tmp_path, no_skull_max_ml=20.0)
    plan = build_plan(cfg, _four_inputs(tmp_path), out_dir=tmp_path / "out")
    _registered_study(plan, {r: slab for r in plan.outputs})
    monkeypatch.setattr(
        clinical_preprocess, "brain_masks", lambda f, m, d, to_template: {m[0]: small_atlas}
    )
    assert clinical_preprocess._apply_own_brain_mask(plan) is False


def test_the_skull_check_is_off_by_default_and_for_other_atlases(tmp_path: Path) -> None:
    volumes = {"t1ce": np.zeros((3, 3, 3), dtype=np.float32)}
    for overrides in ({}, {"no_skull_max_ml": 20.0, "atlas": "MNI152"}):
        plan = build_plan(
            _make_cfg(tmp_path, **overrides), _four_inputs(tmp_path), out_dir=tmp_path / "out"
        )
        assert clinical_preprocess._sequences_without_skull(plan, volumes) == ([], {})


def test_own_brain_mask_names_missing_registered_volumes(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, brain_mask_method="t1ce+t1")
    plan = build_plan(cfg, _four_inputs(tmp_path), out_dir=tmp_path / "out")
    with pytest.raises(RuntimeError, match="no registered volume"):
        clinical_preprocess._apply_own_brain_mask(plan)


def test_run_plan_with_own_mask_lets_brainles_only_register(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor

    monkeypatch.setattr(clinical_preprocess, "resolve_atlas_image", lambda member: tmp_path)
    monkeypatch.setattr(
        clinical_preprocess,
        "_make_brain_extractor",
        lambda plan: pytest.fail("brainles must not strip the skull here"),
    )
    cfg = _make_cfg(tmp_path, brain_mask_method="t1ce+t1")
    plan = build_plan(cfg, _four_inputs(tmp_path), out_dir=tmp_path / "out")
    seen: dict[str, Any] = {}

    def _fake_run(self: Any, **kwargs: Any) -> None:
        seen.update(kwargs, extractor=self.brain_extractor)
        _registered_volumes(plan)

    monkeypatch.setattr(AtlasCentricPreprocessor, "run", _fake_run)
    monkeypatch.setattr(
        clinical_preprocess,
        "brain_masks",
        lambda f, m, d, to_template: {m[0]: np.ones((3, 3, 3), dtype=bool)},
    )
    result = clinical_preprocess.run_plan(plan)

    assert seen["extractor"] is None and "save_dir_brain_extraction" not in seen
    assert "brain_extraction" in result.stages_run  # the skull was removed, by us
    assert all(path.is_file() for path in [*result.outputs.values(), result.brain_mask])
