"""Tests for `neurovision.data.parallel_registration`.

No real registration and no patient data: the child process is faked, or the registrator is.
Tests that need brainles itself call `pytest.importorskip` and run in `.venv-clinical` only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest

from neurovision.data import parallel_registration as parallel

_THREADS_ENV = "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"
_MOVING = ("t1", "t2", "flair")


def _child_paths(folder: Path) -> dict[str, Path]:
    return {
        "fixed_image_path": folder / "fixed.nii.gz",
        "moving_image_path": folder / "moving.nii.gz",
        "transformed_image_path": folder / "co__t1ce__t2.nii.gz",
        "matrix_path": folder / "M_co__t1ce__t2",  # brainles passes it without a suffix
        "log_file_path": folder / "co__t1ce__t2.log",
    }


def _fake_subprocess(
    monkeypatch: pytest.MonkeyPatch, returncode: int = 0, stderr: str = "", leaves: tuple = ()
) -> list[tuple[list[str], dict[str, Any]]]:
    """Replaces the child. It creates the files in `leaves`; returns the recorded calls."""
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def _run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append((command, kwargs))
        for path in leaves:
            path.write_bytes(b"half")
        return subprocess.CompletedProcess(command, returncode, stdout="", stderr=stderr)

    monkeypatch.setattr(parallel.subprocess, "run", _run)
    return calls


# ---------------------------------------------------------------------------
# The child process
# ---------------------------------------------------------------------------


def test_child_command_environment_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_THREADS_ENV, "8")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    calls = _fake_subprocess(monkeypatch)
    paths = _child_paths(tmp_path)

    parallel.register_in_child(**paths, seed=42, threads=1)

    (command, kwargs), *rest = calls
    assert not rest
    assert command[:4] == [
        sys.executable,
        "-P",
        "-m",
        "neurovision.data.parallel_registration",
    ]
    assert json.loads(command[4]) == {**{k: str(v) for k, v in paths.items()}, "seed": 42}
    assert not kwargs.get("shell", False)
    assert kwargs["env"][_THREADS_ENV] == "1"  # not the parent's 8
    assert os.environ[_THREADS_ENV] == "8"  # the parent's own environment is left alone
    # Only the folder holding neurovision, and no empty entry (= the current folder).
    source_root = Path(parallel.__file__).resolve().parents[2]
    assert kwargs["env"]["PYTHONPATH"] == str(source_root)


def test_child_without_thread_count_inherits_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(_THREADS_ENV, raising=False)
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    calls = _fake_subprocess(monkeypatch)

    parallel.register_in_child(**_child_paths(tmp_path), seed=None, threads=None)

    env = calls[0][1]["env"]
    assert _THREADS_ENV not in env
    assert env["PYTHONPATH"].split(os.pathsep)[1:] == ["/somewhere"]
    assert json.loads(calls[0][0][4])["seed"] is None


def test_failed_child_raises_with_last_lines_and_removes_half_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _child_paths(tmp_path)
    half = (paths["transformed_image_path"], tmp_path / "M_co__t1ce__t2.mat")
    stderr = "\n".join(f"line {i}" for i in range(100))
    _fake_subprocess(monkeypatch, returncode=1, stderr=stderr, leaves=half)

    with pytest.raises(RuntimeError) as excinfo:
        parallel.register_in_child(**paths, seed=42, threads=1)

    message = str(excinfo.value)
    assert "co__t1ce__t2" in message and "code 1" in message
    assert message.endswith("line 99")
    assert "line 85\n" in message and "line 84\n" not in message  # the last 15 only
    assert not any(path.exists() for path in half)


def test_child_runs_one_seeded_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[Any] = []

    class _FakeRegistrator:
        def register(self, **kwargs: Any) -> None:
            events.append(("register", kwargs))

    @contextmanager
    def _fake_seed(seed: int | None):
        events.append(("seed", seed))
        yield
        events.append(("unseed", seed))

    registration = types.ModuleType("brainles_preprocessing.registration")
    registration.ANTsRegistrator = _FakeRegistrator  # type: ignore[attr-defined]
    package = types.ModuleType("brainles_preprocessing")
    monkeypatch.setitem(sys.modules, "brainles_preprocessing", package)
    monkeypatch.setitem(sys.modules, "brainles_preprocessing.registration", registration)
    monkeypatch.setattr(parallel, "ants_seed", _fake_seed)

    parallel._run_child(json.dumps({"fixed_image_path": "a", "log_file_path": "b", "seed": 7}))

    assert events == [
        ("seed", 7),
        ("register", {"fixed_image_path": "a", "log_file_path": "b"}),
        ("unseed", 7),
    ]


def test_child_module_import_stays_light() -> None:
    """A child must not spend seconds loading libraries registration never uses."""
    code = (
        "import sys, neurovision.data.parallel_registration;"
        "print([m for m in ('torch', 'monai', 'ants', 'brainles_preprocessing')"
        " if m in sys.modules])"
    )
    source_root = str(Path(parallel.__file__).resolve().parents[2])
    done = subprocess.run(
        [sys.executable, "-P", "-c", code],
        env={**os.environ, "PYTHONPATH": source_root},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "[]"


# ---------------------------------------------------------------------------
# One group side by side
# ---------------------------------------------------------------------------


def test_side_by_side_calls_overlap() -> None:
    barrier = threading.Barrier(3, timeout=5)  # breaks if the calls run one after another
    done: list[str] = []

    def _call(name: str) -> None:
        barrier.wait()
        done.append(name)

    parallel.register_side_by_side([(n, lambda n=n: _call(n)) for n in _MOVING], 3)

    assert sorted(done) == sorted(_MOVING)


def test_side_by_side_failure_names_the_sequence_after_the_others_finish() -> None:
    failed = threading.Event()
    finished: list[str] = []

    def _fail() -> None:
        failed.set()
        raise RuntimeError("ANTs said no")

    def _slow(name: str) -> None:
        assert failed.wait(timeout=5)  # still running when the other one has already failed
        finished.append(name)

    calls = [("t1", lambda: _slow("t1")), ("t2", _fail), ("flair", lambda: _slow("flair"))]
    with pytest.raises(RuntimeError, match=r"registration of 't2' failed: ANTs said no"):
        parallel.register_side_by_side(calls, 3)

    assert sorted(finished) == ["flair", "t1"]


def test_wrong_brainles_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel.metadata, "version", lambda name: "0.7.0")
    with pytest.raises(RuntimeError, match=r"0\.6\.13.*0\.7\.0.*registration_workers"):
        parallel.make_parallel_preprocessor_class(3)


# ---------------------------------------------------------------------------
# With the real brainles classes (.venv-clinical)
# ---------------------------------------------------------------------------


def test_child_registrator_passes_seed_and_keeps_transform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.registration import ANTsRegistrator

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(parallel, "register_in_child", lambda **kwargs: seen.append(kwargs))
    registrator = parallel.make_child_registrator(seed=42, threads=1)
    paths = _child_paths(tmp_path)

    registrator.register(**paths)

    assert seen == [{**paths, "seed": 42, "threads": 1}]
    assert type(registrator).transform is ANTsRegistrator.transform


class _CopyRegistrator:
    """Stands in for ANTs: the "registered" image is a copy of the moving one."""

    def __init__(self, together: int = 1, fail_on: str | None = None) -> None:
        # Calls of one group meet at a barrier, which breaks if they do not overlap.
        self.barrier = threading.Barrier(together, timeout=10) if together > 1 else None
        self.fail_on = fail_on
        self.registered: list[str] = []

    def register(
        self,
        fixed_image_path: Any,
        moving_image_path: Any,
        transformed_image_path: Any,
        matrix_path: Any,
        log_file_path: Any,
    ) -> None:
        name = Path(transformed_image_path).name.removesuffix(".nii.gz")
        if self.barrier is not None and name.startswith(("co__", "atlas_corrected__")):
            self.barrier.wait()
        if name == self.fail_on:
            raise RuntimeError("ANTs said no")
        shutil.copyfile(moving_image_path, transformed_image_path)
        Path(matrix_path).with_suffix(".mat").write_text(name)
        self.registered.append(name)

    def transform(self, moving_image_path: Any, transformed_image_path: Any, **kwargs: Any) -> None:
        shutil.copyfile(moving_image_path, transformed_image_path)


def _run_preprocessor(
    preprocessor_class: type, registrator: _CopyRegistrator, folder: Path
) -> None:
    """A whole brainles run on 4x4x4 volumes, each sequence with its own values."""
    from brainles_preprocessing.modality import CenterModality, Modality
    from brainles_preprocessing.normalization import PercentileNormalizer

    folder.mkdir()
    inputs = {}
    for index, role in enumerate(("t1ce", *_MOVING, "atlas")):
        data = np.random.default_rng(index).random((4, 4, 4)).astype(np.float32)
        inputs[role] = folder / f"in_{role}.nii.gz"
        nib.save(nib.Nifti1Image(data, np.eye(4)), str(inputs[role]))

    def _modality(cls: type, role: str) -> Any:
        return cls(
            modality_name=role,
            input_path=inputs[role],
            normalizer=PercentileNormalizer(),
            normalized_skull_output_path=folder / "out" / f"{role}.nii.gz",
        )

    preprocessor_class(
        center_modality=_modality(CenterModality, "t1ce"),
        moving_modalities=[_modality(Modality, role) for role in _MOVING],
        registrator=registrator,
        atlas_image_path=inputs["atlas"],
        temp_folder=folder / "tmp",
        use_gpu=False,
    ).run(
        save_dir_coregistration=folder / "kept" / "coregistration",
        save_dir_atlas_correction=folder / "kept" / "atlas_correction",
        save_dir_transformations=folder / "kept" / "transformations",
        log_file=folder / "preprocess.log",
    )


def _tree(folder: Path) -> dict[str, Any]:
    """Every output file (logs hold times, so they are left out) with its content."""
    tree: dict[str, Any] = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix == ".log":
            continue
        is_image = path.name.endswith(".nii.gz")
        content = np.asarray(nib.load(path).dataobj).tobytes() if is_image else path.read_bytes()
        tree[str(path.relative_to(folder))] = content
    return tree


def _log_messages(folder: Path) -> list[str]:
    """The messages of brainles' log, without times, code locations and the run's folder."""
    lines = (folder / "preprocess.log").read_text().splitlines()
    return [line.split(" - ", 1)[1].replace(str(folder), "") for line in lines if " - " in line]


def test_parallel_preprocessor_writes_what_the_library_writes(tmp_path: Path) -> None:
    pytest.importorskip("brainles_preprocessing")
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor

    plain = _CopyRegistrator()
    side_by_side = _CopyRegistrator(together=3)
    _run_preprocessor(AtlasCentricPreprocessor, plain, tmp_path / "plain")
    _run_preprocessor(
        parallel.make_parallel_preprocessor_class(3), side_by_side, tmp_path / "parallel"
    )

    expected, actual = _tree(tmp_path / "plain"), _tree(tmp_path / "parallel")
    assert actual.keys() == expected.keys()
    assert [name for name in expected if actual[name] != expected[name]] == []
    assert _log_messages(tmp_path / "parallel") == _log_messages(tmp_path / "plain")
    assert len(_log_messages(tmp_path / "plain")) > 10  # the log was really read
    # Each sequence ends up with its own image, not a neighbour's.
    for role in _MOVING:
        final = actual[f"tmp/atlas-correction/atlas_corrected__t1ce__{role}.nii.gz"]
        assert final == actual[f"in_{role}.nii.gz"]
    # Co-registrations, then the T1CE to the atlas, then the corrections.
    order = side_by_side.registered
    assert sorted(order[:3]) == sorted(f"co__t1ce__{role}" for role in _MOVING)
    assert order[3] == "atlas__t1ce"
    assert sorted(order[4:]) == sorted(f"atlas_corrected__t1ce__{role}" for role in _MOVING)


def test_one_failed_registration_stops_the_job(tmp_path: Path) -> None:
    pytest.importorskip("brainles_preprocessing")
    registrator = _CopyRegistrator(together=3, fail_on="co__t1ce__t2")

    with pytest.raises(RuntimeError, match=r"registration of 't2' failed"):
        _run_preprocessor(
            parallel.make_parallel_preprocessor_class(3), registrator, tmp_path / "run"
        )

    # Its two siblings finished; nothing after the group ran.
    assert sorted(registrator.registered) == ["co__t1ce__flair", "co__t1ce__t1"]
    assert not (tmp_path / "run" / "out").exists()
