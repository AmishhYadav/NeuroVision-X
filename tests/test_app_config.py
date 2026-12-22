"""Tests for the demo backend's settings defaults (`app/backend/config.py`, `jobs.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.backend import config, jobs

_ENV_VARS = (
    "NVX_EXPERIMENT",
    "NVX_EVAL_DIR",
    "NVX_CHECKPOINT",
    "NVX_REPORT_DIR",
    "NVX_JOB_DIR",
    "NVX_CACHE_DIR",
)


@pytest.fixture
def settings_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Clears NVX_* vars and points REPO_ROOT at tmp_path so no real directory is created."""
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(jobs, "REPO_ROOT", tmp_path)
    config.get_settings.cache_clear()
    yield tmp_path
    config.get_settings.cache_clear()


def test_defaults_are_the_neurovision_row(settings_env: Path) -> None:
    s = config.get_settings()
    assert s.experiment == "neurovision"
    assert s.eval_dir == settings_env / "outputs/neurovision/eval_test"
    assert s.checkpoint == settings_env / "outputs/neurovision/checkpoints/best.pt"
    assert s.report_dir == settings_env / "outputs/report_neurovision/reports"
    assert jobs.job_root(s) == settings_env / "outputs/clinical_jobs"


def test_baseline_experiment_gives_baseline_row(
    settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NVX_EXPERIMENT", "baseline_unet3d")
    s = config.get_settings()
    assert s.eval_dir == settings_env / "outputs/eval_test_baseline_unet3d"
    assert s.checkpoint == settings_env / "outputs/checkpoints/baseline_unet3d/best.pt"
    assert s.report_dir == settings_env / "outputs/report_baseline/reports"


def test_only_eval_dir_set_still_gets_neurovision_report_dir(
    settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The author's exact case: NVX_EXPERIMENT + NVX_EVAL_DIR and nothing else."""
    monkeypatch.setenv("NVX_EXPERIMENT", "neurovision")
    monkeypatch.setenv("NVX_EVAL_DIR", "outputs/neurovision/eval_test")
    s = config.get_settings()
    assert s.report_dir == settings_env / "outputs/report_neurovision/reports"


def test_explicit_report_dir_wins(settings_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVX_REPORT_DIR", "elsewhere/reports")
    s = config.get_settings()
    assert s.report_dir == settings_env / "elsewhere/reports"
    # The other defaults are untouched by one override.
    assert s.eval_dir == settings_env / "outputs/neurovision/eval_test"


def test_unknown_experiment_uses_repo_convention(
    settings_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NVX_EXPERIMENT", "my_run")
    s = config.get_settings()
    assert s.experiment == "my_run"
    assert s.eval_dir == settings_env / "outputs/my_run/eval_test"
    assert s.checkpoint == settings_env / "outputs/my_run/checkpoints/best.pt"
    assert s.report_dir == settings_env / "outputs/report_my_run/reports"
