"""Tests for `neurovision.utils.provenance`, on throwaway repositories in `tmp_path`."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

from neurovision.utils import provenance
from neurovision.utils.provenance import file_sha256, git_revision, library_versions


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A one-commit repository. No git variable may point these commands anywhere else."""
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "repo"
    for folder in ("src", "docs"):
        (root / folder).mkdir(parents=True)
        (root / folder / "a.py").write_text("x = 1\n")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    for args in (["init", "-q"], ["add", "."], [*identity, "commit", "-qm", "one"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


def test_git_revision_of_a_clean_tree(repo: Path) -> None:
    sha, modified = git_revision(repo)
    assert len(sha) == 40
    assert modified is False


def test_git_revision_ignores_untracked_files_and_other_folders(repo: Path) -> None:
    (repo / "src" / "new.py").write_text("y = 2\n")
    (repo / "docs" / "a.py").write_text("x = 2\n")
    assert git_revision(repo)[1] is False


def test_git_revision_sees_a_changed_tracked_file(repo: Path) -> None:
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert git_revision(repo)[1] is True


def test_git_revision_outside_a_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert git_revision(tmp_path) == (None, None)


@pytest.mark.parametrize("error", [FileNotFoundError("git"), subprocess.TimeoutExpired("git", 5.0)])
def test_git_revision_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def _fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(provenance.subprocess, "run", _fail)
    assert git_revision(tmp_path) == (None, None)


def test_file_sha256_matches_and_is_cached_until_the_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    path.write_bytes(b"one")
    first = file_sha256(path)
    assert first == hashlib.sha256(b"one").hexdigest()

    stamp = path.stat().st_mtime_ns
    path.write_bytes(b"two")  # same size
    os.utime(path, ns=(stamp, stamp))
    assert file_sha256(path) == first  # size and time unchanged: not read again

    os.utime(path, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))
    assert file_sha256(path) == hashlib.sha256(b"two").hexdigest()


def test_file_sha256_of_a_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        file_sha256(tmp_path / "nothing.pt")


def test_library_versions_gives_none_for_what_is_not_installed() -> None:
    versions = library_versions(["pytest", "no-such-distribution-nvx"])
    assert versions["pytest"] == pytest.__version__
    assert versions["no-such-distribution-nvx"] is None
