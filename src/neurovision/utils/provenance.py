"""Which code, weights and libraries produced a result.

Everything here is best effort and read only. A missing git checkout or an
uninstalled library gives `None`, so a report says "not recorded" instead of
failing or guessing.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import threading
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

__all__ = ["git_revision", "file_sha256", "library_versions"]

logger = logging.getLogger(__name__)

_GIT_TIMEOUT_S = 5.0
# The folders whose tracked files can change what a live result looks like.
_CODE_FOLDERS = ("src", "app", "configs")
_HASH_CHUNK_BYTES = 1024 * 1024

_HASH_LOCK = threading.Lock()
# (resolved path, size, mtime_ns) -> digest. A checkpoint is hundreds of MB and
# every job records it, so it is read once per version of the file.
_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _git(root: Path, *args: str) -> str | None:
    """Runs one read-only git command in `root`; `None` if it cannot be run."""
    try:
        # --no-optional-locks: never take the index lock, so this cannot get in
        # the way of someone committing in the same checkout.
        result = subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def git_revision(root: Path) -> tuple[str | None, bool | None]:
    """The commit checked out at `root`, and whether the code differs from it.

    Args:
        root: The repository folder.

    Returns:
        `(sha, modified)`. `sha` is the full commit SHA. `modified` is `True`
        when a tracked file under `src`, `app` or `configs` differs from that
        commit (staged or not), and `None` if that could not be checked.
        `(None, None)` when git or the repository is absent. Never raises.
    """
    sha = _git(root, "rev-parse", "HEAD")
    if not sha:
        return None, None
    status = _git(root, "status", "--porcelain", "--untracked-files=no", "--", *_CODE_FOLDERS)
    return sha, None if status is None else bool(status)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, remembered until its size or modification time changes.

    Args:
        path: The file to hash.

    Returns:
        The hex digest.

    Raises:
        OSError: If the file cannot be read.
    """
    resolved = Path(path).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    with _HASH_LOCK:
        cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached

    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    value = digest.hexdigest()
    with _HASH_LOCK:
        _HASH_CACHE[key] = value
    return value


def library_versions(names: Sequence[str]) -> dict[str, str | None]:
    """Installed version of each named distribution, `None` when it is not installed.

    Args:
        names: Distribution names as pip knows them, e.g. `"HD-BET"`.

    Returns:
        name -> version string or `None`, in the order given.
    """
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
