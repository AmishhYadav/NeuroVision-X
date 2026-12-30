"""Shared pieces of the Kaggle notebooks: clone at a pinned commit, install, write the folder.

Every line here answers a loss recorded in docs/research_docs/lessons.md or gpu_ledger.md:
clone THEN checkout (a commit cannot be cloned directly), assert the commit, install nnU-Net without
its dependencies (or it replaces Kaggle's own CUDA build of torch), a hard stop for every GPU run.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

REPO_URL = "https://github.com/AmishhYadav/NeuroVision-X.git"
KERNEL_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "kaggle_kernels"

INSTALL_CELL = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
    "nnunetv2==2.8.1", "acvl-utils>=0.2,<0.3", "dynamic-network-architectures>=0.4.4,<0.5",
    "dicom2nifti", "batchgenerators>=0.25", "batchgeneratorsv2>=0.2", "graphviz", "yacs",
    "imagecodecs", "connected-components-3d"], check=True)
import re
_req = (REPO / "requirements.txt").read_text()
_excl = {w for m in re.findall(r"^#\\s*kaggle-exclude:\\s*(.+)$", _req, re.M) for w in m.split()}
_keep = [ln for ln in _req.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
         and re.split(r"[=<>~!\\[]", ln.strip())[0].strip() not in _excl]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_keep], check=True)
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1")
import importlib.metadata as im
print("nnunetv2", im.version("nnunetv2"), "monai", im.version("monai"))
print(f"installed after {(time.time()-T0)/60:.1f} min", flush=True)
"""


def clone_cell(git_sha: str, watchdog_hours: float | None = None) -> str:
    """First cell: imports, optional hard stop, clone, checkout and check of the pinned commit.

    Args:
        git_sha: Full 40-character commit, already pushed.
        watchdog_hours: Kill the whole session after this many hours, or None (CPU runs).

    Raises:
        ValueError: The commit is not a full SHA; a branch name would not pin anything.
    """
    if len(git_sha) != 40 or any(c not in "0123456789abcdef" for c in git_sha):
        raise ValueError(f"need a full 40-character commit SHA, got {git_sha!r}")
    dog = (
        f"""
# A hang must never burn GPU quota: hard exit, whatever is running.
threading.Timer({watchdog_hours} * 3600,
    lambda: (print("NVX_WATCHDOG: hard exit", flush=True), os._exit(3))).start()"""
        if watchdog_hours
        else ""
    )
    return f"""
import os, subprocess, sys, json, time, threading, hashlib, shutil
from pathlib import Path
T0 = time.time(){dog}
def sh(c): print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout, flush=True)
REPO = Path("/kaggle/working/repo")
subprocess.run(["git", "clone", "-q", "{REPO_URL}", str(REPO)], check=True)
subprocess.run(["git", "-C", str(REPO), "checkout", "-q", "{git_sha}"], check=True)
head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                      check=True).stdout.strip()
print("repo at", head); assert head == "{git_sha}"
sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | tail -2")
"""


def write_kernel(
    *,
    slug: str,
    owner: str,
    title_md: str,
    cells: Sequence[str],
    gpu: bool,
    kernel_sources: Sequence[str] = (),
    dataset_sources: Sequence[str] = (),
) -> Path:
    """Writes `<KERNEL_ROOT>/<slug without prefix>/` with the notebook and its metadata.

    The kernel is always private: its inputs and outputs hold patient images whose terms do not
    allow us to pass them on.

    Returns:
        The folder to give to `kaggle kernels push -p`.
    """
    out = KERNEL_ROOT / slug.removeprefix("neurovision-")
    out.mkdir(parents=True, exist_ok=True)
    source = [{"cell_type": "markdown", "metadata": {}, "source": title_md}]
    source += [
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": cell.strip("\n") + "\n",
        }
        for cell in cells
    ]
    notebook = {
        "cells": source,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    code_file = f"{slug}.ipynb"
    (out / code_file).write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true" if gpu else "false",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": list(dataset_sources),
        "competition_sources": [],
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"  # never the P100: this torch build cannot use it
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
