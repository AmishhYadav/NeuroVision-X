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
    competition_sources: Sequence[str] = (),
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
        "competition_sources": list(competition_sources),
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"  # never the P100: this torch build cannot use it
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


# Finds inputs without walking the whole mount (a competition can hold 400,000 files), and checks
# files that come from the internet against the committed hashes.
HELPERS_CELL = """
I = Path("/kaggle/input")
def near(pattern, depth=6):
    for d in range(depth):
        hits = sorted(I.glob("*/" * d + pattern))
        if hits: return hits
    raise FileNotFoundError(pattern)
def only(paths, what):
    paths = sorted(set(paths)); assert len(paths) == 1, (what, paths); return paths[0]
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
    return h.hexdigest()
PUBLIC = {}
for ln in (REPO / "docs/data_manifests/public_tool_files.sha256").read_text().splitlines():
    if ln.strip() and not ln.startswith("#"): PUBLIC[ln.split()[1]] = ln.split()[0]
def check_public(path):
    assert sha(path) == PUBLIC[Path(path).name], (str(path), "SHA MISMATCH")
    print("public file ok", Path(path).name)
"""


def checkpoints_cell(names: Sequence[str]) -> str:
    """Cell that links the project's own checkpoints into the clone, each checked by hash.

    Args:
        names: Repo-relative checkpoint paths, as listed in docs/data_manifests/checkpoints.sha256.
            The Kaggle dataset stores them flattened: `outputs/a/b.pt` becomes `a__b.pt`.
    """
    return f"""
MAP = {{p.removeprefix("outputs/").replace("/", "__"): p for p in {list(names)!r}}}
lines = (REPO / "docs/data_manifests/checkpoints.sha256").read_text().splitlines()
want = {{p.strip(): h for h, p in (ln.split(None, 1) for ln in lines if ln.strip())}}
found = {{p.name: p for p in Path("/kaggle/input").rglob("*.pt") if p.name in MAP}}
assert set(found) == set(MAP), (sorted(found), sorted(MAP))
for flat, rel in MAP.items():
    h = hashlib.sha256()
    with open(found[flat], "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
    assert h.hexdigest() == want[rel], (rel, "SHA MISMATCH")
    dst = REPO / rel; dst.parent.mkdir(parents=True, exist_ok=True); dst.symlink_to(found[flat])
    print("checkpoint ok", rel)
"""


def cohort_cell(jobs: Sequence[dict], hours: float) -> str:
    """Cell that scores cohorts with scripts/severity_ladder.py, uncorrupted images only.

    Args:
        jobs: One dict per run: `name` (output folder), `prep` (a Python expression giving the
            preprocessed folder), `splits` (expression), `split`, `models`, and optionally
            `bridge` (True: compare with the saved clean run of these cases) and `extra`
            (more Hydra overrides).
        hours: Budget per run; the script stops cleanly between chunks.
    """
    return f"""
JOBS = {list(jobs)!r}
for job in JOBS:
    out = Path("/kaggle/working/scored") / job["name"]
    o = "analysis.severity_ladder."
    cmd = [sys.executable, str(REPO / "scripts/severity_ladder.py"), o + "clean_only=true",
           o + "models_to_run=[" + ",".join(job["models"]) + "]", o + "max_hours={hours}",
           f"{{o}}prep_dir={{eval(job['prep'])}}", f"{{o}}splits_path={{eval(job['splits'])}}",
           o + "split=" + job["split"], f"{{o}}out_dir={{out}}",
           o + "nnunet.model_search_root=/kaggle/input", o + "nnunet.work_dir=/tmp/nnunet_work",
           "device=cuda", *job.get("extra", [])]
    if not job.get("bridge"):
        cmd += [f"{{o}}models.{{m}}.reference_metrics=null" for m in job["models"]]
    print("RUN", job["name"], flush=True); t = time.time()
    p = subprocess.Popen(cmd, env=ENV, cwd=REPO, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "it/s]" not in line and "s/it]" not in line: print(line, end="", flush=True)
    p.wait()
    minutes = f"{{(time.time()-t)/60:.1f}} min"
    print("NVX_COHORT", job["name"], "exit", p.returncode, minutes, flush=True)
"""


FINISH_CELL = """
done = sorted(str(p.parent) for p in Path("/kaggle/working").rglob("DONE"))
print("NVX_DONE_SHARDS", len(done)); [print("  ", d) for d in done]
shutil.rmtree(REPO, ignore_errors=True)
for p in Path("/kaggle/working").rglob("*.partial"): shutil.rmtree(p, ignore_errors=True)
tot = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file())
print(f"output {tot/2**20:.1f} MB"); print(f"NVX_SESSION_END {(time.time()-T0)/3600:.2f} h")
"""
