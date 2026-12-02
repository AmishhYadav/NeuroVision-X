"""Tests for scripts/lockbox_check.py. Tiny synthetic NIfTI volumes in tmp_path, CPU only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from tests.script_loader import load_script

lb = load_script("lockbox_check")

SHAPE = (4, 4, 4)
GLOBS = {
    "t1": "*-t1n.nii.gz",
    "t1ce": "*-t1c.nii.gz",
    "t2": "*-t2w.nii.gz",
    "flair": "*-t2f.nii.gz",
}
SUFFIX = {"t1": "t1n", "t1ce": "t1c", "t2": "t2w", "flair": "t2f"}


def _save(path: Path, data: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), str(path))


def _make_case(
    raw: Path,
    cid: str,
    label_values: tuple[int, ...] = (0, 1, 2),
    skip: tuple[str, ...] = (),
    shape_override: dict[str, tuple[int, int, int]] | None = None,
) -> Path:
    d = raw / cid
    d.mkdir(parents=True)
    label = np.zeros(SHAPE)
    for i, v in enumerate(label_values):
        label.flat[i] = v
    _save(d / f"{cid}-seg.nii.gz", label)
    for mod, suf in SUFFIX.items():
        if mod not in skip:
            shp = (shape_override or {}).get(mod, SHAPE)
            _save(d / f"{cid}-{suf}.nii.gz", np.ones(shp))
    return d


def _cfg(raw: Path, out: Path, **extra: object) -> object:
    base = {
        "raw_dir": str(raw),
        "out_dir": str(out),
        "case_ids_file": None,
        "exclude_ids_file": None,
        "label_glob": "*-seg.nii.gz",
        "modality_globs": GLOBS,
        "allowed_label_values": [0, 1, 2, 3],
    }
    base.update(extra)
    return OmegaConf.create(base)


def _row(out: Path, cid: str) -> pd.Series:
    df = pd.read_csv(out / "label_check.csv").set_index("case_id")
    return df.loc[cid]


def test_ok_case_and_outputs(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A")
    summary = lb.run(_cfg(raw, out))
    assert (summary["n_cases"], summary["n_ok"], summary["n_fail"]) == (1, 1, 0)
    row = _row(out, "A")
    assert row["status"] == "ok" and row["label_values_found"] == "0 1 2"
    assert not row["unexpected_values"] and not row["label_empty"]
    assert row["shape_match_t1"] and row["affine_match_flair"]
    saved = json.loads((out / "summary.json").read_text())
    assert {"config", "git_sha", "timestamp_utc", "failing_cases"} <= set(saved)


def test_unexpected_label_value(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A", label_values=(0, 1, 4))
    summary = lb.run(_cfg(raw, out))
    assert summary["n_fail"] == 1
    row = _row(out, "A")
    assert row["unexpected_values"] and row["status"] == "fail"
    assert "unexpected label values" in row["reason"]


def test_empty_label(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A", label_values=(0,))
    lb.run(_cfg(raw, out))
    row = _row(out, "A")
    assert row["label_empty"] and row["status"] == "fail"


def test_missing_modality(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A", skip=("t2",))
    lb.run(_cfg(raw, out))
    row = _row(out, "A")
    assert row["n_t2"] == 0 and row["n_t1"] == 1 and row["status"] == "fail"
    assert "t2" in row["reason"]


def test_shape_mismatch(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A", shape_override={"flair": (4, 4, 5)})
    lb.run(_cfg(raw, out))
    row = _row(out, "A")
    assert not row["shape_match_flair"] and row["shape_match_t1"]
    assert row["status"] == "fail"


def test_excluded_id_overlap_is_error(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A")
    ids = tmp_path / "ids.txt"
    ids.write_text("A\n")
    with pytest.raises(ValueError, match="both"):
        lb.run(_cfg(raw, out, case_ids_file=str(ids), exclude_ids_file=str(ids)))


def test_exclude_file_skips_case(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A")
    _make_case(raw, "B")
    excl = tmp_path / "excl.txt"
    excl.write_text("# already used\nB\n")
    summary = lb.run(_cfg(raw, out, exclude_ids_file=str(excl)))
    assert summary["n_cases"] == 1
    assert "B/" not in (out / "sha256_manifest.txt").read_text()


def test_t1_glob_does_not_match_t1ce(tmp_path: Path) -> None:
    """A case with only a t1ce file must count as missing t1 (substring trap)."""
    d = tmp_path / "raw" / "A"
    d.mkdir(parents=True)
    _save(d / "A-t1c.nii.gz", np.ones(SHAPE))
    assert list(d.glob("*-t1n.nii.gz")) == []
    # the looser, wrong-style pattern WOULD match; the shipped t1 glob must not
    assert list(d.glob("*-t1*.nii.gz")) != []
    row = lb.check_case(d, "*-seg.nii.gz", GLOBS, {0, 1, 2, 3})
    assert row["n_t1"] == 0 and row["n_t1ce"] == 1


def test_manifest_format_and_sorting(tmp_path: Path) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "B")
    _make_case(raw, "A")
    lb.run(_cfg(raw, out))
    lines = (out / "sha256_manifest.txt").read_text().splitlines()
    paths = [ln.split("  ", 1)[1] for ln in lines]
    assert paths == sorted(paths) and len(paths) == 10
    assert paths[0].startswith("A/")
    digest, rel = lines[0].split("  ", 1)
    assert len(digest) == 64
    assert digest == hashlib.sha256((raw / rel).read_bytes()).hexdigest()


def test_main_exit_code_nonzero_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw, out = tmp_path / "raw", tmp_path / "out"
    _make_case(raw, "A", label_values=(0,))
    summary = lb.run(_cfg(raw, out))
    assert summary["n_fail"] == 1
    assert (out / "summary.json").exists() and (out / "label_check.csv").exists()
    # main() is Hydra-wrapped; call its undecorated function to test the exit path.
    monkeypatch.setattr(lb, "run", lambda cfg: summary)
    with pytest.raises(SystemExit) as exc:
        lb.main.__wrapped__(_cfg(raw, out))
    assert exc.value.code == 1
