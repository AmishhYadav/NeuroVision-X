"""Tests for scripts/merge_nnunet_preprocessed.py: tiny fake datasets, no nnU-Net needed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.script_loader import load_script

mg = load_script("merge_nnunet_preprocessed")

_BASE_LABELS = {"background": 0, "whole tumor": [1, 2, 3], "tumor core": [2, 3], "enhancing": [3]}


def _dataset(root: Path, name: str, cases: list[str], *, cavity: bool = False, **plans) -> Path:
    folder = root / name
    config = folder / "nnUNetPlans_3d_fullres"
    config.mkdir(parents=True)
    for case in cases:
        for suffix in ("_seg.b2nd", ".b2nd", ".pkl"):
            (config / f"{case}{suffix}").write_text(f"{case}{suffix}")
    labels = {**_BASE_LABELS, **({"cavity": [4]} if cavity else {})}
    dataset = {
        "channel_names": {"0": "T1"},
        "labels": labels,
        "regions_class_order": [1, 2, 3] + ([4] if cavity else []),
        "numTraining": len(cases),
    }
    (folder / "dataset.json").write_text(json.dumps(dataset))
    (folder / "nnUNetPlans.json").write_text(
        json.dumps({"dataset_name": name, "patch": [8, 8, 8], **plans})
    )
    (folder / "dataset_fingerprint.json").write_text(json.dumps({"from": name}))
    return folder


def test_merge_links_repeats_and_rewrites_only_the_name(tmp_path: Path) -> None:
    base = _dataset(tmp_path, "Dataset901_A", ["a1", "a2", "a3"])
    extra = _dataset(tmp_path, "Dataset902_B", ["b1", "b2"], cavity=True)
    info = mg.merge(base, extra, tmp_path / "out", "Dataset903_C", extra_repeat=2)
    # 3 base + 2 extra listed twice = 7 names; extra share 4/7.
    assert (info["n_listed"], info["share_extra"]) == (7, round(4 / 7, 4))
    out = tmp_path / "out" / "Dataset903_C"
    config = out / "nnUNetPlans_3d_fullres"
    assert mg.list_cases(config) == ["a1", "a2", "a3", "b1", "b1__r2", "b2", "b2__r2"]
    # The second name points at the first case's own files, image and label alike.
    assert (config / "b2__r2_seg.b2nd").read_text() == "b2_seg.b2nd"
    assert (config / "b2__r2.b2nd").read_text() == "b2.b2nd"
    plans = json.loads((out / "nnUNetPlans.json").read_text())
    assert plans == {"dataset_name": "Dataset903_C", "patch": [8, 8, 8]}
    dataset = json.loads((out / "dataset.json").read_text())
    assert dataset["numTraining"] == 7 and dataset["labels"]["cavity"] == [4]
    assert json.loads((out / "dataset_fingerprint.json").read_text()) == {"from": "Dataset901_A"}
    with pytest.raises(FileExistsError):
        mg.merge(base, extra, tmp_path / "out", "Dataset903_C")


def test_different_plans_are_refused(tmp_path: Path) -> None:
    base = _dataset(tmp_path, "Dataset901_A", ["a1"])
    extra = _dataset(tmp_path, "Dataset902_B", ["b1"], spacing=[2, 2, 2])
    with pytest.raises(ValueError, match="spacing"):
        mg.merge(base, extra, tmp_path / "out", "Dataset903_C")


def test_changed_label_wrong_count_shared_name_and_bad_repeat_are_refused(tmp_path: Path) -> None:
    base = _dataset(tmp_path, "Dataset901_A", ["a1", "x"])
    extra = _dataset(tmp_path, "Dataset902_B", ["b1"])
    with pytest.raises(ValueError, match="expected 3"):
        mg.merge(base, extra, tmp_path / "o1", "D", expect_base=3)
    with pytest.raises(ValueError, match="at least 1"):
        mg.merge(base, extra, tmp_path / "o2", "D", extra_repeat=0)
    shared = _dataset(tmp_path, "Dataset904_S", ["x"])
    with pytest.raises(ValueError, match="share a case name"):
        mg.merge(base, shared, tmp_path / "o3", "D")
    dataset = json.loads((extra / "dataset.json").read_text())
    dataset["labels"]["tumor core"] = [1, 3]  # the oedema/core swap this guard exists for
    (extra / "dataset.json").write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match="tumor core"):
        mg.merge(base, extra, tmp_path / "o4", "D")


def test_incomplete_case_and_stray_file_are_refused(tmp_path: Path) -> None:
    base = _dataset(tmp_path, "Dataset901_A", ["a1", "a2"])
    config = base / "nnUNetPlans_3d_fullres"
    (config / "a2.pkl").unlink()
    with pytest.raises(ValueError, match="incomplete cases \\['a2'\\]"):
        mg.list_cases(config)
    (config / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="unexpected file"):
        mg.list_cases(config)


def test_main_reports_one_line_and_an_exit_code(tmp_path: Path, capsys) -> None:
    base = _dataset(tmp_path, "Dataset901_A", ["a1"])
    extra = _dataset(tmp_path, "Dataset902_B", ["b1"], cavity=True)
    args = ["--base", str(base), "--extra", str(extra), "--out-root", str(tmp_path / "o")]
    args += ["--dataset-folder", "Dataset903_C", "--summary-json", str(tmp_path / "s.json")]
    assert mg.main(args) == 0
    assert "NVX_MERGE: OK base=1 extra=1 listed=2" in capsys.readouterr().out
    assert json.loads((tmp_path / "s.json").read_text())["n_listed"] == 2
    assert mg.main(args) == 1  # the folder exists now
    assert "NVX_MERGE: FAIL" in capsys.readouterr().out
