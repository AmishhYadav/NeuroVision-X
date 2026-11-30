"""Tests for scripts/paper_provenance.py (tiny synthetic inputs, CPU, no real results)."""

from __future__ import annotations

import json

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from tests.script_loader import load_script

mod = load_script("paper_provenance")


def test_count_parameters_tiny_module():
    # Linear(3, 2): 3*2 weights + 2 biases = 8. Freezing the bias leaves 6 trainable.
    layer = nn.Linear(3, 2)
    layer.bias.requires_grad_(False)
    assert mod.count_parameters(layer) == {"total": 8, "trainable": 6}


def test_count_state_dict_parameters_skips_integer_buffers():
    sd = {"w": torch.zeros(2, 3), "num_batches_tracked": torch.zeros(1, dtype=torch.long)}
    assert mod.count_state_dict_parameters(sd) == 6


def _table(accepted, usable):
    return pd.DataFrame(
        {
            "case_id": [f"c{i}" for i in range(len(accepted))],
            "accepted": accepted,
            "usable": usable,
        }
    )


def test_paired_silent_failure_point_estimate_and_ci():
    # A: cases 0,1 are silent failures (accepted, unusable) -> 2/10. B: only case 0 -> 1/10.
    n = 10
    acc = [True] * n
    use_a = [False, False] + [True] * 8
    use_b = [False] + [True] * 9
    # Shuffle B's row order: the function must pair by case_id, not by position.
    table_b = _table(acc, use_b).iloc[::-1].reset_index(drop=True)
    res = mod.paired_silent_failure(_table(acc, use_a), table_b, n_boot=200, ci=0.95, seed=42)
    assert res["difference_a_minus_b"] == pytest.approx(0.1)
    assert (res["n_silent_a"], res["n_silent_b"], res["n"]) == (2, 1, 10)
    assert res["ci_lo"] <= 0.1 <= res["ci_hi"]


def test_silent_failure_requires_accepted_and_unusable():
    df = _table([True, True, False, False], [False, True, False, True]).set_index("case_id")
    assert mod.silent_failure_indicator(df).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_paired_silent_failure_rejects_mismatched_cases():
    a, b = _table([True] * 3, [True] * 3), _table([True] * 4, [True] * 4)
    with pytest.raises(ValueError):
        mod.paired_silent_failure(a, b, n_boot=10, ci=0.95, seed=0)


def test_thick_slice_volume_median_of_ratios(tmp_path):
    # Ratios are 1, 0.5, 2 (median 1.0); a ratio of medians would give 60/100 = 0.6.
    df = pd.DataFrame(
        {
            "model": "m",
            "kind": "thick_slice",
            "level_index": 4,
            "severity": 7.0,
            "pred_voxels_WT": [100, 50, 60],
            "gt_voxels_WT": [100, 100, 30],
        }
    )
    f = tmp_path / "per_case.csv"
    df.to_csv(f, index=False)
    out = mod.thick_slice_volume_table([f])
    assert out["median_wt_volume_ratio"].iloc[0] == pytest.approx(1.0)
    assert out["n_cases"].iloc[0] == 3


def test_run_writes_not_measured_when_sources_missing(tmp_path):
    cfg = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "param_models": [],
            "nnunet_checkpoint": str(tmp_path / "no_such_checkpoint.pth"),
            "silent_failure": {
                "table_nnunet": str(tmp_path / "a.csv"),
                "table_deployed": str(tmp_path / "b.csv"),
                "label_a": "a",
                "label_b": "b",
                "n_boot": 10,
                "ci": 0.95,
                "seed": 1,
            },
            "thick_slice": {"roots": [str(tmp_path / "nowhere")], "patterns": ["*.csv"]},
        }
    )
    mod.run(cfg)
    out = tmp_path / "out"
    params = json.loads((out / "param_counts.json").read_text())
    assert params["models"]["nnunet_gatea"]["value"].startswith("not measured:")
    sf = json.loads((out / "ssa_silent_failure_paired.json").read_text())
    assert sf["measured"] is False and sf["value"].startswith("not measured:")
    vol = json.loads((out / "thick_slice_volume.json").read_text())
    assert vol["value"].startswith("not measured:")
