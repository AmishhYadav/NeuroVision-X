"""Tests for scripts/conformal_halftest.py. Tiny synthetic curves, CPU, no real data."""

from __future__ import annotations

import numpy as np
import pytest
from omegaconf import OmegaConf

from neurovision.uncertainty.conformal import CaseLossCurve
from tests.script_loader import load_script

ht = load_script("conformal_halftest")

GRID = (0.1, 0.5)


def _curves(n: int, region: str, gt: list[int] | None = None) -> list[CaseLossCurve]:
    """n cases; at tau=0.1 nothing is missed, at tau=0.5 everything is (miss rate 0 then 1)."""
    gts = gt if gt is not None else [100] * n
    return [CaseLossCurve(f"c{i:03d}", region, g, GRID, (0, g), (g, 0)) for i, g in enumerate(gts)]


def test_halving_sizes_and_pairing() -> None:
    v2 = ht._load_v2()
    perms = v2.make_perms(189, 5, 42)
    assert perms.shape == (5, 189)
    assert len(perms[0, : 189 // 2]) == 94 and len(perms[0, 189 // 2 :]) == 95
    # each halving is a true partition, and the same seed gives the same halvings (pairing)
    assert all(sorted(p) == list(range(189)) for p in perms)
    assert np.array_equal(perms, v2.make_perms(189, 5, 42))


def test_crc_threshold_known() -> None:
    """Loss 0 at tau 0.1 and 1 at tau 0.5: CRC adjusted risk is 1/95 (ok) then 1 (not ok)."""
    perms = ht._load_v2().make_perms(40, 4, 42)
    rows = ht.halve_cell(
        _curves(40, "WT"), perms, alphas=[0.2], delta=0.1, empty="exclude", order_seed=42
    )
    crc = next(r for r in rows if r["guarantee"] == "crc")
    assert crc["n_feasible"] == 4
    assert crc["median_threshold"] == 0.1
    assert crc["mean_realised"] == 0.0
    assert crc["verdict"] == "holds"  # v2 wording; run() maps it to "consistent"


def test_empty_reference_conventions() -> None:
    v2 = ht._load_v2()
    gts = [100] * 38 + [0, 0]
    perms = v2.make_perms(40, 3, 42)
    et = ht.halve_cell(
        _curves(40, "ET", gts), perms, alphas=[0.2], delta=0.1, empty="zero", order_seed=42
    )
    wt = ht.halve_cell(
        _curves(40, "WT", gts), perms, alphas=[0.2], delta=0.1, empty="exclude", order_seed=42
    )
    assert et[0]["n_excluded_empty"] == 0  # ET empty -> loss 0, kept
    assert wt[0]["n_excluded_empty"] == 2  # TC/WT empty -> excluded and counted


@pytest.mark.parametrize(
    ("v2_verdict", "word"),
    [("holds", "consistent"), ("FAILS", "differs"), ("infeasible", "infeasible")],
)
def test_verdict_words(v2_verdict: str, word: str) -> None:
    assert ht.verdict_word(v2_verdict) == word


def test_verdict_boundary() -> None:
    """CRC: mean == alpha + 2 MCSE is consistent; just above differs. RCPS likewise with delta."""
    v2 = ht._load_v2()
    # 100 halvings, realised = 0.1 +- noise. Build values then place alpha exactly on the line.
    r = np.array([0.08, 0.12] * 50)
    mean, mcse = r.mean(), r.std(ddof=1) / np.sqrt(r.size)
    on_line = mean - 2 * mcse  # alpha such that mean == alpha + 2 MCSE
    assert v2.summarise_resplits(r, on_line + 1e-9, "crc", 0.1)["verdict"] == "holds"
    assert v2.summarise_resplits(r, on_line - 1e-6, "crc", 0.1)["verdict"] == "FAILS"
    # RCPS: P(realised > 0.1) = 0.5 here, far above delta + 2 MCSE
    assert v2.summarise_resplits(r, 0.1, "rcps", 0.1)["verdict"] == "FAILS"
    assert v2.summarise_resplits(r, 0.2, "rcps", 0.1)["verdict"] == "holds"


def test_wrong_grid_is_refused(tmp_path) -> None:
    thresholds = np.linspace(0.1, 0.9, 5)
    path = tmp_path / "curves.npz"
    np.savez(
        path,
        thresholds=thresholds,
        WT__case_ids=np.array(["a", "b"]),
        WT__gt_voxels=np.array([10, 10]),
        WT__fn_voxels=np.zeros((2, 5), dtype=np.int64),
        WT__mask_voxels=np.zeros((2, 5), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="extended grid"):
        ht.load_test_curves(path, ["WT"])


def test_run_end_to_end(tmp_path) -> None:
    """Full run on tiny synthetic 73-point curves: writes summary.csv/json, paired verdicts."""
    import json

    import pandas as pd

    n_t, n = 73, 20
    grid = np.linspace(0.05, 0.95, n_t)
    fn = np.zeros((n, n_t), dtype=np.int64)
    fn[:, -1] = 100  # miss everything only at the top threshold
    arrays: dict[str, np.ndarray] = {"thresholds": grid}
    for r in ("ET", "TC", "WT"):
        arrays[f"{r}__case_ids"] = np.array([f"c{i:03d}" for i in range(n)])
        arrays[f"{r}__gt_voxels"] = np.full(n, 100)
        arrays[f"{r}__fn_voxels"] = fn
        arrays[f"{r}__mask_voxels"] = np.full((n, n_t), 100)
    npz = tmp_path / "curves.npz"
    np.savez(npz, **arrays)
    pd.DataFrame(
        {"model": [], "region": [], "alpha": [], "guarantee": [], "n_feasible": []}
    ).to_csv(tmp_path / "x.csv", index=False)
    cfg = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "n_halvings": 3,
            "seed": 42,
            "rcps_order_seed": 42,
            "alphas": [0.2],
            "delta": 0.1,
            "regions": ["ET", "TC", "WT"],
            "empty": {"ET": "zero", "TC": "exclude", "WT": "exclude"},
            "models": {
                "m": {
                    "test_curves": str(npz),
                    "val_fits": str(tmp_path / "x.csv"),
                    "resplits": str(tmp_path / "x.csv"),
                }
            },
        }
    )
    csv_path, json_path = ht.run(cfg)
    table = pd.read_csv(csv_path)
    assert len(table) == 3 * 1 * 2  # regions x alphas x guarantees
    crc = table[table.guarantee == "crc"]
    assert set(crc.verdict) == {"consistent"}
    assert (crc.median_threshold < 0.95).all()  # never picks the all-missing top threshold
    meta = json.loads(json_path.read_text())
    assert meta["n_halvings"] == 3 and meta["n_calibration"] == 10 and meta["n_evaluation"] == 10
