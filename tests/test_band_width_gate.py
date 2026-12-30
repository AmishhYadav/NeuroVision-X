"""Tests for scripts/band_width_gate.py: tiny synthetic cohorts, hand-computed values."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from neurovision.analysis.statistics import holm_bonferroni
from tests.script_loader import load_script

gate = load_script("band_width_gate")

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "analysis" / "band_width_gate.yaml"
GRID = [0.1, 0.5, 0.9]


def write_cohort(
    folder: Path,
    wt: list[tuple[int, int]],
    tc: list[tuple[int, int]],
    ent: list[float],
    dice: list[tuple[float, float]],
    usable_dice: list[bool],
    usable_volume: list[bool],
    qc_prefix: str = "qc_pred_",
) -> dict:
    """Writes the four source files; `wt`/`tc` are (generous, strict) voxel counts per case."""
    folder.mkdir(parents=True, exist_ok=True)
    n = len(wt)
    ids = [f"case{i:02d}" for i in range(n)]
    pd.DataFrame(
        {"case_id": ids, "usable_dice": usable_dice, "usable_volume": usable_volume}
    ).to_csv(folder / "volumes.csv", index=False)
    arrays = {"thresholds": np.array(GRID)}
    for region, voxels in (("WT", wt), ("TC", tc)):
        mask = np.array([[g, (g + s) // 2, s] for g, s in voxels], dtype=np.int64)
        arrays[f"{region}__case_ids"] = np.array(ids[::-1])  # another order than the tables
        arrays[f"{region}__gt_voxels"] = np.zeros(n, dtype=np.int64)
        arrays[f"{region}__fn_voxels"] = np.zeros((n, 3), dtype=np.int64)
        arrays[f"{region}__mask_voxels"] = mask[::-1]
    np.savez(folder / "curves.npz", **arrays)
    pd.DataFrame({"case_id": ids, "ENT": ent}).to_csv(folder / "entropy.csv", index=False)
    pd.DataFrame(
        {
            "case_id": ids,
            f"{qc_prefix}WT": [d[0] for d in dice],
            f"{qc_prefix}TC": [d[1] for d in dice],
        }
    ).to_csv(folder / "qc.csv", index=False)
    return {
        "volumes": str(folder / "volumes.csv"),
        "curves": str(folder / "curves.npz"),
        "entropy": str(folder / "entropy.csv"),
        "qc": str(folder / "qc.csv"),
        "qc_prefix": qc_prefix,
        "n_expected": n,
    }


def small_cohort(folder: Path) -> DictConfig:
    """Three cases: widths ln 2.5, 0 (empty mask) and ln 8 (from TC)."""
    source = write_cohort(
        folder,
        wt=[(2000, 500), (0, 0), (1000, 500)],
        tc=[(1000, 500), (0, 0), (3500, 0)],
        ent=[0.3, float("nan"), 0.1],
        dice=[(0.9, 0.6), (0.2, 0.4), (0.8, 0.85)],
        usable_dice=[True, False, True],
        usable_volume=[False, False, True],
    )
    cfg = OmegaConf.load(CONFIG)
    cfg.cohorts = {"tiny": source}
    return cfg


def test_band_width_signals_and_labels_by_hand(tmp_path):
    frame = gate.load_cohort("tiny", small_cohort(tmp_path))
    assert list(frame["case_id"]) == ["case00", "case01", "case02"]
    # l(v) = ln(v + 0.5): case00 WT ln(2.5/1.0), TC ln(1.5/1.0); case02 TC ln(4.0/0.5).
    np.testing.assert_allclose(frame["BW_WT"], [math.log(2.5), 0.0, math.log(1.5)])
    np.testing.assert_allclose(frame["BW_TC"], [math.log(1.5), 0.0, math.log(8.0)])
    np.testing.assert_allclose(frame["BW"], [math.log(2.5), 0.0, math.log(8.0)])
    assert list(frame["ENT"]) == [0.3, np.inf, 0.1]  # no entropy = most suspicious
    np.testing.assert_allclose(frame["QC"], [-0.6, -0.2, -0.8])
    assert list(frame["unusable_dice"]) == [False, True, False]
    assert list(frame["unusable_volume"]) == [True, True, False]


def test_case_id_mismatch_and_wrong_count_raise(tmp_path):
    cfg = small_cohort(tmp_path)
    cfg.cohorts.tiny.n_expected = 4
    with pytest.raises(ValueError, match="volumes.csv: 3 cases, expected 4"):
        gate.load_cohort("tiny", cfg)

    cfg.cohorts.tiny.n_expected = 3
    entropy = pd.read_csv(tmp_path / "entropy.csv")
    entropy.loc[0, "case_id"] = "stranger"
    entropy.to_csv(tmp_path / "entropy.csv", index=False)
    with pytest.raises(ValueError, match="entropy.csv: case ids differ"):
        gate.load_cohort("tiny", cfg)


def test_repeated_id_in_a_source_raises(tmp_path):
    cfg = small_cohort(tmp_path)
    qc = pd.read_csv(tmp_path / "qc.csv")
    pd.concat([qc, qc.iloc[[0]]]).to_csv(tmp_path / "qc.csv", index=False)
    with pytest.raises(ValueError, match="qc.csv: repeated case ids"):
        gate.load_cohort("tiny", cfg)


def test_threshold_off_the_grid_raises(tmp_path):
    cfg = small_cohort(tmp_path)
    cfg.strict_threshold = 0.95
    with pytest.raises(ValueError, match="threshold 0.95 is not on the curve grid"):
        gate.load_cohort("tiny", cfg)


def test_negative_band_width_raises(tmp_path):
    cfg = small_cohort(tmp_path)
    cfg.generous_threshold, cfg.strict_threshold = 0.9, 0.1  # swapped: the width turns negative
    with pytest.raises(ValueError, match="band width is negative"):
        gate.load_cohort("tiny", cfg)


@pytest.mark.parametrize(
    ("file", "column", "value", "message"),
    [
        ("volumes.csv", "usable_dice", "yes", "only True or False"),
        ("volumes.csv", "usable_volume", np.nan, "only True or False"),
        ("qc.csv", "qc_pred_TC", np.nan, "predicted Dice is NaN"),
    ],
)
def test_bad_values_raise(tmp_path, file, column, value, message):
    cfg = small_cohort(tmp_path)
    table = pd.read_csv(tmp_path / file, dtype=object)
    table.loc[0, column] = value
    table.to_csv(tmp_path / file, index=False)
    with pytest.raises(ValueError, match=message):
        gate.load_cohort("tiny", cfg)


def test_three_rules_counted_by_hand_and_strict_at_the_cut():
    frame = pd.DataFrame(
        {
            # case:            0     1     2     3     4     5
            "BW": [1.0, 1.01, 2.0, 0.5, 0.5, 0.5],  # case 0 sits exactly on the cut
            "predicted_dice_WT": [0.9, 0.9, 0.6, 0.7, 0.69, 0.9],  # case 3 exactly on it
            "predicted_dice_TC": [0.9, 0.9, 0.9, 0.9, 0.9, 0.4],
        }
    )
    ruled = gate.apply_rules(frame, cut=1.0, below={"WT": 0.7, "TC": 0.5})
    assert list(ruled["refused_band"]) == [False, True, True, False, False, False]
    assert list(ruled["refused_deployed"]) == [False, False, True, False, True, True]

    unusable = np.array([True, True, True, False, False, False])
    band = gate.gate_counts(ruled["refused_band"], unusable)
    assert (band["n_refused"], band["n_unusable_refused"], band["n_usable_refused"]) == (2, 2, 0)
    assert band["share_unusable_refused"] == pytest.approx(2 / 3)
    assert band["n_unusable_passed"] == 1
    deployed = gate.gate_counts(ruled["refused_deployed"], unusable)
    assert deployed["share_unusable_refused"] == pytest.approx(1 / 3)
    assert deployed["share_usable_refused"] == pytest.approx(2 / 3)
    either = gate.gate_counts(ruled["refused_band"] | ruled["refused_deployed"], unusable)
    assert either["share_refused"] == pytest.approx(4 / 6)
    assert either["share_unusable_refused"] == pytest.approx(2 / 3)
    assert either["n_unusable_passed"] == 1
    # Clopper-Pearson for 0 of 3: from 0 to 1 - 0.025 ** (1/3).
    assert band["share_usable_refused_lo"] == 0.0
    assert band["share_usable_refused_hi"] == pytest.approx(1 - 0.025 ** (1 / 3))

    nothing_unusable = gate.gate_counts(ruled["refused_band"], np.zeros(6, dtype=bool))
    assert math.isnan(nothing_unusable["share_unusable_refused"])
    assert math.isnan(nothing_unusable["share_unusable_refused_hi"])


@pytest.mark.parametrize(
    ("either", "deployed", "usable", "adopt"),
    [
        (0.55, 0.30, 0.05, True),  # both exactly on the edge (0.55 - 0.30 is not exactly 0.25)
        (0.549, 0.30, 0.05, False),  # gain just short
        (0.55, 0.30, 0.0501, False),  # one usable mask too many
        (float("nan"), 0.30, 0.0, False),  # nothing unusable to catch
    ],
)
def test_adoption_rule_at_its_edges(either, deployed, usable, adopt):
    result = gate.adoption_rule(either, deployed, usable, min_gain=0.25, max_usable_refused=0.05)
    assert result["adopt"] is adopt


def test_json_safe_leaves_no_infinity_or_numpy_types():
    safe = gate._json_safe({"a": [np.inf, -np.inf, float("nan")], "b": np.bool_(True)})
    assert safe == {"a": [None, None, None], "b": True}
    assert safe["b"] is True


def synthetic_run(tmp_path: Path) -> DictConfig:
    """The real config with its paths pointed at six tiny cohorts.

    In every scored cohort cases 0-5 are bad masks (only cases 0-1 on PED for T-Dice). BW and
    QC rank them first; ENT ranks them last, except in the outside cohorts where it is mixed.
    """
    rng = np.random.default_rng(0)
    cfg = OmegaConf.load(CONFIG)
    # val: BW_i = ln((i + 0.5) / 0.5) = ln(2i + 1), i = 0..10.
    cfg.cohorts.val.update(
        write_cohort(
            tmp_path / "val",
            wt=[(1000 * i, 0) for i in range(11)],
            tc=[(0, 0)] * 11,
            ent=[0.1] * 11,
            dice=[(0.9, 0.9)] * 11,
            usable_dice=[True] * 11,
            usable_volume=[True] * 11,
            qc_prefix="predicted_dice_",
        )
    )
    bad = [i < 6 for i in range(12)]
    for name in ("test", "ssa", "ped", "lockbox_ssa35", "lockbox_ucsf"):
        n_bad_dice = 2 if name == "ped" else 6
        if name in ("test", "ped"):
            wt = [(30000 - 100 * i, 0) if b else (1000 + i, 500) for i, b in enumerate(bad)]
            ent = [0.1 if b else 0.9 for b in bad]
            dice = [(0.3, 0.8) if b else (0.9, 0.9) for b in bad]
        else:
            wt = [(int(rng.integers(600, 40000)), 500) for _ in bad]
            ent = [float(v) for v in rng.random(12)]
            dice = [(float(v), 0.9) for v in rng.uniform(0.5, 1.0, 12)]
        ent[11] = float("nan") if name == "ssa" else ent[11]
        cfg.cohorts[name].update(
            write_cohort(
                tmp_path / name,
                wt=wt,
                tc=[(0, 0)] * 12,
                ent=ent,
                dice=dice,
                usable_dice=[i >= n_bad_dice for i in range(12)],
                usable_volume=[not b for b in bad],
            )
        )
    thresholds = {"predicted_dice": {"WT": [0.7, 0.8], "TC": [0.5, 0.6]}}
    (tmp_path / "thresholds.json").write_text(json.dumps(thresholds))
    cfg.gate_thresholds = str(tmp_path / "thresholds.json")
    fits = {"pipeline": ["NV-ENT", "NV-ENT", "NN-ENT"], "beta": [0.05, 0.1, 0.1]}
    pd.DataFrame({**fits, "lam": [0.2, 0.5, 0.4]}).to_csv(tmp_path / "fits.csv", index=False)
    cfg.posthoc_entropy.fits = str(tmp_path / "fits.csv")
    cfg.out_dir = str(tmp_path / "out")
    cfg.n_boot = 100
    return cfg


def test_whole_run_writes_five_files_and_refuses_a_second(tmp_path):
    cfg = synthetic_run(tmp_path)
    gate.run(cfg)
    out = tmp_path / "out"

    per_case = pd.read_csv(out / "per_case.csv")
    aurocs = pd.read_csv(out / "auroc.csv")
    family = pd.read_csv(out / "family.csv")
    table = pd.read_csv(out / "gate.csv")

    def reject(token):
        raise AssertionError(f"invalid JSON token {token}")

    summary = json.loads((out / "summary.json").read_text(), parse_constant=reject)

    assert len(per_case) == 11 + 5 * 12
    assert len(aurocs) == 5 * 2 * 3
    assert len(family) == 20
    assert len(table) == (6 + 1) * 3 * 2
    assert "val" not in set(family["cohort"])

    # 0.98 quantile of ln 1, ln 3, ..., ln 21: position 9.8 of 0..10.
    cut = math.log(19) + 0.8 * (math.log(21) - math.log(19))
    assert summary["cut"] == pytest.approx(cut)
    assert summary["deployed_refuse_below"] == {"WT": 0.7, "TC": 0.5}
    val = table.query("cohort == 'val' and rule == 'band' and target == 'T-Dice'").iloc[0]
    assert (val["role"], val["n_refused"]) == ("calibration", 1)

    cell = aurocs.query("cohort == 'test' and target == 'T-Dice'").set_index("signal")["auroc"]
    assert (cell["BW"], cell["ENT"], cell["QC"]) == (1.0, 0.0, 1.0)
    test_rows = family.query("cohort == 'test' and target == 'T-Dice'").set_index("against")
    assert test_rows.loc["ENT", "delta"] == 1.0
    assert test_rows.loc["ENT", "verdict"] == "better"
    assert test_rows.loc["QC", "verdict"] == "inconclusive"
    ssa = aurocs.query("cohort == 'ssa' and signal == 'ENT'")
    assert list(ssa["n_infinite"]) == [1, 1]
    assert summary["counts"]["ssa"]["n_ent_infinite"] == 1

    # PED has 2 unusable masks for T-Dice: reported, and outside the Holm family.
    gone = family.query("cohort == 'ped' and target == 'T-Dice'")
    assert list(gone["verdict"]) == ["not_estimable"] * 2
    assert gone[["delta", "lo", "hi", "p", "p_holm"]].isna().all().all()
    assert not gone["estimable"].any() and list(gone["n_unusable"]) == [2, 2]
    kept = family[family["estimable"]]
    assert len(kept) == 18
    adjusted, _ = holm_bonferroni(kept["p"].to_numpy())
    np.testing.assert_allclose(kept["p_holm"], adjusted)

    pooled = table.query("cohort == 'adult_outside' and target == 'T-Dice'").set_index("rule")
    assert list(pooled["n"]) == [36, 36, 36]
    outside = per_case[per_case["cohort"].isin(["ssa", "lockbox_ssa35", "lockbox_ucsf"])]
    either = outside["refused_band"] | outside["refused_deployed"]
    gain = (
        either[outside["unusable_dice"]].mean()
        - outside.loc[outside["unusable_dice"], "refused_deployed"].mean()
    )
    assert summary["adoption"]["gain"] == pytest.approx(gain)
    assert summary["adoption"]["usable_refused"] == pytest.approx(
        either[~outside["unusable_dice"]].mean()
    )

    entropy = pd.read_csv(out / "posthoc_entropy_gate.csv").set_index(["cohort", "rule"])
    assert len(entropy) == 8 and set(entropy["entropy_cut"]) == {0.5}
    by_hand = outside["ENT"] > 0.5
    row = entropy.loc[("adult_outside", "entropy")]
    assert row["n_unusable_refused"] == (by_hand & outside["unusable_dice"]).sum()
    assert row["n_usable_refused"] == (by_hand & ~outside["unusable_dice"]).sum()
    deployed = entropy.loc[("adult_outside", "deployed")]
    assert deployed["n_refused"] == outside["refused_deployed"].sum()

    first, second, third = summary["expectations"]
    assert first["values"]["cohorts_compared"] == sorted(
        ["test", "ssa", "ped", "lockbox_ssa35", "lockbox_ucsf"]
    )
    assert {"test", "ped"} <= set(first["values"]["cohorts_bw_higher"])
    assert first["holds"] is (len(first["values"]["cohorts_bw_higher"]) >= 3)
    assert second["values"] == {"verdict": "not_estimable"} and second["holds"] is True
    assert third["holds"] is (not summary["adoption"]["adopt"])

    with pytest.raises(FileExistsError):
        gate.run(cfg)
