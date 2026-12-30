"""Tests for scripts/ped_decomposition.py. Synthetic arrays only, CPU, no real data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import DictConfig

from neurovision.uncertainty.conformal import case_loss_curve
from tests.script_loader import load_script

pd_ = load_script("ped_decomposition")

_CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")


def _compose() -> DictConfig:
    with hydra.initialize_config_dir(config_dir=_CONFIG_DIR, version_base="1.3"):
        return hydra.compose(config_name="analysis/ped_decomposition")


# ---------------------------------------------------------------------------
# Labels and the patient match
# ---------------------------------------------------------------------------


def test_merge_rule() -> None:
    # new: 0 background, 1 ET, 2 NET, 3 CC, 4 oedema -> old: 0, 3, 1, 1, 2
    merged = pd_.merge_to_old_scheme(np.array([0, 1, 2, 3, 4], dtype=np.uint8))
    np.testing.assert_array_equal(merged, [0, 3, 1, 1, 2])


def _volume(voxels: dict[int, int]) -> np.ndarray:
    """A 6x6x6 label volume from `{flat index: value}`."""
    out = np.zeros(216, dtype=np.uint8)
    for index, value in voxels.items():
        out[index] = value
    return out.reshape(6, 6, 6)


def _fake_crosswalk() -> list[dict]:
    old = {
        "c1": _volume({i: 1 for i in range(20)} | {20: 3}),
        "c2": _volume({i: 1 for i in range(20)}),  # claims the same mask as c1
        "c3": _volume({i: 1 for i in range(100, 110)}),  # half of it is in m3
    }
    new = {
        "m1": _volume({i: 2 for i in range(20)} | {20: 1}),  # c1 exactly
        "m2": _volume({i: 2 for i in range(15)}),
        "m3": _volume({i: 3 for i in range(105, 115)}),
        "m4": _volume({200: 2}),
    }
    return pd_.build_crosswalk(list(old), old.__getitem__, list(new), new.__getitem__, 0.95)


def test_crosswalk_duplicate_claim_and_below_bar() -> None:
    c1, c2, c3 = _fake_crosswalk()
    # c1 equals m1 after the merge; the runner-up m2 shares 15 of its 21 voxels: 2*15/(21+15).
    assert c1["id_tcia_v1"] == "m1" and c1["accepted"] and c1["reason"] == ""
    assert c1["identical_after_merge"] and c1["dice_wt"] == c1["dice_tc"] == c1["dice_et"] == 1.0
    assert c1["runner_up_wt"] == pytest.approx(30 / 36)
    # c2 (20 voxels) against m1 (21 voxels): 40/41 passes the bar, but c1 (lower id) holds m1.
    # Its ET is empty while m1 has one ET voxel: Dice 0.
    assert c2["id_tcia_v1"] == "m1" and not c2["accepted"]
    assert c2["reason"] == "exact duplicate of c1"
    assert c2["dice_wt"] == pytest.approx(40 / 41) and c2["dice_et"] == 0.0
    # c3 shares 5 of 10 voxels with m3: Dice 0.5, so no id is reported. Both ET empty: Dice 1.
    assert c3["id_tcia_v1"] == "" and not c3["accepted"] and c3["reason"] == "below 0.95"
    assert c3["dice_wt"] == pytest.approx(0.5) and c3["dice_et"] == 1.0


def test_compare_crosswalk_names_the_differing_column(tmp_path: Path) -> None:
    rows = _fake_crosswalk()
    table = pd.DataFrame(rows)
    for column in ("dice_wt", "dice_tc", "dice_et", "runner_up_wt"):
        table[column] = table[column].round(4)
    path = tmp_path / "crosswalk.csv"
    table.to_csv(path, index=False)
    pd_.compare_crosswalk(rows, path)  # equal after rounding
    table.loc[0, "runner_up_wt"] = 0.8332  # rebuilt value is 0.8333
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="column runner_up_wt"):
        pd_.compare_crosswalk(rows, path)


def test_verify_manifest_mismatch_missing_and_extra(tmp_path: Path) -> None:
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "a-seg.nii.gz").write_bytes(b"abc")
    manifest = tmp_path / "manifest.txt"
    digest = hashlib.sha256(b"abc").hexdigest()
    manifest.write_text(f"# comment\n{digest}  data/raw/x/a-seg.nii.gz\n")
    assert pd_.verify_manifest(masks, manifest) == ["a-seg.nii.gz"]
    (masks / "b-seg.nii.gz").write_bytes(b"x")
    with pytest.raises(ValueError, match="extra"):
        pd_.verify_manifest(masks, manifest)
    (masks / "b-seg.nii.gz").unlink()
    (masks / "a-seg.nii.gz").write_bytes(b"abd")
    with pytest.raises(ValueError, match="hash mismatch"):
        pd_.verify_manifest(masks, manifest)
    (masks / "a-seg.nii.gz").unlink()
    with pytest.raises(ValueError, match="missing"):
        pd_.verify_manifest(masks, manifest)


def test_load_mask_rejects_bad_value_and_affine(tmp_path: Path) -> None:
    path = tmp_path / "m-seg.nii.gz"
    data = np.zeros((2, 2, 2), dtype=np.uint8)
    data[0, 0, 0] = 5
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    with pytest.raises(ValueError, match="outside 0..4"):
        pd_.load_mask(path, (2, 2, 2), np.eye(4))
    with pytest.raises(ValueError, match="affine"):
        pd_.load_mask(path, (2, 2, 2), np.diag([-1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="shape"):
        pd_.load_mask(path, (3, 2, 2), np.eye(4))


# ---------------------------------------------------------------------------
# Thresholds and the bridge
# ---------------------------------------------------------------------------


def test_threshold_is_compared_in_float64_like_the_published_curves() -> None:
    # float32(1e-4) is 0.0000999999975, just BELOW 1e-4 in float64. Comparing in float32 would
    # call this voxel part of the mask; the published curves call it missed.
    prob = np.array([1e-4], dtype=np.float32)
    assert pd_.tc_missed(prob, 1e-4).tolist() == [True]
    curve = case_loss_curve(prob, np.array([1]), case_id="a", region="TC", thresholds=[1e-4])
    assert curve.fn_voxels == (1,)


def test_published_threshold_picks_the_right_row_and_disagreement_raises(tmp_path: Path) -> None:
    base = {"model": "m", "region": "TC", "alpha": 0.2, "empty": "exclude"}
    base |= {"grid": "extended", "guarantee": "crc", "threshold": 0.98}
    decoys = [
        {"grid": "v1", "threshold": 0.95},
        {"guarantee": "rcps", "threshold": 0.96},
        {"alpha": 0.1, "threshold": 0.9},
        {"region": "WT", "threshold": 0.8},
    ]
    path = tmp_path / "fits.csv"
    pd.DataFrame([base] + [base | d for d in decoys]).to_csv(path, index=False)
    assert pd_.published_threshold(path, "m", 0.2) == 0.98
    fit_json = tmp_path / "fit.json"
    fit_json.write_text(json.dumps({"TC__alpha_0.2": {"threshold": 0.95}}))
    assert pd_.published_threshold(fit_json, "m", 0.2) == 0.95
    pd_.check_threshold("m", 0.98, 0.98)
    with pytest.raises(ValueError, match="differs from the published"):
        pd_.check_threshold("m", 0.97, 0.98)


def test_bridge_raises_on_one_changed_integer() -> None:
    prob = np.random.default_rng(0).uniform(size=(4, 4, 4)).astype(np.float32)
    old_tc = np.zeros((4, 4, 4), dtype=bool)
    old_tc[:2] = True
    curve = case_loss_curve(prob, old_tc, case_id="a", region="TC", thresholds=[0.25, 0.5])
    points = {"lo": 0.25, "hi": 0.5}
    assert pd_.bridge_case("m", old_tc, prob, curve, points) == []
    fn = (curve.fn_voxels[0], curve.fn_voxels[1] + 1)
    changed = type(curve)("a", "TC", curve.gt_voxels, curve.thresholds, fn, curve.mask_voxels)
    (message,) = pd_.bridge_case("m", old_tc, prob, changed, points)
    assert "m/a/hi" in message


# ---------------------------------------------------------------------------
# Counts (by hand)
# ---------------------------------------------------------------------------


def test_counts_on_a_hand_built_case() -> None:
    # voxel  old TC  new label  p_TC  p_WT   at t = 0.5
    #   0      yes   1 ET       0.9   0.9    found
    #   1      yes   1 ET       0.2   0.8    missed, inside WT
    #   2      yes   2 NET      0.1   0.1    missed, OUTSIDE WT
    #   3      yes   2 NET      0.4   0.5    missed, inside WT (0.5 counts)
    #   4      yes   2 NET      0.5   0.0    found (0.5 counts)
    #   5      yes   3 CC       0.3   0.7    missed, inside WT
    #   6      yes   0          0.0   0.9    unassigned, missed, inside WT
    #   7      yes   4 oedema   0.8   0.9    unassigned, found
    #   8      NO    3 CC       0.0   0.9    not old TC: never counted
    # ET, NET, CC, unassigned -> voxels 2 3 1 2; missed 1 2 1 1; missed inside WT 1 1 1 1.
    old_tc, new, p_tc, p_wt = (np.zeros(64) for _ in range(4))
    old_tc[:8] = 1
    new[:9] = [1, 1, 2, 2, 2, 3, 0, 4, 3]
    p_tc[:9] = [0.9, 0.2, 0.1, 0.4, 0.5, 0.3, 0.0, 0.8, 0.0]
    p_wt[:9] = [0.9, 0.8, 0.1, 0.5, 0.0, 0.7, 0.9, 0.9, 0.9]
    shape = (4, 4, 4)
    voxels, missed, inside = pd_.count_case(
        old_tc.astype(bool).reshape(shape),
        new.astype(np.uint8).reshape(shape),
        p_tc.astype(np.float32).reshape(shape),
        p_wt.astype(np.float32).reshape(shape),
        0.5,
        0.5,
    )
    assert voxels.tolist() == [2, 3, 1, 2]
    assert missed.tolist() == [1, 2, 1, 1]
    assert inside.tolist() == [1, 1, 1, 1]


def test_new_tc_counts_include_voxels_outside_the_crop_as_missed() -> None:
    new = np.zeros((6, 6, 6), dtype=np.uint8)
    new[1, 1, 1], new[1, 1, 2], new[2, 2, 2] = 1, 3, 4  # two TC voxels in the crop, one oedema
    new[5, 5, 5] = 2  # TC outside the crop
    crop = (slice(1, 4),) * 3
    prob = np.zeros((3, 3, 3), dtype=np.float32)
    prob[0, 0, 0] = 1.0  # finds the ET voxel only
    assert pd_.count_new_tc(new, crop, prob, 0.5) == (3, 2, 1)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_rates_shares_and_differences_against_hand_arithmetic() -> None:
    #                  ET  NET  CC  unassigned
    voxels = np.array([[10, 20, 0, 0], [10, 0, 10, 0]])
    missed = np.array([[1, 10, 0, 0], [3, 0, 8, 0]])
    inside = np.array([[1, 5, 0, 0], [0, 0, 8, 0]])
    counts = pd_.bootstrap_counts(2, 200, 42)
    rows = pd_.tissue_rates(
        voxels, missed, inside, np.array([30, 20]), np.array([15, 4]), counts, 0.95
    )
    table = {(r["quantity"], r["tissue"]): r for r in rows}
    expected = {
        ("miss_rate", "ET"): 4 / 20,
        ("miss_rate", "NET"): 10 / 20,
        ("miss_rate", "CC"): 8 / 10,
        ("miss_rate", "NET_or_CC"): 18 / 30,
        ("miss_rate", "TC"): 22 / 50,
        ("missed_share", "ET"): 4 / 22,
        ("missed_share", "NET_or_CC"): 18 / 22,
        ("voxel_share", "NET_or_CC"): 30 / 50,
        ("miss_rate_difference", "NET_or_CC-ET"): 0.4,
        ("miss_rate_difference", "CC-ET"): 0.6,
        ("inside_wt_share", "TC"): 14 / 22,
        ("case_mean_miss_rate", "ET"): (0.1 + 0.3) / 2,
        ("case_mean_miss_rate", "CC"): 0.8,  # only the second case has CC
        ("case_mean_miss_rate", "NET_or_CC"): (0.5 + 0.8) / 2,
        ("miss_rate", "TC_new_labels"): 19 / 50,
        ("case_mean_miss_rate", "TC_new_labels"): (0.5 + 0.2) / 2,
    }
    for key, value in expected.items():
        assert table[key]["estimate"] == pytest.approx(value), key
    assert table[("case_mean_miss_rate", "CC")]["n_cases"] == 1
    empty = table[("miss_rate", "unassigned")]
    assert np.isnan(empty["estimate"]) and empty["n_cases"] == 0
    assert empty["n_undefined_resamples"] == 200
    # Resamples that drew only the first case have no CC voxel at all.
    assert table[("miss_rate", "CC")]["n_undefined_resamples"] == int((counts[:, 1] == 0).sum())


def test_bootstrap_interval_equals_a_plain_loop() -> None:
    num = np.array([1.0, 0.0, 4.0, 0.0, 2.0])
    den = np.array([3.0, 0.0, 5.0, 0.0, 9.0])  # some resamples draw only the two zeros
    other = (np.array([1.0, 1.0, 1.0, 1.0, 0.0]), np.array([2.0, 4.0, 2.0, 4.0, 0.0]))
    n_boot, n = 400, 5
    idx = np.random.default_rng(7).integers(0, n, (n_boot, n))
    ratios, diffs = [], []
    for draw in idx:
        d1, d2 = den[draw].sum(), other[1][draw].sum()
        if d1 > 0:
            ratios.append(num[draw].sum() / d1)
            if d2 > 0:
                diffs.append(num[draw].sum() / d1 - other[0][draw].sum() / d2)
    counts = pd_.bootstrap_counts(n, n_boot, 7)
    got = pd_.ratio_estimate(num, den, counts, 0.95)
    assert got["n_undefined_resamples"] == n_boot - len(ratios) > 0
    np.testing.assert_allclose([got["ci_lo"], got["ci_hi"]], np.quantile(ratios, [0.025, 0.975]))
    diff = pd_.difference_estimate((num, den), other, counts, 0.95)
    assert diff["n_undefined_resamples"] == n_boot - len(diffs)
    np.testing.assert_allclose([diff["ci_lo"], diff["ci_hi"]], np.quantile(diffs, [0.025, 0.975]))


def _flag_rows(diff_lo: float, cc_lo: float, inside_lo: float) -> list[dict]:
    def row(quantity: str, tissue: str, lo: float, hi: float) -> dict:
        return {"quantity": quantity, "tissue": tissue, "estimate": lo, "ci_lo": lo, "ci_hi": hi}

    return [
        row("miss_rate_difference", "NET_or_CC-ET", diff_lo, 0.9),
        row("miss_rate", "CC", cc_lo, 0.9),
        row("miss_rate", "ET", 0.1, 0.3),
        row("inside_wt_share", "TC", inside_lo, 0.9),
    ]


@pytest.mark.parametrize(
    ("values", "holds", "word"),
    [
        ((0.01, 0.31, 0.51), (True, True, True), "supported"),
        ((0.01, 0.31, 0.50), (True, True, False), "partly supported"),  # must be MORE than half
        ((0.0, 0.3, 0.2), (False, False, False), "not supported"),  # touching is not above
        ((float("nan"),) * 3, (False, False, False), "not supported"),
    ],
)
def test_verdict_logic(values: tuple, holds: tuple, word: str) -> None:
    flags = pd_.prediction_flags(_flag_rows(*values))
    got = tuple(flags[f]["holds"] for f in ("p1", "p2", "p3"))
    assert got == holds
    assert pd_.verdict(*got) == word


# ---------------------------------------------------------------------------
# Config and the whole run on a synthetic tree
# ---------------------------------------------------------------------------


def test_config_composes_and_holds_the_pinned_values() -> None:
    cfg = _compose()
    assert (cfg.seed, cfg.n_boot, cfg.t_min, cfg.alpha) == (42, 10000, 0.0001, 0.2)
    assert cfg.primary_model == "neurovision" and cfg.overwrite is False
    assert {m: v.t_alpha for m, v in cfg.models.items()} == {
        "neurovision": 0.98,
        "baseline_unet3d": 0.97,
        "nnunet_gatea": 0.995,
        "neurovision_ft_ped": 0.95,
    }
    assert len(cfg.models.neurovision_ft_ped.logit_dirs) == 2


def _build_tree(root: Path) -> DictConfig:
    """Four tiny cases and masks on a 6x6x6 grid, and the real config pointed at them.

    c1 and c4 are accepted (c2 duplicates c1, c3 matches nothing). In c1 the old TC is 4 ET voxels
    (found), 2 NET (one missed, one at probability 0.96) and 2 CC (missed), all inside the model's
    WT. In c4 the old TC is 8 NET voxels, all missed and all outside the model's WT.
    """
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    box_a, box_b, box_c = (slice(1, 3),) * 3, (slice(3, 5),) * 3, (slice(0, 2), slice(4, 6))
    old = {c: np.zeros((6, 6, 6), dtype=np.uint8) for c in ("c1", "c2", "c3", "c4")}
    new = {m: np.zeros((6, 6, 6), dtype=np.uint8) for m in ("m1", "m2", "m3", "m4")}
    for c in ("c1", "c2"):
        old[c][box_a] = 1
        old[c][1, 1:3, 1:3] = 3
    new["m2"][1, 1:3, 1:3] = 1  # ET
    new["m2"][2, 1, 1:3] = 2  # NET
    new["m2"][2, 2, 1:3] = 3  # CC
    old["c4"][box_b] = 1
    new["m1"][box_b] = 2
    old["c3"][box_c] = 1
    new["m3"][0, 4, 0] = 2
    new["m4"][5, 0, 0] = 2
    bboxes = {
        "c1": [[0, 4], [0, 5], [1, 5]],
        "c2": [[0, 4], [0, 5], [1, 5]],
        "c3": [[0, 3], [3, 6], [0, 6]],
        "c4": [[2, 6], [2, 6], [3, 6]],
    }

    mask_dir, lines = root / "masks", []
    mask_dir.mkdir()
    for name, data in new.items():
        path = mask_dir / f"{name}-seg.nii.gz"
        nib.save(nib.Nifti1Image(data, affine), path)
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  x/{path.name}")
    (root / "manifest.txt").write_text("# header\n" + "\n".join(lines) + "\n")

    logits, crops = {}, {}
    for case_id, bbox in bboxes.items():
        crop = tuple(slice(a, b) for a, b in bbox)
        case_dir = root / "prep" / case_id
        case_dir.mkdir(parents=True)
        np.save(case_dir / "label.npy", old[case_id][crop])
        meta = {"original_shape": [6, 6, 6], "bbox": bbox, "affine": affine.tolist()}
        meta |= {"source_axcodes": "LPS", "target_axcodes": "LPS"}
        (case_dir / "meta.json").write_text(json.dumps(meta))
        # Channels (ET, TC, WT). ET is all "yes" so that reading it as TC would change the counts.
        full = np.full((3, 6, 6, 6), -20.0)
        full[0] = 20.0
        if case_id != "c4":
            full[2] = 20.0
            full[1, 1, 1:3, 1:3] = 20.0  # the ET voxels of box A are found
            full[1, 2, 1, 1] = np.log(0.96 / 0.04)  # one NET voxel at probability 0.96
        crops[case_id] = crop
        logits[case_id] = full[(slice(None), *crop)].astype(np.float16)

    cfg = _compose()
    cfg.paths = {
        "prep_dir": str(root / "prep"),
        "mask_dir": str(mask_dir),
        "manifest": str(root / "manifest.txt"),
        "crosswalk": str(root / "crosswalk.csv"),
    }
    cfg.out_dir = str(root / "out")
    cfg.n_boot = 200
    pd.DataFrame(
        [
            ["c1", "m2", 1.0, 1.0, 1.0, 0.0, True, True, ""],
            ["c2", "m2", 1.0, 1.0, 1.0, 0.0, True, False, "exact duplicate of c1"],
            # c3 (2x2x6 = 24 voxels) shares its one voxel with m3: Dice 2 / 25.
            ["c3", "", 0.08, 0.08, 1.0, 0.0, False, False, "below 0.95"],
            ["c4", "m1", 1.0, 1.0, 1.0, 0.0, True, True, ""],
        ],
        columns=list(pd_._CROSSWALK_COLUMNS),
    ).to_csv(root / "crosswalk.csv", index=False)

    fits = []
    for model, mcfg in cfg.models.items():
        dirs = [root / f"{model}_{i}" for i in range(len(mcfg.logit_dirs))]
        for i, (case_id, array) in enumerate(logits.items()):
            (dirs[i % len(dirs)] / "logits").mkdir(parents=True, exist_ok=True)
            np.save(dirs[i % len(dirs)] / "logits" / f"{case_id}.npy", array)
        mcfg.logit_dirs = [str(d) for d in dirs]
        # The "published" curves come from the library's own curve function, not from the script.
        grid = sorted([0.0001, 0.5, float(mcfg.t_alpha)])
        curves = []
        for case_id, array in logits.items():
            prob = torch.sigmoid(torch.from_numpy(array.astype(np.float32))).numpy()[1]
            target = np.isin(old[case_id][crops[case_id]], (1, 3))
            curves.append(
                case_loss_curve(prob, target, case_id=case_id, region="TC", thresholds=grid)
            )
        np.savez(
            root / f"{model}.npz",
            thresholds=np.array(grid),
            TC__case_ids=np.array([c.case_id for c in curves]),
            TC__gt_voxels=np.array([c.gt_voxels for c in curves]),
            TC__fn_voxels=np.array([c.fn_voxels for c in curves]),
            TC__mask_voxels=np.array([c.mask_voxels for c in curves]),
        )
        mcfg.curves = str(root / f"{model}.npz")
        if str(mcfg.published_threshold).endswith(".json"):
            path = root / f"{model}_fit.json"
            path.write_text(json.dumps({"TC__alpha_0.2": {"threshold": float(mcfg.t_alpha)}}))
            mcfg.published_threshold = str(path)
        else:
            row = {"model": model, "region": "TC", "alpha": 0.2, "empty": "exclude"}
            row |= {"grid": "extended", "guarantee": "crc", "threshold": float(mcfg.t_alpha)}
            fits.append(row)
            mcfg.published_threshold = str(root / "fits.csv")
    pd.DataFrame(fits).to_csv(root / "fits.csv", index=False)
    return cfg


def test_run_end_to_end_on_a_synthetic_tree(tmp_path: Path) -> None:
    cfg = _build_tree(tmp_path)
    written = pd_.run(cfg)
    assert [p.name for p in written] == [
        "per_case.csv",
        "rates.csv",
        "merged_check.csv",
        "summary.json",
    ]
    per_case = pd.read_csv(tmp_path / "out" / "per_case.csv")
    assert sorted(per_case["case_id"].unique()) == ["c1", "c4"]
    net = per_case[(per_case["case_id"] == "c1") & (per_case["tissue"] == "NET")]
    n_missed = {(r.model, r.operating_point): r.n_missed for r in net.itertuples()}
    # The voxel at probability 0.96 is missed only where the threshold is above it.
    assert n_missed[("neurovision", "t_min")] == 1
    assert n_missed[("neurovision", "default")] == 1
    assert n_missed[("neurovision", "t_alpha_0.20")] == 2  # t = 0.98
    assert n_missed[("neurovision_ft_ped", "t_alpha_0.20")] == 1  # t = 0.95

    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    # At t_min: NET_or_CC 11 of 12 missed against ET 0 of 4; 3 of the 11 misses lie inside WT.
    prediction = summary["prediction"]
    assert prediction["verdict"] == "partly supported"
    assert [prediction[f]["holds"] for f in ("p1", "p2", "p3")] == [True, True, False]
    assert prediction["p3"]["inside_wt_share"]["estimate"] == pytest.approx(3 / 11)
    # 1 ground-truth count + 3 operating points, for 4 cases.
    assert summary["bridge"]["n_integers_compared"]["neurovision"] == 16
    assert summary["crosswalk"]["n_accepted"] == 2
    assert summary["tissue_shares"]["tc_voxels"]["NET_or_CC"]["share"] == pytest.approx(12 / 16)
    assert summary["label"] == "exploratory"

    with pytest.raises(FileExistsError):
        pd_.run(cfg)


def test_run_stops_without_output_on_one_changed_published_integer(tmp_path: Path) -> None:
    cfg = _build_tree(tmp_path)
    path = Path(cfg.models.nnunet_gatea.curves)
    arrays = dict(np.load(path))
    arrays["TC__fn_voxels"][2, 1] += 1  # c3, a case the match does not accept: still checked
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="bridge failed: 1 published integers"):
        pd_.run(cfg)
    assert not (tmp_path / "out").exists()


def test_run_stops_when_config_threshold_differs_from_the_fit(tmp_path: Path) -> None:
    cfg = _build_tree(tmp_path)
    cfg.models.neurovision.t_alpha = 0.97
    with pytest.raises(ValueError, match="differs from the published"):
        pd_.run(cfg)
