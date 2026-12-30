"""Tests for scripts/volume_interval.py. Synthetic files only, CPU, no real data."""

from __future__ import annotations

import json
import math
from pathlib import Path

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

from neurovision.uncertainty import volume_interval as vi
from tests.script_loader import load_script

script = load_script("volume_interval")

_CONFIG_DIR = str(Path(__file__).resolve().parent.parent / "configs")
REGIONS = ["WT", "TC", "ET"]
COHORT_SIZES = {
    "val": 20,
    "test": 12,
    "ssa": 14,
    "ped": 13,
    "lockbox_ssa35": 9,
    "lockbox_ucsf": 15,
}
MODELS = ["neurovision", "baseline_unet3d"]
GRID = np.array([0.1, 0.5, 0.9])


def _compose() -> DictConfig:
    with hydra.initialize_config_dir(config_dir=_CONFIG_DIR, version_base="1.3"):
        return hydra.compose(config_name="analysis/volume_interval")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_composes_and_holds_the_protocol_values() -> None:
    cfg = _compose()
    assert list(cfg.levels) == [0.8, 0.9, 0.95] and cfg.main_level == 0.9 and cfg.seed == 42
    assert cfg.n_resplits == 1000 and cfg.local.n_draws == 1000
    assert list(cfg.local.k) == [10, 20, 30, 40] and cfg.local.min_held_out == 10
    assert (cfg.band_thresholds.small_mask, cfg.band_thresholds.large_mask) == (0.9, 0.1)
    assert cfg.out_dir == "outputs/volume_interval" and cfg.overwrite is False
    assert sorted(cfg.models) == ["baseline_unet3d", "neurovision", "nnunet_gatea"]
    for model, cohorts in cfg.models.items():
        assert sorted(cohorts) == sorted(COHORT_SIZES)
        for cohort, paths in cohorts.items():
            assert f"/{model}_{cohort}/per_case_volumes.csv" in paths.volumes
            assert not Path(paths.volumes).is_absolute() and not Path(paths.curves).is_absolute()


def test_curve_paths_match_the_two_sided_config() -> None:
    cfg = _compose()
    with hydra.initialize_config_dir(config_dir=_CONFIG_DIR, version_base="1.3"):
        other = hydra.compose(config_name="analysis/conformal_two_sided")
    for model, mcfg in other.models.items():
        assert cfg.models[model].val.curves == mcfg.calibration
        for cohort, path in mcfg.cohorts.items():
            assert cfg.models[model][cohort].curves == path
    assert cfg.ladder == other.ladder


def test_leave_one_out_table() -> None:
    cfg = _compose()
    assert OmegaConf.to_container(cfg.sources) == {
        "brats": ["val"],
        "africa": ["ssa", "lockbox_ssa35"],
        "ucsf": ["lockbox_ucsf"],
    }
    assert OmegaConf.to_container(cfg.leave_one_out) == {
        "test": ["africa", "ucsf"],
        "ssa": ["brats", "ucsf"],
        "lockbox_ssa35": ["brats", "ucsf"],
        "lockbox_ucsf": ["brats", "africa"],
        "ped": ["brats", "africa", "ucsf"],
    }


# ---------------------------------------------------------------------------
# Verdict, two images, grid
# ---------------------------------------------------------------------------


def test_verdict_rule() -> None:
    assert script.verdict(0.11, 0.3, 0.1) == "VIOLATED"
    assert script.verdict(0.0, 0.0894, 0.1) == "HOLDS"
    assert script.verdict(0.0, 0.1, 0.1) == "HOLDS"  # at the level still holds
    assert script.verdict(0.1, 0.3, 0.1) == "INCONCLUSIVE"  # lower limit not ABOVE


def test_two_image_row_by_hand() -> None:
    # l(v) = ln(v + 0.5). a: 9.5, 9.5, 0.2, 4.0;  b: 19.5, 9.5, 0.7, 1.4.
    a = np.array([9.5, 9.5, 0.2, 4.0])
    b = np.array([19.5, 9.5, 0.7, 1.4])
    d = [math.log(2), 0.0, math.log(1.2 / 0.7), math.log(1.9 / 4.5)]
    row = script.two_image_row(a, b)
    assert row["n"] == 4
    assert row["median"] == pytest.approx((0.0 + math.log(1.2 / 0.7)) / 2)
    limit = float(np.quantile(np.abs(d), 0.95))
    assert row["limit95"] == pytest.approx(limit)
    assert row["limit95_factor"] == pytest.approx(math.exp(limit))
    assert row["p2_5"] == pytest.approx(np.quantile(d, 0.025))
    assert row["p97_5"] == pytest.approx(np.quantile(d, 0.975))
    # Clean volume >= 0.5: cases 0, 1, 3. Ratios 19.5/9.5 = 2.05, 1.0, 1.4/4.0 = 0.35.
    assert row["n_clean_ge_0_5"] == 3
    assert row["share_ratio_ge_1_40"] == pytest.approx(1 / 3)
    assert row["share_ratio_le_0_35"] == pytest.approx(1 / 3)


def test_threshold_index_needs_the_exact_value() -> None:
    assert script.threshold_index(GRID, 0.9) == 2
    with pytest.raises(ValueError, match="does not contain"):
        script.threshold_index(GRID, 0.9 + 1e-6)


# ---------------------------------------------------------------------------
# Fitting and scoring
# ---------------------------------------------------------------------------


def _cohort(n: int, seed: int, prefix: str = "c") -> script.CohortData:
    rng = np.random.default_rng(seed)
    ref = {r: np.round(rng.lognormal(2.0, 0.8, n), 3) for r in REGIONS}
    pred = {r: np.round(ref[r] * rng.lognormal(0.0, 0.2, n), 3) for r in REGIONS}
    return script.CohortData(
        case_ids=[f"{prefix}{i:03d}" for i in range(n)],
        ref=ref,
        pred=pred,
        small={r: np.round(0.8 * pred[r], 3) for r in REGIONS},
        large={r: np.round(1.25 * pred[r], 3) for r in REGIONS},
    )


@pytest.mark.parametrize("method", ["ratio", "band"])
def test_split_scores_equal_fitting_each_split_separately(method: str) -> None:
    data = _cohort(31, 1)
    perms = np.stack([np.random.default_rng(i).permutation(31) for i in range(6)])
    scores = script.split_scores(data, "WT", 0.8, method, perms, 15)
    for h in range(6):
        fit_idx, eval_idx = perms[h, :15], perms[h, 15:]
        part = [script.pool_cohorts([_take(data, i)]) for i in (fit_idx, eval_idx)]
        fit = script.fit_method(part[0], "WT", 0.8, method)
        lower, upper = script.intervals(part[1], "WT", fit)
        assert scores["coverage"][h] == pytest.approx(
            vi.covered(lower, upper, part[1].ref["WT"]).mean()
        )
        assert scores["median_width"][h] == pytest.approx(np.median(vi.width_factor(lower, upper)))


def _take(data: script.CohortData, idx: np.ndarray) -> script.CohortData:
    def pick(values: dict) -> dict:
        return {r: v[idx] for r, v in values.items()}

    return script.CohortData(
        case_ids=[data.case_ids[i] for i in idx],
        ref=pick(data.ref),
        pred=pick(data.pred),
        small=pick(data.small),
        large=pick(data.large),
    )


def _flat(pred: list[float], ref: list[float]) -> script.CohortData:
    p, g = {"WT": np.array(pred)}, {"WT": np.array(ref)}
    ids = [str(i) for i in range(len(pred))]
    return script.CohortData(case_ids=ids, ref=g, pred=p, small=p, large=p)


def test_coverage_row_counts_each_side_by_hand() -> None:
    # Interval for V = 9.5 with +-ln 2 is [4.5, 19.5]. References: one above, one below, two in.
    data = _flat([9.5] * 4, [30.0, 1.0, 4.5, 19.5])
    fit = vi.RatioFit(-math.log(2), math.log(2), 0.9, 19)
    row = script.coverage_row(data, "WT", 0.9, "ratio", "F1", fit)
    assert (row["n"], row["n_missed"], row["n_ref_above"], row["n_ref_below"]) == (4, 2, 1, 1)
    assert row["miscoverage"] == 0.5
    assert (row["cp_lo"], row["cp_hi"]) == vi.clopper_pearson(2, 4)
    assert row["verdict"] == "INCONCLUSIVE"  # lower limit of 2 of 4 is 0.068 < 0.1
    assert row["median_width_factor"] == pytest.approx(4.0)
    assert row["share_width_below_1_4"] == 0.0 and math.isnan(row["q"])


def test_coverage_row_of_a_cohort_in_the_fit_reports_only_the_width() -> None:
    data = _flat([9.5] * 4, [30.0, 1.0, 4.5, 19.5])
    fit = vi.BandFit(np.inf, 0.9, 3)
    row = script.coverage_row(data, "WT", 0.9, "band", "F3", fit, in_fit=True)
    assert row["verdict"] == "in fit" and row["n_missed"] is None
    assert math.isnan(row["miscoverage"]) and math.isnan(row["cp_hi"])
    assert row["median_width_factor"] == np.inf and row["p90_width_factor"] == np.inf


def test_build_fits_takes_the_widest_other_source_and_refuses_the_own_one() -> None:
    # V = 0.5 (l = 0), so e = l(G). Level 0.5 with 3 cases: ranks floor(1) = 1 and ceil(3) = 3.
    def shifted(errors: list[float], start: int) -> script.CohortData:
        d = _flat([0.5] * 3, list(np.exp(errors) - 0.5))
        d.case_ids = [str(start + i) for i in range(3)]
        return d

    cohorts = {
        "val": shifted([-0.1, 0.0, 0.1], 0),
        "a": shifted([-0.5, 0.0, 0.2], 10),
        "b": shifted([0.0, 0.3, 0.6], 20),
    }
    sources = {"brats": ["val"], "x": ["a"], "y": ["b"]}
    fits = script.build_fits(cohorts, sources, {"a": ["brats", "y"]}, "val", "WT", 0.5, "ratio")
    assert (fits["F1"].q_lo, fits["F1"].q_hi) == (pytest.approx(-0.1), pytest.approx(0.1))
    assert (fits["F2"]["a"].q_lo, fits["F2"]["a"].q_hi) == (
        pytest.approx(-0.1),
        pytest.approx(0.6),
    )
    assert (fits["F3"].q_lo, fits["F3"].q_hi, fits["F3"].n) == (
        pytest.approx(-0.5),
        pytest.approx(0.6),
        9,
    )
    with pytest.raises(ValueError, match="own sources"):
        script.build_fits(cohorts, sources, {"a": ["x"]}, "val", "WT", 0.5, "ratio")


def test_choose_method_picks_the_narrower_passing_one() -> None:
    # The band is exactly the reference (L = U = G), so q = 0: covers all, width factor 1.
    data = _cohort(30, 3)
    data.small = data.ref
    data.large = data.ref
    out = script.choose_method(data, REGIONS, 0.9, 30, 42)
    assert out["chosen"] == "band" and not out["fell_back"]
    assert out["per_method"]["band"]["mean_width_factor"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# A tiny synthetic tree for the hard check and the whole run
# ---------------------------------------------------------------------------


def _write_curves(path: Path, ids: list[str], gt: dict[str, np.ndarray]) -> None:
    """A curves.npz on a 3-point grid. Mask volumes are 1.2x, 1.0x, 0.7x the reference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {"thresholds": GRID}
    for region in REGIONS:
        mask = np.stack([np.rint(gt[region] * f) for f in (1.2, 1.0, 0.7)], axis=1)
        arrays[f"{region}__case_ids"] = np.array(ids)
        arrays[f"{region}__gt_voxels"] = gt[region].astype(np.int64)
        arrays[f"{region}__fn_voxels"] = np.zeros_like(mask, dtype=np.int64)
        arrays[f"{region}__mask_voxels"] = mask.astype(np.int64)
    np.savez(path, **arrays)


def _write_cohort(
    root: Path, model: str, cohort: str, ids: list[str], gt: dict[str, np.ndarray], seed: int
) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    table: dict[str, object] = {"case_id": ids, "dice_check_max_abs_diff": 0.0}
    for region in REGIONS:
        table[f"vol_ref_{region}_ml"] = gt[region] / 1000.0
        noisy = gt[region] * rng.lognormal(0, 0.2, len(ids))
        table[f"vol_pred_{region}_ml"] = np.rint(noisy) / 1000.0
    volumes = root / "volumes" / f"{model}_{cohort}.csv"
    volumes.parent.mkdir(parents=True, exist_ok=True)
    # Reversed row order: the loader must sort, not trust the file.
    pd.DataFrame(table).iloc[::-1].to_csv(volumes, index=False)
    curves = root / "curves" / model / cohort / "curves.npz"
    _write_curves(curves, ids, gt)
    return {"volumes": str(volumes), "curves": str(curves)}


def _write_mask(path: Path, ncr: int, ed: int, et: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = np.zeros(20 * 20 * 20, dtype=np.uint8)
    flat[:ncr] = 1
    flat[ncr : ncr + ed] = 2
    flat[ncr + ed : ncr + ed + et] = 3
    nib.save(nib.Nifti1Image(flat.reshape(20, 20, 20), np.eye(4)), str(path))


def _gt(cohort: str, n: int) -> tuple[list[str], dict[str, np.ndarray]]:
    rng = np.random.default_rng(len(cohort) + n)
    ids = [f"{cohort}-{i:03d}" for i in range(n)]
    return ids, {r: rng.integers(200, 5000, n).astype(float) for r in REGIONS}


def _tree(root: Path) -> DictConfig:
    """Writes the whole synthetic input tree and returns a config pointing at it."""
    models: dict[str, dict] = {}
    for m, model in enumerate(MODELS):
        models[model] = {}
        for cohort, n in COHORT_SIZES.items():
            ids, gt = _gt(cohort, n)
            models[model][cohort] = _write_cohort(root, model, cohort, ids, gt, seed=m)
        ladder_ids, ladder_gt = _gt("test", COHORT_SIZES["test"])
        base = root / "ladder" / model
        _write_curves(base / "none" / "level0" / "curves.npz", ladder_ids, ladder_gt)
        # The second model has no "bias" files: it must be skipped and listed.
        kinds = ["rician", "bias"] if model == "neurovision" else ["rician"]
        for kind in kinds:
            bigger = {r: v * 2 for r, v in ladder_gt.items()}
            _write_curves(base / kind / "level2" / "curves.npz", ladder_ids, bigger)

    test_ids, _ = _gt("test", COHORT_SIZES["test"])
    studies = pd.DataFrame({"case_id": test_ids[:3], "status": ["done", "done", "refused"]}).assign(
        override_status=[None, None, "done"]
    )
    per_case = root / "per_case.csv"
    studies.to_csv(per_case, index=False)
    for case_id, arm in zip(test_ids[:3], ["deployed", "deployed", "override"]):
        _write_mask(root / "cases" / case_id / arm / "atlas_space_mask.nii.gz", 100, 300, 50)

    return OmegaConf.create(
        {
            "out_dir": str(root / "out"),
            "overwrite": False,
            "seed": 42,
            "levels": [0.8, 0.9],
            "main_level": 0.9,
            "regions": REGIONS,
            "tool_model": "neurovision",
            "n_resplits": 20,
            "calibration_cohort": "val",
            "resplit_pool": ["val", "test"],
            "band_thresholds": {"small_mask": 0.9, "large_mask": 0.1},
            "point_threshold": 0.5,
            "dice_check_tol": 1e-3,
            "sources": {
                "brats": ["val"],
                "africa": ["ssa", "lockbox_ssa35"],
                "ucsf": ["lockbox_ucsf"],
            },
            "leave_one_out": {
                "test": ["africa", "ucsf"],
                "ssa": ["brats", "ucsf"],
                "lockbox_ssa35": ["brats", "ucsf"],
                "lockbox_ucsf": ["brats", "africa"],
                "ped": ["brats", "africa", "ucsf"],
            },
            "local": {
                "cohorts": ["ssa", "ped", "lockbox_ssa35", "lockbox_ucsf"],
                "k": [10],
                "min_held_out": 2,
                "n_draws": 20,
            },
            "models": models,
            "ladder": {
                "roots": {m: str(root / "ladder") for m in MODELS},
                "clean_kind": "none",
                "kinds": ["rician", "bias"],
                "levels": [2],
            },
            "real_dicom": {
                "enabled": True,
                "per_case": str(per_case),
                "cases_dir": str(root / "cases"),
                "reference_cohort": "test",
            },
        }
    )


def test_hard_check_raises_on_one_changed_voxel(tmp_path: Path) -> None:
    ids, gt = _gt("val", 5)
    paths = _write_cohort(tmp_path, "m", "val", ids, gt, seed=0)
    args = (Path(paths["volumes"]), Path(paths["curves"]), REGIONS, 0.9, 0.1, 1e-3)
    loaded = script.load_cohort(*args)
    assert loaded.case_ids == ids
    np.testing.assert_allclose(loaded.ref["TC"], gt["TC"] / 1000)
    np.testing.assert_allclose(loaded.small["TC"], np.rint(0.7 * gt["TC"]) / 1000)  # thr 0.9
    np.testing.assert_allclose(loaded.large["TC"], np.rint(1.2 * gt["TC"]) / 1000)  # thr 0.1

    changed = {r: v.copy() for r, v in gt.items()}
    changed["TC"][3] += 1
    _write_curves(Path(paths["curves"]), ids, changed)
    with pytest.raises(ValueError, match="val-003 TC reference"):
        script.load_cohort(*args)


def test_hard_check_raises_on_other_ids_and_bad_dice(tmp_path: Path) -> None:
    ids, gt = _gt("val", 5)
    paths = _write_cohort(tmp_path, "m", "val", ids, gt, seed=0)
    args = (Path(paths["volumes"]), Path(paths["curves"]), REGIONS, 0.9, 0.1, 1e-3)
    _write_curves(Path(paths["curves"]), [*ids[:4], "other"], gt)
    with pytest.raises(ValueError, match="case ids differ"):
        script.load_cohort(*args)
    table = pd.read_csv(paths["volumes"])
    table["dice_check_max_abs_diff"] = 0.01
    table.to_csv(paths["volumes"], index=False)
    with pytest.raises(ValueError, match="Dice"):
        script.load_cohort(*args)


def test_check_case_sets_rejects_a_patient_in_two_cohorts() -> None:
    val, ssa = _cohort(4, 0, "v"), _cohort(4, 1, "s")
    script.check_case_sets({"m": {"val": val, "ssa": ssa}})
    with pytest.raises(ValueError, match="is in both val and ssa"):
        script.check_case_sets({"m": {"val": val, "ssa": val}})
    with pytest.raises(ValueError, match="differ from the first model"):
        script.check_case_sets({"m": {"val": val}, "n": {"val": ssa}})


def test_run_writes_every_output(tmp_path: Path) -> None:
    cfg = _tree(tmp_path)
    written = script.run(cfg)
    out = tmp_path / "out"
    assert sorted(p.name for p in written) == sorted(
        [
            "resplits.csv",
            "coverage.csv",
            "local.csv",
            "two_images.csv",
            "real_dicom.csv",
            "fits.json",
            "summary.json",
        ]
    )

    resplits = pd.read_csv(out / "resplits.csv")
    assert len(resplits) == 2 * 3 * 2 * 2  # models x regions x levels x methods
    assert set(resplits["n_fit"]) == {16}  # (20 + 12) // 2

    cov = pd.read_csv(out / "coverage.csv")
    cell = cov[(cov["model"] == "neurovision") & (cov["region"] == "WT") & (cov["level"] == 0.9)]
    ratio = cell[cell["method"] == "ratio"]
    assert sorted(ratio[ratio["fit"] == "F1"]["cohort"]) == sorted(
        ["test", "ssa", "ped", "lockbox_ssa35", "lockbox_ucsf"]
        + ["real_dicom_all", "real_dicom_deployed", "real_dicom_override"]
    )
    assert sorted(ratio[ratio["fit"] == "F2"]["cohort"]) == sorted(cfg.leave_one_out)
    # F3 is scored only where the cohort did not help to fit it.
    f3 = ratio[ratio["fit"] == "F3"]
    inside = f3["cohort"].isin(["val", "ssa", "lockbox_ssa35", "lockbox_ucsf"])
    assert set(f3[inside]["verdict"]) == {"in fit"} and f3[inside]["n_missed"].isna().all()
    assert "in fit" not in set(f3[~inside]["verdict"]) and f3[~inside]["n_missed"].notna().all()
    assert not cell[cell["method"] == "band"]["cohort"].str.startswith("real_dicom").any()

    local = pd.read_csv(out / "local.csv")
    assert set(local["cohort"]) == {"ssa", "ped", "lockbox_ucsf"}  # 9 - 10 cases: skipped
    assert len(local) == 2 * 3 * 3 * 2

    # Real DICOM: WT = 450 voxels, TC = 150, ET = 50.
    dicom = pd.read_csv(out / "real_dicom.csv")
    assert list(dicom["arm"]) == ["deployed", "deployed", "override"]
    np.testing.assert_allclose(dicom[["vol_pred_WT_ml", "vol_pred_TC_ml"]].iloc[0], [0.45, 0.15])
    np.testing.assert_allclose(dicom["vol_pred_ET_ml"], 0.05)

    two = pd.read_csv(out / "two_images.csv")
    rician = two[(two["kind"] == "rician") & (two["model"] == "neurovision")]
    assert (rician["share_ratio_ge_1_40"] == 1.0).all()  # corrupted masks are twice as big
    assert not ((two["model"] == "baseline_unet3d") & (two["kind"] == "bias")).any()
    assert set(two[two["model"] == "neurovision"]["kind"]) >= {"route_all", "route_override"}
    # Route: V_b = 0.45 (mask), V_a = the deployed volume of the same patient.
    deployed = pd.read_csv(cfg.models.neurovision.test.volumes).set_index("case_id")
    v_a = deployed.loc[dicom["case_id"], "vol_pred_WT_ml"].to_numpy()
    route = two[(two["kind"] == "route_all") & (two["region"] == "WT")].iloc[0]
    assert route["median"] == pytest.approx(np.median(np.log(0.95) - np.log(v_a + 0.5)))

    fits = json.loads((out / "fits.json").read_text())
    assert fits["thresholds"] == {"small_mask": 0.9, "large_mask": 0.1}
    assert fits["sources"]["africa"]["n"] == 14 + 9 and fits["offset_cm3"] == 0.5
    entry = fits["fits"]["ET"]["0.90"]["ratio"]
    assert sorted(entry) == ["F1", "F3", "source_africa", "source_brats", "source_ucsf"]
    assert entry["F1"] == entry["source_brats"] and entry["F1"]["n"] == 20
    assert vi.RatioFit.from_dict(entry["F3"]).n == 20 + 23 + 15
    assert "NaN" not in (out / "summary.json").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["label"] == "exploratory" and summary["ladder_skipped"] == [
        "baseline_unet3d/bias"
    ]
    assert summary["method_choice"]["chosen"] in ("ratio", "band")
    assert sum(summary["verdict_counts"]["F3"]["ratio"]["ssa"].values()) == 2 * 3

    # A second run refuses to overwrite.
    with pytest.raises(FileExistsError):
        script.run(cfg)


def test_run_writes_nothing_when_the_hard_check_fails(tmp_path: Path) -> None:
    cfg = _tree(tmp_path)
    ids, gt = _gt("ped", COHORT_SIZES["ped"])
    gt["ET"][0] += 1
    _write_curves(Path(cfg.models.baseline_unet3d.ped.curves), ids, gt)
    with pytest.raises(ValueError, match="reference"):
        script.run(cfg)
    assert not (tmp_path / "out").exists()
