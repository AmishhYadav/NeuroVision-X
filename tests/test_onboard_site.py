"""Tests for scripts/onboard_site.py on a 12-case synthetic site (tiny volumes, CPU, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from tests.script_loader import load_script
from tests.test_onboarding_shift_check import _ood_files
from tests.test_onboarding_site_cohort import _build

ob = load_script("onboard_site")

OUTPUT_FILES = {
    "report",
    "thresholds",
    "frozen_bound",
    "recalibration",
    "gate",
    "ood_cases",
}


def _write_frozen(root: Path) -> dict[str, Path]:
    """Hand-made frozen files: conformal fits, risk-gate fits and the OOD model + cuts."""
    root.mkdir(parents=True, exist_ok=True)
    base = dict(empty="zero", grid="extended", n_calibration=187, n_excluded_empty=0)
    rows = [
        dict(model="neurovision", region=r, alpha=0.1, guarantee=g, feasible=True,
             threshold=0.5, **base)
        for r in ("WT", "TC", "ET")
        for g in ("crc", "rcps")
    ]  # fmt: skip
    conformal = root / "conformal_fits.csv"
    pd.DataFrame(rows).to_csv(conformal, index=False)
    gate = root / "risk_gate_fits.csv"
    pd.DataFrame({"pipeline": ["NV-ENT"], "beta": [0.1], "feasible": [True], "lam": [0.5]}).to_csv(
        gate, index=False
    )
    (root / "ood").mkdir()
    _, _, ood_model, ood_cuts = _ood_files(root / "ood", caution_cut=1.0, refuse_cut=2.0)
    volume = root / "volume_fits.json"
    band = {"0.90": {"band": {"F3": {"q": 0.0, "level": 0.9, "n": 100}}}}
    volume.write_text(
        json.dumps(
            {
                "model": "neurovision",
                "thresholds": {"small_mask": 0.9, "large_mask": 0.1},
                "fits": {r: band for r in ("WT", "TC", "ET")},
            }
        )
    )
    return {"conformal": conformal, "gate": gate, "ood_model": ood_model, "ood_cuts": ood_cuts}


def _cfg(tmp_path: Path, *extra: str) -> DictConfig:
    """Composes the REAL yaml, overriding the ??? fields and shrinking the heavy knobs."""
    site = tmp_path / "site"
    prep, ev = site / "prep", site / "eval"
    if not site.exists():  # a test may compose twice; build the site once
        _build(site, n=12)
        for case in prep.iterdir():  # the OOD model wants a 4-channel image
            np.save(case / "image.npy", np.random.default_rng(0).normal(size=(4, 6, 6, 6)))
        _write_frozen(tmp_path / "frozen")
    f = {
        "conformal": tmp_path / "frozen" / "conformal_fits.csv",
        "gate": tmp_path / "frozen" / "risk_gate_fits.csv",
        "ood_model": tmp_path / "frozen" / "ood" / "model.json",
        "ood_cuts": tmp_path / "frozen" / "ood" / "thresholds.json",
    }
    overrides = [
        "site_name=synth",
        f"site_prep_dir={prep}",
        f"eval_dir={ev}",
        f"out_dir={tmp_path / 'out'}",
        f"curves_cache_dir={tmp_path / 'cache'}",
        f"frozen.conformal_fits.neurovision={f['conformal']}",
        f"frozen.risk_gate_fits={f['gate']}",
        f"frozen.ood_model={f['ood_model']}",
        f"frozen.ood_thresholds={f['ood_cuts']}",
        "frozen.w35_table=null",
        f"volume_check.fits={tmp_path / 'frozen' / 'volume_fits.json'}",
        "alphas=[0.1]",
        "betas=[0.1]",
        "n_splits=5",
        "n_boot=20",
        *extra,
    ]
    with initialize_config_dir(config_dir=ob._CONFIG_DIR, version_base="1.3"):
        return compose(config_name="onboarding/default", overrides=overrides)


def test_full_run_writes_all_outputs(tmp_path: Path) -> None:
    paths = ob.run(_cfg(tmp_path))
    assert set(paths) == OUTPUT_FILES | {"volume_check", "label_check"}
    assert all(p.is_file() for p in paths.values())
    bundle = json.loads(paths["thresholds"].read_text())
    prov = bundle["provenance"]
    assert prov["k"] == 12
    assert prov["git_sha"]
    assert any("risk_gate_fits" in name for name in prov["frozen_hashes"])
    assert set(prov["extra"]["timings_s"]) == {
        "M1_site_cohort",
        "M2_ood_check",
        "M2_frozen_bound",
        "M3_recalibrate",
        "M4_site_gate",
        "volume_check",
        "label_check",
    }
    report = paths["report"].read_text()
    assert "## 6. Cautious start" in report and "Q6 Can the cautious BraTS threshold" in report
    assert "volume_interval_fits" in prov["frozen_hashes"]
    assert set(bundle["volume_interval"]) == {"WT", "TC", "ET"}
    assert not (tmp_path / "out" / ".hydra").exists()


def test_refuses_nonempty_out_dir_then_overwrite_succeeds(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="not empty"):
        ob.run(_cfg(tmp_path))
    assert not (tmp_path / "cache").exists()  # refused before any computation
    paths = ob.run(_cfg(tmp_path, "overwrite=true"))
    assert set(paths) == OUTPUT_FILES | {"volume_check", "label_check"}


def test_dry_run_writes_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _cfg(tmp_path, "dry_run=true")
    with caplog.at_level("INFO"):
        assert ob.run(cfg) == {}
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "cache").exists()
    assert "12 case directories" in caplog.text
    assert "12 logit files" in caplog.text
    assert "sha256=" in caplog.text


def test_unknown_model_is_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not in frozen.conformal_fits"):
        ob.run(_cfg(tmp_path, "model_name=mystery"))
    # in the fits table but without a gate pipeline
    with pytest.raises(ValueError, match="not in gate_pipeline"):
        ob.run(_cfg(tmp_path, "model_name=baseline_unet3d"))


def test_real_yaml_composes() -> None:
    with initialize_config_dir(config_dir=ob._CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            config_name="onboarding/default",
            overrides=["site_name=X", "site_prep_dir=/p", "eval_dir=/e"],
        )
    assert cfg.out_dir == "outputs/onboarding/X"
    assert cfg.curves_cache_dir == "outputs/onboarding/X_cache"
    assert cfg.gate_pipeline.nnunet_gatea == "NN-ENT"
    assert cfg.annotation_minutes_per_case == 60.0
    assert (ob._REPO_ROOT / cfg.frozen.w35_table).is_file()
    assert (ob._REPO_ROOT / cfg.frozen.conformal_fits.neurovision).is_file()


def test_voxel_volume_is_the_product_of_the_spacing(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "meta.json").write_text(json.dumps({"spacing": [0.5, 2.0, 3.0]}))
    assert ob._voxel_volumes(tmp_path, ("a",)) == {"a": 3.0}
    (tmp_path / "a" / "meta.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="spacing"):
        ob._voxel_volumes(tmp_path, ("a",))


@pytest.mark.parametrize("extra", ["volume_check.enabled=false", "other_model"])
def test_volume_check_is_skipped_with_a_reason(
    tmp_path: Path, extra: str, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _cfg(tmp_path)
    if extra == "other_model":
        fits = tmp_path / "frozen" / "volume_fits.json"
        data = json.loads(fits.read_text())
        fits.write_text(json.dumps({**data, "model": "another"}))
    else:
        cfg = _cfg(tmp_path, extra)
    with caplog.at_level("INFO"):
        paths = ob.run(cfg)
    assert set(paths) == OUTPUT_FILES | {"label_check"}
    assert "volume check skipped" in caplog.text
    assert "## 5." not in paths["report"].read_text()


def test_label_check_can_be_switched_off(tmp_path: Path) -> None:
    paths = ob.run(_cfg(tmp_path, "label_check.enabled=false"))
    assert set(paths) == OUTPUT_FILES | {"volume_check"}
    assert "## 6." not in paths["report"].read_text()
