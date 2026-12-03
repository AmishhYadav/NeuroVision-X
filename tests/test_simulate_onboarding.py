"""Tests for scripts/simulate_onboarding.py on a tiny synthetic cohort (CPU, no real data)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from tests.script_loader import load_script
from tests.test_onboarding_simulate import EMPTY, _cohort, _fits

so = load_script("simulate_onboarding")

CONFORMAL_LOGGER = "neurovision.uncertainty.conformal"
OUTPUT_FILES = {
    "per_draw.csv",
    "gate_draws.csv",
    "summary.csv",
    "gate_summary.csv",
    "truth.csv",
    "summary.md",
    "provenance.json",
}


@pytest.fixture
def seen_levels(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replaces `load_site_cohort` with a fake 12-case cohort; records the logger level seen."""
    levels: list[int] = []

    def fake_load(*args: object, **kwargs: object):
        levels.append(logging.getLogger(CONFORMAL_LOGGER).level)
        return _cohort(12)

    monkeypatch.setattr(so, "load_site_cohort", fake_load)
    return levels


def _cfg(tmp_path: Path, *extra: str) -> DictConfig:
    """Composes the REAL yaml, shrunk to two regions, two sites and a handful of draws."""
    fits = _fits(tmp_path / "fits.csv")
    with initialize_config_dir(config_dir=so._CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            config_name="onboarding/simulate",
            overrides=[
                f"out_dir={tmp_path / 'out'}",
                f"frozen.conformal_fits.neurovision={fits}",
                "ks=[4,6]",
                "n_draws=3",
                "n_splits_inner=2",
                "n_boot=20",
                "min_k=4",
                "alphas=[0.2]",
                "betas=[0.1]",
                *extra,
            ],
        )
    # Replace (not merge) the dict/list fields the fake cohort cannot satisfy.
    cfg.regions = ["WT", "ET"]
    cfg.empty = OmegaConf.create(EMPTY)
    cfg.sites = OmegaConf.create(
        [
            {"name": n, "site_prep_dir": "p", "eval_dir": "e", "curves_cache_dir": "c"}
            for n in ("siteA", "siteB")
        ]
    )
    return cfg


def test_writes_all_files_with_expected_columns(tmp_path: Path, seen_levels: list[int]) -> None:
    paths = so.run(_cfg(tmp_path))
    assert {p.name for p in paths.values()} == OUTPUT_FILES
    assert all(p.is_file() for p in paths.values())

    per_draw = pd.read_csv(paths["per_draw"])
    assert per_draw.columns[0] == "site"
    assert {"k", "draw", "region", "alpha", "guarantee", "heldout_miss"} <= set(per_draw.columns)
    assert set(per_draw["site"]) == {"siteA", "siteB"}
    # 2 sites x 2 ks x 3 draws x 2 regions x 1 alpha x 2 guarantees
    assert len(per_draw) == 2 * 2 * 3 * 2 * 1 * 2

    gate_draws = pd.read_csv(paths["gate_draws"])
    assert {"site", "k", "draw", "beta", "kit_decision"} <= set(gate_draws.columns)
    summary = pd.read_csv(paths["summary"])
    assert {"site", "n_FEASIBLE", "n_NEEDS_MORE_CASES", "n_UNRESTORABLE", "promise_kept"} <= set(
        summary.columns
    )
    assert set(pd.read_csv(paths["gate_summary"])["site"]) == {"siteA", "siteB"}
    assert {"site", "r_min", "truly_unrestorable"} <= set(pd.read_csv(paths["truth"]).columns)

    prov = json.loads(paths["provenance"].read_text())
    assert prov["cohorts"]["siteA"]["n_cases"] == 12
    assert prov["cohorts"]["siteA"]["sha256_inputs"]["per_case_metrics.csv"] == "abc"
    assert len(prov["frozen_fits_csv"]["sha256"]) == 64
    assert prov["wall_time_s"] >= 0 and "config" in prov

    md = paths["summary_md"].read_text()
    assert md.startswith("# EXPLORATORY — capstone simulated small sites; not external validation")
    assert "## Site: siteA" in md and "## Site: siteB" in md and "## Site gate" in md
    assert "n_NEEDS_MORE_CASES" in md and "share broken per attempt" in md
    assert "### What a site would install (rcps)" in md and "### Reference only (crc)" in md
    assert "Installed threshold (rcps)" in md
    assert prov["install_guarantee"] == "rcps" and prov["min_heldout_n"] == 30


def test_nonempty_out_dir_refused_unless_overwrite(tmp_path: Path, seen_levels: list[int]) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="not empty"):
        so.run(_cfg(tmp_path))
    assert seen_levels == []  # refused before loading anything
    assert (out / "old.txt").read_text() == "keep me"
    so.run(_cfg(tmp_path, "overwrite=true"))  # allowed on request
    assert (out / "summary.csv").is_file()


def test_k_not_smaller_than_cohort_raises(tmp_path: Path, seen_levels: list[int]) -> None:
    with pytest.raises(ValueError, match=r"siteA.*12 cases.*\[12\]"):
        so.run(_cfg(tmp_path, "ks=[4,12]"))


def test_rerun_is_byte_identical(tmp_path: Path, seen_levels: list[int]) -> None:
    first = so.run(_cfg(tmp_path))
    contents = {n: p.read_bytes() for n, p in first.items() if p.suffix in (".csv", ".md")}
    second = so.run(_cfg(tmp_path, "overwrite=true"))
    for name, data in contents.items():
        assert second[name].read_bytes() == data, name


def test_conformal_logger_silenced_then_restored(tmp_path: Path, seen_levels: list[int]) -> None:
    logger = logging.getLogger(CONFORMAL_LOGGER)
    logger.setLevel(logging.INFO)
    try:
        so.run(_cfg(tmp_path))
        assert set(seen_levels) == {logging.ERROR}  # silenced while the cohorts ran
        assert logger.level == logging.INFO  # and put back
    finally:
        logger.setLevel(logging.NOTSET)


def test_conformal_logger_restored_after_error(tmp_path: Path, seen_levels: list[int]) -> None:
    logger = logging.getLogger(CONFORMAL_LOGGER)
    logger.setLevel(logging.INFO)
    try:
        with pytest.raises(ValueError):
            so.run(_cfg(tmp_path, "ks=[12]"))
        assert logger.level == logging.INFO
    finally:
        logger.setLevel(logging.NOTSET)


def _summary_frame() -> pd.DataFrame:
    """A hand-made summary: 3 rcps cells (2 judged) and 1 crc cell; region TC is hopeless."""

    def row(guarantee, region, alpha, judged, broken, rec, truly):
        return {
            "k": 10, "region": region, "alpha": alpha, "guarantee": guarantee,
            "n_draws": 10, "n_FEASIBLE": rec, "n_NEEDS_MORE_CASES": 10 - rec,
            "n_UNRESTORABLE": 0, "n_recommended": rec, "mean_heldout_miss": 0.05,
            "mcse_heldout_miss": 0.01, "p_heldout_exceeds_alpha": broken,
            "share_broken_promise": broken, "heldout_n_min": 40.0, "judged": judged,
            "not_judged_reason": "" if judged else "held-out n < 30",
            "promise_kept": True if judged else float("nan"), "truly_unrestorable": truly,
        }  # fmt: skip

    return pd.DataFrame(
        [
            row("rcps", "WT", 0.1, True, 0.0, 10, False),
            row("rcps", "ET", 0.1, True, 0.2, 10, False),  # 0.2 > delta 0.1: broken
            row("rcps", "TC", 0.1, False, 0.3, 3, True),
            row("rcps", "TC", 0.2, False, 0.0, 2, True),
            row("crc", "WT", 0.1, True, 0.5, 10, False),
        ]
    )


def test_headline_values_computed_from_frame() -> None:
    lines = so._headline(_summary_frame(), "rcps", 0.1)
    assert lines[0] == (
        "Installed threshold (rcps): across judged cells, the share of site attempts that "
        "installed a threshold missing more than α on unseen cases was at most 0.200 "
        "(promise: ≤ δ = 0.1); 1 of 2 judged cells kept the promise."
    )
    # TC is truly unrestorable at every alpha: 3 + 2 thresholds given in 20 draws.
    assert lines[1] == (
        "Label-definition check: cells that cannot be fixed on the full cohort (TC) were "
        "given a threshold in 5 of 20 draws."
    )


def test_table_one_holds_only_install_guarantee(tmp_path: Path) -> None:
    out = tmp_path / "s.md"
    so._write_summary_md(
        out, {"x": _summary_frame()}, pd.DataFrame({"k": [10]}), install="rcps", delta=0.1,
        min_heldout_n=30,
    )  # fmt: skip
    md = out.read_text()
    t1 = md.split("### What a site would install (rcps)")[1].split("### Reference only (crc)")[0]
    t2 = md.split("### Reference only (crc)")[1]
    assert t1.count("\n| 10 |") == 4  # the four rcps rows
    assert t2.split("A cell is judged")[0].count("\n| 10 |") == 1  # the one crc row
    assert "held-out n < 30" in t1 and "at least 30 held-out" in md and "not a per-site" in md


def test_missing_new_keys_use_defaults(tmp_path: Path, seen_levels: list[int]) -> None:
    cfg = _cfg(tmp_path)
    OmegaConf.set_struct(cfg, False)  # allow deleting keys
    del cfg["install_guarantee"], cfg["min_heldout_n"]
    paths = so.run(cfg)
    prov = json.loads(paths["provenance"].read_text())
    assert prov["install_guarantee"] == "rcps" and prov["min_heldout_n"] == 30
    assert "Installed threshold (rcps)" in paths["summary_md"].read_text()


def test_crc_install_flips_the_tables(tmp_path: Path, seen_levels: list[int]) -> None:
    paths = so.run(_cfg(tmp_path, "install_guarantee=crc", "min_heldout_n=5"))
    md = paths["summary_md"].read_text()
    assert "### What a site would install (crc)" in md and "### Reference only (rcps)" in md
    assert json.loads(paths["provenance"].read_text())["min_heldout_n"] == 5
