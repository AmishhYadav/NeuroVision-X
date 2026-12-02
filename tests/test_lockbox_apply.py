"""Tests for scripts/lockbox_apply.py. Tiny synthetic (3, 8, 8, 8) logits, CPU only, no real data.

The synthetic cohort has 14 cases, written in the on-disk format the real loaders read:
  <eval_dir>/logits/<case>.npy       fp16 (3, D, H, W), channel order (ET, TC, WT)
  <eval_dir>/per_case_metrics.csv    case_id, dice_WT, dice_TC
  <prep_dir>/<case>/label.npy        int class map {0,1,2,3}
  <prep_dir>/<case>/meta.json        {"spacing": [...]}

Case types: 8 "strong" (usable), 5 "weak" (unusable: dice 0.5, plus a low-confidence false-positive
blob, so their entropy is higher) and 1 "empty" (predicts nothing: NaN entropy, unusable).
Every non-empty case has the SAME whole-tumour logit pattern, so miss rates are hand-computable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from neurovision.analysis import detection
from neurovision.analysis import risk_gate as risk_gate_lib
from tests.script_loader import load_script

lb = load_script("lockbox_apply")

N_STRONG, N_WEAK = 8, 5
N = N_STRONG + N_WEAK + 1  # + the empty case
IDS = [f"c{i:02d}" for i in range(N)]
STRONG, WEAK, EMPTY = IDS[:N_STRONG], IDS[N_STRONG : N_STRONG + N_WEAK], IDS[-1]
WT_VOXELS = 14  # 10 label-2 voxels + 2 label-1 + 2 label-3
MODELS = ("neurovision", "baseline_unet3d", "nnunet_gatea")


def _label() -> np.ndarray:
    lab = np.zeros((8, 8, 8), dtype=np.uint8)
    lab[1, 1, :] = 2  # edema: whole tumour only (8 voxels)
    lab[1, 2, 0:2] = 2  # 2 more
    lab[4, 4, 0:2] = 1  # necrotic core: TC and WT
    lab[5, 5, 0:2] = 3  # enhancing: ET, TC and WT
    return lab


def _logits(kind: str) -> np.ndarray:
    """WT channel: 4 voxels at p=0.98, 3 at p=0.73, 7 at p=0.02 (the rest of the tumour)."""
    out = np.full((3, 8, 8, 8), -8.0, dtype=np.float32)
    if kind == "empty":
        return out.astype(np.float16)
    lab = _label()
    out[0][lab == 3] = 4.0  # ET found everywhere
    out[1][(lab == 1) | (lab == 3)] = 4.0  # TC found everywhere
    wt_idx = np.argwhere(lab > 0)  # row-major order, 14 voxels
    levels = [4.0] * 4 + [1.0] * 3 + [-4.0] * 7
    for (z, y, x), level in zip(wt_idx, levels):
        out[2, z, y, x] = level
    if kind == "weak":
        out[2, 7, 6:8, :] = 0.3  # 16 false-positive voxels at p=0.574 -> higher mean entropy
    return out.astype(np.float16)


def _kind(case_id: str) -> str:
    return "empty" if case_id == EMPTY else "weak" if case_id in WEAK else "strong"


def _write_eval_dir(root: Path, name: str, with_logits: bool = True) -> Path:
    d = root / name
    (d / "logits").mkdir(parents=True)
    if with_logits:
        for cid in IDS:
            np.save(d / "logits" / f"{cid}.npy", _logits(_kind(cid)))
    pd.DataFrame(
        {
            "case_id": IDS,
            "dice_WT": [0.9 if _kind(c) == "strong" else 0.5 for c in IDS],
            "dice_TC": 0.9,
        }
    ).to_csv(d / "per_case_metrics.csv", index=False)
    return d


def _write_prep(root: Path) -> Path:
    prep = root / "prep"
    for cid in IDS:
        (prep / cid).mkdir(parents=True)
        np.save(prep / cid / "label.npy", _label())
        (prep / cid / "meta.json").write_text(json.dumps({"spacing": [1.0, 1.0, 1.0]}))
    return prep


def _mid_entropy() -> float:
    """A gate cut-point between the strong and the weak cases' entropy (computed by the library)."""
    ent = {
        k: float(detection.case_entropy_scalars(_logits(k).astype(np.float32))["ent_mean_fg_mean"])
        for k in ("strong", "weak")
    }
    assert ent["strong"] < ent["weak"]
    return (ent["strong"] + ent["weak"]) / 2


def _write_frozen(root: Path, wt_crc_tau: float = 0.9) -> tuple[Path, Path]:
    """Frozen conformal fits (alpha 0.2) and frozen gate fits, with known values."""
    rows = []
    for model in MODELS:
        for region in ("ET", "TC", "WT"):
            tau = {"WT": wt_crc_tau}.get(region, 0.3)
            for g in ("crc", "rcps"):
                infeasible = region == "WT" and g == "rcps"  # one infeasible frozen fit
                rows.append(
                    {
                        "model": model,
                        "region": region,
                        "alpha": 0.2,
                        "empty": "zero" if region == "ET" else "exclude",
                        "grid": "extended",
                        "guarantee": g,
                        "feasible": not infeasible,
                        "threshold": np.nan if infeasible else tau,
                    }
                )
    conf = root / "conformal_fits.csv"
    pd.DataFrame(rows).to_csv(conf, index=False)

    mid = _mid_entropy()
    gate = []
    for pid, model, signal, lams in [
        ("NV-ENT", "neurovision", "ENT", (mid, mid)),
        ("NV-ENSPD", "neurovision", "ENS_PD", (0.5, 0.5)),
        ("NN-ENT", "nnunet_gatea", "ENT", (np.nan, mid)),  # beta 0.05 infeasible, as in W2.4
    ]:
        for beta, lam in zip((0.05, 0.10), lams):
            gate.append(
                {
                    "pipeline": pid,
                    "model": model,
                    "signal": signal,
                    "beta": beta,
                    "delta": 0.1,
                    "feasible": not np.isnan(lam),
                    "lam": lam,
                }
            )
    gate_path = root / "gate_fits.csv"
    pd.DataFrame(gate).to_csv(gate_path, index=False)
    return conf, gate_path


def _cfg(root: Path, **overrides) -> OmegaConf:
    evals = {m: _write_eval_dir(root, f"eval_{m}") for m in MODELS}
    seeds = [_write_eval_dir(root, f"eval_{k}") for k in ("seed43", "heavy")]
    conf, gate = _write_frozen(root)
    cfg = {
        "cohort": "lockbox_test",
        "registration_id": "dummy-registration",
        "prep_dir": str(_write_prep(root)),
        "out_dir": str(root / "out"),
        "models": {m: str(p) for m, p in evals.items()},
        "ensemble_members": [str(evals["neurovision"]), *map(str, seeds)],
        "frozen": {
            "conformal_fits": {m: str(conf) for m in MODELS},
            "risk_gate_fits": str(gate),
        },
        "qc_csv": None,
        "ood_csv": None,
        "alphas": [0.2],
        "regions": ["ET", "TC", "WT"],
        "betas": [0.05, 0.10],
        "dice_bar": 0.7,
        "conf": 0.95,
        "pipelines": {
            "NV-ENT": {"model": "neurovision", "signal": "ENT"},
            "NV-ENSPD": {"model": "neurovision", "signal": "ENS_PD"},
            "NN-ENT": {"model": "nnunet_gatea", "signal": "ENT"},
        },
        "detection_signals": ["QC", "ENS-PD", "ENS-ENT", "OOD"],
        "baseline_signal": "ENT",
        "min_each": 5,
        "n_boot": 200,
        "boot_seed": 42,
        "ci": 0.95,
        "family_alpha": 0.05,
        "inference": {
            "postprocess": {
                "threshold": 0.5,
                "enforce_nesting": True,
                "min_component_size": 0,
                "connectivity": 1,
                "keep_largest_only": False,
                "et_min_volume": 0,
            }
        },
    }
    cfg.update(overrides)
    return OmegaConf.create(cfg)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One full run (no QC / OOD tables), shared by the read-only tests below."""
    root = tmp_path_factory.mktemp("lockbox")
    cfg = _cfg(root)
    paths = lb.run(cfg)
    return {"cfg": cfg, "root": root, "paths": paths, "out": Path(cfg.out_dir)}


def _cell(df: pd.DataFrame, **where) -> pd.Series:
    mask = np.ones(len(df), dtype=bool)
    for k, v in where.items():
        mask &= (df[k] == v).to_numpy()
    assert mask.sum() == 1, where
    return df[mask].iloc[0]


# ---------------------------------------------------------------------------
# Guard rails
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("registration_id", [None, "", "   "])
def test_refuses_without_registration_id(tmp_path: Path, registration_id) -> None:
    cfg = _cfg(tmp_path, registration_id=registration_id)
    with pytest.raises(ValueError, match="section B3 rule 3"):
        lb.run(cfg)
    assert not Path(cfg.out_dir).exists()  # nothing was touched


def test_refuses_when_out_dir_non_empty(world: dict) -> None:
    # The fixture's run left files in out_dir, so a second pass must be refused.
    before = sorted(p.name for p in world["out"].iterdir())
    with pytest.raises(FileExistsError, match="ONCE"):
        lb.run(world["cfg"])
    assert sorted(p.name for p in world["out"].iterdir()) == before  # nothing overwritten


def test_empty_existing_out_dir_is_allowed(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    lb.require_unused_out_dir(tmp_path / "out")  # does not raise
    (tmp_path / "out" / "x.txt").write_text("x")
    with pytest.raises(FileExistsError):
        lb.require_unused_out_dir(tmp_path / "out")


def test_case_set_mismatch_between_models_is_an_error(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (Path(cfg.models.baseline_unet3d) / "logits" / f"{IDS[3]}.npy").unlink()
    with pytest.raises(ValueError, match="case-set mismatch"):
        lb.run(cfg)
    assert not Path(cfg.out_dir).exists()


def test_deployed_member_must_be_first(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.ensemble_members = list(reversed(list(cfg.ensemble_members)))
    with pytest.raises(ValueError, match="deployed neurovision"):
        lb.run(cfg)


def test_real_config_composes_and_refuses_without_registration() -> None:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=lb._CONFIG_DIR, version_base="1.3"):
        cfg = compose(config_name="analysis/lockbox_apply")
    assert cfg.registration_id is None
    assert cfg.inference.postprocess.threshold == 0.5
    assert cfg.ensemble_members[0] == cfg.models.neurovision
    with pytest.raises(ValueError, match="registration_id is empty"):
        lb.run(cfg)


# ---------------------------------------------------------------------------
# Conformal: frozen thresholds
# ---------------------------------------------------------------------------


def test_frozen_threshold_is_used_verbatim(world: dict) -> None:
    realised = pd.read_csv(world["paths"]["realised"])
    wt = _cell(realised, model="neurovision", region="WT", guarantee="crc", alpha=0.2)
    assert wt["threshold"] == 0.9  # copied from the frozen fits, not re-estimated
    assert wt["cohort"] == "lockbox_test"
    # Hand check at tau 0.9: only the 4 voxels at p=0.98 are found -> miss 10/14 on the 13
    # non-empty cases; the empty case finds nothing -> miss 1.
    expected = (13 * (10 / 14) + 1.0) / 14
    assert wt["mean_miss_rate"] == pytest.approx(expected)
    assert wt["n"] == 14 and wt["n_excluded_empty"] == 0
    assert wt["verdict"] == "VIOLATED"  # CI lower bound is far above alpha 0.2
    # ET is frozen at tau 0.3 and is found in every non-empty case, so only the empty case misses.
    et = _cell(realised, model="neurovision", region="ET", guarantee="crc", alpha=0.2)
    assert et["threshold"] == 0.3
    assert et["mean_miss_rate"] == pytest.approx(1 / 14)  # ET "zero": all 14 cases count
    assert et["n_excluded_empty"] == 0


def test_different_frozen_threshold_gives_different_hand_value(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    conf, _ = _write_frozen(tmp_path, wt_crc_tau=0.3)  # overwrite with tau 0.3 for WT
    out = lb.run(cfg)
    wt = _cell(pd.read_csv(out["realised"]), model="neurovision", region="WT", guarantee="crc")
    assert wt["threshold"] == 0.3
    # tau 0.3 finds 4 + 3 voxels -> miss 7/14 = 0.5 on 13 cases, 1.0 on the empty one
    assert wt["mean_miss_rate"] == pytest.approx((13 * 0.5 + 1.0) / 14)


def test_infeasible_frozen_fit_is_reported_not_repaired(world: dict) -> None:
    realised = pd.read_csv(world["paths"]["realised"])
    row = _cell(realised, model="neurovision", region="WT", guarantee="rcps", alpha=0.2)
    assert row["verdict"] == "infeasible"
    assert np.isnan(row["threshold"]) and np.isnan(row["mean_miss_rate"])
    assert list(realised.columns)[:9] == [
        "model",
        "cohort",
        "region",
        "alpha",
        "guarantee",
        "empty",
        "grid",
        "threshold",
        "verdict",
    ]
    assert len(realised) == 3 * 3 * 2  # models x regions x guarantees, one alpha


def test_no_fitting_function_is_called(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("a fitting function was called on the lockbox")

    from neurovision.uncertainty import conformal as conformal_lib

    for name in ("fit_threshold", "fit_threshold_crc", "fit_threshold_rcps"):
        monkeypatch.setattr(conformal_lib, name, boom)
        monkeypatch.setattr(lb._V2, name, boom)  # the name conformal_v2 imported
    monkeypatch.setattr(risk_gate_lib, "fit_ltt", boom)
    monkeypatch.setattr(lb._RG, "fit_pipelines", boom)
    out = lb.run(_cfg(tmp_path))
    assert out["realised"].is_file() and out["gate_cells"].is_file()


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


def test_gate_accept_rule_and_nan_score_treated_as_inf(world: dict) -> None:
    cells = pd.read_csv(world["paths"]["gate_cells"])
    assert list(cells.columns) == lb._RG._CELL_COLUMNS
    row = _cell(cells, pipeline="NV-ENT", beta=0.10)
    # Accept iff score <= lam: the 8 strong cases. The 5 weak cases have higher entropy, and the
    # empty case has a NaN entropy that must count as +inf (refused), not slip in as "<= lam".
    assert row["n"] == 14 and row["n_accepted"] == 8
    assert row["k_unusable_accepted"] == 0 and row["selective_risk"] == 0
    assert row["coverage"] == pytest.approx(8 / 14)
    assert row["over_refusal"] == 0 and row["silent_failure"] == 0
    assert row["cohort"] == "lockbox_test"
    # The raw stage-1 table keeps the NaN: only the gate treats it as +inf.
    signals = pd.read_csv(world["paths"]["signals"]).set_index("case_id")
    assert np.isnan(signals.loc[EMPTY, "ENT"]) and signals["ENT"].drop(EMPTY).notna().all()


def test_gate_infeasible_fit_is_never_applied(world: dict) -> None:
    cells = pd.read_csv(world["paths"]["gate_cells"])
    row = _cell(cells, pipeline="NN-ENT", beta=0.05)
    assert row["verdict"] == "gate_infeasible" and np.isnan(row["coverage"])
    assert _cell(cells, pipeline="NN-ENT", beta=0.10)["n_accepted"] == 8
    assert len(cells) == 6  # 3 pipelines x 2 betas


# ---------------------------------------------------------------------------
# Detection and "not measured"
# ---------------------------------------------------------------------------


def test_missing_qc_and_ood_csv_give_not_measured_rows(world: dict) -> None:
    det = pd.read_csv(world["paths"]["detection"])
    for sig in ("QC", "OOD"):
        row = _cell(det, signal=sig)
        assert row["status"] == "not_measured"
        assert f"{sig.lower()}_csv not configured" in row["reason"]
        assert np.isnan(row["auroc"])
    ent = _cell(det, signal="ENT")
    assert ent["status"] == "measured" and ent["target"] == "T-Dice"
    assert ent["n"] == 14 and ent["n_unusable"] == 6 and bool(ent["estimable"])
    # every unusable case (weak or empty/+inf) has a higher entropy than every usable one
    assert ent["auroc"] == pytest.approx(1.0)
    assert ent["random_aurc"] == pytest.approx(6 / 14)
    meta = json.loads((world["out"] / "run_meta.json").read_text())
    assert {r["signal"] for r in meta["not_measured"]} == {"QC", "OOD"}
    family = pd.read_csv(world["paths"]["detection_family"])
    assert set(family["signal"]) == {"ENS-PD", "ENS-ENT"}  # unmeasured signals are not in it


def test_qc_and_ood_csv_are_used_when_configured(tmp_path: Path) -> None:
    pd.DataFrame(
        {
            "case_id": IDS,
            "qc_pred_WT": [0.9 if _kind(c) == "strong" else 0.4 for c in IDS],
            "qc_pred_TC": 0.9,
        }
    ).to_csv(tmp_path / "qc.csv", index=False)
    pd.DataFrame({"case_id": IDS, "ood_score": np.arange(N, dtype=float)}).to_csv(
        tmp_path / "ood.csv", index=False
    )
    cfg = _cfg(tmp_path, qc_csv=str(tmp_path / "qc.csv"), ood_csv=str(tmp_path / "ood.csv"))
    out = lb.run(cfg)
    det = pd.read_csv(out["detection"])
    assert (det["status"] == "measured").all()
    assert _cell(det, signal="QC")["auroc"] == pytest.approx(1.0)  # -min(pred): low pred = bad
    meta = json.loads(out["run_meta"].read_text())
    assert str(tmp_path / "qc.csv") in meta["sha256_cohort_inputs"]


def test_configured_qc_table_missing_a_case_is_an_error(tmp_path: Path) -> None:
    pd.DataFrame({"case_id": IDS[:-1], "qc_pred_WT": 0.5, "qc_pred_TC": 0.5}).to_csv(
        tmp_path / "qc.csv", index=False
    )
    with pytest.raises(ValueError, match="qc table"):
        lb.run(_cfg(tmp_path, qc_csv=str(tmp_path / "qc.csv")))


# ---------------------------------------------------------------------------
# run_meta.json
# ---------------------------------------------------------------------------


def test_run_meta_records_provenance(world: dict) -> None:
    meta = json.loads((world["out"] / "run_meta.json").read_text())
    assert meta["registration_id"] == "dummy-registration"
    assert meta["n_cases"] == {m: N for m in MODELS} and meta["case_sets_identical"]
    assert meta["utc_start"] < meta["utc_end"] or meta["utc_start"] == meta["utc_end"]
    assert "git_sha" in meta and meta["postprocess"]["threshold"] == 0.5
    frozen = meta["sha256_frozen_files"]
    for path in {
        world["cfg"].frozen.risk_gate_fits,
        world["cfg"].frozen.conformal_fits.neurovision,
    }:
        assert frozen[path] == hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert meta["config"]["cohort"] == "lockbox_test"
