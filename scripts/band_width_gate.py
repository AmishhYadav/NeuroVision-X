"""Does the width of the volume band show an unusable mask? (EXPLORATORY)

The model's mask at a generous probability threshold and at a strict one give two volumes. Where
they lie far apart the model does not know how large the tumour is. This script asks whether
that width (BW) picks out the unusable masks better than mean entropy (ENT) or the QC model's
predicted Dice (QC), and what a BW cut would do as a refusal rule. No inference.

Protocol: docs/research_docs/protocols/band_width_gate_protocol.md (binding; read it first).

Run:  python scripts/band_width_gate.py
Then: python scripts/sync_results.py
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from neurovision.analysis.detection import auroc
from neurovision.analysis.failure_detection import (
    detection_family,
    estimable,
    paired_delta_bootstrap,
)
from neurovision.uncertainty.conformal import CaseLossCurve, load_curves_npz
from neurovision.uncertainty.volume_interval import clopper_pearson, log_volume
from neurovision.utils.io import ensure_dir, read_json, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_VOXELS_PER_CM3 = 1000.0  # 1 mm isotropic voxels
_SIGNALS = ("BW", "ENT", "QC")
_TARGETS = {"T-Dice": "unusable_dice", "T-Vol": "unusable_volume"}
_TOL = 1e-9  # so that a gain of exactly 0.25 counts, whatever floating point makes of it


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(str(path))
    return p if p.is_absolute() else _REPO_ROOT / p


def _read_table(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Reads a per-case csv as text ids plus the named columns, indexed by case id."""
    table = pd.read_csv(path, dtype={"case_id": str, "usable_dice": str, "usable_volume": str})
    missing = [c for c in ("case_id", *columns) if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}")
    if table["case_id"].duplicated().any():
        raise ValueError(f"{path}: repeated case ids")
    return table.set_index("case_id")


def _check_same_cases(ids: Sequence[str], expected: Sequence[str], path: Path) -> None:
    """Raises unless `ids` are exactly the cases of the volumes table, each once."""
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: repeated case ids")
    if set(ids) != set(expected):
        lacking, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected))
        raise ValueError(f"{path}: case ids differ (lacks {lacking[:3]}, extra {extra[:3]})")


def _unusable(usable: pd.Series, path: Path) -> np.ndarray:
    """Turns a column of "True"/"False" text into unusable flags; anything else raises."""
    if not usable.isin(["True", "False"]).all():
        raise ValueError(f"{path}: {usable.name} must hold only True or False")
    return (usable == "False").to_numpy()


def mask_volume_cm3(curve: CaseLossCurve, threshold: float) -> float:
    """Volume of the predicted mask at `threshold`, which must be on the curve's grid."""
    at = np.flatnonzero(np.abs(np.asarray(curve.thresholds) - threshold) <= _TOL)
    if at.size != 1:
        raise ValueError(f"threshold {threshold} is not on the curve grid of {curve.case_id}")
    return curve.mask_voxels[int(at[0])] / _VOXELS_PER_CM3


def load_cohort(name: str, cfg: DictConfig) -> pd.DataFrame:
    """Joins one cohort's four sources into one row per case, in the volumes table's order.

    Higher BW, ENT and QC all mean "more suspicious". Raises `ValueError`, naming the file,
    if ids or counts disagree, a threshold is off the grid or a value cannot be used.
    """
    source = cfg.cohorts[name]
    regions = list(cfg.regions)
    paths = {k: _resolve(source[k]) for k in ("volumes", "curves", "entropy", "qc")}

    volumes = _read_table(paths["volumes"], ["usable_dice", "usable_volume"])
    cases = list(volumes.index)
    if len(cases) != int(source.n_expected):
        raise ValueError(f"{paths['volumes']}: {len(cases)} cases, expected {source.n_expected}")

    frame = pd.DataFrame({"cohort": name, "case_id": cases})
    curves = load_curves_npz(paths["curves"], regions)
    for region in regions:
        _check_same_cases([c.case_id for c in curves[region]], cases, paths["curves"])
        by_id = {c.case_id: c for c in curves[region]}
        generous, strict = (
            np.array([mask_volume_cm3(by_id[i], float(t)) for i in cases])
            for t in (cfg.generous_threshold, cfg.strict_threshold)
        )
        width = log_volume(generous) - log_volume(strict)
        if not (np.isfinite(width).all() and (width >= 0).all()):
            raise ValueError(f"{paths['curves']}: {region} band width is negative or not finite")
        frame[f"BW_{region}"] = width
    frame["BW"] = frame[[f"BW_{r}" for r in regions]].max(axis=1)

    entropy = _read_table(paths["entropy"], ["ENT"])
    _check_same_cases(list(entropy.index), cases, paths["entropy"])
    # No predicted tumour means no entropy: ranked most suspicious, as registered.
    frame["ENT"] = entropy.loc[cases, "ENT"].astype(float).fillna(np.inf).to_numpy()

    dice_columns = [f"{source.qc_prefix}{r}" for r in regions]
    qc = _read_table(paths["qc"], dice_columns)
    _check_same_cases(list(qc.index), cases, paths["qc"])
    dice = qc.loc[cases, dice_columns].to_numpy(dtype=float)
    if not np.isfinite(dice).all():
        raise ValueError(f"{paths['qc']}: predicted Dice is NaN or not finite")
    frame["QC"] = -dice.min(axis=1)
    for i, region in enumerate(regions):
        frame[f"predicted_dice_{region}"] = dice[:, i]

    for column in ("usable_dice", "usable_volume"):
        frame[column.replace("usable", "unusable")] = _unusable(volumes[column], paths["volumes"])
    return frame


def rank_signals(
    frames: Mapping[str, pd.DataFrame], cfg: DictConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AUROC of each signal per cell, and BW against ENT and QC under one Holm correction.

    A cell that is not estimable keeps its AUROC as a description, but its comparisons get
    NaN statistics and leave the family. Returns `(auroc_table, family)`.
    """
    cells, rows = [], []
    for cohort, frame in frames.items():
        for target, column in _TARGETS.items():
            bad = frame[column].to_numpy(dtype=bool)
            ok = estimable(bad, min_each=int(cfg.min_each))
            key = {"cohort": cohort, "target": target}
            size = {"n": int(bad.size), "n_unusable": int(bad.sum()), "estimable": ok}
            values = {}
            for signal in _SIGNALS:
                score = frame[signal].to_numpy(dtype=float)
                values[signal] = auroc(score, bad)
                n_inf = int(np.isinf(score).sum())
                cells.append(
                    {**key, "signal": signal, **size, "auroc": values[signal], "n_infinite": n_inf}
                )
            for against in ("ENT", "QC"):
                row = {**key, "signal": "BW", "against": against, **size}
                row.update(auroc_bw=values["BW"], auroc_against=values[against])
                row.update(delta=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n_boot_valid=0)
                if ok:
                    result = paired_delta_bootstrap(
                        frame["BW"], frame[against], bad, "auroc", int(cfg.n_boot), int(cfg.seed)
                    )
                    row.update({k: result[k] for k in ("delta", "lo", "hi", "p", "n_boot_valid")})
                rows.append(row)
    family = detection_family(pd.DataFrame(rows), alpha=float(cfg.alpha))
    return pd.DataFrame(cells), family


def apply_rules(frame: pd.DataFrame, cut: float, below: Mapping[str, float]) -> pd.DataFrame:
    """Adds `refused_band` (BW above the cut) and `refused_deployed` (any predicted Dice low).

    Both comparisons are strict, so a case exactly on a cut passes.
    """
    low = [frame[f"predicted_dice_{r}"] < bar for r, bar in below.items()]
    return frame.assign(refused_band=frame["BW"] > cut, refused_deployed=np.logical_or.reduce(low))


def _share(k: int, n: int, name: str) -> dict[str, float]:
    """A share with its Clopper-Pearson 95% interval; all NaN when there is nothing to share."""
    if n == 0:
        return {name: np.nan, f"{name}_lo": np.nan, f"{name}_hi": np.nan}
    lo, hi = clopper_pearson(k, n)
    return {name: k / n, f"{name}_lo": lo, f"{name}_hi": hi}


def gate_counts(refused: np.ndarray, unusable: np.ndarray) -> dict[str, float]:
    """What one refusal rule does to one group of cases: who it refuses and who slips through."""
    refused, unusable = np.asarray(refused, dtype=bool), np.asarray(unusable, dtype=bool)
    n, n_refused, n_unusable = int(refused.size), int(refused.sum()), int(unusable.sum())
    caught = int((refused & unusable).sum())
    false_alarms = n_refused - caught
    return {
        "n": n,
        "n_refused": n_refused,
        "share_refused": n_refused / n if n else np.nan,
        "n_unusable": n_unusable,
        "n_unusable_refused": caught,
        **_share(caught, n_unusable, "share_unusable_refused"),
        "n_usable": n - n_unusable,
        "n_usable_refused": false_alarms,
        **_share(false_alarms, n - n_unusable, "share_usable_refused"),
        "n_unusable_passed": n_unusable - caught,
    }


def gate_table(cases: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Band, deployed and "either" rules per cohort and pooled: one row per cohort, rule, target."""
    groups = [
        (name, "calibration" if name == cfg.calibration_cohort else "evaluation", [name])
        for name in cfg.cohorts
    ]
    groups.append((str(cfg.adoption.pooled_name), "pooled", list(cfg.adoption.cohorts)))
    rows = []
    for name, role, members in groups:
        group = cases[cases["cohort"].isin(members)]
        rules = {
            "band": group["refused_band"],
            "deployed": group["refused_deployed"],
            "either": group["refused_band"] | group["refused_deployed"],
        }
        for rule, refused in rules.items():
            for target, column in _TARGETS.items():
                key = {"cohort": name, "role": role, "rule": rule, "target": target}
                rows.append({**key, **gate_counts(refused, group[column])})
    return pd.DataFrame(rows)


def entropy_gate_rows(cases: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """POST HOC (added 2026-12-31 after the first run had been read; not in the protocol's tables).

    The entropy cut-off that note 72 certified on BraTS validation, beside the deployed rule, per
    adult cohort from outside BraTS and pooled. It refuses above the cut, like the band rule.
    """
    spec = cfg.posthoc_entropy
    fits = pd.read_csv(_resolve(spec.fits))
    hit = fits[(fits["pipeline"] == spec.pipeline) & np.isclose(fits["beta"], float(spec.beta))]
    if len(hit) != 1:
        raise ValueError(f"{spec.fits}: expected one row for {spec.pipeline} at {spec.beta}")
    cut = float(hit["lam"].iloc[0])
    rows = []
    pooled = [str(cfg.adoption.pooled_name), list(cfg.adoption.cohorts)]
    for name, members in [*((c, [c]) for c in cfg.adoption.cohorts), pooled]:
        group = cases[cases["cohort"].isin(members)]
        for rule, refused in (
            ("entropy", group["ENT"] > cut),
            ("deployed", group["refused_deployed"]),
        ):
            key = {"cohort": name, "rule": rule, "target": "T-Dice"}
            rows.append({**key, **gate_counts(refused, group["unusable_dice"])})
    return pd.DataFrame(rows).assign(entropy_cut=cut)


def adoption_rule(
    either_caught: float,
    deployed_caught: float,
    either_usable_refused: float,
    min_gain: float,
    max_usable_refused: float,
) -> dict[str, Any]:
    """Adopt BW only if it catches enough more unusable masks at a small enough price.

    Both bounds are inclusive. A NaN share (nothing to count) never adopts.
    """
    gain = either_caught - deployed_caught
    adopt = gain >= min_gain - _TOL and either_usable_refused <= max_usable_refused + _TOL
    return {
        "gain": gain,
        "min_gain": min_gain,
        "usable_refused": either_usable_refused,
        "max_usable_refused": max_usable_refused,
        "adopt": bool(adopt),
    }


def check_expectations(
    auroc_table: pd.DataFrame, family: pd.DataFrame, adopt: bool
) -> list[dict[str, Any]]:
    """States whether each written prediction held, with the numbers it was judged on."""
    vol = auroc_table[auroc_table["target"] == "T-Vol"]
    vol = vol.pivot(index="cohort", columns="signal", values="auroc").dropna(subset=["BW", "ENT"])
    higher = [str(c) for c in vol.index[vol["BW"] > vol["ENT"]]]
    ped = family[
        (family["cohort"] == "ped") & (family["target"] == "T-Dice") & (family["against"] == "QC")
    ]
    verdict = str(ped["verdict"].iloc[0]) if len(ped) else None
    return [
        {
            "statement": "T-Vol: AUROC(BW) > AUROC(ENT) in at least 3 of the 5 cohorts",
            "values": {
                "cohorts_compared": [str(c) for c in vol.index],
                "cohorts_bw_higher": higher,
                "auroc": vol[["BW", "ENT"]].to_dict("index"),
            },
            "holds": len(higher) >= 3,
        },
        {
            "statement": "PED, T-Dice: BW is not better than QC",
            "values": {"verdict": verdict},
            "holds": None if verdict is None else verdict != "better",
        },
        {
            "statement": "the adoption rule is not met",
            "values": {"adopt": adopt},
            "holds": not adopt,
        },
    ]


def _json_safe(value: Any) -> Any:
    """Plain Python types for JSON; NaN and infinity (not valid JSON) become null."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def run(cfg: DictConfig) -> dict[str, Any]:
    """Writes the five result files into `cfg.out_dir` and returns the content of summary.json."""
    out = _resolve(cfg.out_dir)
    if out.exists() and any(out.iterdir()) and not cfg.overwrite:
        raise FileExistsError(f"{out} is not empty; set overwrite=true to replace it")

    frames = {name: load_cohort(name, cfg) for name in cfg.cohorts}
    calibration = str(cfg.calibration_cohort)
    cut = float(np.quantile(frames[calibration]["BW"], 1.0 - float(cfg.refuse_quantile)))
    deployed = read_json(_resolve(cfg.gate_thresholds))["predicted_dice"]
    below = {r: float(deployed[r][0]) for r in cfg.regions}  # [0] = refuse, [1] = caution
    cases = apply_rules(pd.concat(frames.values(), ignore_index=True), cut, below)

    scored = {name: f for name, f in frames.items() if name != calibration}
    auroc_table, family = rank_signals(scored, cfg)
    gate = gate_table(cases, cfg)

    rule = cfg.adoption
    pooled = gate[(gate["cohort"] == rule.pooled_name) & (gate["target"] == rule.target)]
    pooled = pooled.set_index("rule")
    adoption = {
        "cohorts": list(rule.cohorts),
        "target": str(rule.target),
        **adoption_rule(
            float(pooled.loc["either", "share_unusable_refused"]),
            float(pooled.loc["deployed", "share_unusable_refused"]),
            float(pooled.loc["either", "share_usable_refused"]),
            float(rule.min_gain),
            float(rule.max_usable_refused),
        ),
    }
    counts = {
        name: {
            "n": len(f),
            "n_unusable_dice": int(f["unusable_dice"].sum()),
            "n_unusable_volume": int(f["unusable_volume"].sum()),
            "n_ent_infinite": int(np.isinf(f["ENT"]).sum()),
        }
        for name, f in frames.items()
    }
    summary = _json_safe(
        {
            "seed": int(cfg.seed),
            "n_boot": int(cfg.n_boot),
            "cut": cut,
            "deployed_refuse_below": below,
            "counts": counts,
            "adoption": adoption,
            "expectations": check_expectations(auroc_table, family, adoption["adopt"]),
        }
    )

    ensure_dir(out)
    columns = ["cohort", "case_id", *(f"BW_{r}" for r in cfg.regions), "BW", "ENT", "QC"]
    columns += [f"predicted_dice_{r}" for r in cfg.regions]
    columns += ["unusable_dice", "unusable_volume", "refused_band", "refused_deployed"]
    cases[columns].to_csv(out / "per_case.csv", index=False)
    auroc_table.to_csv(out / "auroc.csv", index=False)
    family.to_csv(out / "family.csv", index=False)
    gate.to_csv(out / "gate.csv", index=False)
    entropy_gate_rows(cases, cfg).to_csv(out / "posthoc_entropy_gate.csv", index=False)
    write_json(summary, out / "summary.json")

    shown = ["cohort", "target", "against", "auroc_bw", "auroc_against", "p_holm", "verdict"]
    logger.info("BW against the others:\n%s", family[shown].to_string(index=False))
    shown = ["cohort", "rule", "target", "share_refused"]
    shown += ["share_unusable_refused", "share_usable_refused"]
    logger.info("gate (cut %.4f):\n%s", cut, gate[shown].to_string(index=False))
    logger.info("adoption: %s", summary["adoption"])
    for item in summary["expectations"]:
        logger.info("expected %s -> holds: %s", item["statement"], item["holds"])
    logger.info("wrote %s", out)
    return summary


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/band_width_gate")
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/band_width_gate.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
