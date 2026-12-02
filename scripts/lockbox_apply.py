"""Hydra entry point: apply FROZEN conformal thresholds and gate cut-points to a lockbox cohort.

MasterPlan W3.1. A lockbox cohort is evaluated exactly ONCE, with every threshold and cut-point
fixed by earlier analyses. So this script only READS the frozen fits (tracked CSVs) and applies
them to the new cohort's saved logits. It never calls a fitting function: there is no
`fit_threshold_*`, no `fit_ltt`, no re-estimation of anything on the lockbox. If a frozen fit is
infeasible it is reported as infeasible; it is never repaired.

Guard rails (each one is a test):
  * `registration_id` must be set, otherwise the script refuses (MasterPlan section B3 rule 3:
    nothing runs on a lockbox before its protocol is registered externally);
  * `out_dir` must be absent or empty, otherwise the script refuses (one pass, no overwrite flag;
    the only sanctioned rerun is after a documented crash, when the operator deletes the dir by
    hand);
  * every model must have logits for the same cases, and every case must have a label.

Outputs (all in `out_dir`; column names mirror the existing W2.1 / W2.3 / W2.4 tables):
  realised.csv            conformal miss rate at the frozen threshold, per model x region x alpha
                          x guarantee (as results/conformal_v2/realised.csv);
  gate_cells.csv          the frozen risk gate, per pipeline x beta (as risk_gate/cells.csv);
  signals.csv             stage-1 signals from the three neurovision members (W2.3 code);
  signals_<model>.csv     entropy of a non-neurovision model, when a pipeline needs it;
  detection.csv           AUROC / AURC per signal against the T-Dice target (as W2.3 metrics.csv);
  detection_family.csv    paired-bootstrap Holm family on this single cohort (see caveat below);
  run_meta.json           config, registration id, git SHA, UTC times, SHA-256 of every file read,
                          case counts.

Caveat on detection_family.csv: the registered W2.3 family pools 3 cohorts x 2 targets, so Holm
here runs over a SMALLER family (one cohort, T-Dice only). It is the same function, called
unchanged, but its p_holm values are not comparable with results/failure_detection/family.csv.

Run:  python scripts/lockbox_apply.py registration_id=<id> cohort=<name> ...
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.analysis import detection, failure_detection
from neurovision.analysis import risk_gate as risk_gate_lib
from neurovision.analysis.replay import _resolve_postprocess_cfg, available_logit_cases
from neurovision.analysis.statistics import load_per_case
from neurovision.uncertainty.conformal import EXTENDED_THRESHOLDS, CaseLossCurve
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_SCRIPTS_DIR = Path(__file__).resolve().parent
_GUARANTEES = ("crc", "rcps")
# The lockbox is an EXTERNAL cohort, so it gets the shifted-cohort verdict rule of conformal v2
# (VIOLATED / holds / inconclusive from the bootstrap CI). conformal_v2.cell_verdict switches on
# the cohort name and uses the in-distribution rule only for the literal "test".
_VERDICT_COHORT = "external"
_TARGET = "T-Dice"
_REALISED_COLUMNS = [  # identical to results/conformal_v2/realised.csv
    "model",
    "cohort",
    "region",
    "alpha",
    "guarantee",
    "empty",
    "grid",
    "threshold",
    "verdict",
    "mean_miss_rate",
    "n",
    "n_excluded_empty",
    "ci_lo",
    "ci_hi",
    "precision_mean",
    "precision_median",
    "precision_n_nan",
    "dice_mean",
    "dice_median",
    "dice_n_nan",
    "volume_ratio_mean",
    "volume_ratio_median",
    "volume_ratio_n_nan",
]
_DETECTION_COLUMNS = [
    "cohort",
    "target",
    "signal",
    "status",
    "reason",
    "estimable",
    "n",
    "n_unusable",
    "auroc",
    "aurc",
    "oracle_aurc",
    "random_aurc",
]
_NOT_MEASURED_REASON = {
    "QC": "qc_csv not configured: no per-case QC-model prediction for this cohort",
    "OOD": "ood_csv not configured: no per-case OOD score for this cohort",
}


# ---------------------------------------------------------------------------
# Reusing the other scripts (scripts/ is not a package)
# ---------------------------------------------------------------------------


def _load_script(name: str) -> Any:
    """Loads `scripts/<name>.py` as module `<name>_script`, reusing an already-loaded copy.

    The module is registered in `sys.modules` BEFORE it runs (dataclasses and Hydra look their
    module up by name while the file is still executing). The `<name>_script` naming matches
    the other scripts and `tests/script_loader.py`, so each script is executed only once.
    """
    module_name = f"{name}_script"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS_DIR / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError(f"lockbox_apply: cannot import scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_V2 = _load_script("conformal_v2")  # threshold_lookup, evaluate_cell, cell_verdict, extract_curves
_RG = _load_script("risk_gate")  # label / join / NaN->inf helpers and the gate row formatting
_FD = _load_script("failure_detection")  # stage-1 signals and the bootstrap family rows


# ---------------------------------------------------------------------------
# Guard rails and small helpers
# ---------------------------------------------------------------------------


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(str(path))
    return p if p.is_absolute() else _REPO_ROOT / p


def require_registration(registration_id: str | None) -> str:
    """Refuses to run unless the lockbox protocol has an external registration id.

    Args:
        registration_id: The id (DOI, OSF handle, ...) of the registered protocol.

    Returns:
        The stripped id.

    Raises:
        ValueError: The id is missing or blank.
    """
    if registration_id is None or not str(registration_id).strip():
        raise ValueError(
            "lockbox_apply refuses to run: registration_id is empty. MasterPlan section B3 "
            "rule 3: nothing runs on a lockbox before its protocol is registered externally."
        )
    return str(registration_id).strip()


def require_unused_out_dir(out_dir: Path) -> None:
    """Enforces the one-pass rule: `out_dir` must not exist, or must be an empty directory.

    There is deliberately no overwrite flag. After a documented crash the operator deletes the
    directory by hand; this function then finds none and logs that.

    Raises:
        FileExistsError: `out_dir` exists and holds anything (or is not a directory).
    """
    if out_dir.exists():
        if not out_dir.is_dir() or any(out_dir.iterdir()):
            raise FileExistsError(
                f"lockbox_apply refuses to run: {out_dir} already exists and is not empty. A "
                "lockbox is evaluated ONCE. If a documented crash is the reason for a rerun, "
                "delete the directory by hand and record the crash."
            )
    logger.info("out_dir %s holds no earlier run: this is the one pass.", out_dir)


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_case_sets(case_sets: dict[str, list[str]]) -> list[str]:
    """Requires every model to have logits for exactly the same cases.

    Args:
        case_sets: model name -> case ids that have saved logits.

    Returns:
        The shared, sorted case ids.

    Raises:
        ValueError: A model has no logits, or two models disagree on the case set. A silently
            dropped case would bias every table below, so a mismatch is an error.
    """
    reference_model = next(iter(case_sets))
    reference = sorted(case_sets[reference_model])
    if not reference:
        raise ValueError(
            f"{reference_model}: no logits found; nothing to apply the frozen fits to."
        )
    for model, ids in case_sets.items():
        if sorted(ids) != reference:
            only_here = sorted(set(ids) - set(reference))
            only_ref = sorted(set(reference) - set(ids))
            raise ValueError(
                f"case-set mismatch between {reference_model} ({len(reference)} cases) and "
                f"{model} ({len(ids)} cases): {len(only_here)} only in {model}, e.g. "
                f"{only_here[:3]}; {len(only_ref)} only in {reference_model}, e.g. {only_ref[:3]}."
            )
    return reference


# ---------------------------------------------------------------------------
# Conformal: frozen thresholds applied to the lockbox curves
# ---------------------------------------------------------------------------


def build_realised(
    cohort: str,
    model_curves: dict[str, dict[str, list[CaseLossCurve]]],
    frozen_fits: dict[str, pd.DataFrame],
    *,
    alphas: list[float],
    regions: list[str],
    n_boot: int,
    boot_seed: int,
) -> pd.DataFrame:
    """Applies each FROZEN threshold to the lockbox curves; nothing is fitted.

    Args:
        cohort: Cohort name written into the `cohort` column.
        model_curves: model -> region -> per-case loss curves (extended grid).
        frozen_fits: model -> that model's `fits.csv` (W2.1 / W2.6 output).
        alphas: Alpha levels to report (must exist in the frozen fits).
        regions: Regions to report.
        n_boot: Bootstrap resamples for the miss-rate CI (as conformal v2).
        boot_seed: Seed of the one bootstrap generator, advanced across rows in table order.

    Returns:
        One row per model x region x alpha x guarantee with `_REALISED_COLUMNS`.

    Raises:
        ValueError: A requested cell has no row in the frozen fits (never silently dropped), or
            a frozen threshold is not on the curves' grid.
    """
    generator = np.random.default_rng(boot_seed)
    rows: list[dict[str, Any]] = []
    for model, by_region in model_curves.items():
        fits = frozen_fits[model]
        lookup = _V2.threshold_lookup(fits)
        meta = {
            (r.model, r.region, float(r.alpha), r.guarantee): (str(r.empty), str(r.grid))
            for r in fits.itertuples(index=False)
        }
        for region in regions:
            for alpha in alphas:
                for guarantee in _GUARANTEES:
                    key = (model, region, float(alpha), guarantee)
                    if key not in lookup:
                        raise ValueError(f"frozen fits for {model} have no row for {key[1:]}.")
                    empty, grid = meta[key]  # the frozen empty-reference convention, verbatim
                    tau = lookup[key]
                    base = {
                        "model": model,
                        "cohort": cohort,
                        "region": region,
                        "alpha": float(alpha),
                        "guarantee": guarantee,
                        "empty": empty,
                        "grid": grid,
                    }
                    if tau is None:
                        # Infeasible at calibration: there is no threshold to apply.
                        rows.append({**base, "threshold": float("nan"), "verdict": "infeasible"})
                        continue
                    res = _V2.evaluate_cell(
                        by_region[region], tau, empty=empty, n_boot=n_boot, generator=generator
                    )
                    verdict = _V2.cell_verdict(
                        _VERDICT_COHORT,
                        res["mean_miss_rate"],
                        res["ci_lo"],
                        res["ci_hi"],
                        float(alpha),
                    )
                    rows.append({**base, "threshold": tau, **res, "verdict": verdict})
    return pd.DataFrame(rows, columns=_REALISED_COLUMNS)


# ---------------------------------------------------------------------------
# Risk gate: frozen lambda applied to the lockbox scores
# ---------------------------------------------------------------------------


def build_gate_cells(
    cohort: str,
    tables: dict[str, pd.DataFrame],
    pipelines: dict[str, dict[str, str]],
    frozen_fits: pd.DataFrame,
    *,
    betas: list[float],
    conf: float,
) -> pd.DataFrame:
    """Applies each FROZEN gate cut-point `lam` (accept iff score <= lam) to the lockbox.

    Args:
        cohort: Cohort name written into the `cohort` column.
        tables: model -> table indexed by `case_id` with the signal columns (NaN already
            replaced by +inf) and a bool `unusable` column.
        pipelines: id -> {model, signal}, as in the risk-gate config.
        frozen_fits: `results/risk_gate/fits.csv`.
        betas: Selective-risk targets to report.
        conf: Clopper-Pearson level.

    Returns:
        One row per pipeline x beta with the same columns as `results/risk_gate/cells.csv`.

    Raises:
        ValueError: A pipeline x beta has no (or an inconsistent) row in the frozen fits.
    """
    rows: list[dict[str, Any]] = []
    for pid, spec in pipelines.items():
        table = tables[spec["model"]]
        for beta in betas:
            match = frozen_fits[
                (frozen_fits["pipeline"] == pid) & np.isclose(frozen_fits["beta"], beta)
            ]
            if len(match) != 1:
                raise ValueError(f"frozen risk-gate fits have {len(match)} rows for {pid}/{beta}.")
            fit = match.iloc[0]
            if fit["model"] != spec["model"] or fit["signal"] != spec["signal"]:
                raise ValueError(
                    f"{pid}: config says {spec} but the frozen fit is for "
                    f"{fit['model']}/{fit['signal']}."
                )
            lam = float(fit["lam"])
            base = {
                "pipeline": pid,
                "model": spec["model"],
                "signal": spec["signal"],
                "beta": float(beta),
                "cohort": cohort,
                "lam": lam,
            }
            if bool(fit["feasible"]) and not np.isnan(lam):
                app = risk_gate_lib.apply_gate(
                    table[spec["signal"]].to_numpy(dtype=float),
                    table["unusable"].to_numpy(dtype=bool),
                    lam,
                    float(beta),
                    conf,
                )
                rows.append({**base, **_RG._metric_row(app)})
            else:
                # An infeasible gate is never applied (and never re-fitted).
                rows.append({**base, **_RG._infeasible_metrics(len(table))})
    return pd.DataFrame(rows, columns=_RG._CELL_COLUMNS)


# ---------------------------------------------------------------------------
# Failure detection: AUROC / AURC per available signal
# ---------------------------------------------------------------------------


def build_detection(
    cohort: str,
    table: pd.DataFrame,
    *,
    signals: list[str],
    baseline_signal: str,
    min_each: int,
    n_boot: int,
    boot_seed: int,
    ci: float,
    family_alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AUROC / AURC per signal against the T-Dice target, plus the Holm family on one cohort.

    A signal whose column is absent from `table` gets a "not_measured" row with the reason;
    it is never silently dropped, and never enters the family.

    Args:
        cohort: Cohort name.
        table: Indexed by `case_id`; signal columns (`ENT`, `ENS_ENT`, `ENS_PD`, and `QC` /
            `OOD` if measured) with NaN entropy already replaced by +inf, and bool
            `unusable_T-Dice`.
        signals: Signals compared against the baseline (config ids, e.g. "ENS-PD").
        baseline_signal: The baseline (ENT).
        min_each: A cell with fewer unusable or usable cases is "not estimable".
        n_boot: Bootstrap resamples for the paired family.
        boot_seed: Bootstrap seed.
        ci: Bootstrap CI level.
        family_alpha: Family-wise level of the Holm correction.

    Returns:
        `(detection, family)`; `family` is empty if no comparison signal was measured.
    """
    unusable = table[f"unusable_{_TARGET}"].to_numpy(dtype=bool)
    is_estimable = failure_detection.estimable(unusable, min_each)
    rows: list[dict[str, Any]] = []
    measured: list[str] = []
    for sig in [baseline_signal, *signals]:
        column = _FD._SIGNAL_COLUMN[sig]
        base = {"cohort": cohort, "target": _TARGET, "signal": sig}
        if column not in table.columns:
            rows.append(
                {
                    **base,
                    "status": "not_measured",
                    "reason": _NOT_MEASURED_REASON.get(sig, "input absent"),
                }
            )
            continue
        if sig != baseline_signal:
            measured.append(sig)
        score = table[column].to_numpy(dtype=float)
        rows.append(
            {
                **base,
                "status": "measured",
                "reason": "",
                "estimable": is_estimable,
                "n": len(unusable),
                "n_unusable": int(unusable.sum()),
                "auroc": detection.auroc(score, unusable),
                "aurc": failure_detection.aurc(score, unusable),
                "oracle_aurc": failure_detection.oracle_aurc(unusable),
                "random_aurc": failure_detection.random_aurc(unusable),
            }
        )
    detection_df = pd.DataFrame(rows, columns=_DETECTION_COLUMNS)

    family = pd.DataFrame()
    if measured:
        block = {
            "signals": measured,
            "baseline_signal": baseline_signal,
            "min_each": min_each,
            "n_boot": n_boot,
            "boot_seed": boot_seed,
            "ci": ci,
        }
        family_rows, _ = _FD._cell_rows(table, cohort, _TARGET, block, "auroc")
        family = failure_detection.detection_family(
            pd.DataFrame(family_rows), alpha=family_alpha, higher_is_better=True
        )
    return detection_df, family


def _join_optional_signals(
    table: pd.DataFrame, qc_path: Path | None, ood_path: Path | None
) -> pd.DataFrame:
    """Adds the `QC` / `OOD` columns when their CSVs are configured (same formulas as W2.3).

    QC is `-min(qc_pred_WT, qc_pred_TC)`: higher = predicted worse, so the predicted Dice enters
    with a minus sign (mirrors `build_cohort_table`). A configured table that lacks a case or
    holds a missing value is an error, never a silent drop.
    """
    ids = table.index
    if qc_path is not None:
        qc = load_per_case(qc_path)
        pred = pd.concat(
            [
                _FD._lookup(qc, "qc_pred_WT", ids, "qc table"),
                _FD._lookup(qc, "qc_pred_TC", ids, "qc table"),
            ],
            axis=1,
        )
        table["QC"] = -pred.min(axis=1)
    if ood_path is not None:
        table["OOD"] = _FD._lookup(load_per_case(ood_path), "ood_score", ids, "ood table")
    return table


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _optional_path(value: str | None) -> Path | None:
    """Resolves a nullable config path."""
    return None if value is None or not str(value).strip() else _resolve(value)


def run(cfg: DictConfig) -> dict[str, Path]:
    """Applies every frozen artifact to the lockbox cohort and writes the tables (one pass).

    Args:
        cfg: The `lockbox_apply` config (see `configs/analysis/lockbox_apply.yaml`).

    Returns:
        Output name -> path.

    Raises:
        ValueError: No registration id, a case-set mismatch, or a frozen-fit inconsistency.
        FileExistsError: `out_dir` already holds files.
    """
    registration_id = require_registration(cfg.get("registration_id"))
    out_dir = _resolve(cfg.out_dir)
    require_unused_out_dir(out_dir)
    t_start = dt.datetime.now(dt.UTC)

    cohort = str(cfg.cohort)
    prep_dir = _resolve(cfg.prep_dir)
    models = {str(m): _resolve(p) for m, p in cfg.models.items()}
    members = [_resolve(p) for p in cfg.ensemble_members]
    if "neurovision" not in models or members[0].resolve() != models["neurovision"].resolve():
        raise ValueError("ensemble_members[0] must be the deployed neurovision eval dir.")
    alphas = [float(a) for a in cfg.alphas]
    regions = [str(r) for r in cfg.regions]
    betas = [float(b) for b in cfg.betas]
    pipelines = {
        str(k): {"model": str(v.model), "signal": str(v.signal)} for k, v in cfg.pipelines.items()
    }
    unknown = sorted({p["model"] for p in pipelines.values()} - set(models))
    if unknown:
        raise ValueError(f"pipelines use models without an eval dir in `models`: {unknown}")

    # --- Frozen artifacts: read-only, hashed ------------------------------
    conformal_paths = {m: _resolve(cfg.frozen.conformal_fits[m]) for m in models}
    gate_path = _resolve(cfg.frozen.risk_gate_fits)
    qc_path, ood_path = _optional_path(cfg.get("qc_csv")), _optional_path(cfg.get("ood_csv"))
    frozen_files = {*conformal_paths.values(), gate_path}
    input_files = {p for p in (qc_path, ood_path) if p is not None}
    hashes = {str(p): sha256_file(p) for p in sorted(frozen_files | input_files)}
    conformal_fits = {m: pd.read_csv(p) for m, p in conformal_paths.items()}
    gate_fits = pd.read_csv(gate_path)

    # --- Case sets: every model must cover exactly the same cases ---------
    case_sets = {m: available_logit_cases(p) for m, p in models.items()}
    case_ids = check_case_sets(case_sets)
    _RG.check_member_logits(members)  # every member must cover every deployed case
    logger.info("%d cases per model, identical across %s", len(case_ids), sorted(models))

    ensure_dir(out_dir)
    pp_full = OmegaConf.to_container(cfg.inference.postprocess, resolve=True)
    threshold = float(pp_full.pop("threshold"))  # type: ignore[union-attr]
    pp_cfg = _resolve_postprocess_cfg(pp_full)  # type: ignore[arg-type]

    # --- Conformal: curves (cache inside out_dir) -> frozen thresholds -----
    model_curves: dict[str, dict[str, list[CaseLossCurve]]] = {}
    for model, eval_dir in models.items():
        curves = _V2.extract_curves(
            eval_dir,
            prep_dir,
            out_dir / "curves" / model,
            regions=regions,
            thresholds=EXTENDED_THRESHOLDS,
        )
        for region in regions:
            have = sorted(c.case_id for c in curves[region])
            if have != case_ids:
                missing = sorted(set(case_ids) - set(have))
                raise ValueError(
                    f"{model}/{region}: {len(missing)} cases with logits have no label under "
                    f"{prep_dir}, e.g. {missing[:3]}."
                )
        model_curves[model] = curves
    realised = build_realised(
        cohort,
        model_curves,
        conformal_fits,
        alphas=alphas,
        regions=regions,
        n_boot=int(cfg.n_boot),
        boot_seed=int(cfg.boot_seed),
    )

    # --- Signals (stage 1) and labels -------------------------------------
    bar = float(cfg.dice_bar)
    signals_path = _FD.run_stage1(cohort, members, out_dir / "signals.csv", threshold, pp_cfg)
    signal_tables: dict[str, pd.DataFrame] = {
        "neurovision": pd.read_csv(signals_path).set_index("case_id")
    }
    for model in sorted({p["model"] for p in pipelines.values()} - {"neurovision"}):
        if any(p["signal"] != "ENT" for p in pipelines.values() if p["model"] == model):
            raise ValueError(f"{model}: only the ENT signal exists for a non-neurovision model.")
        ent_path = _RG.nnunet_ent_table(
            models[model], out_dir / f"signals_{model}.csv", None, False
        )
        signal_tables[model] = pd.read_csv(ent_path).set_index("case_id")

    gate_tables: dict[str, pd.DataFrame] = {}
    inf_counts: dict[str, dict[str, int]] = {}
    for model, sig in signal_tables.items():
        used = sorted({p["signal"] for p in pipelines.values() if p["model"] == model})
        # A case with no predicted foreground has an undefined entropy: NaN -> +inf, so it is
        # above every cut-point and ALWAYS refused (same rule as the frozen gate).
        inf_counts[model] = _RG.nan_to_inf(sig, used)
        unusable = _RG.unusable_labels(load_per_case(models[model] / "per_case_metrics.csv"), bar)
        gate_tables[model] = _RG.join_labels(
            sig, unusable, f"{model}/{cohort}", allow_partial=False
        )
    gate_cells = build_gate_cells(
        cohort,
        gate_tables,
        pipelines,
        gate_fits,
        betas=betas,
        conf=float(cfg.conf),
    )

    # --- Detection (deployed neurovision members' signals) ----------------
    det_table = gate_tables["neurovision"].copy()
    det_table = det_table.rename(columns={"unusable": f"unusable_{_TARGET}"})
    for col in ("ENT", "ENS_ENT"):
        det_table[col] = det_table[col].fillna(np.inf)  # empty foreground -> +inf (as W2.3)
    if det_table["ENS_PD"].isna().any():
        raise ValueError("ENS_PD has missing values; it is defined for every case.")
    det_table = _join_optional_signals(det_table, qc_path, ood_path)
    detection_df, family = build_detection(
        cohort,
        det_table,
        signals=[str(s) for s in cfg.detection_signals],
        baseline_signal=str(cfg.baseline_signal),
        min_each=int(cfg.min_each),
        n_boot=int(cfg.n_boot),
        boot_seed=int(cfg.boot_seed),
        ci=float(cfg.ci),
        family_alpha=float(cfg.family_alpha),
    )

    # --- Write -------------------------------------------------------------
    paths = {
        "realised": out_dir / "realised.csv",
        "gate_cells": out_dir / "gate_cells.csv",
        "detection": out_dir / "detection.csv",
        "detection_family": out_dir / "detection_family.csv",
        "signals": signals_path,
        "run_meta": out_dir / "run_meta.json",
    }
    realised.to_csv(paths["realised"], index=False)
    gate_cells.to_csv(paths["gate_cells"], index=False)
    detection_df.to_csv(paths["detection"], index=False)
    family.to_csv(paths["detection_family"], index=False)
    # The full inference block has interpolations that need Hydra's root config, so leave it out
    # (its postprocess part is recorded separately below).
    own_keys = [k for k in cfg if k != "inference"]
    config_dump = OmegaConf.to_container(OmegaConf.masked_copy(cfg, own_keys), resolve=True)
    meta = {
        "config": config_dump,
        "postprocess": {"threshold": threshold, **pp_cfg},
        "registration_id": registration_id,
        "git_sha": _RG._git_head(_REPO_ROOT),
        "utc_start": t_start.isoformat(),
        "utc_end": dt.datetime.now(dt.UTC).isoformat(),
        "sha256_frozen_files": {k: v for k, v in hashes.items() if Path(k) in frozen_files},
        "sha256_cohort_inputs": {k: v for k, v in hashes.items() if Path(k) in input_files},
        "n_cases": {m: len(ids) for m, ids in case_sets.items()},
        "case_sets_identical": True,  # a mismatch raises before anything is written
        "nan_entropy_replaced_by_inf": inf_counts,
        "targets_computed": [_TARGET],
        "not_measured": detection_df.loc[
            detection_df["status"] == "not_measured", ["signal", "reason"]
        ].to_dict("records"),
    }
    write_json(_RG._jsonable(meta), paths["run_meta"])
    return paths


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/lockbox_apply")
def main(cfg: DictConfig) -> None:
    """Applies the frozen artifacts per `configs/analysis/lockbox_apply.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.boot_seed))
    for name, path in run(cfg).items():
        logger.info("wrote %s: %s", name, path)


if __name__ == "__main__":
    main()
