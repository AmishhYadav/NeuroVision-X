"""Hydra entry point: the one-command site onboarding kit (capstone spec M6).

Runs the onboarding library steps in order on one site's labelled cases and saved logits:
  M1 load_site_cohort     validate the cases and build the per-case loss curves;
  M2 ood_check +          does the site look like BraTS val, and does the frozen conformal bound
     frozen_bound_check   hold on it (nothing is fitted);
  M3 recalibrate_site     what threshold would the site's own cases give, and what would it cost;
  M4 site_gate            a refusal gate fitted on the site, against the shipped gate;
     volume_check         does the printed volume's range hold here, or a locally fitted one;
     label_check          can the cautious BraTS threshold be used without any local fit;
  M5 write_site_report    the one-page Markdown report, site_thresholds.json and the CSVs.

Inference is a separate earlier step (scripts/evaluate.py save_logits=true); this script only reads
the logits. It refuses a non-empty `out_dir` unless `overwrite=true`, and `dry_run=true` only logs
the plan.

Run:  python scripts/onboard_site.py site_name=X site_prep_dir=<prep dir> eval_dir=<eval dir>
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from neurovision.onboarding.label_check import label_check
from neurovision.onboarding.recalibrate import recalibrate_site
from neurovision.onboarding.shift_check import frozen_bound_check, ood_check
from neurovision.onboarding.site_cohort import load_site_cohort
from neurovision.onboarding.site_gate import site_gate
from neurovision.onboarding.site_report import write_site_report
from neurovision.onboarding.volume_check import volume_check
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(str(path))
    return p if p.is_absolute() else _REPO_ROOT / p


def _sha256(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str | None:
    """`git rev-parse HEAD` of the repo, or None (provenance is best effort)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - never a reason to fail the run
        return None


def _volume_fits(cfg: DictConfig) -> Path | None:
    """The volume-interval fits this run will use, or None (with the reason logged).

    A missing file is returned as is, so it fails the run like any other missing frozen file.
    """
    block = cfg.get("volume_check")
    if block is None or not block.enabled:
        logger.info("volume check skipped: volume_check is disabled")
        return None
    path = _resolve(block.fits)
    if not path.is_file():
        return path
    fitted_on = json.loads(path.read_text(encoding="utf-8")).get("model")
    if fitted_on != str(cfg.model_name):
        logger.info(
            "volume check skipped: the fits in %s are for model %r, not %r",
            path,
            fitted_on,
            str(cfg.model_name),
        )
        return None
    return path


def _voxel_volumes(prep: Path, case_ids: tuple[str, ...]) -> dict[str, float]:
    """case id -> volume of one voxel in mm3, from the `spacing` in its `meta.json`."""
    volumes = {}
    for case_id in case_ids:
        meta = json.loads((prep / case_id / "meta.json").read_text(encoding="utf-8"))
        spacing = meta.get("spacing")
        if spacing is None or len(spacing) != 3 or not all(float(s) > 0 for s in spacing):
            raise ValueError(f"{case_id}: meta.json needs 3 positive 'spacing' values in mm.")
        volumes[case_id] = math.prod(float(s) for s in spacing)
    return volumes


def _frozen_paths(cfg: DictConfig) -> dict[str, Path]:
    """Name -> path of every frozen file this run reads (after checking the model is known).

    Raises:
        ValueError: `cfg.model_name` is not in `frozen.conformal_fits` or `gate_pipeline`.
    """
    model = str(cfg.model_name)
    for table, name in ((cfg.frozen.conformal_fits, "frozen.conformal_fits"),
                        (cfg.gate_pipeline, "gate_pipeline")):  # fmt: skip
        if model not in table:
            raise ValueError(
                f"model {model!r} is not in {name} (known: {sorted(table)}); "
                "the kit has no frozen fit or gate pipeline for it."
            )
    paths = {
        f"conformal_fits[{model}]": _resolve(cfg.frozen.conformal_fits[model]),
        "risk_gate_fits": _resolve(cfg.frozen.risk_gate_fits),
        "ood_model": _resolve(cfg.frozen.ood_model),
        "ood_thresholds": _resolve(cfg.frozen.ood_thresholds),
    }
    if cfg.frozen.get("w35_table") is not None:
        paths["w35_table"] = _resolve(cfg.frozen.w35_table)
    volume_fits = _volume_fits(cfg)
    if volume_fits is not None:
        paths["volume_interval_fits"] = volume_fits
    block = cfg.get("label_check")
    if block is not None and block.enabled:
        paths["cautious_thresholds"] = _resolve(block.thresholds)
    return paths


def _log_plan(cfg: DictConfig, frozen: dict[str, Path]) -> None:
    """Logs what a real run would read; used by `dry_run`. Computes and writes nothing."""
    prep, ev = _resolve(cfg.site_prep_dir), _resolve(cfg.eval_dir)
    n_prep = sum(1 for p in prep.iterdir() if p.is_dir()) if prep.is_dir() else 0
    n_logits = len(list((ev / "logits").glob("*.npy"))) if (ev / "logits").is_dir() else 0
    logger.info("dry run: site %s, model %s", cfg.site_name, cfg.model_name)
    logger.info("  site_prep_dir %s: %d case directories", prep, n_prep)
    logger.info("  eval_dir %s: %d logit files", ev, n_logits)
    logger.info("  would write to %s", _resolve(cfg.out_dir))
    for name, path in frozen.items():
        digest = _sha256(path) if path.is_file() else "MISSING"
        logger.info("  frozen %s: %s sha256=%s", name, path, digest)


def _refuse_nonempty(out_dir: Path) -> None:
    """Raises if `out_dir` already holds anything."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"out_dir {out_dir} is not empty; pass overwrite=true to replace the report files."
        )


def run(cfg: DictConfig) -> dict[str, Path]:
    """Runs the onboarding kit and writes the report files.

    Args:
        cfg: Config composed from `configs/onboarding/default.yaml`.

    Returns:
        Output name -> path as returned by `write_site_report` (empty for a dry run).

    Raises:
        ValueError: Unknown model, or any validation error from the library steps.
        FileExistsError: `out_dir` is non-empty and `overwrite` is false.
    """
    frozen = _frozen_paths(cfg)
    if cfg.dry_run:
        _log_plan(cfg, frozen)
        return {}

    out_dir = _resolve(cfg.out_dir)
    if not cfg.overwrite:
        _refuse_nonempty(out_dir)  # before any computation
    missing = [f"{n}: {p}" for n, p in frozen.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"frozen file(s) not found: {missing}")

    model = str(cfg.model_name)
    prep, ev = _resolve(cfg.site_prep_dir), _resolve(cfg.eval_dir)
    empty = {str(k): str(v) for k, v in cfg.empty.items()}
    alphas = [float(a) for a in cfg.alphas]
    guarantees = [str(g) for g in cfg.guarantees]
    timings: dict[str, float] = {}

    def timed(stage: str, fn: Any) -> Any:
        """Calls `fn()`, logs and records how long the stage took."""
        start = time.perf_counter()
        result = fn()
        timings[stage] = round(time.perf_counter() - start, 3)
        logger.info("stage %s took %.1f s", stage, timings[stage])
        return result

    cohort = timed(
        "M1_site_cohort",
        lambda: load_site_cohort(
            prep,
            ev,
            model=model,
            regions=[str(r) for r in cfg.regions],
            empty=empty,
            min_k=int(cfg.min_k),
            curves_cache_dir=_resolve(cfg.curves_cache_dir),
        ),
    )
    ood = timed(
        "M2_ood_check",
        lambda: ood_check(
            prep,
            cohort.case_ids,
            frozen["ood_model"],
            frozen["ood_thresholds"],
        ),
    )
    frozen_table = timed(
        "M2_frozen_bound",
        lambda: frozen_bound_check(
            cohort,
            frozen[f"conformal_fits[{model}]"],
            alphas=alphas,
            guarantees=guarantees,
            n_boot=int(cfg.n_boot),
            seed=int(cfg.seed),
        ),
    )
    minutes = cfg.annotation_minutes_per_case
    recal = timed(
        "M3_recalibrate",
        lambda: recalibrate_site(
            cohort,
            alphas=alphas,
            guarantees=guarantees,
            delta=float(cfg.delta),
            delta_floor=float(cfg.delta_floor),
            empty=empty,
            n_splits=int(cfg.n_splits),
            calib_frac=float(cfg.calib_frac),
            seed=int(cfg.seed),
            w35_table=frozen.get("w35_table"),
            annotation_minutes_per_case=None if minutes is None else float(minutes),
        ),
    )
    gate = timed(
        "M4_site_gate",
        lambda: site_gate(
            cohort,
            betas=[float(b) for b in cfg.betas],
            delta=float(cfg.delta),
            dice_bar=float(cfg.dice_bar),
            n_splits=int(cfg.n_splits),
            calib_frac=float(cfg.calib_frac),
            seed=int(cfg.seed),
            shipped_fits_csv=frozen["risk_gate_fits"],
            pipeline=str(cfg.gate_pipeline[model]),
        ),
    )

    volume = None
    if "volume_interval_fits" in frozen:
        volume = timed(
            "volume_check",
            lambda: volume_check(
                cohort,
                _voxel_volumes(prep, cohort.case_ids),
                frozen["volume_interval_fits"],
                level=float(cfg.volume_check.level),
                fit_name=str(cfg.volume_check.fit),
                n_splits=int(cfg.n_splits),
                calib_frac=float(cfg.calib_frac),
                seed=int(cfg.seed),
                max_factor=float(cfg.volume_check.max_factor),
            ),
        )

    label = None
    if "cautious_thresholds" in frozen:
        label = timed(
            "label_check",
            lambda: label_check(
                cohort,
                frozen["cautious_thresholds"],
                alphas=alphas,
                empty=empty,
                alarm_at=float(cfg.label_check.alarm_at),
                n_bets=int(cfg.label_check.n_bets),
                min_mask_dice=float(cfg.min_mask_dice),
                volume_ratio_range=tuple(float(v) for v in cfg.volume_ratio_range),
            ),
        )

    provenance = {
        "git_sha": _git_head(),
        "utc_time": dt.datetime.now(dt.UTC).isoformat(),
        "frozen_files": {name: _sha256(p) for name, p in frozen.items()},
        "timings_s": timings,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    return timed(
        "M5_report",
        lambda: write_site_report(
            out_dir,
            site_name=str(cfg.site_name),
            cohort=cohort,
            ood=ood,
            frozen=frozen_table,
            recal=recal,
            gate=gate,
            provenance=provenance,
            overwrite=bool(cfg.overwrite),
            install_guarantee=str(cfg.install_guarantee),
            min_mask_dice=float(cfg.min_mask_dice),
            volume_ratio_range=tuple(float(v) for v in cfg.volume_ratio_range),
            volume=volume,
            label=label,
        ),
    )


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="onboarding/default")
def main(cfg: DictConfig) -> None:
    """Onboards one site per `configs/onboarding/default.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for name, path in run(cfg).items():
        logger.info("wrote %s: %s", name, path)


if __name__ == "__main__":
    main()
