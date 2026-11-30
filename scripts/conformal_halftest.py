"""Hydra entry point: half-test calibration check (exploratory; see the protocol).

Question: the conformal thresholds were fitted on the validation split, which the checkpoints were
also selected on. If we instead fit on half of the TEST cases (cases the checkpoint never saw
during selection) and measure risk on the other half, does the in-distribution result change?

No inference and no new maths: this reads the saved extended-grid test curves and reuses the
conformal v2 re-split code (`make_perms`, `resplit_cell`, `summarise_resplits`), applied to the
189 test cases only instead of the val+test pool.

Protocol: docs/research_docs/protocols/halftest_calibration_protocol.md

Run:  python scripts/conformal_halftest.py
Then: python scripts/sync_results.py   (mirrors outputs/conformal_halftest/ into results/)
"""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from neurovision.uncertainty.conformal import CaseLossCurve, load_curves_npz
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")
_EXTENDED_GRID_SIZE = 73  # the extended threshold grid; anything else means the wrong curves
_GUARANTEES = ("crc", "rcps")
# Protocol wording for the verdict; conformal v2 calls the same outcomes "holds" / "FAILS".
_VERDICT_WORDS = {"holds": "consistent", "FAILS": "differs", "infeasible": "infeasible"}


def _load_v2() -> Any:
    """Loads `scripts/conformal_v2.py` by path (scripts/ is not a package); reuses a loaded copy."""
    name = "conformal_v2_script"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "scripts" / "conformal_v2.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError("conformal_halftest: cannot import scripts/conformal_v2.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p


def _rel(path: Path) -> str:
    """Repo-relative POSIX path when possible, so output files do not embed a home directory."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def git_sha() -> str:
    """Returns `git rev-parse HEAD`, or "unknown" if git is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_test_curves(path: Path, regions: list[str]) -> dict[str, list[CaseLossCurve]]:
    """Reads one model's saved test curves, sorted by case id, and checks the grid size.

    Args:
        path: A `curves.npz` written by conformal v2 (extended grid).
        regions: Regions to read.

    Returns:
        `{region: [CaseLossCurve, ...]}` sorted by case id (the order `resplit_cell` expects).

    Raises:
        ValueError: The file is not on the 73-point extended grid.
    """
    curves = load_curves_npz(path, regions)
    out: dict[str, list[CaseLossCurve]] = {}
    for region, items in curves.items():
        if items and len(items[0].thresholds) != _EXTENDED_GRID_SIZE:
            raise ValueError(
                f"{path}: grid has {len(items[0].thresholds)} points, expected "
                f"{_EXTENDED_GRID_SIZE} (extended grid). Not recomputing from logits."
            )
        out[region] = sorted(items, key=lambda c: c.case_id)
    return out


def verdict_word(v2_verdict: str) -> str:
    """Maps conformal v2's verdict ("holds"/"FAILS") onto the protocol's wording."""
    return _VERDICT_WORDS[v2_verdict]


def halve_cell(
    curves: list[CaseLossCurve],
    perms: np.ndarray,
    *,
    alphas: list[float],
    delta: float,
    empty: str,
    order_seed: int,
) -> list[dict[str, Any]]:
    """Runs all halvings for one model x region and summarises each alpha x guarantee cell.

    Args:
        curves: Test curves sorted by case id, for one region.
        perms: Halvings, shape `(S, N)`: first `N // 2` of each row calibrate, the rest evaluate.
        alphas: Alpha levels.
        delta: RCPS confidence level.
        empty: `"zero"` or `"exclude"` (empty-reference convention).
        order_seed: RCPS case-order seed.

    Returns:
        One dict per (guarantee, alpha) with the v2 summary fields, `median_threshold` and
        `n_excluded_empty` (cases with an empty reference that the `exclude` rule drops).
    """
    v2 = _load_v2()
    losses = v2.loss_matrix(curves, empty)
    grid = np.asarray(curves[0].thresholds)
    result = v2.resplit_cell(losses, perms, alphas, delta, order_seed)
    n_excluded = int(np.isnan(losses[:, 0]).sum())
    rows: list[dict[str, Any]] = []
    for (guarantee, alpha), (tau_idx, realised) in result.items():
        used = tau_idx[tau_idx >= 0]  # -1 marks an infeasible halving
        rows.append(
            {
                "guarantee": guarantee,
                "alpha": alpha,
                **v2.summarise_resplits(realised, alpha, guarantee, delta),
                "median_threshold": float(np.median(grid[used])) if used.size else float("nan"),
                "n_excluded_empty": n_excluded,
            }
        )
    return rows


def run(cfg: DictConfig) -> list[Path]:
    """Runs the half-test check for every configured model and writes the outputs.

    Returns:
        Paths written (`summary.csv`, `summary.json`).
    """
    v2 = _load_v2()
    t0 = time.perf_counter()
    out_dir = ensure_dir(_resolve(cfg.out_dir))
    alphas = [float(a) for a in cfg.alphas]
    delta = float(cfg.delta)
    regions = [str(r) for r in cfg.regions]

    perms: np.ndarray | None = None
    reference_ids: list[str] | None = None
    sources: list[str] = []
    rows: list[dict[str, Any]] = []
    for model, mcfg in cfg.models.items():
        curve_path = _resolve(mcfg.test_curves)
        curves = load_test_curves(curve_path, regions)
        val_path, resplit_path = _resolve(mcfg.val_fits), _resolve(mcfg.resplits)
        sources += [_rel(curve_path), _rel(val_path), _rel(resplit_path)]
        val_thr = v2.threshold_lookup(pd.read_csv(val_path))
        resplits = pd.read_csv(resplit_path).set_index(["model", "region", "alpha", "guarantee"])

        ids = [c.case_id for c in curves[regions[0]]]
        if reference_ids is None:
            reference_ids = ids
            # ONE set of halvings for every model: same perms because same sorted case ids.
            perms = v2.make_perms(len(ids), int(cfg.n_halvings), int(cfg.seed))
        elif ids != reference_ids:
            raise ValueError(f"{model}: test case ids differ from the first model's; cannot pair.")
        assert perms is not None

        for region in regions:
            if [c.case_id for c in curves[region]] != ids:
                raise ValueError(f"{model}/{region}: case ids differ across regions.")
            logger.info("halvings: %s / %s (%d cases)", model, region, len(ids))
            for cell in halve_cell(
                curves[region],
                perms,
                alphas=alphas,
                delta=delta,
                empty=str(cfg.empty[region]),
                order_seed=int(cfg.rcps_order_seed),
            ):
                key = (model, region, cell["alpha"], cell["guarantee"])
                old = resplits.loc[key] if key in resplits.index else None
                rows.append(
                    {
                        "model": model,
                        "region": region,
                        "alpha": cell["alpha"],
                        "guarantee": cell["guarantee"],
                        "n_halvings": cell["n_resplits"],
                        "n_feasible": cell["n_feasible"],
                        "feasible_fraction": cell["n_feasible"] / cell["n_resplits"],
                        "n_excluded_empty": cell["n_excluded_empty"],
                        "mean_realised": cell["mean_realised"],
                        "mcse_mean": cell["mcse_mean"],
                        "p_exceed": cell["p_exceed"],
                        "mcse_p": cell["mcse_p"],
                        "verdict": verdict_word(cell["verdict"]),
                        "median_threshold": cell["median_threshold"],
                        "val_threshold": val_thr.get(key, float("nan")) or float("nan"),
                        "resplit_n_feasible": None if old is None else old["n_feasible"],
                        "resplit_mean_realised": None if old is None else old["mean_realised"],
                        "resplit_p_exceed": None if old is None else old["p_exceed"],
                        "resplit_verdict": None if old is None else old["verdict"],
                    }
                )

    summary = pd.DataFrame(rows)
    csv_path = out_dir / "summary.csv"
    summary.to_csv(csv_path, index=False)
    json_path = out_dir / "summary.json"
    write_json(
        {
            "protocol": "docs/research_docs/protocols/halftest_calibration_protocol.md",
            "label": "exploratory",
            "sources": sources,
            "git_sha": git_sha(),
            "n_halvings": int(cfg.n_halvings),
            "seed": int(cfg.seed),
            "rcps_order_seed": int(cfg.rcps_order_seed),
            "delta": delta,
            "alphas": alphas,
            "n_cases": len(reference_ids or []),
            "n_calibration": len(reference_ids or []) // 2,
            "n_evaluation": len(reference_ids or []) - len(reference_ids or []) // 2,
            "wall_time_s": round(time.perf_counter() - t0, 1),
        },
        json_path,
    )
    return [csv_path, json_path]


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/conformal_halftest")
def main(cfg: DictConfig) -> None:
    """Runs the half-test calibration check per `configs/analysis/conformal_halftest.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for p in run(cfg):
        logger.info("wrote %s", p)


if __name__ == "__main__":
    main()
