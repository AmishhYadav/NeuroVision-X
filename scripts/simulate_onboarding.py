"""Hydra entry point: simulated small sites for the onboarding kit (capstone, EXPLORATORY).

The question: when a real site onboards with only k labelled cases, does the kit's promise hold on
that site's FUTURE cases? We cannot wait for future cases, so we simulate it on cohorts we already
have (BraTS-Africa SSA, 60 cases; paediatric PED, 99 cases):

  1. draw k cases at random -- the only cases the kit is allowed to see;
  2. run the kit on them (frozen-bound check, recalibration, site gate);
  3. score what the kit recommended on the REMAINING cases, which it never saw.

Repeating that `n_draws` times for each k gives rates ("in what share of draws did the promise
hold?"). The maths lives in `neurovision.onboarding.simulate`; this script only loads each cohort
from saved logits (zero inference, CPU only), calls the library, and writes the results.

Outputs in `out_dir` (the CSVs use a fixed float format, so a rerun is byte-identical):
  per_draw.csv, gate_draws.csv   one row per draw (the raw simulation);
  summary.csv, gate_summary.csv  the draws collapsed to rates;
  truth.csv                      what the full cohort says is truly unrestorable;
  summary.md                     the same summaries as readable tables;
  provenance.json                git HEAD, resolved config, input hashes, wall time.

It refuses a non-empty `out_dir` unless `overwrite=true`.

Run:  python scripts/simulate_onboarding.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from neurovision.onboarding.simulate import (
    full_cohort_truth,
    simulate_site,
    summarise,
    summarise_gate,
)
from neurovision.onboarding.site_cohort import load_site_cohort
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")

_FLOAT_FORMAT = "%.12g"  # fixed format: the same numbers always give the same bytes
_HEADER = "EXPLORATORY — capstone simulated small sites; not external validation"

# summary.csv columns shown in summary.md, with their table headings.
_SUMMARY_COLUMNS = {
    "k": "k",
    "region": "region",
    "alpha": "alpha",
    "guarantee": "guarantee",
    "n_FEASIBLE": "n_FEASIBLE",
    "n_NEEDS_MORE_CASES": "n_NEEDS_MORE_CASES",
    "n_UNRESTORABLE": "n_UNRESTORABLE",
    "held-out miss": "held-out miss (mean ± MCSE)",
    "p_heldout_exceeds_alpha": "P(held-out > alpha)",
    "promise_kept": "promise kept",
    "truly_unrestorable": "truly unrestorable",
    "frozen_agreement": "frozen agreement",
}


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


def _refuse_nonempty(out_dir: Path) -> None:
    """Raises if `out_dir` already holds anything."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"out_dir {out_dir} is not empty; pass overwrite=true to replace it.")


def _format_cell(value: Any) -> str:
    """One table cell: floats to 3 decimals, bools as yes/no, NaN as a dash."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "-" if value != value else f"{value:.3f}"  # value != value is the NaN test
    return str(value)


def _markdown_table(headings: list[str], rows: list[list[str]]) -> str:
    """A GitHub-style Markdown table (no `tabulate` dependency)."""
    lines = ["| " + " | ".join(headings) + " |", "|" + "|".join("---" for _ in headings) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _summary_table(summary: pd.DataFrame) -> str:
    """The per-site summary as a Markdown table; every cell is read from `summary`."""
    rows = []
    for r in summary.to_dict(orient="records"):
        cells = {
            **{c: _format_cell(r[c]) for c in _SUMMARY_COLUMNS if c in r},
            "held-out miss": f"{_format_cell(r['mean_heldout_miss'])} ± "
            f"{_format_cell(r['mcse_heldout_miss'])}",
        }
        rows.append([cells[c] for c in _SUMMARY_COLUMNS])
    return _markdown_table(list(_SUMMARY_COLUMNS.values()), rows)


def _gate_table(gate_summary: pd.DataFrame) -> str:
    """The gate summary (every site, every k and beta) as a Markdown table."""
    headings = list(gate_summary.columns)
    rows = [[_format_cell(r[c]) for c in headings] for r in gate_summary.to_dict(orient="records")]
    return _markdown_table(headings, rows)


def _write_summary_md(path: Path, summaries: dict[str, pd.DataFrame], gate: pd.DataFrame) -> None:
    """Writes `summary.md`: the header, one table per site, then the gate table."""
    parts = [f"# {_HEADER}", ""]
    for site, table in summaries.items():
        parts += [f"## Site: {site}", "", _summary_table(table), ""]
    parts += ["## Site gate (all sites)", "", _gate_table(gate), ""]
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Writes a CSV with a fixed float format and Unix newlines (byte-stable across reruns)."""
    frame.to_csv(path, index=False, float_format=_FLOAT_FORMAT, lineterminator="\n")


def run(cfg: DictConfig) -> dict[str, Path]:
    """Simulates small sites for every cohort in `cfg.sites` and writes the results.

    Args:
        cfg: Config composed from `configs/onboarding/simulate.yaml`.

    Returns:
        Output name -> path of every file written.

    Raises:
        FileExistsError: `out_dir` is non-empty and `overwrite` is false.
        ValueError: Unknown model, or some k is not smaller than a cohort.
    """
    out_dir = _resolve(cfg.out_dir)
    if not cfg.overwrite:
        _refuse_nonempty(out_dir)  # before any computation

    model = str(cfg.model_name)
    if model not in cfg.frozen.conformal_fits:
        raise ValueError(
            f"model {model!r} is not in frozen.conformal_fits "
            f"(known: {sorted(cfg.frozen.conformal_fits)})."
        )
    fits_csv = _resolve(cfg.frozen.conformal_fits[model])
    if not fits_csv.is_file():
        raise FileNotFoundError(f"frozen conformal fits not found: {fits_csv}")

    regions = [str(r) for r in cfg.regions]
    empty = {str(k): str(v) for k, v in cfg.empty.items()}
    alphas = [float(a) for a in cfg.alphas]
    delta = float(cfg.delta)
    ks = [int(k) for k in cfg.ks]

    start = time.perf_counter()
    # Infeasible fits make the conformal module log one WARNING each; across thousands of draws
    # that is noise, so silence it for this run only and put the level back afterwards.
    conformal_logger = logging.getLogger("neurovision.uncertainty.conformal")
    old_level = conformal_logger.level
    conformal_logger.setLevel(logging.ERROR)
    per_draw_all, gate_all, summary_all, gate_summary_all, truth_all = [], [], [], [], []
    summaries: dict[str, pd.DataFrame] = {}
    cohort_info: dict[str, Any] = {}
    try:
        for site in cfg.sites:
            name = str(site.name)
            cohort = load_site_cohort(
                _resolve(site.site_prep_dir),
                _resolve(site.eval_dir),
                model=model,
                regions=regions,
                empty=empty,
                min_k=int(cfg.min_k),
                curves_cache_dir=_resolve(site.curves_cache_dir),
            )
            n_cases = len(cohort.case_ids)
            too_big = [k for k in ks if k >= n_cases]
            if too_big:
                raise ValueError(
                    f"site {name!r} has {n_cases} cases; every k must be smaller, got {too_big}."
                )
            logger.info("site %s: %d cases, simulating ks=%s", name, n_cases, ks)
            per_draw, gate_draws = simulate_site(
                cohort,
                ks=ks,
                n_draws=int(cfg.n_draws),
                alphas=alphas,
                guarantees=[str(g) for g in cfg.guarantees],
                regions=regions,
                empty=empty,
                delta=delta,
                betas=[float(b) for b in cfg.betas],
                dice_bar=float(cfg.dice_bar),
                n_splits_inner=int(cfg.n_splits_inner),
                calib_frac=float(cfg.calib_frac),
                seed=int(cfg.seed),
                frozen_fits_csv=fits_csv,
                n_boot=int(cfg.n_boot),
            )
            truth = full_cohort_truth(cohort, alphas=alphas, regions=regions, empty=empty)
            summary = summarise(per_draw, delta)
            gate_summary = summarise_gate(gate_draws)
            for frame in (per_draw, gate_draws, summary, gate_summary, truth):
                frame.insert(0, "site", name)
            per_draw_all.append(per_draw)
            gate_all.append(gate_draws)
            summary_all.append(summary)
            gate_summary_all.append(gate_summary)
            truth_all.append(truth)
            summaries[name] = summary
            cohort_info[name] = {
                "n_cases": n_cases,
                "sha256_inputs": dict(cohort.sha256_inputs),
            }
    finally:
        conformal_logger.setLevel(old_level)

    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        "per_draw": pd.concat(per_draw_all, ignore_index=True),
        "gate_draws": pd.concat(gate_all, ignore_index=True),
        "summary": pd.concat(summary_all, ignore_index=True),
        "gate_summary": pd.concat(gate_summary_all, ignore_index=True),
        "truth": pd.concat(truth_all, ignore_index=True),
    }
    paths: dict[str, Path] = {}
    for key, frame in frames.items():
        paths[key] = out_dir / f"{key}.csv"
        _write_csv(frame, paths[key])
    paths["summary_md"] = out_dir / "summary.md"
    _write_summary_md(paths["summary_md"], summaries, frames["gate_summary"])

    provenance = {
        "git_sha": _git_head(),
        "utc_time": dt.datetime.now(dt.UTC).isoformat(),
        "wall_time_s": round(time.perf_counter() - start, 3),
        "frozen_fits_csv": {"path": str(fits_csv), "sha256": _sha256(fits_csv)},
        "cohorts": cohort_info,
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    paths["provenance"] = out_dir / "provenance.json"
    paths["provenance"].write_text(json.dumps(provenance, indent=2, sort_keys=True), "utf-8")
    return paths


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="onboarding/simulate")
def main(cfg: DictConfig) -> None:
    """Simulates small sites per `configs/onboarding/simulate.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for name, path in run(cfg).items():
        logger.info("wrote %s: %s", name, path)


if __name__ == "__main__":
    main()
