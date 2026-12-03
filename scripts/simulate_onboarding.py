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
  summary.md                     per site: a headline, what a site would install, the reference;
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

# Columns of the two per-site tables: (heading, how to read it from a summary row).
_TABLE_HEADINGS = [
    "k",
    "region",
    "alpha",
    "n_FEASIBLE",
    "n_NEEDS_MORE_CASES",
    "n_UNRESTORABLE",
    "share broken per attempt",
    "held-out miss (mean ± MCSE)",
    "judged",
    "promise kept",
    "truly unrestorable",
]
_TOL = 1e-9  # float slack when comparing a share to delta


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


def _summary_table(summary: pd.DataFrame, guarantee: str) -> str:
    """One guarantee's rows of the per-site summary as a Markdown table (cells read from frame)."""
    rows = []
    for r in summary[summary["guarantee"] == guarantee].to_dict(orient="records"):
        judged = "yes" if bool(r["judged"]) else (str(r["not_judged_reason"]) or "no")
        rows.append(
            [
                _format_cell(r["k"]),
                _format_cell(r["region"]),
                _format_cell(r["alpha"]),
                _format_cell(r["n_FEASIBLE"]),
                _format_cell(r["n_NEEDS_MORE_CASES"]),
                _format_cell(r["n_UNRESTORABLE"]),
                _format_cell(r["share_broken_promise"]),
                f"{_format_cell(r['mean_heldout_miss'])} ± {_format_cell(r['mcse_heldout_miss'])}",
                judged,
                _format_cell(r["promise_kept"]),
                _format_cell(bool(r["truly_unrestorable"])),
            ]
        )
    return _markdown_table(_TABLE_HEADINGS, rows)


def _headline(summary: pd.DataFrame, install: str, delta: float) -> list[str]:
    """The per-site headline lines, computed from the install guarantee's rows of `summary`.

    A cell is "kept" when the share of site ATTEMPTS that installed a threshold whose held-out
    miss rate exceeded alpha is at most delta (refusals count as kept: nothing was installed).
    """
    cells = summary[summary["guarantee"] == install]
    judged = cells[cells["judged"].astype(bool)]
    if judged.empty:
        first = f"Installed threshold ({install}): no cell was judged, so no promise can be read."
    else:
        shares = judged["share_broken_promise"].astype(float)
        kept = int((shares <= delta + _TOL).sum())
        first = (
            f"Installed threshold ({install}): across judged cells, the share of site attempts "
            "that installed a threshold missing more than α on unseen cases was at most "
            f"{shares.max():.3f} (promise: ≤ δ = {delta:g}); {kept} of {len(judged)} judged "
            "cells kept the promise."
        )
    lines = [first]
    # Regions that cannot be fixed even on the full cohort: truly unrestorable at every alpha.
    flags = cells.assign(_t=cells["truly_unrestorable"].astype(bool))
    hopeless = [r for r, g in flags.groupby("region") if g["_t"].all()]
    if hopeless:
        hard = cells[cells["region"].isin(hopeless)]
        given = int(hard["n_recommended"].sum())
        lines.append(
            "Label-definition check: cells that cannot be fixed on the full cohort "
            f"({', '.join(hopeless)}) were given a threshold in {given} of "
            f"{int(hard['n_draws'].sum())} draws."
        )
    return lines


def _other_guarantee(summary: pd.DataFrame, install: str) -> list[str]:
    """Guarantees present in `summary` other than the installed one, in file order."""
    return [g for g in dict.fromkeys(summary["guarantee"]) if g != install]


def _gate_table(gate_summary: pd.DataFrame) -> str:
    """The gate summary (every site, every k and beta) as a Markdown table."""
    headings = list(gate_summary.columns)
    rows = [[_format_cell(r[c]) for c in headings] for r in gate_summary.to_dict(orient="records")]
    return _markdown_table(headings, rows)


def _write_summary_md(
    path: Path,
    summaries: dict[str, pd.DataFrame],
    gate: pd.DataFrame,
    *,
    install: str,
    delta: float,
    min_heldout_n: int,
) -> None:
    """Writes `summary.md`: the header, per site a headline and two tables, then the gate table."""
    parts = [f"# {_HEADER}", ""]
    for site, table in summaries.items():
        parts += [f"## Site: {site}", ""]
        parts += [f"{line}\n" for line in _headline(table, install, delta)]
        parts += [
            f"### What a site would install ({install})",
            "",
            _summary_table(table, install),
            "",
        ]
        for other in _other_guarantee(table, install):
            parts += [f"### Reference only ({other})", "", _summary_table(table, other), ""]
        parts += [
            f"A cell is judged only if at least {min_heldout_n} held-out cases could be scored "
            "for every recommended draw; otherwise it is not judged.",
            "",
            "CRC promises an average over many recalibrations, not a per-site promise.",
            "",
        ]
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
    # Older configs lack these two keys; fall back to the kit's defaults.
    install = str(cfg.get("install_guarantee", "rcps"))
    min_heldout_n = int(cfg.get("min_heldout_n", 30))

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
            summary = summarise(per_draw, delta, min_heldout_n=min_heldout_n)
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
    _write_summary_md(
        paths["summary_md"],
        summaries,
        frames["gate_summary"],
        install=install,
        delta=delta,
        min_heldout_n=min_heldout_n,
    )

    provenance = {
        "git_sha": _git_head(),
        "utc_time": dt.datetime.now(dt.UTC).isoformat(),
        "wall_time_s": round(time.perf_counter() - start, 3),
        "frozen_fits_csv": {"path": str(fits_csv), "sha256": _sha256(fits_csv)},
        "cohorts": cohort_info,
        "install_guarantee": install,
        "min_heldout_n": min_heldout_n,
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
