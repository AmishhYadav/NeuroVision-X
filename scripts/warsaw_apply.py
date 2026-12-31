"""The one-pass analysis of the sealed Warsaw cohort: eight pre-registered questions.

Reads the tables that one GPU scoring pass wrote (per_case.csv and curves.npz per part and model)
and answers A1-A5 (scans before surgery) and B1-B3 (scans after surgery). No inference, no images.
Written before any model saw the cohort; every guard below exists so that it can run only once, on
exactly the examinations named in advance.

Protocol: docs/research_docs/preregistrations/preregistration_warsaw.md (binding; read it first).

Rehearsal:  python scripts/warsaw_apply.py --config-name analysis/warsaw_rehearsal
Sealed run: python scripts/warsaw_apply.py registration_id=10.5281/zenodo.<n> \\
                prepost_passed_earlier_rule=<true|false>
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import (  # noqa: E402
    Scored,
    accuracy_rows,
    bootstrap,
    bound_rows,
    cavity_row,
    combined_limits,
    gate_row,
    load_scored,
    paired_rows,
    patient_means,
    verdict,
    visit_pairs,
)
from scripts.prepare_mu_glioma_post import _git_sha  # noqa: E402

from neurovision.uncertainty.conformal import load_curves_npz  # noqa: E402
from neurovision.uncertainty.volume_interval import (  # noqa: E402
    BandFit,
    RatioFit,
    band_interval,
    clopper_pearson,
    covered,
    ratio_interval,
    width_factor,
)
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

_CONFIG_DIR = str(REPO_ROOT / "configs")
_PROTOCOL = "docs/research_docs/preregistrations/preregistration_warsaw.md"
_DOI = re.compile(r"10\.5281/zenodo\.\d+")
_VOXELS_PER_CM3 = 1000.0  # voxels are 1 mm3
_PARTS = ("before", "after")

NV = "neurovision"  # the model the tool runs today
NN = "nnunet_gatea"
PP = "nnunet_prepost"  # the new model for before and after treatment
PUBLISHED = (NV, "baseline_unet3d", NN)
MODELS = (*PUBLISHED, PP)
VETO = "VETO"
_NETWORKS = {VETO: 2, PP: 1}  # networks a candidate runs; breaks a tie

_PREDICTIONS = (
    "A1: tumour core is VIOLATED for at least one of the three models, whole tumour for none.",
    "A2: whole tumour HOLDS; no cell is VIOLATED.",
    "A3: E replaces D.",
    "A4: VETO qualifies.",
    "A5: the margin of two carries over.",
    "B1: the new model is better in ET, by more than 0.05.",
    "B2: at least one of the three cells is VIOLATED.",
    "B3: the range on the change is narrower than the two single ranges combined, and is not "
    "VIOLATED in WT.",
)


def _resolve(path: str | Path) -> Path:
    """Resolves a config path against the repo root (absolute paths pass through)."""
    p = Path(str(path))
    return p if p.is_absolute() else REPO_ROOT / p


def _plain(value: Any) -> Any:
    """Turns numpy numbers into Python ones, so JSON holds numbers and not strings.

    NaN becomes null, an open range end becomes the string "inf" or "-inf".
    """
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None if np.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


# ---------------------------------------------------------------------------
# Guards and input
# ---------------------------------------------------------------------------


def check_settings(cfg: DictConfig) -> list[dict[str, str]]:
    """Refuses a run that is not allowed, before a single scored number is read.

    Args:
        cfg: The run's config.

    Returns:
        The examinations the preparation left out, as `{id, part, reason}`.

    Raises:
        ValueError: No DOI, a preparation report with another DOI, `overwrite` on a sealed run, or
            the earlier rule of `nnunet_prepost` not answered.
        FileExistsError: `out_dir` already holds a run.
    """
    sealed = not cfg.rehearsal
    doi = cfg.registration_id
    if sealed and not _DOI.fullmatch(str(doi or "")):
        raise ValueError("the cohort is sealed: registration_id must be the DOI of the deposit")
    if sealed and cfg.overwrite:
        raise ValueError("a sealed run is never overwritten")
    flag = cfg.prepost_passed_earlier_rule
    if flag is not None and not isinstance(flag, bool):
        raise ValueError(f"prepost_passed_earlier_rule must be true, false or null, not {flag!r}")
    if sealed and flag is None:
        raise ValueError("prepost_passed_earlier_rule is null: it must be known before the run")
    if (_resolve(cfg.out_dir) / "summary.json").exists() and not cfg.overwrite:
        raise FileExistsError(f"{cfg.out_dir} already holds a run")
    if cfg.prep_summary is None:
        if sealed:
            raise ValueError("a sealed run needs the preparation report (prep_summary)")
        return []
    report = read_json(_resolve(cfg.prep_summary))
    if report["registration_id"] != doi:
        raise ValueError(
            f"the preparation report carries {report['registration_id']}, this run {doi}"
        )
    return list(report["left_out"])


def frozen_hashes(cfg: DictConfig) -> dict[str, str]:
    """Model -> SHA-256 of its frozen weights, from the committed manifest.

    Raises:
        ValueError: The manifest has no line for a model's weights.
    """
    lines = _resolve(cfg.checkpoint_manifest).read_text().splitlines()
    listed = {path.strip(): sha for sha, path in (ln.split(None, 1) for ln in lines if ln.strip())}
    missing = [m for m in MODELS if cfg.checkpoints[m] not in listed]
    if missing:
        raise ValueError(f"{cfg.checkpoint_manifest} has no line for the weights of {missing}")
    return {m: listed[cfg.checkpoints[m]] for m in MODELS}


def read_tool_fits(cfg: DictConfig, frozen: Mapping[str, str] | None) -> dict[str, Any] | None:
    """The frozen volume and change ranges of the new model.

    Args:
        cfg: The run's config.
        frozen: Output of `frozen_hashes`; None in a rehearsal, which does not check weights.

    Returns:
        The file's content, or None if a rehearsal has no such file yet.

    Raises:
        FileNotFoundError: A sealed run without the file.
        ValueError: The file is for another level, or was made with other weights than the frozen
            ones of `nnunet_prepost`.
    """
    path = _resolve(cfg.tool_fits)
    if not path.is_file():
        if not cfg.rehearsal:
            raise FileNotFoundError(f"{path}: the sealed run needs the frozen ranges")
        logger.warning("%s does not exist: B2 and B3 are skipped", path)
        return None
    fits = read_json(path)
    if not np.isclose(float(fits["level"]), float(cfg.level)):
        raise ValueError(f"{path}: level {fits['level']}, the protocol says {cfg.level}")
    if frozen is not None and fits.get("checkpoint_sha256") != frozen[PP]:
        raise ValueError(f"{path}: made with weights {fits.get('checkpoint_sha256')}, not {PP}'s")
    return fits


def scored_folder(cfg: DictConfig, part: str, model: str) -> Path:
    """`<scored_root>/<folder of the part>/<model>/none/level0`, unless the config names another."""
    spec = cfg.parts[part]
    override = spec.folders.get(model)
    if override is not None:
        return _resolve(override)
    return _resolve(cfg.scored_root) / spec.folder / model / "none" / "level0"


def load_unlisted(folder: Path, regions: Sequence[str]) -> Scored:
    """A scored cohort without an exam table (rehearsal only): every scan is its own patient."""
    table = pd.read_csv(folder / "per_case.csv").set_index("case_id").sort_index()
    if table.index.has_duplicates:
        raise ValueError(f"{folder}: repeated cases")
    table["patient"] = table.index
    curves = load_curves_npz(folder / "curves.npz", list(regions))
    for region, items in curves.items():
        order = {c.case_id: c for c in items}
        curves[region] = [order[i] for i in table.index]
    return Scored(table, curves)


def without(data: Scored, ids: set[str]) -> Scored:
    """The same cohort without the named examinations."""
    return Scored(
        data.table[~data.table.index.isin(ids)],
        {r: [c for c in items if c.case_id not in ids] for r, items in data.curves.items()},
    )


def load_cohorts(
    cfg: DictConfig,
    left_out: Sequence[Mapping[str, str]],
    frozen: Mapping[str, str] | None,
) -> tuple[dict[str, dict[str, Scored]], dict[str, pd.DataFrame | None], dict[str, dict]]:
    """Reads every part and model and checks that exactly the named examinations are there.

    Excluded (duplicate) examinations are dropped even though the scoring pass scored them: the
    pass runs on everything the preparation wrote.

    Args:
        cfg: The run's config.
        left_out: Examinations the preparation left out, `{id, part, reason}`.
        frozen: Output of `frozen_hashes`; None in a rehearsal, which does not check weights.

    Returns:
        `(scored, visits, counts)`: part -> model -> `Scored`; part -> exam table (or None);
        part -> numbers of examinations.

    Raises:
        ValueError: An id outside the split, a sealed id in a rehearsal, a part without a table in
            a sealed run, scored examinations that are not the expected ones, or scores made with
            other weights than the frozen ones.
        FileNotFoundError: A sealed run with a model that was not scored.
    """
    regions = [str(r) for r in cfg.regions]
    splits = {}
    for part in _PARTS:
        spec = cfg.parts[part]
        content = OmegaConf.to_container(OmegaConf.load(_resolve(spec.split_file)))
        splits[part] = set(content[spec.split_key])
    for row in left_out:
        if row["id"] not in splits[row["part"]]:
            raise ValueError(f"left out by preparation but not in the split: {row['id']}")
    excluded = set(cfg.excluded)
    unknown = sorted(excluded - splits["before"] - splits["after"])
    if unknown:
        raise ValueError(f"excluded but not in the split: {unknown}")

    scored: dict[str, dict[str, Scored]] = {}
    visits: dict[str, pd.DataFrame | None] = {}
    counts: dict[str, dict] = {}
    for part in _PARTS:
        spec = cfg.parts[part]
        visits[part] = None
        if spec.table is not None:
            columns = {v: k for k, v in spec.columns.items()}
            visits[part] = pd.read_csv(_resolve(spec.table)).set_index("id").rename(columns=columns)
        elif not cfg.rehearsal:
            raise ValueError(f"a sealed run needs an exam table for the part {part}")
        gone = {row["id"] for row in left_out if row["part"] == part}
        expected = splits[part] - gone - excluded
        scored[part] = {}
        for model in MODELS:
            folder = scored_folder(cfg, part, model)
            if not (folder / "per_case.csv").is_file():
                if not cfg.rehearsal:
                    raise FileNotFoundError(f"{folder}: {model} was not scored on {part}")
                logger.warning("%s was not scored on the part %s", model, part)
                continue
            if frozen is not None:
                used = read_json(folder / "shard_meta.json").get("checkpoint_sha256")
                if used != frozen[model]:
                    raise ValueError(f"{folder}: scored with weights {used}, not the frozen ones")
            ids = pd.read_csv(folder / "per_case.csv", usecols=["case_id"])["case_id"].astype(str)
            if cfg.rehearsal and ids.str.startswith("WAW-").any():
                raise ValueError(f"{folder}: a rehearsal must never read the sealed cohort")
            if visits[part] is None:
                data = load_unlisted(folder, regions)
            else:
                data = load_scored(folder, visits[part], regions, float(cfg.reference_slack))
            data = without(data, excluded)
            got = set(data.table.index)
            if got != expected:
                raise ValueError(
                    f"{folder}: not the expected examinations; missing "
                    f"{sorted(expected - got)[:5]}, extra {sorted(got - expected)[:5]}"
                )
            scored[part][model] = data
        patients = {
            str(i) if visits[part] is None else str(visits[part].at[i, "patient"]) for i in expected
        }
        counts[part] = {
            "n_split": len(splits[part]),
            "n_left_out": len(gone),
            "n_excluded": len(excluded & splits[part]),
            "n_examinations": len(expected),
            "n_patients": len(patients),
        }
    return scored, visits, counts


# ---------------------------------------------------------------------------
# A1 and the described bound tables
# ---------------------------------------------------------------------------


def bound_table(data: Mapping[str, Scored], cfg: DictConfig) -> pd.DataFrame:
    """Realised miss rate at the frozen thresholds, for every published model that is there."""
    rows = []
    for model in PUBLISHED:
        if model not in data:
            continue
        fits = pd.read_csv(_resolve(cfg.conformal_fits[model]))
        fits = fits[(fits["model"] == model) & (fits["grid"] == "extended")]
        for row in bound_rows(
            data[model],
            fits,
            [float(a) for a in cfg.alphas],
            dict(cfg.empty),
            int(cfg.n_boot),
            int(cfg.seed),
        ):
            rows.append({"model": model, **row})
    return pd.DataFrame(rows)


def mark_deciding(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Adds `decides`: the six cells of A1 (CRC at `alpha`, WT and TC)."""
    decides = (
        (table["guarantee"] == "crc")
        & np.isclose(table["alpha"], alpha)
        & table["region"].isin(["WT", "TC"])
    )
    return table.assign(decides=decides)


def margin_cells(bound: pd.DataFrame, levels: Sequence[float], factor: float) -> pd.DataFrame:
    """A5: thresholds fitted for one level, judged at `factor` times that level.

    Args:
        bound: Output of `bound_table`.
        levels: The levels the thresholds were fitted for.
        factor: The margin.

    Returns:
        The CRC cells of WT and TC at those levels, with `promised` and their verdict there.
    """
    at_level = np.isclose(bound["alpha"].to_numpy()[:, None], np.asarray(levels)[None, :]).any(
        axis=1
    )
    cells = bound[(bound["guarantee"] == "crc") & bound["region"].isin(["WT", "TC"]) & at_level]
    cells = cells.reindex(
        columns=["model", "region", "alpha", "miss_mean", "miss_ci_lo", "miss_ci_hi"]
    ).assign(promised=(factor * cells["alpha"]).round(9))
    readings = [
        "infeasible" if np.isnan(c.miss_mean) else verdict(c.miss_ci_lo, c.miss_ci_hi, c.promised)
        for c in cells.itertuples()
    ]
    return cells.assign(verdict=readings).reset_index(drop=True)


def margin_answer(cells: pd.DataFrame) -> str:
    """FAILS if one cell is VIOLATED, CARRIES OVER if no mean is above its promise."""
    if (cells["verdict"] == "VIOLATED").any():
        return "FAILS"
    # A NaN (no threshold exists) compares False, so an infeasible cell never carries over.
    return "CARRIES OVER" if (cells["miss_mean"] <= cells["promised"]).all() else "NOT DECIDED"


# ---------------------------------------------------------------------------
# A2: the printed volume range before surgery
# ---------------------------------------------------------------------------


def _contain_reported(
    lower: np.ndarray, upper: np.ndarray, reported: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Widens each range to hold the volume printed beside it, as the clinical tool does."""
    return np.minimum(lower, reported), np.maximum(upper, reported)


def printed_ranges(
    data: Scored, fits: Mapping[str, Any], level: float, fit_name: str, regions: Sequence[str]
) -> pd.DataFrame:
    """The range the tool would print for every scan (`volume_ranges` of the clinical block).

    The curves hold the voxel count of the raw mask at every probability threshold, so no images or
    logits are needed: the small mask is the count at 0.9, the large one the count at 0.1.

    Args:
        data: One model's scored scans.
        fits: Parsed `results/volume_interval/fits.json`.
        level: Promised coverage.
        fit_name: Which stored fit, e.g. "F3".
        regions: Regions.

    Returns:
        Indexed by scan id: `lo_<R>`, `hi_<R>` (cm3) and `in_range_<R>`.

    Raises:
        ValueError: A threshold of the fits is not on the curves' grid.
    """
    out = pd.DataFrame(index=data.table.index)
    for region in regions:
        curves = data.curves[region]
        grid = np.asarray(curves[0].thresholds)
        volumes = []
        for name in ("small_mask", "large_mask"):
            threshold = float(fits["thresholds"][name])
            at = int(np.argmin(np.abs(grid - threshold)))
            if abs(grid[at] - threshold) > 1e-9:
                raise ValueError(f"threshold {threshold} is not on the curves' grid")
            volumes.append(np.array([c.mask_voxels[at] for c in curves]) / _VOXELS_PER_CM3)
        fit = BandFit.from_dict(fits["fits"][region][f"{level:.2f}"]["band"][fit_name])
        lower, upper = band_interval(volumes[0], volumes[1], fit)
        reported = data.table[f"pred_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3
        lower, upper = _contain_reported(lower, upper, reported)
        reference = data.table[f"gt_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3
        out[f"lo_{region}"] = lower
        out[f"hi_{region}"] = upper
        out[f"in_range_{region}"] = covered(lower, upper, reference)
    return out


def miss_row(inside: np.ndarray, width: np.ndarray, allowed: float) -> dict[str, Any]:
    """Share of patients whose volume lies outside the range, judged against `allowed`.

    Args:
        inside: One flag per patient: the reference volume is in the range.
        width: Width factor of each patient's range.
        allowed: Promised share of misses.
    """
    n = len(inside)
    k = int(n - np.sum(inside))
    lo, hi = clopper_pearson(k, n)
    return {
        "n_misses": k,
        "n_patients": n,
        "miss_share": k / n,
        "ci_lo": lo,
        "ci_hi": hi,
        "median_width_factor": float(np.median(width)),
        "verdict": verdict(lo, hi, allowed),
    }


# ---------------------------------------------------------------------------
# A3: which gate
# ---------------------------------------------------------------------------


def gate_flags(
    table: pd.DataFrame,
    cuts: Mapping[str, Sequence[float]],
    entropy_cut: float,
    usable: float,
) -> pd.DataFrame:
    """Per scan: is the mask unusable, and does gate D or gate E refuse it?

    Args:
        table: Scored scans of one model.
        cuts: Region -> (refuse below, caution below) on the predicted Dice (gate D).
        entropy_cut: Gate E refuses above this mean foreground entropy.
        usable: Dice a usable mask reaches in WT and in TC.

    Returns:
        Indexed like `table`: `unusable`, `refused_D`, `refused_E`.
    """
    # Both gates refuse unless the signal is clearly fine, so a missing number (NaN) refuses.
    passed_d = np.ones(len(table), dtype=bool)
    for region, (refuse_below, _) in cuts.items():
        passed_d &= table[f"predicted_dice_{region}"].to_numpy(dtype=float) >= refuse_below
    passed_e = (table["ent_mean_fg_mean"].to_numpy(dtype=float) <= entropy_cut) & (
        table["pred_voxels_WT"].to_numpy(dtype=float) > 0
    )
    return pd.DataFrame(
        {
            "unusable": (table["dice_WT"] < usable) | (table["dice_TC"] < usable),
            "refused_D": ~passed_d,
            "refused_E": ~passed_e,
        },
        index=table.index,
    )


def mcnemar_p(first: np.ndarray, second: np.ndarray) -> float:
    """Exact two-sided McNemar test of two yes/no answers on the same patients.

    Only the patients on which the two disagree carry information: under "no difference" each of
    them is a fair coin. With no disagreement, p is 1.
    """
    only_first = int(np.sum(first & ~second))
    only_second = int(np.sum(~first & second))
    n = only_first + only_second
    return 1.0 if n == 0 else float(binomtest(only_first, n, 0.5).pvalue)


def _share_row(prefix: str, k: int, n: int) -> dict[str, float]:
    """k of n with its exact interval; NaN when there is nobody to take a share of."""
    lo, hi = clopper_pearson(k, n) if n else (np.nan, np.nan)
    return {f"{prefix}share": k / n if n else np.nan, f"{prefix}ci_lo": lo, f"{prefix}ci_hi": hi}


def compare_gates(flags: pd.DataFrame, usable_refused_max: float) -> tuple[list[dict], dict]:
    """The pre-registered rule: does E replace D?

    Args:
        flags: Output of `gate_flags`, one scan per patient.
        usable_refused_max: Largest share of usable masks E may refuse under clause (i).

    Returns:
        One row per gate, and the decision with both p-values and the clauses that fired.
    """
    unusable = flags["unusable"].to_numpy(dtype=bool)
    n_bad, n_good = int(unusable.sum()), int((~unusable).sum())
    refused = {g: flags[f"refused_{g}"].to_numpy(dtype=bool) for g in ("D", "E")}
    caught = {g: int((refused[g] & unusable).sum()) for g in refused}
    lost = {g: int((refused[g] & ~unusable).sum()) for g in refused}
    rows = [
        {
            "gate": g,
            "n_refused": int(refused[g].sum()),
            "n_unusable": n_bad,
            "n_unusable_refused": caught[g],
            **_share_row("unusable_refused_", caught[g], n_bad),
            "n_usable": n_good,
            "n_usable_refused": lost[g],
            **_share_row("usable_refused_", lost[g], n_good),
        }
        for g in ("D", "E")
    ]
    p_unusable = mcnemar_p(refused["D"][unusable], refused["E"][unusable])
    p_usable = mcnemar_p(refused["D"][~unusable], refused["E"][~unusable])
    # Without both kinds of patient the two gates cannot be compared, and D stays.
    both = n_bad > 0 and n_good > 0
    clause_i = bool(
        both
        and caught["E"] > caught["D"]
        and p_unusable < 0.05
        and lost["E"] <= usable_refused_max * n_good + 1e-9
    )
    clause_ii = bool(
        both and caught["E"] >= caught["D"] and lost["E"] < lost["D"] and p_usable < 0.05
    )
    decision = {
        "replace": clause_i or clause_ii,
        "gate": "E" if clause_i or clause_ii else "D",
        "clauses_fired": [n for n, hit in (("i", clause_i), ("ii", clause_ii)) if hit],
        "p_unusable": p_unusable,
        "p_usable": p_usable,
    }
    return rows, decision


# ---------------------------------------------------------------------------
# A4: which model before surgery
# ---------------------------------------------------------------------------


def veto_table(nv: pd.DataFrame, nn: pd.DataFrame, regions: Sequence[str]) -> pd.DataFrame:
    """VETO: nnU-Net's mask, with TC and ET cleared where `neurovision` draws no tumour core.

    No masks are needed: a cleared region has volume 0, so its Dice is 1 if the reference region
    is empty too and 0 otherwise. WT stays as nnU-Net drew it.

    Args:
        nv: `neurovision`'s scored scans.
        nn: nnU-Net's scored scans, the same ids.
        regions: Regions.

    Returns:
        A copy of `nn` with the cleared cells changed.
    """
    out = nn.copy()
    cleared = out.index[nv.loc[out.index, "pred_voxels_TC"] == 0]
    for region in regions:
        if region == "WT":
            continue
        empty_reference = out.loc[cleared, f"gt_voxels_{region}"] == 0
        out.loc[cleared, f"pred_voxels_{region}"] = 0.0
        out.loc[cleared, f"dice_{region}"] = empty_reference.astype(float)
    return out


def compare_models(
    nv: pd.DataFrame,
    candidates: Mapping[str, pd.DataFrame],
    regions: Sequence[str],
    passed_earlier: bool | None,
    no_harm_margin: float,
    tie_margin: float,
    n_boot: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """The pre-registered rule: which model should the tool run before surgery?

    Args:
        nv: `neurovision`'s scored scans.
        candidates: Name (`VETO`, `nnunet_prepost`) -> its scored scans, the same ids.
        regions: Regions.
        passed_earlier: Whether `nnunet_prepost` passed the rule on the four earlier cohorts.
        no_harm_margin: Largest loss of mean Dice allowed in any region.
        tie_margin: Two qualifying candidates this close are a tie.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.

    Returns:
        One row for `neurovision` and one per candidate, and the decision.
    """
    who = nv["patient"]
    columns = [f"dice_{r}" for r in regions]

    def region_means(table: pd.DataFrame) -> dict[str, float]:
        return {r: float(patient_means(table[f"dice_{r}"], who).mean()) for r in regions}

    reference = region_means(nv)
    reference_overall = float(np.mean(list(reference.values())))
    rows: list[dict] = [
        {
            "model": NV,
            **{f"dice_{r}": v for r, v in reference.items()},
            "mean_dice": reference_overall,
        }
    ]
    qualified: dict[str, float] = {}
    for name, table in candidates.items():
        table = table.loc[nv.index]
        means = region_means(table)
        overall = float(np.mean(list(means.values())))
        paired = (table[columns] - nv[columns]).mean(axis=1)  # mean over regions, per scan
        est = bootstrap(patient_means(paired, who), n_boot, seed)
        no_harm = all(means[r] >= reference[r] - no_harm_margin - 1e-12 for r in regions)
        qualifies = bool(no_harm and est.mean > 0 and est.ci_lo > 0)
        if name == PP:
            qualifies = qualifies and passed_earlier is True
        if qualifies:
            qualified[name] = overall
        rows.append(
            {
                "model": name,
                **{f"dice_{r}": v for r, v in means.items()},
                "mean_dice": overall,
                **{f"diff_{r}": means[r] - reference[r] for r in regions},
                **est.row("diff_"),
                "no_region_harmed": no_harm,
                "passed_earlier_rule": passed_earlier if name == PP else None,
                "qualifies": qualifies,
            }
        )
    return rows, {"decision": choose_model(qualified, tie_margin)}


def choose_model(qualified: Mapping[str, float], tie_margin: float) -> str:
    """None qualifies: `neurovision`. Else the higher mean; in a tie the fewer networks."""
    if not qualified:
        return NV
    best = max(qualified.values())
    tied = [name for name, mean in qualified.items() if best - mean <= tie_margin + 1e-12]
    return min(tied, key=lambda name: _NETWORKS[name])


# ---------------------------------------------------------------------------
# B2 and B3: the ranges after surgery
# ---------------------------------------------------------------------------


def coverage_verdict(ci_lo: float, ci_hi: float, promised: float) -> str:
    """VIOLATED if the whole interval is below the promise, HOLDS if none of it is."""
    if ci_hi < promised:
        return "VIOLATED"
    return "HOLDS" if ci_lo >= promised else "INCONCLUSIVE"


def single_ranges(
    table: pd.DataFrame,
    tool_fits: Mapping[str, Any],
    regions: Sequence[str],
    level: float,
    n_boot: int,
    seed: int,
) -> tuple[list[dict], pd.DataFrame]:
    """B2: the new model's range on one volume.

    Returns:
        One row per region, and per scan `lo_<R>`, `hi_<R>`, `in_range_<R>`.
    """
    rows, flags = [], pd.DataFrame(index=table.index)
    for region in regions:
        fit = RatioFit.from_dict(tool_fits["single"][region])
        reported = table[f"pred_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3
        lower, upper = _contain_reported(*ratio_interval(reported, fit), reported)
        reference = table[f"gt_voxels_{region}"].to_numpy(dtype=float) / _VOXELS_PER_CM3
        inside = covered(lower, upper, reference)
        flags[f"lo_{region}"] = lower
        flags[f"hi_{region}"] = upper
        flags[f"in_range_{region}"] = inside
        est = bootstrap(patient_means(inside.astype(float), table["patient"]), n_boot, seed)
        rows.append(
            {
                "region": region,
                "level": level,
                "n_examinations": len(table),
                **est.row("coverage_"),
                "median_width_factor": float(np.median(width_factor(lower, upper))),
                "verdict": coverage_verdict(est.ci_lo, est.ci_hi, level),
            }
        )
    return rows, flags


def change_ranges(
    table: pd.DataFrame,
    visits: pd.DataFrame,
    tool_fits: Mapping[str, Any],
    regions: Sequence[str],
    level: float,
    n_boot: int,
    seed: int,
) -> tuple[list[dict], pd.DataFrame]:
    """B3: the new model's range on the change between neighbouring examinations.

    Args:
        table: The new model's scored examinations after surgery.
        visits: Exam table with the column `visit` (the running number of an examination).
        tool_fits: The frozen ranges.
        regions: Regions.
        level: Promised coverage.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.

    Returns:
        One row per region, and every pair.
    """
    rows, all_pairs = [], []
    for region in regions:
        pairs = visit_pairs(table, visits, region)
        fit = RatioFit.from_dict(tool_fits["change"][region])
        single = RatioFit.from_dict(tool_fits["single"][region])
        lower = pairs["change_pred"] + fit.q_lo
        upper = pairs["change_pred"] + fit.q_hi
        inside = (pairs["change_ref"] >= lower - 1e-12) & (pairs["change_ref"] <= upper + 1e-12)
        est = bootstrap(
            patient_means(inside.astype(float), pairs["patient"]),
            n_boot,
            seed,
        )
        combined_lo, combined_hi = combined_limits(single)
        rows.append(
            {
                "region": region,
                "level": level,
                "n_pairs": len(pairs),
                **est.row("coverage_"),
                "width_factor": float(np.exp(fit.q_hi - fit.q_lo)),
                "combined_width_factor": float(np.exp(combined_hi - combined_lo)),
                "verdict": coverage_verdict(est.ci_lo, est.ci_hi, level),
            }
        )
        all_pairs.append(
            pairs.assign(region=region, lower=lower, upper=upper, in_range=inside.astype(bool))
        )
    return rows, pd.concat(all_pairs, ignore_index=True)


# ---------------------------------------------------------------------------
# Described, no verdict
# ---------------------------------------------------------------------------


def day_group(days: float) -> str:
    """Days since surgery in the protocol's groups."""
    if pd.isna(days):
        return "unknown"
    if days <= 3:
        return "0-3"
    return "4-30" if days <= 30 else "over 30"


def subgroup_rows(
    data: Mapping[str, Scored],
    groups: pd.Series,
    part: str,
    by: str,
    regions: Sequence[str],
    in_range: Mapping[str, pd.DataFrame],
) -> list[dict]:
    """Mean Dice per model and region inside each group, one patient one vote.

    Args:
        data: Model -> scored examinations of one part.
        groups: Group name per examination id.
        part: Name of the part, written into the rows.
        by: What the groups are, written into the rows.
        regions: Regions.
        in_range: Model -> flags `in_range_<R>` per examination; for these models the share of
            volumes inside the printed range is added.
    """
    rows = []
    for model, scored in data.items():
        table = scored.table
        for name, chunk in table.groupby(groups.loc[table.index], sort=True):
            for region in regions:
                per_patient = patient_means(chunk[f"dice_{region}"], chunk["patient"])
                row = {
                    "part": part,
                    "model": model,
                    "by": by,
                    "group": name,
                    "region": region,
                    "n_examinations": len(chunk),
                    "n_patients": len(per_patient),
                    "dice_mean": float(per_patient.mean()),
                }
                if model in in_range:
                    inside = in_range[model].loc[chunk.index, f"in_range_{region}"].astype(float)
                    row["in_range_share"] = float(patient_means(inside, chunk["patient"]).mean())
                rows.append(row)
    return rows


def false_core_rows(tables: Mapping[str, pd.DataFrame]) -> list[dict]:
    """Patients without a tumour core in the reference: how many get one drawn, and how large."""
    rows = []
    for model, table in tables.items():
        empty = table[table["gt_voxels_TC"] == 0]
        drawn = empty.loc[empty["pred_voxels_TC"] > 0, "pred_voxels_TC"]
        rows.append(
            {
                "model": model,
                "n_without_core": len(empty),
                "n_drawn": len(drawn),
                "median_drawn_cm3": float(drawn.median() / _VOXELS_PER_CM3),
            }
        )
    return rows


def case_table(table: pd.DataFrame, regions: Sequence[str], extra: pd.DataFrame) -> pd.DataFrame:
    """One row per examination: ids, Dice, volumes in cm3 and the flags in `extra`."""
    out = pd.DataFrame(index=table.index)
    out["patient"] = table["patient"]
    for region in regions:
        out[f"dice_{region}"] = table[f"dice_{region}"]
        out[f"pred_cm3_{region}"] = table[f"pred_voxels_{region}"] / _VOXELS_PER_CM3
        out[f"ref_cm3_{region}"] = table[f"gt_voxels_{region}"] / _VOXELS_PER_CM3
    return out.join(extra).rename_axis("case_id").reset_index()


# ---------------------------------------------------------------------------
# Predictions and the rehearsal's check
# ---------------------------------------------------------------------------


def predictions(answers: Mapping[str, Any]) -> list[dict]:
    """The eight predictions of the protocol; `held` is None where there is no answer."""
    held: list[bool | None] = [None] * len(_PREDICTIONS)
    if "A1" in answers:
        cells = answers["A1"]
        violated = {c["region"] for c in cells if c["verdict"] == "VIOLATED"}
        held[0] = "TC" in violated and "WT" not in violated
    if "A2" in answers:
        a2 = answers["A2"]
        held[1] = a2["WT"]["verdict"] == "HOLDS" and all(
            r["verdict"] != "VIOLATED" for r in a2.values()
        )
    if "A3" in answers:
        held[2] = bool(answers["A3"]["replace"])
    if "A4" in answers and VETO in answers["A4"]["candidates"]:
        held[3] = bool(answers["A4"]["candidates"][VETO]["qualifies"])
    if "A5" in answers:
        held[4] = answers["A5"]["answer"] == "CARRIES OVER"
    if "B1" in answers:
        held[5] = bool(answers["B1"]["ET"]["diff_mean"] > 0.05)
    if "B2" in answers:
        held[6] = any(r["verdict"] == "VIOLATED" for r in answers["B2"].values())
    if "B3" in answers:
        b3 = answers["B3"]
        held[7] = (
            all(r["width_factor"] < r["combined_width_factor"] for r in b3.values())
            and b3["WT"]["verdict"] != "VIOLATED"
        )
    return [
        {"n": n, "text": text, "held": value}
        for n, (text, value) in enumerate(zip(_PREDICTIONS, held, strict=True), start=1)
    ]


def rehearsal_check(
    cfg: DictConfig,
    bound: pd.DataFrame | None,
    gate_rows: Sequence[Mapping[str, Any]],
    dice_tables: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Every number of the rehearsal that has a published counterpart, side by side.

    Args:
        cfg: The run's config (`rehearsal_check` names the published files and tolerances).
        bound: Miss rates on the part before, or None.
        gate_rows: A3's rows, or empty.
        dice_tables: Model (or VETO) -> scored scans of the part before.

    Returns:
        Columns `what, ours, published, difference, allowed, ok`.
    """
    spec = cfg.rehearsal_check
    rows: list[dict] = []

    def add(what: str, ours: float, published: float, allowed: float) -> None:
        difference = ours - published
        rows.append(
            {
                "what": what,
                "ours": ours,
                "published": published,
                "difference": difference,
                "allowed": allowed,
                "ok": bool(abs(difference) <= allowed + 1e-12),  # NaN is never ok
            }
        )

    if bound is not None:
        published = pd.concat([pd.read_csv(_resolve(p)) for p in spec.realised])
        published = published[(published["cohort"] == spec.cohort)]
        published = published[published["grid"] == "extended"]
        for row in bound.to_dict("records"):
            match = published[
                (published["model"] == row["model"])
                & (published["region"] == row["region"])
                & np.isclose(published["alpha"], row["alpha"])
                & (published["guarantee"] == row["guarantee"])
                & (published["empty"] == cfg.empty[row["region"]])
            ]
            theirs = float(match["mean_miss_rate"].iloc[0]) if len(match) == 1 else np.nan
            ours = float(row.get("miss_mean", np.nan))
            if len(match) == 1 and np.isnan(ours) and np.isnan(theirs):
                continue  # infeasible on both sides: there is no number to compare
            what = f"A1 miss {row['model']} {row['region']} {row['alpha']} {row['guarantee']}"
            add(what, ours, theirs, float(spec.miss_tolerance))
    if gate_rows:
        published = pd.read_csv(_resolve(spec.gate_table))
        match = published[
            (published["cohort"] == spec.cohort)
            & (published["rule"] == "deployed")
            & (published["target"] == "T-Dice")
        ]
        if len(match) != 1:
            raise ValueError(f"{spec.gate_table}: {len(match)} rows for the deployed gate")
        ours_d = next(r for r in gate_rows if r["gate"] == "D")
        for key in ("n_refused", "n_unusable", "n_unusable_refused", "n_usable_refused"):
            add(
                f"gate D {key}",
                float(ours_d[key]),
                float(match[key].iloc[0]),
                float(spec.gate_count_tolerance),
            )
    published = pd.read_csv(_resolve(spec.model_summary))
    published = published[published["cohort"] == spec.cohort].set_index("cand")
    for model, candidate in ((NV, "NV"), (NN, "NN"), (VETO, "VETO")):
        if model not in dice_tables:
            continue
        for region in cfg.regions:
            table = dice_tables[model]
            ours = float(patient_means(table[f"dice_{region}"], table["patient"]).mean())
            add(
                f"mean Dice {candidate} {region}",
                ours,
                float(published.at[candidate, f"dice_{region}"]),
                float(spec.dice_tolerance),
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> dict[str, Any]:
    """Checks the guards, answers every question that has its input, writes tables and summary.

    Args:
        cfg: See `configs/analysis/warsaw_apply.yaml`.

    Returns:
        The content of `summary.json`.
    """
    left_out = check_settings(cfg)
    frozen = None if cfg.rehearsal else frozen_hashes(cfg)
    tool_fits = read_tool_fits(cfg, frozen)
    scored, visits, counts = load_cohorts(cfg, left_out, frozen)

    regions = [str(r) for r in cfg.regions]
    n_boot, seed = int(cfg.n_boot), int(cfg.seed)
    before, after = scored["before"], scored["after"]
    cuts = read_json(_resolve(cfg.gate_thresholds))["predicted_dice"]
    tables: dict[str, pd.DataFrame] = {}
    answers: dict[str, Any] = {}
    not_answered: list[str] = []

    # A1 and A5 need all three published models.
    bound = None
    if before.keys() >= set(PUBLISHED):
        bound = mark_deciding(bound_table(before, cfg), float(cfg.deciding_alpha))
        tables["a1_bound"] = bound
        keys = ["model", "region", "miss_mean", "miss_ci_lo", "miss_ci_hi", "verdict"]
        answers["A1"] = bound[bound["decides"]].reindex(columns=keys).to_dict("records")
        margin = margin_cells(
            bound, [float(v) for v in cfg.margin_levels], float(cfg.margin_factor)
        )
        tables["a5_margin"] = margin
        answers["A5"] = {"answer": margin_answer(margin), "cells": margin.to_dict("records")}
    else:
        not_answered += ["A1", "A5"]

    # A2 and A3 read neurovision before surgery.
    ranges = flags = None
    gate_rows: list[dict] = []
    if NV in before:
        fits = read_json(_resolve(cfg.volume_fits))
        if before[NV].table["patient"].duplicated().any():
            raise ValueError("before surgery there must be one scan per patient")
        rows = []
        for level in (float(cfg.level), *(float(v) for v in cfg.described_levels)):
            at_level = printed_ranges(before[NV], fits, level, str(cfg.volume_fit_name), regions)
            if ranges is None:
                ranges = at_level  # the deciding level comes first
            for region in regions:
                width = width_factor(at_level[f"lo_{region}"], at_level[f"hi_{region}"])
                inside = at_level[f"in_range_{region}"].to_numpy(dtype=bool)
                row = miss_row(inside, width, round(1.0 - level, 9))
                decides = level == float(cfg.level)
                rows.append({"level": level, "region": region, **row, "decides": decides})
        tables["a2_volume_range"] = pd.DataFrame(rows)
        answers["A2"] = {r["region"]: r for r in rows if r["decides"]}

        flags = gate_flags(before[NV].table, cuts, float(cfg.entropy_cut), float(cfg.usable_dice))
        gate_rows, decision = compare_gates(flags, float(cfg.usable_refused_max))
        tables["a3_gate"] = pd.DataFrame(gate_rows)
        answers["A3"] = {**decision, "gates": gate_rows}
    else:
        not_answered += ["A2", "A3"]

    # A4: the candidates that can be built.
    candidates: dict[str, pd.DataFrame] = {}
    if NV in before and NN in before:
        candidates[VETO] = veto_table(before[NV].table, before[NN].table, regions)
    if NV in before and PP in before:
        candidates[PP] = before[PP].table
    if candidates:
        rows, decision = compare_models(
            before[NV].table,
            candidates,
            regions,
            cfg.prepost_passed_earlier_rule,
            float(cfg.no_harm_margin),
            float(cfg.tie_margin),
            n_boot,
            seed,
        )
        tables["a4_model"] = pd.DataFrame(rows)
        answers["A4"] = {**decision, "candidates": {r["model"]: r for r in rows[1:]}}
        not_answered += [f"A4:{name}" for name in (VETO, PP) if name not in candidates]
    else:
        not_answered.append("A4")

    # B1 to B3: the new model after surgery.
    if PP in after and NN in after:
        a, b = after[PP].table, after[NN].table
        rows = paired_rows(a, b, a["patient"], regions, n_boot, seed)
        tables["b1_models"] = pd.DataFrame(rows)
        answers["B1"] = {r["region"]: r for r in rows}
    else:
        not_answered.append("B1")
    after_flags = None
    if PP in after and tool_fits is not None:
        rows, after_flags = single_ranges(
            after[PP].table, tool_fits, regions, float(cfg.level), n_boot, seed
        )
        tables["b2_volume_range"] = pd.DataFrame(rows)
        answers["B2"] = {r["region"]: r for r in rows}
    else:
        not_answered.append("B2")
    if (
        PP in after
        and tool_fits is not None
        and visits["after"] is not None
        and after[PP].table["patient"].duplicated().any()  # at least one pair
    ):
        rows, pairs = change_ranges(
            after[PP].table, visits["after"], tool_fits, regions, float(cfg.level), n_boot, seed
        )
        tables["b3_change_range"] = pd.DataFrame(rows)
        tables["b3_pairs"] = pairs
        answers["B3"] = {r["region"]: r for r in rows}
    else:
        not_answered.append("B3")

    # Described, no verdict.
    accuracy = []
    for part, data in scored.items():
        models = dict(data)
        if part == "before" and VETO in candidates:
            models[VETO] = Scored(candidates[VETO], {})
        for model, one in models.items():
            for row in accuracy_rows(one, regions, n_boot, seed):
                accuracy.append({"part": part, "model": model, **row})
    tables["accuracy"] = pd.DataFrame(accuracy)
    tables["after_bound"] = bound_table(after, cfg)
    tables["after_cavity"] = pd.DataFrame(
        [{"model": m, **cavity_row(d, n_boot, seed)} for m, d in after.items()]
    )
    tables["after_gate"] = pd.DataFrame(
        [
            {"model": m, **gate_row(after[m], cuts, float(cfg.usable_dice), n_boot, seed)}
            for m in PUBLISHED
            if m in after
        ]
    )
    subgroups: list[dict] = []
    for part, by, column, label in (
        ("before", "WHO grade", "grade", str),
        ("after", "days since surgery", "days", day_group),
    ):
        if not scored[part]:
            continue
        table = visits[part]
        ids = next(iter(scored[part].values())).table.index
        if table is None or column not in table:
            groups = pd.Series("unknown", index=ids)
        else:
            groups = table.loc[ids, column].map(label)
        in_range = {"before": {NV: ranges}, "after": {PP: after_flags}}[part]
        in_range = {m: f for m, f in in_range.items() if f is not None}
        subgroups += subgroup_rows(scored[part], groups, part, by, regions, in_range)
    tables["subgroups"] = pd.DataFrame(subgroups)
    before_tables = {m: d.table for m, d in before.items()}
    if VETO in candidates:
        before_tables[VETO] = candidates[VETO]
    tables["false_cores"] = pd.DataFrame(false_core_rows(before_tables))
    if NV in before:
        tables["per_case"] = case_table(
            before[NV].table,
            regions,
            flags.join(ranges[[f"in_range_{r}" for r in regions]]),
        )
    if PP in after:
        extra = pd.DataFrame(index=after[PP].table.index)
        if after_flags is not None:
            extra = after_flags[[f"in_range_{r}" for r in regions]]
        tables["per_case_after"] = case_table(after[PP].table, regions, extra)

    summary: dict[str, Any] = {
        "protocol": _PROTOCOL,
        "registration_id": cfg.registration_id,
        "rehearsal": bool(cfg.rehearsal),
        "code": _git_sha(),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "counts": counts,
        "left_out": left_out,
        "excluded": OmegaConf.to_container(cfg.excluded),
        "answers": answers,
        "predictions": predictions(answers),
        "not_answered": not_answered,
    }
    if cfg.rehearsal and cfg.rehearsal_check is not None:
        check = rehearsal_check(cfg, bound, gate_rows, before_tables)
        tables["rehearsal_check"] = check
        failed = int((~check["ok"].astype(bool)).sum()) if len(check) else 0
        summary["rehearsal_ok"] = bool(len(check)) and failed == 0
        logger.info("rehearsal check: %d numbers compared, %d failed", len(check), failed)

    out = ensure_dir(_resolve(cfg.out_dir))
    for name, table in tables.items():
        if len(table):
            table.to_csv(out / f"{name}.csv", index=False)
    summary = _plain(summary)
    write_json(summary, out / "summary.json")  # last: its presence means the run is complete
    logger.info("wrote %s (not answered: %s)", out, not_answered)
    return summary


@hydra.main(version_base="1.3", config_path=_CONFIG_DIR, config_name="analysis/warsaw_apply")
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/warsaw_apply.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
