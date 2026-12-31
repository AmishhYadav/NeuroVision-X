"""Uneven brightness: does noticing it and removing it help? (EXPLORATORY)

Reads the tables of the runs on repaired images (`scripts/shading_fields.py`, then
`scripts/severity_ladder.py` with `shading_dir`), puts them next to the results without repair and
answers the protocol's questions. No model runs here.

Three options, each a choice per scan between the image as it is and the repaired one: `nothing`
(never repair), `all` (always repair) and `flagged` (repair a scan whose brightness field is
stronger than that of almost every clean validation scan).

Protocol: docs/research_docs/protocols/shading_protocol.md (binding; read it first).

Run:  python scripts/shading_effect.py stage=val     # makes the one choice, on validation
      python scripts/shading_effect.py stage=test    # reads with it; never changes it
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import Scored, _resolve, bootstrap, bound_rows  # noqa: E402
from scripts.warsaw_apply import (  # noqa: E402
    NN,
    NV,
    _plain,
    bound_table,
    load_unlisted,
    mcnemar_p,
)

from neurovision.inference.gatekeeper import (  # noqa: E402
    Decision,
    Thresholds,
    judge_predicted_dice,
)
from neurovision.uncertainty.volume_interval import clopper_pearson  # noqa: E402
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.utils.provenance import file_sha256, git_revision  # noqa: E402

logger = logging.getLogger(__name__)

_PROTOCOL = "docs/research_docs/protocols/shading_protocol.md"

# Amendment 1: the deployed model's twin that saw such faults in training (note 48).
TRAINED = "neurovision_heavy_aug"

NOTHING, FLAGGED, ALL = "nothing", "flagged", "all"
# The order settles a tie that the number of repaired scans does not: the more careful one first.
OPTIONS = (NOTHING, FLAGGED, ALL)

# A condition is (kind, level) of the severity ladder.
CLEAN, BIAS2, BIAS3, BIAS4 = ("none", 0), ("bias", 2), ("bias", 3), ("bias", 4)
_VAL_CONDITIONS = (CLEAN, BIAS4)
_TEST_CONDITIONS = {NV: (CLEAN, BIAS2, BIAS3, BIAS4), NN: (CLEAN, BIAS4)}

# Fixed by the protocol.
_GATE_REGIONS = ("WT", "TC")  # the regions of the gate, of a silent failure and of the 12 cells
_USABLE_DICE = 0.7  # a mask is unusable if whole tumour or core is below this
_THRESHOLD_QUANTILE = 0.98  # of the strength of the clean validation scans
_MAX_VAL_LOSS = 0.005  # Dice an option may cost on clean validation scans
_MAX_SILENT = 35  # tool rule (a): half of the 71 silent failures without repair
_MAX_PRICE = 0.01  # tool rule (b) and (c)
_CAUTION_FLAG_SHARE = 0.80  # tool rule: the check alone is worth a caution from here
_ROUNDING = 1e-12  # so that "exactly the limit" is not lost to floating point

_EXPECTED = (
    "The check fires in at least 95% of the test scans at level 4 and in fewer than half at "
    "level 2.",
    "With the chosen option silent failures at level 4 fall below 10%.",
    "At most 4 of the 12 cells are still VIOLATED.",
    "Repairing every scan costs less than 0.01 Dice for WT and TC on BraTS test as it is.",
    "The check fires in more than 10% of the SSA scans.",
)
_EXPECTED_TRAINED = (
    "At level 3 the model trained with such faults has at most half as many unusable masks as the "
    "deployed model.",
    "At level 4 at least 3 of its 6 cells are VIOLATED.",
    "At level 4 the chosen option leaves fewer unusable masks than this model.",
)


# ---------------------------------------------------------------------------
# One condition, three options
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """One model on one cohort and condition, without and with repair."""

    as_is: Scored
    repaired: Scored
    strength: pd.Series  # case id -> strength of the brightness field, in the order of the tables


def repairs(option: str, strength: pd.Series, threshold: float) -> np.ndarray:
    """Which scans an option repairs (bool, one per scan).

    Args:
        option: `"nothing"`, `"all"` or `"flagged"`.
        strength: Strength of each scan's brightness field.
        threshold: The check fires when a strength is above this.

    Raises:
        ValueError: Unknown option.
    """
    if option == NOTHING:
        return np.zeros(len(strength), dtype=bool)
    if option == ALL:
        return np.ones(len(strength), dtype=bool)
    if option == FLAGGED:
        return strength.to_numpy(dtype=float) > threshold
    raise ValueError(f"unknown option {option!r}")


def option_scored(option: str, pair: Pair, threshold: float) -> Scored:
    """The scored cohort an option would give: per scan, the row and curves of one of the two runs.

    Args:
        option: `"nothing"`, `"all"` or `"flagged"`.
        pair: The two runs on the same scans, and the strength of each scan.
        threshold: The threshold of the check.

    Returns:
        A `Scored` with the columns and regions of the run without repair.
    """
    use = repairs(option, pair.strength, threshold)
    ids = pair.as_is.table.index
    columns = pair.as_is.table.columns
    table = pd.concat([pair.as_is.table.loc[~use], pair.repaired.table.loc[ids[use], columns]]).loc[
        ids
    ]
    curves = {
        region: [
            new if taken else old
            for old, new, taken in zip(items, pair.repaired.curves[region], use, strict=True)
        ]
        for region, items in pair.as_is.curves.items()
    }
    return Scored(table, curves)


def is_unusable(table: pd.DataFrame) -> pd.Series:
    """Per scan: Dice of the whole tumour or the core is below the limit."""
    return (table[[f"dice_{r}" for r in _GATE_REGIONS]] < _USABLE_DICE).any(axis=1)


def scan_flags(table: pd.DataFrame, cuts: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    """Per scan: refused by the deployed gate, unusable mask, and silent failure.

    Args:
        table: Rows with `predicted_dice_<R>` and `dice_<R>` for WT and TC.
        cuts: The gate's predicted-Dice cut points (`Thresholds.predicted_dice`).

    Returns:
        Bool columns `refused`, `unusable` and `silent` (unusable and not refused).
    """
    refused = []
    for row in table.to_dict("records"):
        values = {r: row[f"predicted_dice_{r}"] for r in _GATE_REGIONS}
        verdict = judge_predicted_dice(values, cuts, _GATE_REGIONS, enabled=True)
        refused.append(verdict.decision == Decision.REFUSE)
    flags = pd.DataFrame({"refused": refused}, index=table.index)
    flags["unusable"] = is_unusable(table)
    flags["silent"] = flags["unusable"] & ~flags["refused"]
    return flags


def share(prefix: str, k: int, n: int) -> dict[str, float]:
    """k of n as `<prefix>share` with its Clopper-Pearson 95% interval."""
    low, high = clopper_pearson(k, n)
    return {f"{prefix}share": k / n, f"{prefix}ci_lo": low, f"{prefix}ci_hi": high}


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def ladder_folder(cfg: DictConfig, run: str, model: str, condition: tuple[str, int]) -> Path:
    """Where one scored condition of one run lies."""
    kind, level = condition
    return _resolve(cfg.scored_root) / run / model / kind / f"level{level}"


def load_ladder(cfg: DictConfig, run: str, model: str, condition: tuple[str, int]) -> Scored:
    """Reads one condition of a run made for this study.

    Args:
        cfg: See `configs/analysis/shading_effect.yaml`.
        run: Folder name under `scored_root`; `*_repaired` runs saw repaired images.
        model: Model name.
        condition: `(kind, level)`.

    Raises:
        ValueError: The run's `shard_meta.json` does not agree with its name about the repair.
    """
    folder = ladder_folder(cfg, run, model, condition)
    expected = run.endswith("_repaired")
    found = read_json(folder / "shard_meta.json").get("brightness_repaired")
    if found is not expected:
        raise ValueError(f"{folder}: brightness_repaired is {found}, expected {expected}")
    return load_unlisted(folder, [str(r) for r in cfg.regions])


def load_published_cohort(cfg: DictConfig, cohort: str) -> Scored:
    """The published results without repair of another cohort: Dice and predicted Dice.

    There are no curves (`Scored.curves` is empty): these cohorts are not asked about the bound.

    Args:
        cfg: See `configs/analysis/shading_effect.yaml`.
        cohort: A key of `cfg.cohorts`.

    Raises:
        ValueError: The two published tables do not name the same cases, each once.
    """
    spec = cfg.cohorts[cohort]
    dice = pd.read_csv(_resolve(spec.metrics)).set_index("case_id")
    dice = dice[[f"dice_{r}" for r in cfg.regions]]
    gate = pd.read_csv(_resolve(cfg.predicted_dice))
    gate = gate[gate["cohort"] == spec.gate_cohort].set_index("case_id")
    gate = gate[[f"predicted_dice_{r}" for r in _GATE_REGIONS]]
    if dice.index.has_duplicates or gate.index.has_duplicates or set(dice.index) != set(gate.index):
        raise ValueError(f"{cohort}: the case ids of the Dice and predicted-Dice tables differ")
    table = dice.join(gate).sort_index()
    table["patient"] = table.index
    return Scored(table, {})


def read_strength(cfg: DictConfig, split: str) -> pd.DataFrame:
    """`strength.csv` of one split (`val`, `test` or a cohort)."""
    return pd.read_csv(_resolve(cfg.fields_root) / split / "strength.csv")


def make_pair(
    as_is: Scored,
    repaired: Scored,
    strengths: pd.DataFrame,
    condition: tuple[str, int],
    name: str,
) -> Pair:
    """Puts the two runs of one condition together with the strength of every scan.

    Args:
        as_is: The run without repair.
        repaired: The run on repaired images.
        strengths: The split's `strength.csv`.
        condition: `(kind, level)`.
        name: What is compared, for the error message.

    Raises:
        ValueError: The two runs or the strength table do not name the same cases.
    """
    kind, level = condition
    rows = strengths[(strengths["kind"] == kind) & (strengths["level"] == level)]
    strength = rows.set_index("case_id")["strength"]
    ids = as_is.table.index
    if list(ids) != list(repaired.table.index):
        raise ValueError(f"{name}: the case ids without and with repair differ")
    if strength.index.has_duplicates or set(strength.index) != set(ids):
        raise ValueError(f"{name}: the case ids of strength.csv differ from the scored ones")
    return Pair(as_is, repaired, strength.loc[ids])


def load_validation(cfg: DictConfig) -> dict[tuple[str, int], Pair]:
    """Condition -> the two validation runs of the deployed model."""
    strengths = read_strength(cfg, "val")
    return {
        condition: make_pair(
            load_ladder(cfg, "val_as_is", NV, condition),
            load_ladder(cfg, "val_repaired", NV, condition),
            strengths,
            condition,
            f"val {condition}",
        )
        for condition in _VAL_CONDITIONS
    }


def load_reading(cfg: DictConfig) -> dict[tuple[str, str, tuple[str, int]], Pair]:
    """`(cohort, model, condition)` -> the pair, for BraTS test and the four other cohorts."""
    pairs = {}
    strengths = read_strength(cfg, "test")
    for model, conditions in _TEST_CONDITIONS.items():
        for condition in conditions:
            kind, level = condition
            published = _resolve(cfg.published_test[model]) / kind / f"level{level}"
            pairs["test", model, condition] = make_pair(
                load_unlisted(published, [str(r) for r in cfg.regions]),
                load_ladder(cfg, "test_repaired", model, condition),
                strengths,
                condition,
                f"test {model} {condition}",
            )
    for cohort in cfg.cohorts:
        pairs[str(cohort), NV, CLEAN] = make_pair(
            load_published_cohort(cfg, cohort),
            load_ladder(cfg, f"{cohort}_repaired", NV, CLEAN),
            read_strength(cfg, cohort),
            CLEAN,
            str(cohort),
        )
    return pairs


def gate_cuts(cfg: DictConfig) -> dict[str, tuple[float, float]]:
    """The deployed gate's predicted-Dice cut points."""
    return Thresholds.from_dict(read_json(_resolve(cfg.gate_thresholds))).predicted_dice


# ---------------------------------------------------------------------------
# Step 1: the one choice, on validation
# ---------------------------------------------------------------------------


def validation_table(
    pairs: Mapping[tuple[str, int], Pair],
    threshold: float,
    cuts: Mapping[str, tuple[float, float]],
    regions: Sequence[str],
) -> pd.DataFrame:
    """One row per option: silent failures, Dice on the clean scans, repaired scans, eligibility.

    Args:
        pairs: Output of `load_validation`.
        threshold: The threshold of the check.
        cuts: The gate's cut points.
        regions: Regions whose Dice an option may not lower by more than the limit.
    """
    rows = []
    for option in OPTIONS:
        clean = option_scored(option, pairs[CLEAN], threshold).table
        shaded = option_scored(option, pairs[BIAS4], threshold).table
        row: dict[str, Any] = {
            "option": option,
            "n": len(clean),
            "silent_level0": int(scan_flags(clean, cuts)["silent"].sum()),
            "silent_level4": int(scan_flags(shaded, cuts)["silent"].sum()),
        }
        row["silent_sum"] = row["silent_level0"] + row["silent_level4"]
        for region in regions:
            before = pairs[CLEAN].as_is.table[f"dice_{region}"].mean()
            row[f"dice_{region}"] = clean[f"dice_{region}"].mean()
            row[f"diff_{region}"] = row[f"dice_{region}"] - before
        row["repaired_level0"] = int(repairs(option, pairs[CLEAN].strength, threshold).sum())
        row["repaired_level4"] = int(repairs(option, pairs[BIAS4].strength, threshold).sum())
        row["repaired"] = row["repaired_level0"] + row["repaired_level4"]
        row["eligible"] = all(row[f"diff_{r}"] >= -_MAX_VAL_LOSS - _ROUNDING for r in regions)
        rows.append(row)
    return pd.DataFrame(rows)


def choose_option(table: pd.DataFrame) -> str:
    """The protocol's rule: fewest silent failures among the eligible; tie: fewer repaired scans.

    Args:
        table: Columns `option`, `eligible`, `silent_sum`, `repaired`, rows in the order of
            `OPTIONS`.
    """
    eligible = table[table["eligible"]].to_dict("records")
    # min keeps the first of equal rows, so a full tie goes to the earlier option.
    return min(eligible, key=lambda row: (row["silent_sum"], row["repaired"]))["option"]


def run_validation(cfg: DictConfig) -> dict[str, Any]:
    """Step 1: sets the threshold, chooses the option and writes `choice.json`.

    Args:
        cfg: See `configs/analysis/shading_effect.yaml`.

    Returns:
        The content of `choice.json`.

    Raises:
        ValueError: The choice was made before and `overwrite` is false, or an input is wrong.
    """
    out = _resolve(cfg.out_dir)
    if (out / "choice.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} already holds a choice; set overwrite=true")
    pairs = load_validation(cfg)
    threshold = float(np.quantile(pairs[CLEAN].strength.to_numpy(float), _THRESHOLD_QUANTILE))
    table = validation_table(pairs, threshold, gate_cuts(cfg), [str(r) for r in cfg.regions])
    chosen = choose_option(table)
    table["chosen"] = table["option"] == chosen

    inputs = [_resolve(cfg.fields_root) / "val" / "strength.csv", _resolve(cfg.gate_thresholds)]
    for run in ("val_as_is", "val_repaired"):
        inputs += [ladder_folder(cfg, run, NV, c) / "per_case.csv" for c in _VAL_CONDITIONS]
    code, modified = git_revision(REPO_ROOT)
    choice = _plain(
        {
            "protocol": _PROTOCOL,
            "label": "exploratory",
            "code": code,
            "code_modified": modified,
            "threshold": threshold,
            "quantile": _THRESHOLD_QUANTILE,
            "n_validation": len(pairs[CLEAN].strength),
            "chosen": chosen,
            "table": table.to_dict("records"),
            # Paths inside the repository are written relative to it, so the file can be committed.
            "input_sha256": {
                str(p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p): file_sha256(p)
                for p in inputs
            },
        }
    )
    ensure_dir(out)
    table.to_csv(out / "validation.csv", index=False)
    write_json(choice, out / "choice.json")
    logger.info("chosen: %s (threshold %.4f)", chosen, threshold)
    return choice


# ---------------------------------------------------------------------------
# Step 2: one reading, with the chosen option
# ---------------------------------------------------------------------------


def check_published(cells: pd.DataFrame, cfg: DictConfig) -> None:
    """Without repair, the 12 published CRC cells (WT and TC) must come out again.

    Args:
        cells: `bound_table` of option `nothing` at bias level 4, both models.
        cfg: See `configs/analysis/shading_effect.yaml`.

    Raises:
        ValueError: There are not 12 cells on both sides, or a value or verdict differs.
    """
    published = pd.read_csv(_resolve(cfg.published_bound))
    published = published[
        (published["quantity"] == "realised_risk")
        & (published["kind"] == BIAS4[0])
        & (published["level_index"] == BIAS4[1])
        & (published["method"] == "crc_v2")
        & published["region"].isin(_GATE_REGIONS)
        & published["model"].isin(list(_TEST_CONDITIONS))
    ]
    ours = cells[(cells["guarantee"] == "crc") & cells["region"].isin(_GATE_REGIONS)]
    keys = ["model", "region", "alpha"]
    both = ours.merge(published[[*keys, "value", "verdict"]], on=keys, suffixes=("", "_published"))
    if not len(ours) == len(published) == len(both) == 12:
        raise ValueError(
            f"expected the 12 published cells; computed {len(ours)}, published {len(published)}, "
            f"matched {len(both)}"
        )
    # A missing value (no threshold) compares False, so it counts as not reproduced.
    same = ((both["miss_mean"] - both["value"]).abs() <= 1e-6) & (
        both["verdict"] == both["verdict_published"]
    )
    if not same.all():
        raise ValueError(
            "published cells are not reproduced:\n"
            + both.loc[
                ~same, [*keys, "miss_mean", "value", "verdict", "verdict_published"]
            ].to_string(index=False)
        )


def bound_by_option(options: Mapping[tuple, Mapping[str, Scored]], cfg: DictConfig) -> pd.DataFrame:
    """Question 1: the miss-rate bound at bias level 4, both models, for every option.

    Option `nothing` comes first and is checked against the published cells before anything else.
    """
    parts = []
    for option in OPTIONS:
        data = {model: options["test", model, BIAS4][option] for model in _TEST_CONDITIONS}
        table = bound_table(data, cfg)
        if option == NOTHING:
            check_published(table, cfg)
        parts.append(table.assign(option=option))
    return pd.concat(parts, ignore_index=True)


def count_cells(bound: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per option, of the 12 cells: how many VIOLATED, how many with the mean at or below."""
    cells = bound[(bound["guarantee"] == "crc") & bound["region"].isin(_GATE_REGIONS)]
    return {
        option: {
            "cells": len(part),
            "violated": int((part["verdict"] == "VIOLATED").sum()),
            "mean_at_or_below": int((part["miss_mean"] <= part["alpha"]).sum()),
        }
        for option, part in ((o, cells[cells["option"] == o]) for o in OPTIONS)
    }


def silent_table(
    options: Mapping[tuple, Mapping[str, Scored]], cuts: Mapping[str, tuple[float, float]]
) -> pd.DataFrame:
    """Question 2: silent failures of the deployed model on BraTS test, per level and option."""
    rows = []
    for condition in _TEST_CONDITIONS[NV]:
        scored = options["test", NV, condition]
        before = scan_flags(scored[NOTHING].table, cuts)["silent"].to_numpy()
        for option in OPTIONS:
            flags = scan_flags(scored[option].table, cuts)
            n, silent = len(flags), int(flags["silent"].sum())
            rows.append(
                {
                    "kind": condition[0],
                    "level": condition[1],
                    "option": option,
                    "n": n,
                    "refused": int(flags["refused"].sum()),
                    "unusable": int(flags["unusable"].sum()),
                    "silent": silent,
                    **share("silent_", silent, n),
                    "mcnemar_p": mcnemar_p(flags["silent"].to_numpy(), before),
                }
            )
    return pd.DataFrame(rows)


def price_table(
    options: Mapping[tuple, Mapping[str, Scored]],
    cuts: Mapping[str, tuple[float, float]],
    cfg: DictConfig,
) -> pd.DataFrame:
    """Question 3: what an option does to scans as they are (option minus `nothing`, paired)."""
    rows = []
    for (cohort, model, condition), scored in options.items():
        if condition != CLEAN:
            continue
        before = scored[NOTHING].table
        silent_before = int(scan_flags(before, cuts)["silent"].sum())
        for option in OPTIONS:
            after = scored[option].table
            silent_after = int(scan_flags(after, cuts)["silent"].sum())
            for region in cfg.regions:
                change = after[f"dice_{region}"] - before[f"dice_{region}"]
                # Every scan is its own patient in these cohorts.
                estimate = bootstrap(change, int(cfg.n_boot), int(cfg.seed))
                rows.append(
                    {
                        "cohort": cohort,
                        "model": model,
                        "region": region,
                        "option": option,
                        **estimate.row("diff_"),
                        "silent_option": silent_after,
                        "silent_nothing": silent_before,
                    }
                )
    return pd.DataFrame(rows)


def check_table(
    pairs: Mapping[tuple, Pair], threshold: float, cuts: Mapping[str, tuple[float, float]]
) -> pd.DataFrame:
    """Question 4: the check alone, per cohort and condition, for the deployed model.

    `silent` counts the silent failures without any repair, `silent_flagged` those of them the
    check flags.
    """
    rows = []
    for (cohort, model, condition), pair in pairs.items():
        if model != NV:  # the check reads the image only; the failures are the deployed model's
            continue
        flagged = repairs(FLAGGED, pair.strength, threshold)
        silent = scan_flags(pair.as_is.table, cuts)["silent"].to_numpy()
        n, k = len(flagged), int(flagged.sum())
        n_silent, n_both = int(silent.sum()), int((silent & flagged).sum())
        rows.append(
            {
                "cohort": cohort,
                "kind": condition[0],
                "level": condition[1],
                "n": n,
                "flagged": k,
                **share("flagged_", k, n),
                "silent": n_silent,
                "silent_flagged": n_both,
                "silent_flagged_share": n_both / n_silent if n_silent else np.nan,
            }
        )
    return pd.DataFrame(rows)


def accuracy_table(
    options: Mapping[tuple, Mapping[str, Scored]], regions: Sequence[str]
) -> pd.DataFrame:
    """Mean Dice per cohort, model, condition, option and region."""
    return pd.DataFrame(
        [
            {
                "cohort": cohort,
                "model": model,
                "kind": condition[0],
                "level": condition[1],
                "option": option,
                "region": region,
                "n": len(data.table),
                "dice_mean": data.table[f"dice_{region}"].mean(),
            }
            for (cohort, model, condition), scored in options.items()
            for option, data in scored.items()
            for region in regions
        ]
    )


def trained_table(
    options: Mapping[tuple, Mapping[str, Scored]], chosen: str, cfg: DictConfig
) -> pd.DataFrame:
    """Question 5a: unusable masks on BraTS test, per level, on the same scans.

    Args:
        options: The deployed model's scored options.
        chosen: The option chosen on validation.
        cfg: See `configs/analysis/shading_effect.yaml`.

    Returns:
        Counts for the deployed model (`deployed`), the model trained with such faults (`trained`)
        and the deployed model with the chosen option (`option`), and the exact McNemar p of
        `trained` against each of the two others.
    """
    rows = []
    for condition in _TEST_CONDITIONS[NV]:
        if condition == CLEAN:  # the protocol: its saved results
            table = pd.read_csv(_resolve(cfg.trained.clean_metrics)).set_index("case_id")
        else:
            table = load_ladder(cfg, "test_trained", TRAINED, condition).table
        deployed = options["test", NV, condition]
        ids = deployed[NOTHING].table.index
        if table.index.has_duplicates or set(table.index) != set(ids):
            raise ValueError(
                f"{TRAINED} {condition}: the case ids differ from the deployed model's"
            )
        trained = is_unusable(table.loc[ids]).to_numpy()
        before = is_unusable(deployed[NOTHING].table).to_numpy()
        after = is_unusable(deployed[chosen].table).to_numpy()
        rows.append(
            {
                "kind": condition[0],
                "level": condition[1],
                "n": len(ids),
                "deployed": int(before.sum()),
                "trained": int(trained.sum()),
                "option": int(after.sum()),
                "p_against_deployed": mcnemar_p(trained, before),
                "p_against_option": mcnemar_p(trained, after),
            }
        )
    return pd.DataFrame(rows)


def trained_bound(cfg: DictConfig) -> pd.DataFrame:
    """Question 5b: that model's miss rate at its own frozen thresholds, bias level 4."""
    fits = pd.read_csv(_resolve(cfg.trained.conformal_fits))
    fits = fits[(fits["model"] == TRAINED) & (fits["grid"] == "extended")]
    rows = bound_rows(
        load_ladder(cfg, "test_trained", TRAINED, BIAS4),
        fits,
        [float(a) for a in cfg.alphas],
        dict(cfg.empty),
        int(cfg.n_boot),
        int(cfg.seed),
    )
    return pd.DataFrame(rows).assign(model=TRAINED)


def read_trained(masks: pd.DataFrame, bound: pd.DataFrame) -> dict[str, Any]:
    """Question 5 in one block: counts, the amendment's rule and its three expectations."""
    cells = bound[(bound["guarantee"] == "crc") & bound["region"].isin(_GATE_REGIONS)]
    violated = int((cells["verdict"] == "VIOLATED").sum())
    at = masks.set_index(["kind", "level"])
    three, four = at.loc[BIAS3], at.loc[BIAS4]
    met = (
        three["trained"] <= three["deployed"] / 2,
        violated >= 3,
        four["option"] < four["trained"],
    )
    return {
        "masks": masks.to_dict("records"),
        "cells": len(cells),
        "violated": violated,
        "mean_at_or_below": int((cells["miss_mean"] <= cells["alpha"]).sum()),
        "training_is_a_way": bool(four["trained"] <= four["deployed"] / 2),
        "expectations": [
            {"text": text, "met": bool(ok)} for text, ok in zip(_EXPECTED_TRAINED, met, strict=True)
        ],
    }


def tool_rule(
    chosen: str,
    silent_level4: int,
    dice_lower_limits: Sequence[float],
    cohort_changes: Sequence[float],
    flagged_share: float,
) -> dict[str, Any]:
    """The protocol's rule for what goes into the tool (all numbers of the deployed model).

    Args:
        chosen: The option chosen on validation.
        silent_level4: Silent failures of that option on BraTS test at bias level 4.
        dice_lower_limits: Lower 95% limit of its Dice change on test as it is, per region.
        cohort_changes: Its mean Dice change for WT and TC in each of the other cohorts.
        flagged_share: Share of the test scans at level 4 that the check flags.
    """
    # Doing nothing cannot lower the silent failures, whatever their number.
    fewer_silent = chosen != NOTHING and silent_level4 <= _MAX_SILENT
    harmless_on_test = all(low > -_MAX_PRICE for low in dice_lower_limits)
    harmless_elsewhere = all(c >= -_MAX_PRICE - _ROUNDING for c in cohort_changes)
    if fewer_silent and harmless_on_test and harmless_elsewhere:
        action = "use the option"
    elif fewer_silent or flagged_share >= _CAUTION_FLAG_SHARE:
        action = "check only, as a caution"
    else:
        action = "nothing changes"
    return {
        "silent_at_most_35_at_level4": bool(fewer_silent),
        "test_interval_above_minus_0.01": bool(harmless_on_test),
        "no_cohort_falls_more_than_0.01": bool(harmless_elsewhere),
        "flagged_share_level4": flagged_share,
        "action": action,
    }


def expectations(
    chosen: str,
    silent: pd.DataFrame,
    cells: Mapping[str, Mapping[str, int]],
    price: pd.DataFrame,
    check: pd.DataFrame,
) -> list[dict]:
    """The protocol's five expectations, each with whether it was met and what was seen.

    Args:
        chosen: The option chosen on validation.
        silent: `silent.csv`.
        cells: Output of `count_cells`.
        price: `price.csv`.
        check: `check.csv`.
    """
    flagged = check.set_index(["cohort", "kind", "level"])["flagged_share"]
    level4, level2 = float(flagged["test", *BIAS4]), float(flagged["test", *BIAS2])
    at4 = silent[(silent["level"] == BIAS4[1]) & (silent["option"] == chosen)]
    silent_share = float(at4["silent_share"].iloc[0])
    violated = cells[chosen]["violated"]
    repaired_all = price[
        (price["cohort"] == "test") & (price["model"] == NV) & (price["option"] == ALL)
    ].set_index("region")["diff_mean"]
    change = {r: float(repaired_all[r]) for r in _GATE_REGIONS}
    ssa = float(flagged["ssa", *CLEAN])
    seen = [
        (level4 >= 0.95 and level2 < 0.50, {"level4": level4, "level2": level2}),
        (silent_share < 0.10, silent_share),
        (violated <= 4, violated),
        (all(v > -0.01 for v in change.values()), change),
        (ssa > 0.10, ssa),
    ]
    return [
        {"text": text, "met": bool(met), "value": value}
        for text, (met, value) in zip(_EXPECTED, seen, strict=True)
    ]


def run_reading(cfg: DictConfig) -> dict[str, Any]:
    """Step 2: reads test and the four cohorts with the choice of step 1, which it never changes.

    Args:
        cfg: See `configs/analysis/shading_effect.yaml`.

    Returns:
        The content of `summary.json`.

    Raises:
        FileNotFoundError: There is no `choice.json`.
        ValueError: A finished reading exists and `overwrite` is false, an input is wrong, or the
            published cells are not reproduced.
    """
    out = _resolve(cfg.out_dir)
    if not (out / "choice.json").is_file():
        raise FileNotFoundError(f"no {cfg.out_dir}/choice.json: run stage=val first")
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} already holds a finished reading; set overwrite=true")
    choice = read_json(out / "choice.json")
    chosen, threshold = str(choice["chosen"]), float(choice["threshold"])
    regions = [str(r) for r in cfg.regions]
    cuts = gate_cuts(cfg)
    pairs = load_reading(cfg)
    options = {
        key: {option: option_scored(option, pair, threshold) for option in OPTIONS}
        for key, pair in pairs.items()
    }

    bound = bound_by_option(options, cfg)
    silent = silent_table(options, cuts)
    price = price_table(options, cuts, cfg)
    check = check_table(pairs, threshold, cuts)
    accuracy = accuracy_table(options, regions)
    trained_masks, trained_cells = trained_table(options, chosen, cfg), trained_bound(cfg)
    for table in (bound, silent, price, accuracy):
        table["chosen"] = table["option"] == chosen

    cells = count_cells(bound)
    at4 = silent[(silent["level"] == BIAS4[1]) & (silent["option"] == chosen)]
    ours = price[(price["model"] == NV) & (price["option"] == chosen)]
    on_test = ours[ours["cohort"] == "test"]
    elsewhere = ours[(ours["cohort"] != "test") & ours["region"].isin(_GATE_REGIONS)]
    flagged = check.set_index(["cohort", "kind", "level"])["flagged_share"]
    rule = tool_rule(
        chosen,
        int(at4["silent"].iloc[0]),
        on_test["diff_ci_lo"].tolist(),
        elsewhere["diff_mean"].tolist(),
        float(flagged["test", *BIAS4]),
    )

    code, modified = git_revision(REPO_ROOT)
    summary = _plain(
        {
            "protocol": _PROTOCOL,
            "label": "exploratory",
            "code": code,
            "code_modified": modified,
            "choice": choice,
            "answers": {
                "q1_cells": cells,
                "q2_silent": silent.to_dict("records"),
                "q3_price": price.to_dict("records"),
                "q4_check": check.to_dict("records"),
                "q5_trained": read_trained(trained_masks, trained_cells),
            },
            "tool_rule": rule,
            "expectations": expectations(chosen, silent, cells, price, check),
        }
    )
    tables = {
        "bound": bound,
        "silent": silent,
        "price": price,
        "check": check,
        "accuracy": accuracy,
        "trained": trained_masks,
        "trained_bound": trained_cells,
    }
    (out / "summary.json").unlink(missing_ok=True)  # an overwritten run is incomplete until the end
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    write_json(summary, out / "summary.json")  # last: its presence means the run is complete
    logger.info("wrote %s (option %s; tool: %s)", out, chosen, rule["action"])
    return summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> dict[str, Any]:
    """Runs the stage named by `cfg.stage` (`val` or `test`).

    Raises:
        ValueError: Unknown stage.
    """
    stages = {"val": run_validation, "test": run_reading}
    if cfg.stage not in stages:
        raise ValueError(f"stage must be val or test, not {cfg.stage!r}")
    return stages[cfg.stage](cfg)


@hydra.main(
    version_base="1.3",
    config_path=str(REPO_ROOT / "configs"),
    config_name="analysis/shading_effect",
)
def main(cfg: DictConfig) -> None:
    """Runs one stage per `configs/analysis/shading_effect.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
