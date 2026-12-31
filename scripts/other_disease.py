"""Another disease: what the glioma models do with brain metastases (EXPLORATORY).

Reads what scripts/severity_ladder.py saved for the metastasis cohort with three frozen models and
answers the protocol's main question and questions 1 to 7. No inference, no network.

Protocol: docs/research_docs/protocols/other_disease_protocol.md (binding; read it first).

Run:  python scripts/other_disease.py
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import (  # noqa: E402
    Scored,
    _resolve,
    accuracy_rows,
    load_scored,
    paired_rows,
    size_rows,
)
from scripts.hospital_studies_score import gate_reading  # noqa: E402
from scripts.margin_check import draw_orders  # noqa: E402
from scripts.warsaw_apply import (  # noqa: E402
    NN,
    NV,
    PUBLISHED,
    _plain,
    bound_table,
    case_table,
    gate_flags,
    margin_cells,
    mark_deciding,
    miss_row,
    printed_ranges,
)

from neurovision.inference.gatekeeper import Thresholds, judge_predicted_dice  # noqa: E402
from neurovision.uncertainty.conformal import CaseLossCurve, load_curves_npz  # noqa: E402
from neurovision.uncertainty.e_value import e_value  # noqa: E402
from neurovision.uncertainty.volume_interval import clopper_pearson, width_factor  # noqa: E402
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.utils.provenance import git_revision  # noqa: E402

logger = logging.getLogger(__name__)

_PROTOCOL = "docs/research_docs/protocols/other_disease_protocol.md"
_VOXELS_PER_CM3 = 1000.0  # voxels are 1 mm3, so this is also voxels per mL
_DECIDING = ("WT", "TC")
_FLAGS = ("found", "found_raw", "half_covered", "in_any_tumour")
_LESION_COLUMNS = ("case_id", "voxels", "diameter_mm", *_FLAGS)
_TOUCHING = np.ones((3, 3, 3))  # 26-connected: corners count as neighbours
_EXPECTED = (
    "At least 5 of the 6 deciding cells are VIOLATED.",
    "Size explains more than half of the excess for the tumour core of the deployed model.",
    "Half the level brings the miss rate under the promise in at most 3 of the 6 deciding cells.",
    "Ten outlined cases sound the alarm for the tumour core in at least 80% of the choices, for "
    "each model.",
    "The volume range for whole tumour fails.",
    "The deployed gate refuses fewer than 25% of the patients, and more than 15% of all patients "
    "are silent failures.",
    "The tool finds fewer than a quarter of the metastases under 5 mm and at least nine in ten "
    "over 10 mm.",
)


# ---------------------------------------------------------------------------
# Input and the four checks
# ---------------------------------------------------------------------------


def frozen_hashes(cfg: DictConfig) -> dict[str, str]:
    """Model -> SHA-256 of its frozen weights, from the committed manifest.

    Raises:
        ValueError: The manifest has no line for a model's weights.
    """
    lines = _resolve(cfg.checkpoint_manifest).read_text().splitlines()
    listed = {path.strip(): sha for sha, path in (ln.split(None, 1) for ln in lines if ln.strip())}
    missing = [m for m in PUBLISHED if cfg.checkpoints[m] not in listed]
    if missing:
        raise ValueError(f"{cfg.checkpoint_manifest} has no line for the weights of {missing}")
    return {m: listed[cfg.checkpoints[m]] for m in PUBLISHED}


def load_inputs(cfg: DictConfig) -> tuple[dict[str, Scored], pd.DataFrame, list[dict]]:
    """Runs the four checks and reads the scored cohort, before anything is computed.

    Args:
        cfg: See `configs/analysis/other_disease.yaml`.

    Returns:
        `(scored, patients, left_out)`: model -> scored patients; the archive's table of the kept
        patients; `{id, reason}` of those the preparation left out.

    Raises:
        ValueError: `out_dir` holds a finished run, the three models and the preparation do not
            name the same patients, the weights are not the frozen ones, or a reference volume
            disagrees with the archive's table.
    """
    if (_resolve(cfg.out_dir) / "summary.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} already holds a finished run; set overwrite=true")

    prepared = pd.read_csv(_resolve(cfg.prepared), dtype=str, keep_default_na=False)
    kept = set(prepared.loc[prepared["reason"] == "", "id"])
    left_out = prepared.loc[prepared["reason"] != "", ["id", "reason"]].to_dict("records")
    folders = {m: _resolve(cfg.scored_root) / m / "none" / "level0" for m in PUBLISHED}
    for model, folder in folders.items():
        got = set(pd.read_csv(folder / "per_case.csv")["case_id"].astype(str))
        if got != kept:
            raise ValueError(
                f"{model}: not the kept patients; missing {sorted(kept - got)[:5]}, "
                f"extra {sorted(got - kept)[:5]}"
            )
    frozen = frozen_hashes(cfg)
    for model, folder in folders.items():
        used = read_json(folder / "shard_meta.json").get("checkpoint_sha256")
        if used != frozen[model]:
            raise ValueError(f"{model}: scored with weights {used}, not the frozen ones")

    patients = pd.read_csv(_resolve(cfg.patients)).set_index("id")
    patients["patient"] = patients.index
    # The mask's labels: 1 necrosis, 2 oedema, 3 enhancing (load_scored adds them per region).
    for label, column in ((1, "necrosis_ml"), (2, "oedema_ml"), (3, "enhancing_ml")):
        patients[f"voxels_label{label}"] = (1000 * patients[column]).round()
    regions = [str(r) for r in cfg.regions]
    scored = {
        m: load_scored(f, patients, regions, float(cfg.reference_slack)) for m, f in folders.items()
    }
    return scored, patients.loc[sorted(kept)], left_out


# ---------------------------------------------------------------------------
# Question 1: disease or size?
# ---------------------------------------------------------------------------


def miss_at(curves: Sequence[CaseLossCurve], threshold: float, empty: str) -> np.ndarray:
    """Each patient's miss rate at one threshold of the curves' grid.

    Args:
        curves: One curve per patient.
        threshold: A value of the grid (the nearest point is read).
        empty: `"exclude"` (NaN for an empty reference) or `"zero"`.
    """
    at = int(np.argmin(np.abs(np.asarray(curves[0].thresholds) - threshold)))
    return np.stack([c.miss_rate_with(empty) for c in curves])[:, at]


def group_means(
    size: np.ndarray, miss: np.ndarray, edges: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Mean miss rate and number of patients in each size group.

    Args:
        size: Reference volume per patient, cm3. An empty reference belongs to no group.
        miss: Miss rate per patient.
        edges: Lower ends of the groups; a group includes its lower end.

    Returns:
        `(means, counts)`, one entry per group; the mean of an empty group is NaN.
    """
    means, counts = [], []
    for low, high in zip(edges, [*edges[1:], np.inf], strict=True):
        inside = (size > 0) & (size >= low) & (size < high)
        counts.append(int(inside.sum()))
        means.append(float(miss[inside].mean()) if inside.any() else np.nan)
    return np.array(means), np.array(counts)


def size_share(
    size_mets: np.ndarray,
    miss_mets: np.ndarray,
    size_brats: np.ndarray,
    miss_brats: np.ndarray,
    edges: Sequence[float],
) -> dict[str, Any]:
    """How much of the excess miss rate over BraTS test disappears with BraTS's size mix.

    Only size groups with a patient in both cohorts count. `reweighted` is the mean miss rate the
    metastases would have if their tumours were as large as those of BraTS test.

    Args:
        size_mets: Reference volume per metastasis patient, cm3.
        miss_mets: Their miss rates.
        size_brats: Reference volume per BraTS test patient, cm3.
        miss_brats: Their miss rates.
        edges: Lower ends of the size groups, cm3.

    Returns:
        `observed, brats, reweighted, explained` (NaN if there is no excess), the numbers of
        patients used, the smallest metastasis group and the lower ends of the groups used.
    """
    mets_mean, mets_n = group_means(size_mets, miss_mets, edges)
    brats_mean, brats_n = group_means(size_brats, miss_brats, edges)
    used = (mets_n > 0) & (brats_n > 0)
    observed = brats = reweighted = explained = np.nan
    if used.any():
        observed = float(np.average(mets_mean[used], weights=mets_n[used]))
        brats = float(np.average(brats_mean[used], weights=brats_n[used]))
        reweighted = float(np.average(mets_mean[used], weights=brats_n[used]))
        if observed > brats:
            explained = (observed - reweighted) / (observed - brats)
    return {
        "observed": observed,
        "brats": brats,
        "reweighted": reweighted,
        "explained": explained,
        "n_mets": int(mets_n[used].sum()),
        "n_brats": int(brats_n[used].sum()),
        "smallest_group_mets": int(mets_n[used].min()) if used.any() else 0,
        "groups_used": " ".join(f"{e:g}" for e, u in zip(edges, used, strict=True) if u),
    }


def model_fits(cfg: DictConfig, model: str) -> pd.DataFrame:
    """One model's frozen thresholds on the published grid."""
    fits = pd.read_csv(_resolve(cfg.conformal_fits[model]))
    return fits[(fits["model"] == model) & (fits["grid"] == "extended")]


def disease_or_size(
    scored: Mapping[str, Scored], cfg: DictConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Question 1: `by_size` (both cohorts, by size group) and `size_share` (one row per cell)."""
    alpha, edges = float(cfg.deciding_alpha), [float(e) for e in cfg.size_edges_cm3]
    by_size, shares = [], []
    for model, data in scored.items():
        fits = model_fits(cfg, model)
        brats = load_curves_npz(_resolve(cfg.brats_test[model]), list(_DECIDING))
        cohorts = {
            "mets": ({r: data.curves[r] for r in _DECIDING}, data.table["patient"].tolist()),
            "brats_test": (brats, [c.case_id for c in brats[_DECIDING[0]]]),
        }
        thresholds: dict[str, float] = {}
        for cohort, (curves, patients) in cohorts.items():
            for row in size_rows(
                curves, patients, fits, alpha, dict(cfg.empty), edges,
                int(cfg.n_boot), int(cfg.seed),
            ):  # fmt: skip
                thresholds[row["region"]] = row["threshold"]
                by_size.append({"model": model, "cohort": cohort, **row})
        for region in _DECIDING:
            arrays = []
            for curves, _ in cohorts.values():
                size = np.array([c.gt_voxels for c in curves[region]]) / _VOXELS_PER_CM3
                arrays += [size, miss_at(curves[region], thresholds[region], "exclude")]
            shares.append({"model": model, "region": region, **size_share(*arrays, edges)})
    return pd.DataFrame(by_size), pd.DataFrame(shares)


# ---------------------------------------------------------------------------
# Question 3: ten outlined cases
# ---------------------------------------------------------------------------


def alarm_share(
    miss: np.ndarray, k: int, draws: int, level: float, n_bets: int, limit: float, seed: int
) -> float:
    """Share of random choices of k patients whose evidence reaches the alarm limit.

    Args:
        miss: Miss rate of every patient at the margin threshold.
        k: Number of outlined patients.
        draws: Number of random choices.
        level: Promised mean miss rate.
        n_bets: See `e_value`.
        limit: E-value from which the alarm sounds.
        seed: The same seed and number of patients give the same choices, so all models are
            compared on the same patients.

    Raises:
        ValueError: There are fewer than k patients.
    """
    if len(miss) < k:
        raise ValueError(f"{len(miss)} patients, but {k} must be outlined")
    orders = draw_orders(len(miss), draws, np.random.default_rng(seed))
    return float((e_value(miss[orders[:, :k]], level, n_bets) >= limit).mean())


def alarm_table(scored: Mapping[str, Scored], bound: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Question 3: the CRC threshold of level / 2, checked on k patients, per model and region."""
    spec = cfg.alarm
    rows = []
    for region in _DECIDING:
        for model, data in scored.items():
            cell = bound[
                (bound["model"] == model)
                & (bound["region"] == region)
                & (bound["guarantee"] == "crc")
                & np.isclose(bound["alpha"], float(spec.level) / 2)
            ]
            if len(cell) != 1:
                raise ValueError(f"{model}/{region}: no CRC cell at level / 2; check alphas")
            row = {"model": model, "region": region, "k": int(spec.k)}
            if cell["verdict"].iloc[0] == "infeasible":
                rows.append(row)
                continue
            threshold = float(cell["threshold"].iloc[0])
            miss = miss_at(data.curves[region], threshold, str(cfg.empty[region]))
            miss = miss[~np.isnan(miss)]
            share = alarm_share(
                miss,
                int(spec.k),
                int(spec.draws),
                float(spec.level),
                int(spec.n_bets),
                float(spec.limit),
                int(cfg.seed),
            )
            row |= {"threshold": threshold, "n_patients": len(miss)}
            rows.append({**row, "alarm_share": share, "mean_miss": float(miss.mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Questions 4 and 5: the volume range and the gate
# ---------------------------------------------------------------------------


def volume_table(data: Scored, cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Question 4: the printed volume range of the deployed model.

    Returns:
        One row per region, and per patient `lo_<R>`, `hi_<R>`, `in_range_<R>`.
    """
    regions, level = [str(r) for r in cfg.regions], float(cfg.level)
    fits = read_json(_resolve(cfg.volume_fits))
    ranges = printed_ranges(data, fits, level, str(cfg.volume_fit_name), regions)
    answers = {"VIOLATED": "fails", "HOLDS": "holds"}
    rows = []
    for region in regions:
        width = width_factor(ranges[f"lo_{region}"], ranges[f"hi_{region}"])
        inside = ranges[f"in_range_{region}"].to_numpy(dtype=bool)
        row = miss_row(inside, width, round(1.0 - level, 9))
        answer = answers.get(row["verdict"], "not decided")
        rows.append(
            {
                "region": region,
                "level": level,
                **row,
                "answer": answer,
                "decides": region == "WT",
            }
        )
    return pd.DataFrame(rows), ranges


def gate_table(scored: Mapping[str, Scored], cfg: DictConfig) -> pd.DataFrame:
    """Question 5: the deployed gate and the entropy cut, one row per model."""
    payload = read_json(_resolve(cfg.gate_thresholds))
    thresholds = Thresholds.from_dict(payload)
    rows = []
    for model, data in scored.items():
        counts = gate_reading(data.table, thresholds)
        n = counts.pop("n")
        row: dict[str, Any] = {"model": model, "n": n}
        for name, k in counts.items():
            low, high = clopper_pearson(k, n)
            row |= {name: k, f"{name}_share": k / n, f"{name}_ci_lo": low, f"{name}_ci_hi": high}
        accepted = n - counts["refused"]
        row["silent_share_of_accepted"] = counts["silent"] / accepted if accepted else np.nan
        flags = gate_flags(
            data.table, payload["predicted_dice"], float(cfg.entropy_cut), float(cfg.usable_dice)
        )
        row["entropy_refused"] = int(flags["refused_E"].sum())
        row["entropy_silent"] = int((~flags["refused_E"] & flags["unusable"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def decision_words(table: pd.DataFrame, cfg: DictConfig) -> list[str]:
    """What the deployed gate says about each patient, in the order of the table."""
    cuts = Thresholds.from_dict(read_json(_resolve(cfg.gate_thresholds))).predicted_dice
    return [
        judge_predicted_dice(
            {r: row[f"predicted_dice_{r}"] for r in _DECIDING}, cuts, _DECIDING, enabled=True
        ).decision.value
        for row in table.to_dict("records")
    ]


# ---------------------------------------------------------------------------
# Question 6: which metastases are found
# ---------------------------------------------------------------------------


def find_lesions(
    label: np.ndarray, shown: np.ndarray, raw: np.ndarray, min_voxels: int
) -> list[dict]:
    """Every lesion of the reference tumour core, and what the model drew there.

    Args:
        label: Reference class map `(D, H, W)`: 1 necrosis, 2 oedema, 3 enhancing.
        shown: The class map the tool shows, same frame.
        raw: The class map before small pieces are removed, same frame.
        min_voxels: Smaller pieces of the reference are not counted.

    Returns:
        One dict per lesion: size, `found` (the shown core touches it), `found_raw`,
        `half_covered` and `in_any_tumour` (any class of the shown mask touches it).
    """
    pieces, n = ndimage.label(np.isin(label, (1, 3)), structure=_TOUCHING)

    def inside(mask: np.ndarray) -> np.ndarray:
        # Voxels of `mask` in every piece; entry 0 (background) is dropped.
        return np.bincount(pieces[mask], minlength=n + 1)[1:]

    voxels = np.bincount(pieces.ravel(), minlength=n + 1)[1:]
    covered = inside(np.isin(shown, (1, 3)))
    covered_raw = inside(np.isin(raw, (1, 3)))
    any_class = inside(shown > 0)
    return [
        {
            "voxels": int(voxels[i]),
            "diameter_mm": float(2.0 * (3.0 * voxels[i] / (4.0 * np.pi)) ** (1.0 / 3.0)),
            "found": bool(covered[i] > 0),
            "found_raw": bool(covered_raw[i] > 0),
            "half_covered": bool(2 * covered[i] >= voxels[i]),
            "in_any_tumour": bool(any_class[i] > 0),
        }
        for i in range(n)
        if voxels[i] >= min_voxels
    ]


def false_pieces(label: np.ndarray, shown: np.ndarray) -> tuple[int, int]:
    """Pieces of the shown core that touch no reference core: `(number, voxels in them)`."""
    pieces, n = ndimage.label(np.isin(shown, (1, 3)), structure=_TOUCHING)
    sizes = np.bincount(pieces.ravel(), minlength=n + 1)
    real = np.unique(pieces[np.isin(label, (1, 3))])
    false = np.setdiff1d(np.arange(1, n + 1), real)
    return len(false), int(sizes[false].sum())


def core_dice(label: np.ndarray, shown: np.ndarray) -> float:
    """Dice of the tumour core of two class maps; 1.0 if both are empty."""
    ours, theirs = np.isin(shown, (1, 3)), np.isin(label, (1, 3))
    total = int(ours.sum()) + int(theirs.sum())
    return 2.0 * float((ours & theirs).sum()) / total if total else 1.0


def read_lesions(cfg: DictConfig, dice_tc: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads reference and deployed-model masks of every patient.

    Args:
        cfg: See `configs/analysis/other_disease.yaml`.
        dice_tc: Patient -> Dice of the tumour core, as the scoring run saved it.

    Returns:
        `(lesions, false)`: one row per reference lesion, and one row per patient with the number
        and volume of the false pieces.

    Raises:
        ValueError: A reference and a mask of one patient differ in shape, or do not give the
            saved Dice, so they are not in the same frame.
    """
    masks = _resolve(cfg.scored_root) / NV / "none" / "level0" / "masks"
    lesions, false = [], []
    for case_id, saved in dice_tc.items():
        with np.load(_resolve(cfg.labels) / f"{case_id}.npz") as data:
            label = data["label"]
        with np.load(masks / f"{case_id}.npz") as data:
            shown, raw = data["shown"], data["raw"]
        if not label.shape == shown.shape == raw.shape or (
            abs(core_dice(label, shown) - saved) > 1e-4
        ):
            raise ValueError(f"{case_id}: reference and mask are not in the same frame")
        found = find_lesions(label, shown, raw, int(cfg.lesions.min_voxels))
        lesions += [{"case_id": case_id, **row} for row in found]
        n, voxels = false_pieces(label, shown)
        false.append({"case_id": case_id, "n_pieces": n, "volume_ml": voxels / _VOXELS_PER_CM3})
    return pd.DataFrame(lesions, columns=list(_LESION_COLUMNS)), pd.DataFrame(false)


def lesion_groups(
    lesions: pd.DataFrame,
    case_ids: Sequence[str],
    edges: Sequence[float],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Share of lesions with each flag, by diameter, with intervals that resample patients.

    Lesions of one patient are alike, so the patient is what is drawn, not the lesion.

    Args:
        lesions: Rows of `find_lesions` with `case_id`.
        case_ids: All patients, also those without a lesion.
        edges: Lower ends of the diameter groups, mm.
        n_boot: Bootstrap draws.
        seed: Bootstrap seed.
    """
    groups = [
        (
            f"under {high:g} mm" if low == 0 else f"{low:g} to under {high:g} mm",
            low,
            high,
        )
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    ]
    groups += [(f"{edges[-1]:g} mm and more", edges[-1], np.inf), ("all", 0.0, np.inf)]
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(case_ids), size=(n_boot, len(case_ids)))  # (B, P)
    rows = []
    for name, low, high in groups:
        part = lesions[(lesions["diameter_mm"] >= low) & (lesions["diameter_mm"] < high)]
        per_patient = part.groupby("case_id").size().reindex(case_ids, fill_value=0).to_numpy()
        total = per_patient[drawn].sum(axis=1)  # lesions of the group in every draw
        row = {"group": name, "n_lesions": len(part), "n_patients": int((per_patient > 0).sum())}
        for flag in _FLAGS:
            hits = part.groupby("case_id")[flag].sum().reindex(case_ids, fill_value=0)
            hits = hits.to_numpy(dtype=float)
            share = low_end = high_end = np.nan
            if len(part):
                share = float(hits.sum() / len(part))
                # A draw without any lesion of this group has no share and is dropped.
                shares = hits[drawn].sum(axis=1)[total > 0] / total[total > 0]
                low_end, high_end = (float(v) for v in np.percentile(shares, [2.5, 97.5]))
            row |= {f"{flag}_share": share, f"{flag}_ci_lo": low_end, f"{flag}_ci_hi": high_end}
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# The rule for the tool and the predictions
# ---------------------------------------------------------------------------


def tool_rule(wt_verdict: str, silent: int, accepted: int) -> dict[str, Any]:
    """The protocol's rule for a study marked as another tumour than a glioma.

    Args:
        wt_verdict: Deployed model, whole tumour, CRC at the deciding level.
        silent: Accepted studies with an unusable mask.
        accepted: Accepted studies (cautioned ones included).
    """
    share = silent / accepted if accepted else np.nan
    not_violated = wt_verdict != "VIOLATED"
    few = bool(share <= 0.10)  # NaN (nothing accepted) is not "at most 10%"
    return {
        "whole_tumour_not_violated": not_violated,
        "unusable_among_accepted": share,
        "at_most_10_percent": few,
        "action": "accept with a caution" if not_violated and few else "refuse",
    }


def predictions(
    bound: pd.DataFrame,
    share: pd.DataFrame,
    margin: pd.DataFrame,
    alarm: pd.DataFrame,
    volume: pd.DataFrame,
    gate: pd.DataFrame,
    groups: pd.DataFrame,
    alpha: float,
) -> list[dict]:
    """The seven expectations of the protocol, each with what was seen and whether it held.

    Args:
        bound: `bound.csv`.
        share: `size_share.csv`.
        margin: `margin.csv`.
        alarm: `alarm.csv`.
        volume: `volume_range.csv`.
        gate: `gate.csv`.
        groups: `lesion_groups.csv`: smallest group first, then larger ones, then `all`.
        alpha: The deciding level.

    Returns:
        `{number, expectation, observed, held}` for 1 to 7. A missing number never "holds".
    """
    violated = int((bound.loc[bound["decides"], "verdict"] == "VIOLATED").sum())
    core = share[(share["model"] == NV) & (share["region"] == "TC")]["explained"].iloc[0]
    kept = int(margin.loc[np.isclose(margin["promised"], alpha), "kept"].sum())
    alarms = alarm[alarm["region"] == "TC"].set_index("model")["alarm_share"]
    whole = volume.set_index("region").at["WT", "answer"]
    deployed = gate.set_index("model").loc[NV]
    small, large = groups["found_share"].iloc[0], groups["found_share"].iloc[-2]
    seen = [
        (violated, violated >= 5),
        (core, core > 0.5),
        (kept, kept <= 3),
        (alarms.to_dict(), len(alarms) > 0 and (alarms >= 0.80).all()),
        (whole, whole == "fails"),
        (
            {"refused": deployed["refused_share"], "silent": deployed["silent_share"]},
            deployed["refused_share"] < 0.25 and deployed["silent_share"] > 0.15,
        ),
        ({"small": small, "large": large}, small < 0.25 and large >= 0.90),
    ]
    return [
        {"number": n, "expectation": text, "observed": observed, "held": bool(held)}
        for n, (text, (observed, held)) in enumerate(zip(_EXPECTED, seen, strict=True), start=1)
    ]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(cfg: DictConfig) -> dict[str, Any]:
    """Checks the inputs, answers every question, writes the tables and then `summary.json`.

    Args:
        cfg: See `configs/analysis/other_disease.yaml`.

    Returns:
        The content of `summary.json`.
    """
    scored, patients, left_out = load_inputs(cfg)
    regions = [str(r) for r in cfg.regions]
    n_boot, seed, alpha = int(cfg.n_boot), int(cfg.seed), float(cfg.deciding_alpha)
    deployed = scored[NV]
    case_ids = deployed.table.index.tolist()

    bound = mark_deciding(bound_table(scored, cfg), alpha)
    by_size, share = disease_or_size(scored, cfg)
    margin = margin_cells(bound, [float(v) for v in cfg.margin_levels], float(cfg.margin_factor))
    margin["kept"] = margin["miss_mean"] <= margin["promised"]  # NaN (infeasible) is not kept
    alarm = alarm_table(scored, bound, cfg)
    volume, ranges = volume_table(deployed, cfg)
    gate = gate_table(scored, cfg)
    lesions, false = read_lesions(cfg, deployed.table["dice_TC"])
    groups = lesion_groups(
        lesions, case_ids, [float(e) for e in cfg.lesions.edges_mm], n_boot, seed
    )
    accuracy = pd.DataFrame(
        [
            {"model": model, **row}
            for model, data in scored.items()
            for row in accuracy_rows(data, regions, n_boot, seed)
        ]
    )
    nn = scored[NN].table
    paired = pd.DataFrame(paired_rows(nn, deployed.table, nn["patient"], regions, n_boot, seed))
    paired = paired.rename(columns={"new": NN, "old": NV})

    per_case = []
    for model, data in scored.items():
        extra = pd.DataFrame(index=data.table.index)
        if model == NV:
            extra = ranges[[f"in_range_{r}" for r in regions]].copy()
            extra["gate"] = decision_words(data.table, cfg)
            by_case = lesions.groupby("case_id")
            extra["n_lesions"] = by_case.size().reindex(extra.index, fill_value=0)
            extra["n_found"] = by_case["found"].sum().reindex(extra.index, fill_value=0)
        per_case.append(case_table(data.table, regions, extra).assign(model=model))

    wt = bound[(bound["model"] == NV) & (bound["region"] == "WT") & bound["decides"]]
    row = gate.set_index("model").loc[NV]
    rule = tool_rule(wt["verdict"].iloc[0], int(row["silent"]), int(row["n"] - row["refused"]))
    code, modified = git_revision(REPO_ROOT)
    summary = {
        "protocol": _PROTOCOL,
        "label": "exploratory",
        "code": code,
        "code_modified": modified,
        "n_patients": len(case_ids),
        "left_out": left_out,
        "counts": {
            "lesions": len(lesions),
            "lesions_in_archive_table": int(patients["enhancing_lesions"].sum()),
            "false_pieces_mean_per_patient": false["n_pieces"].mean(),
            "false_pieces_median_per_patient": false["n_pieces"].median(),
            "share_of_patients_with_a_false_piece": (false["n_pieces"] > 0).mean(),
        },
        "answers": {
            "main": bound[bound["decides"]]
            .reindex(
                columns=["model", "region", "miss_mean", "miss_ci_lo", "miss_ci_hi", "verdict"]
            )
            .to_dict("records"),
            "q1_size": share.to_dict("records"),
            "q2_half_level": margin.to_dict("records"),
            "q3_ten_cases": alarm.to_dict("records"),
            "q4_volume": volume.to_dict("records"),
            "q5_gate": gate.to_dict("records"),
            "q6_lesions": {
                "groups": groups.to_dict("records"),
                # Not in the protocol, so a reader must not take it for a planned measure.
                "added_when_the_script_was_written": ["in_any_tumour"],
            },
            "q7_paired": paired.to_dict("records"),
        },
        "tool_rule": rule,
        "predictions": predictions(bound, share, margin, alarm, volume, gate, groups, alpha),
    }

    tables = {
        "bound": bound,
        "by_size": by_size,
        "size_share": share,
        "margin": margin,
        "alarm": alarm,
        "volume_range": volume,
        "gate": gate,
        "lesions": lesions,
        "lesion_groups": groups,
        "false_pieces": false,
        "accuracy": accuracy,
        "paired": paired,
        "per_case": pd.concat(per_case, ignore_index=True),
    }
    out = ensure_dir(_resolve(cfg.out_dir))
    (out / "summary.json").unlink(missing_ok=True)  # an overwritten run is incomplete until the end
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    summary = _plain(summary)
    write_json(summary, out / "summary.json")  # last: its presence means the run is complete
    logger.info("wrote %s (%d patients, %s)", out, len(case_ids), rule["action"])
    return summary


@hydra.main(
    version_base="1.3",
    config_path=str(REPO_ROOT / "configs"),
    config_name="analysis/other_disease",
)
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/other_disease.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
