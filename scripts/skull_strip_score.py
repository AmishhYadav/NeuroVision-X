"""Scores the brain masks of scripts/skull_strip_study.py and applies the written choice rule.

Protocol: docs/research_docs/protocols/skull_strip_protocol.md (binding). In short: half A of the
studies chooses the mask, half B confirms it; the measure is how much of the reference tumour a
brain mask leaves out; an alarm that needs no reference is set on half A and read on half B.

    python scripts/skull_strip_score.py --cases-root <dir with one scored cohort per candidate>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import binomtest, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurovision.data.brain_mask import (  # noqa: E402
    CANDIDATES,
    inner_brain,
    inner_brain_missing,
)
from neurovision.inference.gatekeeper import (  # noqa: E402
    Decision,
    Thresholds,
    judge_predicted_dice,
)
from neurovision.uncertainty.volume_interval import (  # noqa: E402
    BandFit,
    RatioFit,
    band_interval,
    clopper_pearson,
    covered,
    ratio_interval,
)
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

REGIONS = ("WT", "TC", "ET")
PASS_COUNT = {name: candidate.n_passes for name, candidate in CANDIDATES.items()}
FIRST = tuple(f"B{i}" for i in range(1, 8))  # the candidates of the protocol as first written
# Skull removal skipped, for images that arrive without a skull (hospital_studies_protocol.md).
OUTLINE = "S0"
# Reported, never chosen: B8 needs a graphics card, and on a whole head S0 would keep the skull.
NOT_ELIGIBLE = ("B8", OUTLINE)
TODAY = "B1"
BITTEN = 0.10  # a study is "bitten" when more than this share of its tumour is outside the mask
WITHIN = 0.02  # candidates this close to the lowest bitten share count as equally good
WT_LOSS = 0.70  # volume below this share of the benchmark-route volume: "lost more than 30%"
ET_LOSS = 0.35  # "lost more than 65%"
MIN_VOLUME = 0.5  # cm3; ratios are read only where the benchmark route measured at least this
USABLE_DICE = 0.7  # a mask is usable if whole tumour and core both reach this (note 47)
INNER_MM = 10.0


def halves(case_ids: Sequence[str], seed: int = 42) -> tuple[list[str], list[str]]:
    """Random split into half A (choice) and half B (confirmation), each sorted."""
    ids = sorted(case_ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    cut = len(ids) // 2
    return sorted(ids[i] for i in order[:cut]), sorted(ids[i] for i in order[cut:])


def mask_measures(
    brain: np.ndarray, label: np.ndarray, reference_brain: np.ndarray, inner: np.ndarray
) -> dict[str, float]:
    """How one brain mask treats one study.

    Args:
        brain: Candidate mask, bool `(D, H, W)`, 1 mm voxels.
        label: Carried reference, classes 0..3 (1 necrotic, 2 oedema, 3 enhancing).
        reference_brain: Carried benchmark brain, bool.
        inner: Inner brain of the atlas, bool.

    Returns:
        `lost_<R>` (share of the reference region outside the mask; 0 if the region is empty),
        `extra` (share of the mask more than 2 mm outside the benchmark brain), `brain_dice`,
        `inner_missing` (the alarm's statistic).
    """
    regions = {"WT": label > 0, "TC": (label == 1) | (label == 3), "ET": label == 3}
    out = {
        f"lost_{r}": float((m & ~brain).sum() / m.sum()) if m.any() else 0.0
        for r, m in regions.items()
    }
    near = ndimage.distance_transform_edt(~reference_brain) <= 2.0
    size = float(brain.sum())
    out["extra"] = float((brain & ~near).sum() / size) if size else 0.0
    total = size + float(reference_brain.sum())
    out["brain_dice"] = 2.0 * float((brain & reference_brain).sum()) / total if total else 1.0
    out["inner_missing"] = inner_brain_missing(brain, inner)
    return out


def choose(table: pd.DataFrame) -> dict[str, Any]:
    """The protocol's rule on half A: near-lowest bitten share, then fewest passes, then extra.

    Args:
        table: Rows of half A only, with `candidate`, `lost_WT`, `extra`.

    Returns:
        `chosen` and the numbers per candidate.
    """
    rows = {}
    for name, part in table.groupby("candidate"):
        rows[str(name)] = {
            "passes": PASS_COUNT[str(name)],
            "bitten_share": float((part["lost_WT"] > BITTEN).mean()),
            "mean_extra": float(part["extra"].mean()),
        }
    lowest = min(r["bitten_share"] for r in rows.values())
    eligible = [n for n, r in rows.items() if r["bitten_share"] <= lowest + WITHIN + 1e-12]
    chosen = min(eligible, key=lambda n: (rows[n]["passes"], rows[n]["mean_extra"], n))
    return {"chosen": chosen, "eligible": sorted(eligible), "candidates": rows}


def choose_amended(table: pd.DataFrame) -> dict[str, Any]:
    """Amendment 1's rule on half A: near-lowest bitten share, then the best whole brain.

    The first rule read the tumour only and took a mask that leaves out a quarter of the inner
    brain, so the overlap with the benchmark brain now decides among the near-lowest.

    Args:
        table: Rows of half A only, with `candidate`, `lost_WT`, `brain_dice`.

    Returns:
        `chosen` and the numbers per candidate.
    """
    rows = {
        str(name): {
            "bitten_share": float((part["lost_WT"] > BITTEN).mean()),
            "mean_brain_dice": float(part["brain_dice"].mean()),
        }
        for name, part in table.groupby("candidate")
    }
    able = {n: r for n, r in rows.items() if n not in NOT_ELIGIBLE}
    lowest = min(r["bitten_share"] for r in able.values())
    near = [n for n, r in able.items() if r["bitten_share"] <= lowest + WITHIN + 1e-12]
    chosen = min(near, key=lambda n: (-able[n]["mean_brain_dice"], n))
    return {"chosen": chosen, "eligible": sorted(near), "candidates": rows}


def share(hits: np.ndarray) -> dict[str, Any]:
    """`k of n` with its Clopper-Pearson 95% interval."""
    k, n = int(np.sum(hits)), int(np.size(hits))
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "share": k / n, "ci_lo": lo, "ci_hi": hi}


def paired(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    """Exact McNemar test of two yes/no outcomes on the same studies."""
    only_first = int((first & ~second).sum())
    only_second = int((second & ~first).sum())
    n = only_first + only_second
    p = float(binomtest(only_first, n, 0.5).pvalue) if n else 1.0
    return {"only_first": only_first, "only_second": only_second, "p": p}


def alarm(table: pd.DataFrame, half_a: Sequence[str]) -> dict[str, Any]:
    """Sets the alarm on half A's unbitten studies (today's mask) and reads it on half B.

    Args:
        table: One row per study and candidate.
        half_a: Ids of half A.

    Returns:
        Threshold, and per candidate on half B: caught / missed bitten studies, false flags.
    """
    in_a = table["case_id"].isin(set(half_a))
    clean = table[in_a & (table["candidate"] == TODAY) & (table["lost_WT"] <= BITTEN)]
    threshold = float(clean["inner_missing"].max())
    out: dict[str, Any] = {"threshold": threshold, "n_clean_half_a": int(len(clean))}
    for name, part in table[~in_a].groupby("candidate"):
        fired = (part["inner_missing"] > threshold).to_numpy()
        bitten = (part["lost_WT"] > BITTEN).to_numpy()
        out[str(name)] = {
            "bitten": int(bitten.sum()),
            "caught": int((fired & bitten).sum()),
            "false_flags": int((fired & ~bitten).sum()),
            "fired": int(fired.sum()),
            "n": int(len(part)),
        }
    return out


def volume_measures(
    scored: pd.DataFrame, benchmark: pd.DataFrame, curves: dict[str, Any] | None, fits: dict
) -> pd.DataFrame:
    """Per study: volumes through the model, against the benchmark route and the reference.

    Args:
        scored: `per_case.csv` of one candidate (`pred_voxels_<R>`, `dice_<R>`).
        benchmark: `per_case_volumes.csv` of the same model on the benchmark images.
        curves: `{region: {case_id: (volume at 0.9, volume at 0.1)}}` in cm3, or None.
        fits: `fits` block of results/volume_interval/fits.json.

    Returns:
        One row per study: `vol_<R>`, `ratio_<R>` (against the benchmark route, NaN below 0.5
        cm3), `dice_<R>`, `in_f1_<R>` (one percentage, fitted on BraTS), `in_f3_<R>` (the tool's
        interval, only with curves).
    """
    scored = scored.set_index("case_id")
    bench = benchmark.set_index("case_id").loc[scored.index]
    out = pd.DataFrame(index=scored.index)
    for r in REGIONS:
        volume = scored[f"pred_voxels_{r}"].to_numpy(dtype=float) / 1000.0
        reference = bench[f"vol_ref_{r}_ml"].to_numpy(dtype=float)
        route = bench[f"vol_pred_{r}_ml"].to_numpy(dtype=float)
        out[f"vol_{r}"] = volume
        out[f"ref_{r}"] = reference
        out[f"ratio_{r}"] = np.where(
            route >= MIN_VOLUME, volume / np.maximum(route, 1e-9), np.nan
        )  # fmt: skip
        out[f"dice_{r}"] = scored[f"dice_{r}"].to_numpy(dtype=float)
        lower, upper = ratio_interval(volume, RatioFit.from_dict(fits[r]["0.90"]["ratio"]["F1"]))
        out[f"in_f1_{r}"] = covered(lower, upper, reference)
        if curves is not None:
            small, large = np.array([curves[r][c] for c in scored.index], dtype=float).T
            band = BandFit.from_dict(fits[r]["0.90"]["band"]["F3"])
            out[f"in_f3_{r}"] = covered(*band_interval(small, large, band), reference)
    return out.reset_index()


def summarise_volumes(table: pd.DataFrame) -> dict[str, Any]:
    """Shares the protocol asks for, on whichever studies the table holds."""
    out: dict[str, Any] = {
        "lost_over_30pct_WT": share((table["ratio_WT"].dropna() < WT_LOSS).to_numpy()),
        "lost_over_65pct_ET": share((table["ratio_ET"].dropna() < ET_LOSS).to_numpy()),
    }
    for r in REGIONS:
        out[f"median_ratio_{r}"] = float(table[f"ratio_{r}"].median())
        out[f"mean_dice_{r}"] = float(table[f"dice_{r}"].mean())
        out[f"coverage_f1_{r}"] = share(table[f"in_f1_{r}"].to_numpy())
        if f"in_f3_{r}" in table:
            out[f"coverage_f3_{r}"] = share(table[f"in_f3_{r}"].to_numpy())
    return out


def gate_reading(scored: pd.DataFrame, thresholds: Thresholds) -> dict[str, Any]:
    """What the deployed gate (predicted Dice, frozen cuts) does with these studies.

    Args:
        scored: `per_case.csv` of one cohort (`predicted_dice_<R>`, `dice_<R>` for WT and TC).
        thresholds: The gate's frozen cut points.

    Returns:
        Counts: `n`, `refused`, `caution`, `unusable`, `silent` (accepted but unusable) and
        `usable_accepted`.
    """
    regions = ("WT", "TC")
    decisions = [
        judge_predicted_dice(
            {r: getattr(row, f"predicted_dice_{r}") for r in regions},
            thresholds.predicted_dice,
            regions,
            enabled=True,
        ).decision
        for row in scored.itertuples(index=False)
    ]
    refused = np.array([d == Decision.REFUSE for d in decisions])
    usable = (scored[["dice_WT", "dice_TC"]].to_numpy(dtype=float) >= USABLE_DICE).all(axis=1)
    return {
        "n": len(scored),
        "refused": int(refused.sum()),
        "caution": sum(d == Decision.PROCEED_WITH_CAUTION for d in decisions),
        "unusable": int((~usable).sum()),
        "silent": int((~refused & ~usable).sum()),
        "usable_accepted": int((~refused & usable).sum()),
    }


def against_benchmark(scored: pd.DataFrame, benchmark: pd.DataFrame) -> dict[str, float]:
    """Mean and median Dice change of the same patients, DICOM route minus benchmark images."""
    pairs = scored.merge(benchmark, on="case_id", suffixes=("", "_bench"), validate="1:1")
    if len(pairs) != len(scored):
        raise ValueError("the benchmark run does not hold every scored patient")
    out: dict[str, float] = {}
    for r in ("WT", "TC", "ET"):
        change = pairs[f"dice_{r}"] - pairs[f"dice_{r}_bench"]
        out[f"mean_change_{r}"] = float(change.mean())
        out[f"median_change_{r}"] = float(change.median())
        out[f"median_dice_{r}"] = float(pairs[f"dice_{r}"].median())
        out[f"median_dice_benchmark_{r}"] = float(pairs[f"dice_{r}_bench"].median())
        out[f"mean_dice_benchmark_{r}"] = float(pairs[f"dice_{r}_bench"].mean())
    return out


def offset_check(
    scored: pd.DataFrame, benchmark: pd.DataFrame, offsets: pd.DataFrame
) -> dict[str, Any]:
    """Does a study that lies further from the challenge's position in the atlas segment worse?

    Args:
        scored: `per_case.csv` of one candidate.
        benchmark: The same patients' metrics on the benchmark images.
        offsets: One row per study: `case_id`, `shift_mm`, `rotation_deg`.

    Returns:
        Per offset and region: Spearman correlation of the offset with the Dice change against the
        benchmark, its p-value, and the mean change of the nearer and the further half.
    """
    pairs = scored.merge(benchmark, on="case_id", suffixes=("", "_bench"), validate="1:1")
    pairs = pairs.merge(offsets, on="case_id", validate="1:1")
    out: dict[str, Any] = {"n": len(pairs)}
    for offset in ("shift_mm", "rotation_deg"):
        out[offset] = {"median": float(pairs[offset].median()), "max": float(pairs[offset].max())}
        far = pairs[offset] > pairs[offset].median()
        for r in REGIONS:
            change = pairs[f"dice_{r}"] - pairs[f"dice_{r}_bench"]
            rho, p = spearmanr(pairs[offset], change)
            out[offset][r] = {
                "rho": float(rho),
                "p": float(p),
                "mean_change_near_half": float(change[~far].mean()),
                "mean_change_far_half": float(change[far].mean()),
            }
    return out


def atlas_inner_brain() -> np.ndarray:
    """Atlas brain, more than 10 mm from its surface, on the BraTS grid."""
    import hydra

    from neurovision.anatomy.atlas import load_atlas

    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = hydra.compose(config_name="config", overrides=["device=cpu"])
    return inner_brain(np.asarray(load_atlas(cfg.anatomy).tissue), INNER_MM)


def _threshold_volumes(curves_npz: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """Raw-mask volumes (cm3) at probability 0.9 and 0.1 from one scored cohort."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    with np.load(curves_npz) as data:
        grid = data["thresholds"]
        hi, lo = (int(np.flatnonzero(np.abs(grid - t) < 1e-9)[0]) for t in (0.9, 0.1))
        for r in REGIONS:
            voxels = data[f"{r}__mask_voxels"] / 1000.0
            ids = [str(c) for c in data[f"{r}__case_ids"]]
            out[r] = {c: (float(v[hi]), float(v[lo])) for c, v in zip(ids, voxels, strict=True)}
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Scores everything and writes `per_study.csv`, `volumes.csv` and `summary.json`."""
    from scripts.skull_strip_study import load_masks

    inner = atlas_inner_brain()
    rows = []
    # The candidates may lie in several folders, one per run; every folder holds every study.
    studies = sorted({p.stem for folder in args.masks for p in folder.glob("*.npz")})
    for study in studies:
        case_dir = args.registered / study
        label = np.asarray(nib.load(str(case_dir / "carried_label.nii.gz")).dataobj)
        brain = np.asarray(nib.load(str(case_dir / "carried_brain.nii.gz")).dataobj) > 0
        info = json.loads((case_dir / "info.json").read_text(encoding="utf-8"))
        masks: dict[str, np.ndarray] = {}
        for folder in args.masks:
            found = load_masks(folder / f"{study}.npz")
            if set(found) & set(masks):
                raise ValueError(f"{study}: candidate(s) {sorted(set(found) & set(masks))} twice")
            masks |= found
        for name, mask in masks.items():
            rows.append(
                {
                    "case_id": study,
                    "candidate": name,
                    "carry_correlation": info["correlation"],
                    **mask_measures(mask, label, brain, inner),
                }
            )
    table = pd.DataFrame(rows)
    half_a, half_b = halves(table["case_id"].unique().tolist())
    table["half"] = np.where(table["case_id"].isin(set(half_a)), "A", "B")
    on_a = table[table["half"] == "A"]
    choice = choose(on_a[on_a["candidate"].isin(FIRST)])
    amended = choose_amended(on_a)
    logger.info(
        "chosen on half A: %s; by the amended rule: %s", choice["chosen"], amended["chosen"]
    )

    summary: dict[str, Any] = {
        "protocol": "docs/research_docs/protocols/skull_strip_protocol.md",
        "label": "exploratory",
        "n_studies": int(table["case_id"].nunique()),
        "half_a": half_a,
        "half_b": half_b,
        "choice": choice,
        "choice_amendment_1": amended,
        "alarm": alarm(table, half_a),
        "confirmation": {},
    }
    fits = json.loads(args.fits.read_text(encoding="utf-8"))["fits"]
    benchmark = pd.read_csv(args.benchmark)
    benchmark_dice = pd.read_csv(args.benchmark_dice)
    thresholds = Thresholds.from_dict(read_json(args.gate))
    offsets = pd.DataFrame(
        {
            "case_id": info["case_id"],
            "shift_mm": float(np.linalg.norm(info["translation_mm"])),
            "rotation_deg": float(info["rotation_deg"]),
        }
        for info in (read_json(args.registered / s / "info.json") for s in studies)
    )
    volumes, summary["through_the_model"] = [], {}
    for name in (*PASS_COUNT, OUTLINE):
        shard = args.cases_root / name / "neurovision" / "none" / "level0"
        if not (shard / "per_case.csv").is_file():
            logger.warning("%s was not run through the segmentation model", name)
            continue
        curves = _threshold_volumes(shard / "curves.npz")
        scored = pd.read_csv(shard / "per_case.csv")
        part = volume_measures(scored, benchmark, curves, fits)
        volumes.append(part.assign(candidate=name))
        summary["through_the_model"][name] = {
            "gate": gate_reading(scored, thresholds),
            "against_benchmark": against_benchmark(scored, benchmark_dice),
            "offset": offset_check(scored, benchmark_dice, offsets),
        }
    all_volumes = pd.concat(volumes) if volumes else pd.DataFrame()
    for scope, ids in (("half_b", half_b), ("all", half_a + half_b)):
        block: dict[str, Any] = {}
        masks = table[table["case_id"].isin(set(ids))].pivot(
            index="case_id", columns="candidate", values="lost_WT"
        )
        for name in masks.columns:
            block[name] = {"bitten": share((masks[name] > BITTEN).to_numpy())}
            if len(all_volumes):
                part = all_volumes[
                    (all_volumes["candidate"] == name) & all_volumes["case_id"].isin(set(ids))
                ]
                if len(part):
                    block[name]["volumes"] = summarise_volumes(part)
        today = (masks[TODAY] > BITTEN).to_numpy()
        for key, chosen in (
            ("mcnemar_today_vs_chosen", choice["chosen"]),
            ("mcnemar_today_vs_amended", amended["chosen"]),
        ):
            block[key] = paired(today, (masks[chosen] > BITTEN).to_numpy())
        summary["confirmation"][scope] = block

    ensure_dir(args.out)
    table.to_csv(args.out / "per_study.csv", index=False)
    if len(all_volumes):
        all_volumes.to_csv(args.out / "volumes.csv", index=False)
    write_json(summary, args.out / "summary.json")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    base = REPO_ROOT / "outputs" / "skull_strip"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registered", type=Path, default=base / "registered")
    parser.add_argument("--masks", type=Path, nargs="+", default=[base / "masks"])
    parser.add_argument("--cases-root", type=Path, default=base / "scored")
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=REPO_ROOT / "results/volume_endpoint/neurovision_test/per_case_volumes.csv",
    )
    parser.add_argument(
        "--benchmark-dice",
        type=Path,
        default=REPO_ROOT / "results/neurovision/eval_test/per_case_metrics.csv",
    )
    parser.add_argument(
        "--gate", type=Path, default=REPO_ROOT / "results/gatekeeper/thresholds.json"
    )
    parser.add_argument(
        "--fits", type=Path, default=REPO_ROOT / "results/volume_interval/fits.json"
    )
    parser.add_argument("--out", type=Path, default=base / "score")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    setup_logging(level="INFO")
    summary = run(parse_args(argv))
    print(f"NVX_SKULL_STRIP chosen={summary['choice']['chosen']} n={summary['n_studies']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
