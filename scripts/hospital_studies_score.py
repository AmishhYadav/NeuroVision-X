"""Reads what scripts/hospital_studies.py saved and answers the protocol's questions.

Protocol: docs/research_docs/protocols/hospital_studies_protocol.md (binding). The validation
patients choose the brain mask and set the limit below which a study counts as already stripped;
the test patients only confirm.

    .venv/bin/python scripts/hospital_studies_score.py            # validation patients only
    .venv/bin/python scripts/hospital_studies_score.py --test     # after they have been read
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from neurovision.data.brain_mask import CANDIDATES, SEQUENCES  # noqa: E402
from neurovision.inference.gatekeeper import (  # noqa: E402
    Decision,
    Thresholds,
    judge_predicted_dice,
)
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from skull_strip_score import (  # noqa: E402
    BITTEN,
    NOT_ELIGIBLE,
    TODAY,
    WITHIN,
    _threshold_volumes,
    atlas_inner_brain,
    mask_measures,
    share,
    summarise_volumes,
    volume_measures,
)
from skull_strip_study import load_masks  # noqa: E402

logger = logging.getLogger(__name__)

SAME_DICE = 0.005  # two masks this close in brain overlap count as equal; fewer passes wins
USABLE_DICE = 0.7  # a mask is usable if whole tumour and core both reach this (note 47)


def sequence_row(info: Mapping[str, Any], absent: Sequence[str] = ()) -> dict[str, Any]:
    """Question 1 for one patient: did the tool pick the right four series?

    Args:
        info: The patient's `info.json`.
        absent: Sequences that the examination itself does not contain (looked up by hand for
            every patient with a missing sequence).

    Returns:
        `verdict`: "right" (everything the examination holds was found, nothing wrong), "missed"
        (a sequence that is there was not found) or "wrong" (a chosen series looks more like
        another sequence of the same patient); and the likeness of every chosen series.
    """
    row: dict[str, Any] = {
        "case_id": info["case_id"],
        "n_series": info["n_series"],
        "missing": " ".join(info["missing"]),
        "not_in_examination": " ".join(absent),
    }
    wrong = []
    for name, table in info.get("likeness", {}).items():
        others = {k: v for k, v in table.items() if k != name}
        row[f"like_{name}"] = table[name]
        row[f"next_{name}"] = max(others.values())
        if not table[name] > row[f"next_{name}"]:  # also true for NaN
            wrong.append(name)
    row["wrong"] = " ".join(wrong)
    missed = [r for r in info["missing"] if r not in absent]
    row["verdict"] = "wrong" if wrong else "missed" if missed else "right"
    return row


def choose_mask(table: pd.DataFrame) -> dict[str, Any]:
    """The protocol's rule on the validation patients.

    Among candidates whose share of bitten studies is within 2 points of the lowest: the best mean
    overlap with the benchmark brain; within 0.005 of the best, the fewest network passes.
    """
    rows = {
        str(name): {
            "passes": CANDIDATES[str(name)].n_passes,
            "bitten_share": float((part["lost_WT"] > BITTEN).mean()),
            "mean_brain_dice": float(part["brain_dice"].mean()),
        }
        for name, part in table.groupby("candidate")
    }
    able = {n: r for n, r in rows.items() if n not in NOT_ELIGIBLE}
    lowest = min(r["bitten_share"] for r in able.values())
    near = {n: r for n, r in able.items() if r["bitten_share"] <= lowest + WITHIN + 1e-12}
    best = max(r["mean_brain_dice"] for r in near.values())
    level = {n: r for n, r in near.items() if r["mean_brain_dice"] >= best - SAME_DICE - 1e-12}
    chosen = min(level, key=lambda n: (level[n]["passes"], -level[n]["mean_brain_dice"], n))
    return {
        "chosen": chosen,
        "near_lowest": sorted(near),
        "level_with_best": sorted(level),
        "candidates": rows,
    }


def skull_limit(stripped_ml: Sequence[float], head_ml: Sequence[float]) -> dict[str, float]:
    """The limit between "no skull" and "head": halfway on a logarithmic scale.

    Raises:
        ValueError: If the two groups overlap; then no limit separates them.
    """
    largest, smallest = max(stripped_ml), min(head_ml)
    if largest >= smallest:
        raise ValueError(f"stripped studies reach {largest} mL, heads start at {smallest} mL")
    return {
        "largest_stripped_ml": float(largest),
        "smallest_head_ml": float(smallest),
        "limit_ml": round(math.sqrt(max(largest, 1.0) * smallest), 1),
    }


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
    return out


def read_split(root: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """The `info.json` of every finished patient, and one row per patient and candidate mask."""
    inner = atlas_inner_brain()
    infos, rows = [], []
    for done in sorted(root.glob("registered/*/DONE")):
        info = read_json(done.parent / "info.json")
        infos.append(info)
        packed = root / "masks" / f"{done.parent.name}.npz"
        if info["missing"] or not packed.is_file():
            continue
        label = np.asarray(nib.load(str(done.parent / "carried_label.nii.gz")).dataobj)
        brain = np.asarray(nib.load(str(done.parent / "carried_brain.nii.gz")).dataobj) > 0
        for name, mask in load_masks(packed).items():
            rows.append(
                {
                    "case_id": info["case_id"],
                    "candidate": name,
                    **mask_measures(mask, label, brain, inner),
                }
            )
    return infos, pd.DataFrame(rows)


def _pose(infos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How far the tool's atlas position is from the challenge's, over some patients."""
    moved = [float(np.linalg.norm(i["translation_mm"])) for i in infos if "translation_mm" in i]
    turned = [float(i["rotation_deg"]) for i in infos if "rotation_deg" in i]
    if not moved:
        return {"n": 0}
    return {
        "n": len(moved),
        "translation_mm": {q: float(np.percentile(moved, p)) for q, p in _QUARTILES.items()},
        "rotation_deg": {q: float(np.percentile(turned, p)) for q, p in _QUARTILES.items()},
    }


_QUARTILES = {"q1": 25, "median": 50, "q3": 75, "max": 100}


def describe(infos: Sequence[Mapping[str, Any]], masks: pd.DataFrame, absent: Mapping) -> dict:
    """Everything one split says, in numbers."""
    sequences = pd.DataFrame([sequence_row(i, absent.get(i["case_id"], ())) for i in infos])
    complete = sequences[sequences["not_in_examination"] == ""]
    checks: dict[str, dict[str, int]] = {}
    for info in infos:
        for finding in info["input_check"]["findings"]:
            if finding["severity"] != "ok":
                block = checks.setdefault(finding["check"], {})
                block[finding["severity"]] = block.get(finding["severity"], 0) + 1
    out = {
        "n": len(infos),
        "sequences": {
            "examinations_with_all_four": int(len(complete)),
            "verdicts": sequences["verdict"].value_counts().to_dict(),
            "all_four_right": share((complete["verdict"] == "right").to_numpy()),
        },
        "input_check": {
            "verdicts": pd.Series([i["input_check"]["verdict"] for i in infos])
            .value_counts()
            .to_dict(),
            "findings": checks,
        },
        "registration": _pose(infos),
        "masks": {
            str(name): {
                "bitten": share((part["lost_WT"] > BITTEN).to_numpy()),
                "max_lost_WT": float(part["lost_WT"].max()),
                "mean_brain_dice": float(part["brain_dice"].mean()),
                "median_extra": float(part["extra"].median()),
                "max_inner_missing": float(part["inner_missing"].max()),
            }
            for name, part in (masks.groupby("candidate") if len(masks) else ())
        },
    }
    return out


def _signal(infos: Sequence[Mapping[str, Any]]) -> list[float]:
    return [v for i in infos for v in i.get("signal_outside_ml", {}).values()]


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Validation first; the test patients only with `--test`."""
    absent = read_json(args.absent) if args.absent.is_file() else {}
    summary: dict[str, Any] = {
        "protocol": "docs/research_docs/protocols/hospital_studies_protocol.md",
        "label": "exploratory",
    }
    stripped = pd.read_csv(args.stripped).set_index("case_id")
    stripped_infos = [read_json(p) for p in sorted(args.stripped_registered.glob("*/info.json"))]
    summary["stripped"] = {"registration": _pose(stripped_infos)}
    ensure_dir(args.out)
    for split in ("val", "test") if args.test else ("val",):
        infos, masks = read_split(args.root / split)
        summary[split] = describe(infos, masks, absent)
        rows = [sequence_row(i, absent.get(i["case_id"], ())) for i in infos]
        pd.DataFrame(rows).to_csv(args.out / f"sequences_{split}.csv", index=False)
        masks.to_csv(args.out / f"masks_{split}.csv", index=False)
        if split == "val":
            summary["choice"] = choose_mask(masks)
            summary["skull_limit"] = skull_limit(
                stripped[list(SEQUENCES)].to_numpy().ravel().tolist(), _signal(infos)
            )
            chosen = masks[masks["candidate"] == summary["choice"]["chosen"]]
            clean = chosen[chosen["lost_WT"] <= BITTEN]
            summary["inner_missing_largest_unbitten"] = float(clean["inner_missing"].max())
        else:
            limit = summary["skull_limit"]["limit_ml"]
            summary["test"]["heads_taken_for_stripped"] = sum(v < limit for v in _signal(infos))
            summary["test"]["smallest_signal_outside_ml"] = min(_signal(infos))
    if args.scored is not None:
        fits = read_json(args.fits)["fits"]
        benchmark = pd.read_csv(args.benchmark)
        benchmark_dice = pd.read_csv(args.benchmark_dice)
        thresholds = Thresholds.from_dict(read_json(args.gate))
        summary["end_to_end"] = {}
        for shard in sorted(args.scored.glob("*/neurovision/none/level0/per_case.csv")):
            name = shard.parents[3].name
            scored = pd.read_csv(shard)
            table = volume_measures(
                scored, benchmark, _threshold_volumes(shard.parent / "curves.npz"), fits
            )
            table.to_csv(args.out / f"volumes_{name}.csv", index=False)
            summary["end_to_end"][name] = {
                **summarise_volumes(table),
                "gate": gate_reading(scored, thresholds),
                "against_benchmark": against_benchmark(scored, benchmark_dice),
            }
    write_json(summary, args.out / "summary.json")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    base = REPO_ROOT / "outputs" / "hospital_studies"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=base, help="holds val/ and test/")
    parser.add_argument("--test", action="store_true", help="read the test patients as well")
    parser.add_argument(
        "--absent",
        type=Path,
        default=REPO_ROOT / "docs/data_manifests/upenn_absent_sequences.json",
        help="case id -> sequences its examination does not contain, looked up by hand",
    )
    parser.add_argument(
        "--stripped", type=Path, default=REPO_ROOT / "results/skull_strip/signal_outside.csv"
    )
    parser.add_argument(
        "--stripped-registered",
        type=Path,
        default=REPO_ROOT / "outputs/skull_strip/registered",
    )
    parser.add_argument("--scored", type=Path, default=None, help="cohorts through the model")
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
    today = summary["val"]["masks"].get(TODAY, {})
    print(f"NVX_HOSPITAL_SCORE chosen={summary['choice']['chosen']} today={today}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
