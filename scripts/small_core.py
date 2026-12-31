"""Is a very small tumour core drawn by the model a real one? (EXPLORATORY, post hoc)

Note 80 found that the models draw a core in patients who have none. This script asks what a reader
can do with that: among the patients in whom a model draws at most 1 cm3 of core (or of enhancing
tumour), how many have none in the reference, and had the gate said anything? The limit of 1 cm3 is
the one note 80 used. The numbers were seen before this script was written. No model runs.

Run:  python scripts/small_core.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import _resolve  # noqa: E402
from scripts.warsaw_apply import _plain  # noqa: E402

from neurovision.inference.gatekeeper import (  # noqa: E402
    Decision,
    Thresholds,
    judge_predicted_dice,
)
from neurovision.uncertainty.volume_interval import clopper_pearson  # noqa: E402
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.utils.provenance import git_revision  # noqa: E402

logger = logging.getLogger(__name__)

_GATE_REGIONS = ("WT", "TC")
_VOXELS_PER_CM3 = 1000.0


def count_rows(cases: pd.DataFrame, region: str, limit_cm3: float) -> dict[str, Any]:
    """Counts for one group of patients and one region.

    Args:
        cases: One row per patient with `pred_vox_<R>`, `ref_vox_<R>`, `dice_<R>`, `warned`.
        region: `TC` or `ET`.
        limit_cm3: Largest drawn volume that counts as small.

    Returns:
        How many patients have a small or a larger region drawn, in how many of them the reference
        has none (`false`), or the overlap is below 0.5 (`poor`), and how many of the false ones
        the gate passed without a word (`false_unwarned`). Also the patients in whom nothing is
        drawn (`n_nothing`) and how many of them do have the region (`nothing_missed`).
    """
    drawn = cases[f"pred_vox_{region}"] / _VOXELS_PER_CM3
    empty = cases[f"ref_vox_{region}"] == 0
    row: dict[str, Any] = {
        "n": len(cases),
        "n_without": int(empty.sum()),
        "n_nothing": int((drawn == 0).sum()),
        "nothing_missed": int(((drawn == 0) & ~empty).sum()),
    }
    groups = {"small": (drawn > 0) & (drawn <= limit_cm3), "larger": drawn > limit_cm3}
    for name, chosen in groups.items():
        n, false = int(chosen.sum()), int((chosen & empty).sum())
        low, high = clopper_pearson(false, n) if n else (None, None)
        row |= {
            f"n_{name}": n,
            f"{name}_false": false,
            f"{name}_false_share": false / n if n else None,
            f"{name}_false_ci_lo": low,
            f"{name}_false_ci_hi": high,
            f"{name}_poor": int((chosen & (cases[f"dice_{region}"] < 0.5)).sum()),
            f"{name}_false_unwarned": int((chosen & empty & ~cases["warned"]).sum()),
        }
    return row


def run(cfg: DictConfig) -> dict[str, Any]:
    """Writes `counts.csv` and `summary.json`."""
    out = _resolve(cfg.out_dir)
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} is not empty; set overwrite=true")
    cases = pd.read_csv(_resolve(cfg.per_case))
    gate = pd.read_csv(_resolve(cfg.predicted_dice))
    cuts = Thresholds.from_dict(read_json(_resolve(cfg.gate_thresholds))).predicted_dice

    rows = []
    for model, candidate in cfg.models.items():
        parts = []
        for cohort, names in cfg.cohorts.items():
            part = cases[(cases["cohort"] == names.cases) & (cases["cand"] == candidate)]
            part = part.set_index("case")
            if model == cfg.gate_model:  # the gate's predicted Dice belongs to this model only
                own = gate[gate["cohort"] == names.gate].set_index("case_id")
                if set(own.index) != set(part.index):
                    raise ValueError(f"{cohort}: the two tables name different patients")
                part = part.assign(
                    warned=[
                        judge_predicted_dice(
                            {r: own.at[i, f"predicted_dice_{r}"] for r in _GATE_REGIONS},
                            cuts,
                            _GATE_REGIONS,
                            enabled=True,
                        ).decision
                        != Decision.PROCEED
                        for i in part.index
                    ]
                )
            else:
                part = part.assign(warned=False)
            parts.append(part.assign(group=cohort))
        table = pd.concat(parts)
        for cohort in [*cfg.cohorts, "all"]:
            chosen = table if cohort == "all" else table[table["group"] == cohort]
            for region in cfg.regions:
                counts = count_rows(chosen, region, float(cfg.limit_cm3))
                if model != cfg.gate_model:  # no gate for this model: not "nothing was said"
                    counts |= {k: None for k in counts if k.endswith("_unwarned")}
                rows.append({"model": model, "cohort": cohort, "region": region, **counts})
    code, modified = git_revision(REPO_ROOT)
    summary = _plain(
        {
            "label": "exploratory, post hoc: the numbers were seen before the script was written",
            "code": code,
            "code_modified": modified,
            "limit_cm3": float(cfg.limit_cm3),
            "all_adults": {f"{r['model']}_{r['region']}": r for r in rows if r["cohort"] == "all"},
        }
    )
    ensure_dir(out)
    pd.DataFrame(rows).to_csv(out / "counts.csv", index=False)
    write_json(summary, out / "summary.json")
    return summary


@hydra.main(
    version_base="1.3",
    config_path=str(REPO_ROOT / "configs"),
    config_name="analysis/small_core",
)
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/small_core.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
