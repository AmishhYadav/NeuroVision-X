"""Reads the answers of a reading session together with the key, and counts.

Two questions (docs/research/reader_study_protocol_draft.md):

  1. Do readers accept the tool's outline as often as the reference? Accepted means "use it as it
     is" or "small corrections". The same reader judges both outlines of a patient, so the
     difference is taken patient by patient.
  2. Do the tool's own warnings fall on the outlines that readers reject?
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from neurovision.analysis.risk_gate import clopper_pearson

NEEDED: tuple[str, ...] = ("rating_A", "rating_B", "prefer", "computer")
PROBLEMS: tuple[str, ...] = ("missed", "healthy", "core")
N_RATINGS = 4
ACCEPTED = 2  # ratings 1 and 2


def read_answers(paths: Iterable[Path], key: pd.DataFrame) -> pd.DataFrame:
    """Joins the readers' files and checks them against the key.

    Raises:
        ValueError: The file belongs to another kit, one reader answered a case twice, or an answer
            is not one the page offers.
    """
    text = {"case": str, "reader": str, "kit": str, "prefer": str, "computer": str}
    answers = pd.concat([pd.read_csv(path, dtype=text) for path in paths], ignore_index=True)
    if set(answers["kit"]) != set(key["kit"]):
        raise ValueError(f"answers of kit {set(answers['kit'])}, key of kit {set(key['kit'])}")
    if answers.duplicated(["reader", "case"]).any():
        raise ValueError(
            "one reader has two answers for the same case; keep only one file per reader"
        )
    if unknown := set(answers["case"]) - set(key["case"]):
        raise ValueError(f"cases that the key does not know: {sorted(unknown)}")
    allowed = {
        "rating_A": range(1, N_RATINGS + 1),
        "rating_B": range(1, N_RATINGS + 1),
        "prefer": ("A", "B", "same"),
        "computer": ("A", "B", "unsure"),
    }
    for column, values in allowed.items():
        given = answers[column].dropna()
        if not given.isin(list(values)).all():
            raise ValueError(f"{column}: unexpected answer {sorted(set(given) - set(values))}")
    return answers


def unblind(answers: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """One row per reader and case with "tool" and "reference" in place of the letters.

    Cases with an open question are left out.
    """
    rows = answers.dropna(subset=list(NEEDED)).merge(key.drop(columns="kit"), on="case")
    tool_is_a = rows["tool_is"] == "A"
    out = rows[["reader", "case", *[c for c in key.columns if c not in ("kit", "case", "tool_is")]]]
    out = out.assign(seconds=rows["seconds"])
    for column in ("rating", *PROBLEMS):
        a, b = rows[f"{column}_A"].fillna(0).astype(int), rows[f"{column}_B"].fillna(0).astype(int)
        out = out.assign(
            **{
                f"{column}_tool": a.where(tool_is_a, b),
                f"{column}_reference": b.where(tool_is_a, a),
            }
        )
    named = {True: "tool", False: "reference"}
    prefers = (rows["prefer"] == rows["tool_is"]).map(named)
    guess = (rows["computer"] == rows["tool_is"]).map({True: "right", False: "wrong"})
    return out.assign(
        prefers=prefers.where(rows["prefer"] != "same", "same"),
        guess=guess.where(rows["computer"] != "unsure", "unsure"),
    )


def _share(hits: pd.Series) -> dict[str, float]:
    k, n = int(hits.sum()), len(hits)
    low, high = clopper_pearson(k, n)
    return {"k": k, "n": n, "share": k / n if n else float("nan"), "ci_lo": low, "ci_hi": high}


def weighted_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Agreement of two readers on the four-step scale beyond chance; a step counts one third."""
    table = np.zeros((N_RATINGS, N_RATINGS))
    np.add.at(table, (np.asarray(a) - 1, np.asarray(b) - 1), 1.0)
    table /= table.sum()
    steps = np.arange(N_RATINGS)
    distance = np.abs(steps[:, None] - steps[None, :]) / (N_RATINGS - 1)
    by_chance = float((distance * np.outer(table.sum(axis=1), table.sum(axis=0))).sum())
    return float("nan") if by_chance == 0 else 1.0 - float((distance * table).sum()) / by_chance


def _one_reader(rows: pd.DataFrame) -> dict[str, Any]:
    chosen = rows["prefers"].value_counts()
    for_tool, for_reference = int(chosen.get("tool", 0)), int(chosen.get("reference", 0))
    decided = for_tool + for_reference
    summary: dict[str, Any] = {
        "cases": len(rows),
        "median_seconds": float(rows["seconds"].median()),
        "accepted": {x: _share(rows[f"rating_{x}"] <= ACCEPTED) for x in ("tool", "reference")},
        "prefers": {"tool": for_tool, "reference": for_reference, "same": len(rows) - decided},
        "preference_p": (
            float(stats.binomtest(for_tool, decided).pvalue) if decided else float("nan")
        ),
        "guess": {x: int((rows["guess"] == x).sum()) for x in ("right", "wrong", "unsure")},
        "problems": {
            p: {x: int(rows[f"{p}_{x}"].sum()) for x in ("tool", "reference")} for p in PROBLEMS
        },
    }
    if "verdict" in rows:
        rejected = rows["rating_tool"] > ACCEPTED
        warned = rows["verdict"] != "PROCEED"
        summary["gate"] = {
            "rejected_and_warned": _share(warned[rejected]),
            "accepted_and_warned": _share(warned[~rejected]),
        }
    return summary


def score(rows: pd.DataFrame, n_boot: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Counts everything per reader, and the two main numbers over all readers.

    Over all readers, each patient counts once with the mean of its readers, and the interval comes
    from drawing patients with replacement. The readers themselves are treated as fixed: with two or
    three of them nothing can be said about readers in general.
    """
    per_case = rows.assign(
        accepted=(rows["rating_tool"] <= ACCEPTED).astype(float)
        - (rows["rating_reference"] <= ACCEPTED).astype(float),
        prefers=rows["prefers"].map({"tool": 1.0, "reference": -1.0, "same": 0.0}),
    )
    per_case = per_case.groupby("case")[["accepted", "prefers"]].mean()
    draws = np.random.default_rng(seed).integers(0, len(per_case), size=(n_boot, len(per_case)))
    pooled: dict[str, Any] = {"cases": len(per_case)}
    for column, name in (("accepted", "tool_minus_reference"), ("prefers", "tool_over_reference")):
        values = per_case[column].to_numpy()
        low, high = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
        pooled[name] = {"mean": float(values.mean()), "ci_lo": float(low), "ci_hi": float(high)}

    readers = sorted(rows["reader"].unique())
    agreement = []
    for i, first in enumerate(readers):
        for second in readers[i + 1 :]:
            both = rows[rows["reader"] == first].merge(rows[rows["reader"] == second], on="case")
            if both.empty:
                continue
            pair: dict[str, Any] = {"readers": [first, second], "cases": len(both)}
            for x in ("tool", "reference"):
                a, b = both[f"rating_{x}_x"], both[f"rating_{x}_y"]
                pair[x] = {
                    "same_side": float(((a <= ACCEPTED) == (b <= ACCEPTED)).mean()),
                    "weighted_kappa": weighted_kappa(a.to_numpy(), b.to_numpy()),
                }
            agreement.append(pair)
    return {
        "readers": {name: _one_reader(rows[rows["reader"] == name]) for name in readers},
        "all_readers": pooled,
        "agreement": agreement,
    }
