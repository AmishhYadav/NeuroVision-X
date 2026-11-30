"""Tests for scripts/paper_tables.py (synthetic frames only)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from tests.script_loader import load_script

mod = load_script("paper_tables")

ALPHA = 0.10


@pytest.mark.parametrize(
    ("lo", "hi", "expected"),
    [
        (0.05, 0.10, "holds"),  # ci_hi == alpha: "at most alpha" holds
        (0.05, 0.1000001, "inconclusive"),  # just above alpha
        (0.10, 0.12, "inconclusive"),  # ci_lo == alpha is not > alpha
        (0.1000001, 0.15, "VIOLATED"),
        (0.0, 0.05, "holds"),
        (math.nan, 0.05, "n/a"),
        (0.05, math.nan, "n/a"),
        (math.nan, math.nan, "n/a"),
    ],
)
def test_registered_verdict_edges(lo, hi, expected):
    assert mod.registered_verdict(lo, hi, ALPHA) == expected


def _rows():
    rows = []
    for model in ("m1", "m2"):
        for region in ("WT", "TC"):
            for g, (mean, lo, hi) in {
                "crc": (0.083, 0.0721, 0.0954),
                "rcps": (0.1, 0.09, 0.1),
            }.items():
                rows.append(
                    dict(model=model, region=region, guarantee=g, mean_miss_rate=mean,
                         ci_lo=lo, ci_hi=hi, dice_median=0.9544)
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_table_values_and_registered_verdict():
    text = mod.build_indist_table(
        _rows(), ["m1", "m2"], ["WT", "TC"], ALPHA, {"m1": "Model One"}, "cap", "tab:x", "hdr"
    )
    assert r"\label{tab:x}" in text and r"\caption{cap}" in text and text.startswith("% hdr")
    # 3 decimals, CI in brackets; RCPS ci_hi == alpha -> holds; unlabeled model keeps its key
    assert (
        "Model One & WT & 0.083 [0.072, 0.095] & 0.100 [0.090, 0.100] & holds / holds & 0.954"
        in text
    )
    assert r"m2 & TC &" in text
    assert text.count(r"\addlinespace") == 1  # between the two models only
    assert text.count("\\\\") == 5  # header + 4 data rows


def test_table_ignores_csv_verdict_column():
    df = _rows().assign(verdict="VIOLATED")  # a misleading CSV verdict must not leak in
    text = mod.build_indist_table(df, ["m1"], ["WT"], ALPHA, {}, "c", "l")
    assert "VIOLATED" not in text and "holds / holds" in text


def test_table_missing_row_raises():
    with pytest.raises(ValueError, match="missing row"):
        mod.build_indist_table(_rows(), ["m1"], ["ET"], ALPHA, {}, "c", "l")


def test_table_is_deterministic_and_written_unix(tmp_path):
    kwargs = dict(
        models=["m1"], regions=["WT"], alpha=ALPHA, model_labels={}, caption="c", label="l"
    )
    a = mod.build_indist_table(_rows(), **kwargs)
    b = mod.build_indist_table(_rows(), **kwargs)
    assert a == b
    p1 = mod.write_table(a, tmp_path / "x", "t")
    p2 = mod.write_table(b, tmp_path / "y", "t")
    assert p1.read_bytes() == p2.read_bytes() and b"\r" not in p1.read_bytes()


def test_nan_cell_prints_dashes():
    df = _rows()
    df.loc[0, ["mean_miss_rate", "ci_lo", "ci_hi"]] = float("nan")
    text = mod.build_indist_table(df, ["m1"], ["WT"], ALPHA, {}, "c", "l")
    assert "-- [--, --]" in text and "n/a / holds" in text
