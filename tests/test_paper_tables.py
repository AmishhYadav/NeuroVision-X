"""Tests for scripts/paper_tables.py (synthetic frames only)."""

from __future__ import annotations

import math

import pandas as pd
import pytest
from omegaconf import OmegaConf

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


def test_simple_table_layout_and_cell_count():
    text = mod.build_simple_table("@{}lr@{}", ["A", "$n$"], [["x", "3"]], "cap", "tab:y", ["src"])
    assert "% src\n\\begin{table}[t]\n" in text and text.endswith("\\end{table}\n")
    assert r"\caption{cap}" in text and r"\label{tab:y}" in text
    assert "A & $n$ \\\\\n\\midrule\nx & 3 \\\\\n\\bottomrule" in text
    with pytest.raises(ValueError, match="2 cells"):
        mod.build_simple_table("@{}lr@{}", ["A", "B"], [["x"]], "c", "l")


def _split_file(tmp_path, content):
    path = tmp_path / "splits.yaml"
    OmegaConf.save(OmegaConf.create(content), path)
    return str(path)


def test_cohort_rows_count_cases_and_fill_seed(tmp_path):
    split = _split_file(tmp_path, {"train": ["a", "b", "c"], "val": [], "meta": {"seed": 7}})
    row = dict(name="N", split_file=split, split="train", role="R", notes="seed {seed}")
    assert mod.cohort_rows([row]) == [["N", "3", "R", "seed 7"]]
    for bad in ("val", "test"):  # empty list, missing key
        with pytest.raises(ValueError, match="missing or empty"):
            mod.cohort_rows([{**row, "split": bad}])


def _summary():
    base = dict(
        median_ncr_share=0.0881, median_ed_share=0.00006, median_et_share=0.216,
        median_tc_wt=0.99994, frac_ed_share_below_low_ed_share=0.7475,
    )  # fmt: skip
    return pd.DataFrame(
        [
            dict(kind="reference", name="c1", n=99, **base),
            # a prediction row of the same name must be ignored
            dict(kind="prediction", name="c1", n=5, **base),
        ]
    )


def test_composition_rows_format_and_errors():
    assert mod.composition_rows(_summary(), {"c1": "One"}) == [
        ["One", "99", "0.09", "0.00", "0.22", "1.00", "75\\%"]
    ]
    with pytest.raises(ValueError, match="one reference row"):
        mod.composition_rows(_summary(), {"c2": "Two"})
    broken = _summary().assign(median_et_share=math.nan)
    with pytest.raises(ValueError, match="missing value"):
        mod.composition_rows(broken, {"c1": "One"})


def test_corruption_rows_values_order_and_errors():
    kinds = {"a_b": [1, 2], "z": [0.05, 0.1]}
    spec = {
        "z": {"parameter": "deg {degree}, {line_pct} pct", "fmt": ".2f"},
        "a_b": {"parameter": "$x$", "fmt": "d"},
    }
    rows = mod.corruption_rows(kinds, spec)
    # row order follows the table config; degree and line share come from corruptions.py
    assert rows == [
        [r"\texttt{z}", "deg 3, 40 pct", "0.05", "0.10"],
        [r"\texttt{a\_b}", "$x$", "1", "2"],
    ]
    with pytest.raises(ValueError, match="would round"):
        mod.corruption_rows(kinds, {**spec, "z": {"parameter": "p", "fmt": ".1f"}})
    with pytest.raises(ValueError, match="kinds differ"):
        mod.corruption_rows(kinds, {"z": spec["z"]})


def test_run_cohorts_is_byte_deterministic(tmp_path):
    split = _split_file(tmp_path, {"test": ["a"], "meta": {"seed": 1}})
    row = dict(name="N", split_file=split, split="test", role="R", notes="x")
    cfg = OmegaConf.create(
        {
            "out_dir": str(tmp_path / "out"),
            "cohorts": {"stem": "t", "label": "tab:t", "caption": "c", "rows": [row]},
        }
    )
    first = mod.run_cohorts(cfg)[0].read_bytes()
    assert first == mod.run_cohorts(cfg)[0].read_bytes()
    assert b"N & 1 & R & x" in first and b"sha256=" in first
