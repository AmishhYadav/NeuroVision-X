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
    assert "% src\n\\begin{table*}[t]\n" in text and text.endswith("\\end{table*}\n")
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


# ---------------------------------------------------------------------------
# Appendix D builders
# ---------------------------------------------------------------------------

LABELS = {"m1": "Model One"}


def test_exact_rows_rejects_missing_duplicate_and_extra():
    df = pd.DataFrame({"k": ["a", "b"], "v": [1, 2]})
    assert mod.exact_rows(df, ["k"], [("a",), ("b",)], "t")[("b",)]["v"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        mod.exact_rows(pd.concat([df, df]), ["k"], [("a",), ("b",)], "t")
    with pytest.raises(ValueError, match="missing rows"):
        mod.exact_rows(df, ["k"], [("a",), ("b",), ("c",)], "t")
    with pytest.raises(ValueError, match="unexpected rows"):
        mod.exact_rows(df, ["k"], [("a",)], "t")


@pytest.mark.parametrize(
    ("p", "text"),
    [
        (math.nan, "--"),
        (0.0, "0"),
        (0.001, "0.001"),
        (1.0, "1.000"),
        (4.198e-18, r"$4.2\times10^{-18}$"),
    ],
)
def test_fmt_p(p, text):
    assert mod._fmt_p(p) == text


def test_wide_table_layout():
    text = mod.build_wide_table("@{}l@{}", ["H \\\\"], ["x \\\\"], "cap", "tab:w", ["src"])
    assert "% src\n\\begin{table*}[!tp]\n" in text and text.endswith("\\end{table*}\n")
    assert "\\toprule\nH \\\\\n\\midrule\nx \\\\\n\\bottomrule" in text


def test_read_by_model_takes_only_declared_models(tmp_path):
    old, new = tmp_path / "old.csv", tmp_path / "new.csv"
    pd.DataFrame({"model": ["a", "b"], "v": [1, 99]}).to_csv(old, index=False)  # b superseded
    pd.DataFrame({"model": ["b"], "v": [2]}).to_csv(new, index=False)
    sources = [{"path": str(old), "models": ["a"]}, {"path": str(new), "models": ["b"]}]
    assert mod.read_by_model(sources)["v"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="models absent"):
        mod.read_by_model([{"path": str(new), "models": ["a"]}])
    with pytest.raises(ValueError, match="claimed twice"):
        mod.read_by_model([sources[1], sources[1]])


def _frozen(file_verdict, mean=0.09, lo=0.07, hi=0.12):
    return pd.DataFrame(
        [
            dict(
                model="m1", region="TC", alpha=0.1, guarantee="crc", verdict=file_verdict,
                mean_miss_rate=mean, ci_lo=lo, ci_hi=hi, n=189.0 if mean == mean else math.nan,
                precision_median=0.9, dice_median=0.95, volume_ratio_median=1.0,
            ),
            dict(
                model="m1", region="TC", alpha=0.2, guarantee="crc", verdict="holds",
                mean_miss_rate=0.1, ci_lo=0.08, ci_hi=0.12, n=189.0, precision_median=0.9,
                dice_median=0.95, volume_ratio_median=1.0,
            ),
        ]
    )  # fmt: skip


def _frozen_body(df, derive):
    return mod.conformal_frozen_body(
        df, "test", ["m1"], ["TC"], [0.1, 0.2], ["crc"], LABELS, derive
    )


def test_frozen_body_derives_or_checks_the_verdict():
    body, n = _frozen_body(_frozen("holds"), derive=True)  # file says holds, interval does not
    assert n == 189
    assert (
        body[1] == r"TC & 0.10 & CRC & 0.0900 [0.0700, 0.1200] & inconclusive & 0.900 & 0.950 & "
        r"1.00 \\"
    )
    with pytest.raises(ValueError, match="rule says 'inconclusive'"):
        _frozen_body(_frozen("holds"), derive=False)


def test_frozen_body_infeasible_cells():
    nan = math.nan
    body, _ = _frozen_body(_frozen("infeasible", nan, nan, nan), derive=False)
    assert body[1].startswith("TC & 0.10 & CRC & -- & infeasible &")
    with pytest.raises(ValueError, match="feasibility"):
        _frozen_body(_frozen("infeasible"), derive=False)


def _resplits():
    return pd.DataFrame(
        [
            dict(
                model="m1", region="WT", alpha=0.1, guarantee=g, n_feasible=1000,
                mean_realised=0.0939, mcse_mean=0.0003, p_exceed=0.124, mcse_p=0.0104,
                verdict=v,
            )
            for g, v in (("crc", "holds"), ("rcps", "FAILS"))
        ]
    )  # fmt: skip


def test_resplit_body_prints_file_verdicts():
    body = mod.conformal_resplit_body(_resplits(), ["m1"], ["WT"], [0.1], LABELS)
    assert body[1] == (
        r"WT & 0.10 & 1000 & 0.0939 (0.0003) & holds & 1000 & 0.0939 & 0.124 (0.010) & FAILS \\"
    )
    with pytest.raises(ValueError, match="unknown verdicts"):
        mod.conformal_resplit_body(
            _resplits().assign(verdict="maybe"), ["m1"], ["WT"], [0.1], LABELS
        )


def _ladder():
    primary = pd.DataFrame(
        [
            dict(
                kind="a_b", model="m1", region="WT", L=10.0, mean_l0=0.08, mean_l4=0.2,
                diff=0.12, ci_lo=0.1, ci_hi=0.14, p_holm=1e-5, verdict="GRADED",
            )
        ]
    )  # fmt: skip
    verdicts = pd.DataFrame(
        [
            dict(
                kind="a_b", models_measured=1, graded_regions="WT",
                verdict="GRADED_ON_MEASURED_MODELS_ONLY",
            )
        ]
    )  # fmt: skip
    return primary, verdicts


def test_ladder_body_group_header_values_and_errors():
    primary, verdicts = _ladder()
    args = ({"a_b": ["m1"]}, ["WT"], LABELS)
    body = mod.ladder_body(primary, verdicts, *args)
    assert (
        r"\texttt{a\_b}: GRADED ON MEASURED MODELS ONLY (1 models; graded regions: WT)" in body[0]
    )
    assert r"0.1200 [0.1000, 0.1400] & $1.0\times10^{-5}$ & GRADED" in body[1]
    with pytest.raises(ValueError, match="measured on 3 models"):
        mod.ladder_body(primary, verdicts.assign(models_measured=3), *args)
    with pytest.raises(ValueError, match="unknown cell verdict"):
        mod.ladder_body(primary.assign(verdict="equal"), verdicts, *args)
    with pytest.raises(ValueError, match="duplicate"):
        mod.ladder_body(pd.concat([primary, primary]), verdicts, *args)


def _family():
    return pd.DataFrame(
        [
            dict(
                target="T", cohort="c", signal="QC", metric="auroc", estimable=True,
                delta=-0.2, lo=-0.35, hi=-0.05, p_holm=0.12, n=60, n_pos=12,
                verdict="inconclusive",
            )
        ]
    )  # fmt: skip


def test_detection_family_body():
    args = (["T"], {"c": "Coh"}, ["QC"])
    body = mod.detection_family_body(_family(), *args)
    assert body == [
        r"\multicolumn{4}{@{}l}{\emph{T, Coh: $n=60$, 12 unusable}} \\",
        r"QC & -0.200 [-0.350, -0.050] & 0.120 & inconclusive \\",
    ]
    with pytest.raises(ValueError, match="unknown verdicts"):
        mod.detection_family_body(_family().assign(verdict="equal"), *args)
    with pytest.raises(ValueError, match="estimable AUROC"):
        mod.detection_family_body(_family().assign(estimable=False), *args)


def test_detection_metrics_body_needs_one_oracle_per_group():
    base = dict(
        target="T", cohort="c", estimable=True, n=60, n_unusable=12, auroc=0.9, aurc=0.04,
        oracle_aurc=0.023, random_aurc=0.2,
    )  # fmt: skip
    df = pd.DataFrame([{**base, "signal": "ENT"}, {**base, "signal": "QC"}])
    args = (["T"], {"c": "Coh"}, ["ENT", "QC"])
    body = mod.detection_metrics_body(df, *args)
    assert "AURC oracle 0.023, random 0.200" in body[0] and body[1] == r"ENT & 0.900 & 0.040 \\"
    df.loc[1, "oracle_aurc"] = 0.5
    with pytest.raises(ValueError, match="oracle AURC"):
        mod.detection_metrics_body(df, *args)


def _gate(**override):
    row = dict(
        pipeline="p", beta=0.1, cohort="c", lam=0.2477, n=189, n_accepted=183.0, coverage=0.968,
        k_unusable_accepted=10.0, selective_risk=0.0546, cp_lo=0.0266, cp_hi=0.0982,
        silent_failure=0.053, over_refusal=0.021, verdict="holds",
    )  # fmt: skip
    return pd.DataFrame([{**row, **override}])


def test_risk_gate_body_checks_rule_and_prints_infeasible():
    args = ({"p": "Pipe"}, [0.1], {"c": "Coh"})
    body = mod.risk_gate_body(_gate(), *args)
    assert body[1].startswith("0.10 & Coh & 0.2477 & 183/189 & 0.968 & 10 & 0.055 [0.027, 0.098]")
    with pytest.raises(ValueError, match="rule 'holds'"):
        mod.risk_gate_body(_gate(verdict="VIOLATED"), *args)
    infeasible = _gate(verdict="gate_infeasible", lam=math.nan)
    assert mod.risk_gate_body(infeasible, *args)[1] == (
        r"0.10 & Coh & -- & -- & -- & -- & -- & -- & -- & gate infeasible \\"
    )
    with pytest.raises(ValueError, match="with a threshold"):
        mod.risk_gate_body(_gate(verdict="gate_infeasible"), *args)


def test_recalibration_body_cells_and_consistency():
    base = dict(model="m1", cohort="c", region="WT", alpha=0.05)
    df = pd.DataFrame(
        [
            {**base, "method": "crc", "k_needed": 25.0, "restorable": True,
             "dice_median": 0.827, "volume_ratio_median": 1.393},
            {**base, "method": "rcps", "k_needed": math.nan, "restorable": False,
             "dice_median": math.nan, "volume_ratio_median": math.nan},
        ]
    )  # fmt: skip
    args = (["m1"], ["c"], ["WT"], [0.05], LABELS)
    assert mod.recalibration_body(df, *args)[1] == r"WT & 0.05 & 25 (0.83, 1.39) & none \\"
    with pytest.raises(ValueError, match="disagree"):
        mod.recalibration_body(df.assign(restorable=True), *args)


def _budget():
    row = dict(
        cohort="c", bar=0.7, n=189, n_correct_accept=161, n_silent_failure=8,
        n_over_refusal=16, n_correct_refusal=4,
    )  # fmt: skip
    for p in ("p_accepted", "p_usable", "p_accepted_and_usable", "p_usable_given_accepted"):
        row.update({p: 0.8518518, f"{p}_lo": 0.7989418, f"{p}_hi": 0.8994709})
    return pd.DataFrame([row])


def test_error_budget_body_percentages_and_count_check():
    body = mod.error_budget_body({"Pipe": _budget()}, {"c": "Coh"}, [0.7])
    assert body[1].startswith("Coh (189) & 0.7 & 85.2 [79.9, 89.9] &")
    assert body[1].endswith(r"161 & 8 (4.2) & 16 & 4 \\")
    with pytest.raises(ValueError, match="do not sum"):
        mod.error_budget_body({"Pipe": _budget().assign(n_over_refusal=0)}, {"c": "Coh"}, [0.7])


def _budget_cfg(tmp_path, bars):
    pipelines = []
    for i, bar in enumerate(bars):
        summary, run_config = tmp_path / f"s{i}.csv", tmp_path / f"c{i}.yaml"
        _budget().to_csv(summary, index=False)
        OmegaConf.save(OmegaConf.create({"usable_bar": bar}), run_config)
        pipelines.append({"name": f"P{i}", "summary": str(summary), "run_config": str(run_config)})
    table = dict(stem="t", label="tab:t", caption="bar {bar}", bars=[0.7], pipelines=pipelines)
    return OmegaConf.create(
        {"out_dir": str(tmp_path / "out"), "cohort_labels": {"c": "C"}, "error_budget": table}
    )


def test_run_error_budget_deterministic_and_reads_the_bar(tmp_path):
    cfg = _budget_cfg(tmp_path, [0.7, 0.7])
    first = mod.run_error_budget(cfg)[0].read_bytes()
    assert first == mod.run_error_budget(cfg)[0].read_bytes()
    assert rb"\caption{bar 0.7}" in first and first.count(b"sha256=") == 4
    with pytest.raises(ValueError, match="different usable bars"):
        mod.run_error_budget(_budget_cfg(tmp_path, [0.7, 0.8]))


def _coverage(**changes) -> pd.DataFrame:
    rows = []
    for cohort, miss, factor in (("test", 0.10, 1.4), ("far", 0.25, 1.44), ("near", 0.05, 12.6)):
        for fit in ("F1", "F2"):
            rows.append(
                {
                    "model": "m",
                    "region": "WT",
                    "cohort": cohort,
                    "fit": fit,
                    "miscoverage": miss,
                    "verdict": "VIOLATED" if miss > 0.2 else "INCONCLUSIVE",
                    "median_width_factor": factor,
                }
            )
    return pd.DataFrame(rows).assign(**changes)


def test_volume_interval_body_by_hand():
    args = (["m"], {"m": "Model"}, ["WT"], ["test", "far"], ["F1", "F2"])
    body = mod.volume_interval_body(_coverage(), *args, ["far"])
    assert body == [r"Model & WT & 0.90 I / 0.90 I & 0.75 V / 0.75 V & 1.4 / 1.4 \\"]
    wide = mod.volume_interval_body(
        _coverage(), ["m"], {"m": "Model"}, ["WT"], ["far", "near"], ["F1"], ["far", "near"]
    )
    assert wide[0].endswith(r"& 1--13 \\")
    with pytest.raises(ValueError, match="missing rows"):
        mod.volume_interval_body(_coverage(region="TC"), *args, ["far"])


def test_volume_interval_table_matches_the_committed_file(tmp_path):
    cfg = OmegaConf.load(mod._CONFIG_DIR + "/analysis/paper_tables.yaml")
    cfg.out_dir = str(tmp_path)
    written = mod.run_volume_interval(cfg)[0]
    assert written.read_bytes() == (mod._REPO_ROOT / "paper/tables" / written.name).read_bytes()


def test_format_cell_by_hand():
    row = {"x": 0.12345, "lo": 0.1, "hi": 0.2, "v": "VIOLATED"}
    assert mod.format_cell(row, "{x:.3f} [{lo:.2f}, {hi:.2f}]", "v") == "0.123 [0.10, 0.20] V"
    assert mod.format_cell(row, "{x:+.2f}", None) == "+0.12"
    assert mod.format_cell({**row, "v": "infeasible"}, "{x:.3f}", "v") == "--"
    assert mod.format_cell({**row, "x": math.nan, "v": "holds"}, "{x:.3f}", "v") == "--"
    with pytest.raises(KeyError):
        mod.format_cell({**row, "v": "maybe"}, "{x:.3f}", "v")


def test_cell_table_body_order_and_completeness():
    df = pd.DataFrame(
        [
            {"m": m, "r": r, "a": a, "x": i, "v": "holds"}
            for i, (m, r, a) in enumerate(
                [("p", "WT", 0.1), ("p", "WT", 0.2), ("p", "TC", 0.1), ("p", "TC", 0.2)]
                + [("q", "WT", 0.1), ("q", "WT", 0.2), ("q", "TC", 0.1), ("q", "TC", 0.2)]
            )
        ]
    )
    rows = {"m": {"q": "Q", "p": "P"}, "r": {"WT": "WT", "TC": "TC"}}
    body = mod.cell_table_body(df, rows, {"a": {0.1: "x", 0.2: "y"}}, "{x:d}", "v", "t")
    assert body == [
        r"Q & WT & 4 H & 5 H \\",
        r"Q & TC & 6 H & 7 H \\",
        r"\addlinespace",
        r"P & WT & 0 H & 1 H \\",
        r"P & TC & 2 H & 3 H \\",
    ]
    with pytest.raises(ValueError, match="missing rows"):
        mod.cell_table_body(df.iloc[:-1], rows, {"a": {0.1: "x", 0.2: "y"}}, "{x:d}", "v", "t")


def test_cell_tables_match_the_committed_files(tmp_path):
    cfg = OmegaConf.load(mod._CONFIG_DIR + "/analysis/paper_tables.yaml")
    cfg.out_dir = str(tmp_path)
    written = mod.run_cell_tables(cfg)
    assert len(written) == len(cfg.cell_tables)
    for path in written:
        committed = mod._REPO_ROOT / "paper/tables" / path.name
        assert path.read_bytes() == committed.read_bytes(), path.name


# --- the summary table of the main text ----------------------------------------------------


def _shift_cells(rows):
    """Cells indexed by region and alpha: (region, alpha, miss, lo, hi)."""
    df = pd.DataFrame(rows, columns=["region", "alpha", "miss", "lo", "hi"])
    return df.set_index(["region", "alpha"]).assign(n=10)


def test_shift_row_by_hand():
    cells = _shift_cells(
        [
            ("WT", 0.1, 0.05, 0.03, 0.08),  # holds
            ("WT", 0.2, 0.30, 0.25, 0.35),  # violated, repaired at half the level
            ("TC", 0.1, 0.40, 0.30, 0.50),  # violated, still above alpha
            ("TC", 0.2, 0.22, 0.21, 0.25),  # violated, no threshold at half the level
        ]
    )
    half = _shift_cells(
        [
            ("TC", 0.2, math.nan, math.nan, math.nan),
            ("TC", 0.1, 0.11, 0.05, 0.20),  # inconclusive now, but its mean is above alpha
            ("WT", 0.2, 0.20, 0.15, 0.25),  # exactly alpha counts as repaired
            ("WT", 0.1, 0.02, 0.01, 0.04),  # was not violated, so it does not count
        ]
    )
    row = mod.shift_row(cells, half)
    assert (row["n"], row["n_cells"], row["n_violated"], row["n_repaired"]) == (10, 4, 3, 1)
    assert (row["ratio_min"], row["ratio_max"]) == (pytest.approx(0.5), pytest.approx(4.0))
    assert mod.shift_row(cells, None)["n_repaired"] is None
    with pytest.raises(ValueError, match="other cells"):
        mod.shift_row(cells, half.iloc[:3])
    with pytest.raises(ValueError, match="no miss rate"):
        mod.shift_row(half, None)


def test_read_shift_cells_filters_and_rejects_a_cell_read_twice(tmp_path):
    rows = [
        {"cohort": c, "region": r, "alpha": 0.1, "m": 0.2, "a": 0.1, "b": 0.3, "n": 5, "x": 2}
        for c in ("a", "b")
        for r in ("WT", "TC", "ET")
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "cells.csv", index=False)
    source = {"paths": [str(tmp_path / "cells.csv")], "miss": "m", "lo": "a", "hi": "b"}
    source |= {"n": ["n", "x"], "where": {"cohort": "a", "region": ["WT", "TC"]}}
    found = mod.read_shift_cells(source, ["region", "alpha"])
    assert found.index.tolist() == [("WT", 0.1), ("TC", 0.1)] and set(found["n"]) == {7}
    with pytest.raises(ValueError, match="twice"):  # two cohorts, but no key tells them apart
        mod.read_shift_cells({**source, "where": {"region": ["WT"]}}, ["region", "alpha"])
    with pytest.raises(ValueError, match="no rows"):
        mod.read_shift_cells({**source, "where": {"cohort": "c"}}, ["region", "alpha"])


def test_kinds_table_matches_the_committed_file(tmp_path):
    cfg = OmegaConf.load(mod._CONFIG_DIR + "/analysis/paper_tables.yaml")
    cfg.out_dir = str(tmp_path)
    (path,) = mod.run_kinds(cfg)
    committed = mod._REPO_ROOT / "paper/tables" / path.name
    assert path.read_bytes() == committed.read_bytes()
    text = path.read_text(encoding="utf-8")
    assert text.count(r"\begin{table}[t]") == 1 and "table*" not in text  # one IEEE column
