"""Tests for scripts/plot_paper_figures.py (synthetic frames only)."""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from matplotlib.container import ErrorbarContainer  # noqa: E402

from tests.script_loader import load_script  # noqa: E402

mod = load_script("plot_paper_figures")

EMPTY = {"WT": "exclude", "TC": "exclude", "ET": "zero"}
MODELS = ["m1", "m2", "m3"]


def _frame(extra_variants: bool = False) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for cohort in ("test", "ssa", "ped"):
            for region in ("WT", "TC", "ET"):
                for alpha in (0.05, 0.10, 0.20):
                    for g in ("crc", "rcps"):
                        infeasible = model == "m1" and region == "ET" and alpha == 0.05
                        rows.append(
                            dict(
                                model=model,
                                cohort=cohort,
                                region=region,
                                alpha=alpha,
                                guarantee=g,
                                empty=EMPTY[region],
                                grid="extended",
                                verdict="infeasible" if infeasible else "holds",
                                mean_miss_rate=float("nan") if infeasible else alpha / 2,
                                n=10,
                                ci_lo=float("nan") if infeasible else alpha / 4,
                                ci_hi=float("nan") if infeasible else alpha,
                            )
                        )
    df = pd.DataFrame(rows)
    if extra_variants:
        other = df.copy()
        other["grid"] = "v1"
        df = pd.concat([df, other])
    return df


def _write(tmp_path, df, name="a.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return p


def test_loader_filters_variants(tmp_path):
    p = _write(tmp_path, _frame(extra_variants=True))
    out = mod.load_realised([p], EMPTY, "extended")
    assert len(out) == 3 * 3 * 3 * 3 * 2
    assert set(out["grid"]) == {"extended"}


def test_loader_raises_on_duplicate_cells(tmp_path):
    df = _frame()
    p = _write(tmp_path, df)
    q = _write(tmp_path, df, "b.csv")
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_realised([p, q], EMPTY, "extended")


def test_loader_raises_on_missing_column(tmp_path):
    p = _write(tmp_path, _frame().drop(columns=["ci_lo"]))
    with pytest.raises(ValueError, match="ci_lo"):
        mod.load_realised([p], EMPTY, "extended")


def test_plot_structure_and_infeasible(tmp_path):
    df = mod.load_realised([_write(tmp_path, _frame())], EMPTY, "extended")
    fig = mod.plot_realised_vs_nominal(df, MODELS)
    assert len(fig.axes) == 9
    ax = fig.axes[6]  # ET row, test column: contains the infeasible m1 alpha=0.05 cells
    assert any(list(ln.get_xdata()) == [0, 0.25] and ln.get_linestyle() == "--" for ln in ax.lines)
    # 3 models x 2 guarantees x 3 alphas = 18 cells, 2 infeasible -> 16 error bars
    assert sum(isinstance(c, ErrorbarContainer) for c in ax.containers) == 16
    assert sum(ln.get_marker() == "x" for ln in ax.lines) == 2


def test_save_writes_three_files(tmp_path):
    df = mod.load_realised([_write(tmp_path, _frame())], EMPTY, "extended")
    fig = mod.plot_realised_vs_nominal(df, MODELS)
    text = mod.build_sidecar(df, "cmd", ["results/x/realised.csv"], "extended", EMPTY, "ci.")
    paths = mod.save_figure(fig, tmp_path / "out", "fig", 50, text)
    assert [p.suffix for p in paths] == [".pdf", ".png", ".txt"]
    assert all(p.exists() for p in paths)
    assert "results/x/realised.csv" in paths[2].read_text()


# --------------------------------------------------------------------------- #
# Figure 2
# --------------------------------------------------------------------------- #
def _gate_frames(tmp_path, break_silent=False):
    def row(pipeline, model, cohort, beta, n_acc, k, over):
        n = 100
        return dict(
            pipeline=pipeline,
            model=model,
            signal="",
            beta=beta,
            cohort=cohort,
            lam=0.1,
            n=n,
            n_accepted=n_acc,
            coverage=n_acc / n,
            k_unusable_accepted=k,
            selective_risk=k / n_acc,
            cp_lo=0.01,
            cp_hi=0.2,
            silent_failure=k / n + (0.5 if break_silent else 0.0),
            over_refusal=over,
            verdict="holds",
        )

    cells, dep = [], []
    for cohort in ("test", "ssa", "ped"):
        for beta in (0.05, 0.10):
            cells.append(row("P1", "neurovision", cohort, beta, 80, 8, 0.05))
            cells.append(row("P2", "neurovision", cohort, beta, 70, 7, 0.10))
            dep.append(row("deployed", "neurovision", cohort, beta, 90, 9, 0.02))
            dep.append(row("deployed", "other", cohort, beta, 90, 9, 0.02))
    c = tmp_path / "cells.csv"
    d = tmp_path / "deployed.csv"
    pd.DataFrame(cells).to_csv(c, index=False)
    pd.DataFrame(dep).to_csv(d, index=False)
    return c, d


def test_gate_outcomes_values_and_sum(tmp_path):
    c, d = _gate_frames(tmp_path)
    out = mod.load_gate_outcomes(c, d, ["P1", "P2"], "neurovision", 0.10)
    assert len(out) == 9
    r = out[(out["gate"] == "P1") & (out["cohort"] == "test")].iloc[0]
    assert r["accepted_usable"] == pytest.approx(0.72)
    assert r["accepted_unusable"] == pytest.approx(0.08)
    assert r["refused_usable"] == pytest.approx(0.05)
    assert r["refused_unusable"] == pytest.approx(0.15)  # 0.20 refused - 0.05 usable
    cols = ["accepted_usable", "accepted_unusable", "refused_usable", "refused_unusable"]
    assert (out[cols].sum(axis=1) - 1).abs().max() < 1e-9


def test_gate_outcomes_raises_when_silent_failure_disagrees(tmp_path):
    c, d = _gate_frames(tmp_path, break_silent=True)
    with pytest.raises(ValueError, match="silent_failure"):
        mod.load_gate_outcomes(c, d, ["P1", "P2"], "neurovision", 0.10)


def test_gate_outcomes_raises_on_unknown_beta(tmp_path):
    c, d = _gate_frames(tmp_path)
    with pytest.raises(ValueError, match="gates found"):
        mod.load_gate_outcomes(c, d, ["P1", "P2"], "neurovision", 0.33)


def test_gate_outcomes_plot_and_save(tmp_path):
    c, d = _gate_frames(tmp_path)
    out = mod.load_gate_outcomes(c, d, ["P1", "P2"], "neurovision", 0.10)
    fig = mod.plot_risk_gate_outcomes(out, ["deployed", "P1", "P2"], gate_labels={"P1": "One"})
    assert len(fig.axes) == 3
    # 3 bars x 4 outcomes per panel
    assert len(fig.axes[0].patches) == 12
    assert any("holds" in t.get_text() for t in fig.axes[0].texts)
    paths = mod.save_figure(fig, tmp_path / "o", "f2", 50, "x")
    assert all(p.exists() for p in paths)


# --------------------------------------------------------------------------- #
# Figure 3
# --------------------------------------------------------------------------- #
def _recal_frames(tmp_path, dup=False):
    splits, kn = [], []
    for model in ("m1", "m2"):
        for cohort, region in (("ssa", "WT"), ("ped", "TC")):
            for method in ("crc", "rcps"):
                dead = cohort == "ped"  # PED TC: infeasible at every k
                for k in (5, 10, 20):
                    splits.append(
                        dict(
                            model=model, cohort=cohort, region=region, alpha=0.10,
                            method=method, k=k, n_splits=1000,
                            feasible_rate=0.0 if dead else (0.5 if k == 5 else 1.0),
                            mean_realised_risk=float("nan") if dead else 0.05 + k / 1000,
                            dice_median=float("nan") if dead else 0.8,
                        )
                    )  # fmt: skip
                kn.append(
                    dict(
                        model=model, cohort=cohort, region=region, alpha=0.10, method=method,
                        k_needed=float("nan") if dead else 10.0, restorable=not dead,
                        frozen_dice_median=0.9,
                    )
                )  # fmt: skip
    if dup:
        splits.append(splits[0])
    a = tmp_path / "s.csv"
    b = tmp_path / "k.csv"
    pd.DataFrame(splits).to_csv(a, index=False)
    pd.DataFrame(kn).to_csv(b, index=False)
    return a, b


def test_recalibration_loader_and_duplicates(tmp_path):
    a, b = _recal_frames(tmp_path)
    s, k = mod.load_recalibration(a, b, 0.10)
    assert len(s) == 2 * 2 * 2 * 3 and len(k) == 8
    a2, b2 = _recal_frames(tmp_path, dup=True)
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_recalibration(a2, b2, 0.10)


def test_recalibration_plot_values_and_annotation(tmp_path):
    a, b = _recal_frames(tmp_path)
    s, k = mod.load_recalibration(a, b, 0.10)
    panels = [("ssa", "WT"), ("ped", "TC")]
    fig = mod.plot_recalibration_cost(s, k, ["m1", "m2"], panels, 0.10)
    assert len(fig.axes) == 4  # 2 rows x 2 panels
    top_ped = fig.axes[1]
    assert any("not restorable" in t.get_text() for t in top_ped.texts)
    top_ssa = fig.axes[0]
    # plotted value for m1/crc at k=10 is 0.05 + 10/1000, read off the line data
    ys = [y for ln in top_ssa.lines if len(ln.get_xdata()) == 3 for y in ln.get_ydata()]
    assert pytest.approx(0.06) in list(ys)
    # a k_needed tick exists, and k=5 points (feasible_rate 0.5) are hollow
    assert any(ln.get_marker() == "|" for ln in top_ssa.lines)
    assert any(
        ln.get_marker() == "o" and ln.get_markerfacecolor() == "white" for ln in top_ssa.lines
    )
    paths = mod.save_figure(fig, tmp_path / "o", "f3", 50, "x")
    assert all(p.exists() for p in paths)


def test_save_is_byte_identical_across_runs(tmp_path):
    df = mod.load_realised([_write(tmp_path, _frame())], EMPTY, "extended")
    fig = mod.plot_realised_vs_nominal(df, MODELS)
    first = mod.save_figure(fig, tmp_path / "a", "f", 50, "x")
    second = mod.save_figure(fig, tmp_path / "b", "f", 50, "x")
    assert first[0].read_bytes() == second[0].read_bytes()  # PDF
    assert first[1].read_bytes() == second[1].read_bytes()  # PNG


def _severity_frames(tmp_path):
    rows = []
    for model in ("m1", "m2"):
        rows.append(("none", 0, model, "WT", 0.08))
        for kind in ("bias", "motion"):
            if model == "m2" and kind == "bias":
                continue  # a model cut for a kind: no rows
            for lvl in (2, 3, 4):
                rows.append((kind, lvl, model, "WT", 0.08 + 0.02 * lvl))
    desc = pd.DataFrame(
        [
            dict(model=m, kind=k, level_index=lv, quantity="realised_risk", region=rg,
                 alpha=0.10, method="crc_v1", n=189, value=v, ci_lo=v - 0.01, ci_hi=v + 0.01)
            for k, lv, m, rg, v in rows
        ]
        + [  # a row the loader must ignore: other quantity
            dict(model="m1", kind="bias", level_index=2, quantity="dice", region="WT",
                 alpha=float("nan"), method=float("nan"), n=189, value=0.9, ci_lo=0, ci_hi=1)
        ]
    )  # fmt: skip
    ver = pd.DataFrame(
        [
            dict(kind="bias", models_measured=1, graded_regions="WT", verdict="GRADED"),
            dict(kind="motion", models_measured=2, graded_regions="", verdict="NOT GRADED"),
        ]
    )
    a, b = tmp_path / "d.csv", tmp_path / "v.csv"
    desc.to_csv(a, index=False)
    ver.to_csv(b, index=False)
    return a, b


def test_severity_loader_copies_clean_level_and_checks_duplicates(tmp_path):
    a, b = _severity_frames(tmp_path)
    risk, _ = mod.load_severity(a, b, 0.10, "crc_v1")
    bias_m1 = risk[(risk["kind"] == "bias") & (risk["model"] == "m1")]
    assert sorted(bias_m1["level_index"]) == [0, 2, 3, 4]  # clean level 0 prepended
    assert not (risk["quantity"] != "realised_risk").any()
    d = pd.read_csv(a)
    pd.concat([d, d.iloc[[0]]]).to_csv(a, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        mod.load_severity(a, b, 0.10, "crc_v1")


def test_severity_plot_verdicts_and_values(tmp_path):
    a, b = _severity_frames(tmp_path)
    risk, ver = mod.load_severity(a, b, 0.10, "crc_v1")
    fig = mod.plot_severity_dose_response(risk, ver, ["m1", "m2"], ["bias", "motion"], ["WT"], 0.10)
    assert len(fig.axes) == 2
    assert [t.get_text() for t in fig.axes[0].texts] == ["GRADED"]
    assert [t.get_text() for t in fig.axes[1].texts] == ["NOT GRADED"]
    # bias panel: only m1 has a line (m2 was cut); its level-4 point is 0.08 + 0.02*4
    lines = [ln for ln in fig.axes[0].lines if len(ln.get_xdata()) == 4 and ln.get_marker() == "o"]
    assert len(lines) == 1
    assert lines[0].get_ydata()[-1] == pytest.approx(0.16)
    paths = mod.save_figure(fig, tmp_path / "o", "f4", 50, "x")
    assert all(p.exists() for p in paths)


# --------------------------------------------------------------------------- #
# Figure 5
# --------------------------------------------------------------------------- #
def _dicom_files(tmp_path, bad_n=False):
    import json

    rows = []
    # 6 studies with a mask (carry QC 0.95 x4, 0.80 x2 -> excluded); 4 thick-slice refusals
    for i in range(6):
        qc = 0.95 if i < 4 else 0.80
        rows.append(
            dict(case_id=f"c{i}", carry_qc_dice=qc, thick_slice_refusal=False,
                 override_carry_qc_dice=float("nan"), research_dice_WT=0.95,
                 atlas_dice_WT=0.6 + 0.05 * i, carried_dice_WT=0.90 + 0.01 * i,
                 override_carried_dice_WT=float("nan"))
        )  # fmt: skip
    for i in range(4):
        qc = 0.95 if i < 3 else 0.5
        rows.append(
            dict(case_id=f"t{i}", carry_qc_dice=float("nan"), thick_slice_refusal=True,
                 override_carry_qc_dice=qc, research_dice_WT=float("nan"),
                 atlas_dice_WT=float("nan"), carried_dice_WT=float("nan"),
                 override_carried_dice_WT=0.8 + 0.01 * i)
        )  # fmt: skip
    pc = pd.DataFrame(rows)
    pop = pc[pc["case_id"].isin([f"c{i}" for i in range(4)])]
    diff = pop["carried_dice_WT"] - pop["research_dice_WT"]
    e1 = dict(
        carry_qc_threshold=0.9, n_population=5 if bad_n else 4,
        n_excluded_carry_qc=2, excluded_carry_qc_case_ids=["c4", "c5"],
        per_region=[dict(region="WT", n=4, median_diff=diff.median(), mean_diff=diff.mean())],
    )  # fmt: skip
    e2 = dict(
        usable_threshold=0.7, carry_qc_threshold=0.9, n_thick=4, n_excluded=1,
        excluded_case_ids=["t3"], carried=dict(n=3),
    )  # fmt: skip
    e3 = pd.DataFrame(
        [
            dict(row=r, column=c, value=0.3, ci_lo=0.2, ci_hi=0.4, n=10)
            for r in ("p_accepted_and_usable", "p_silent_failure")
            for c in ("atlas", "carried", "overridden")
        ]
    )
    paths = [tmp_path / n for n in ("pc.csv", "e1.json", "e2.json", "e3.csv")]
    pc.to_csv(paths[0], index=False)
    paths[1].write_text(json.dumps(e1))
    paths[2].write_text(json.dumps(e2))
    e3.to_csv(paths[3], index=False)
    return paths


def test_real_dicom_loader_recomputes_populations(tmp_path):
    paired, over, e3 = mod.load_real_dicom(*_dicom_files(tmp_path))
    assert len(paired) == 4 and len(over) == 3 and len(e3) == 6
    assert set(paired["case_id"]) == {"c0", "c1", "c2", "c3"}


def test_real_dicom_loader_stops_when_e1_disagrees(tmp_path):
    with pytest.raises(ValueError, match="E1 n"):
        mod.load_real_dicom(*_dicom_files(tmp_path, bad_n=True))


def test_real_dicom_plot_and_save(tmp_path):
    paired, over, e3 = mod.load_real_dicom(*_dicom_files(tmp_path))
    fig = mod.plot_real_dicom(paired, over, e3)
    assert len(fig.axes) == 2
    ax = fig.axes[0]
    # usable bar present; 4 paired studies -> 4 grey joining lines (3 points each)
    assert any(list(ln.get_ydata()) == [0.7, 0.7] for ln in ax.lines)
    assert sum(len(ln.get_xdata()) == 3 and ln.get_marker() == "None" for ln in ax.lines) == 4
    paths = mod.save_figure(fig, tmp_path / "o", "f5", 50, "x")
    assert all(p.exists() for p in paths)


# --------------------------------------------------------------------------- #
# Figure 6 (synthetic volumes written to tmp_path)
# --------------------------------------------------------------------------- #
def _montage_table():
    return pd.DataFrame(
        {
            "case_id": ["a", "b", "c", "d", "e", "f", "g"],
            "accepted": [True, True, True, True, False, False, True],
            "usable": [True, True, True, False, False, False, False],
            "dice_WT": [0.90, 0.80, 0.95, 0.5, 0.2, 0.1, 0.4],
        }
    )


def test_select_montage_case_rules():
    t = _montage_table()
    # accepted & usable: Dice 0.90/0.80/0.95, median 0.90 -> "a"
    assert mod.select_montage_case(t, True, True, "median") == "a"
    # accepted & unusable: d (0.5) and g (0.4), median 0.45: tie -> smaller id "d"
    assert mod.select_montage_case(t, True, False, "median") == "d"
    # refused & unusable: lowest Dice -> "f"
    assert mod.select_montage_case(t, False, False, "min") == "f"
    # no refused & usable case -> None
    assert mod.select_montage_case(t, False, True, "min") is None
    # row order must not matter
    assert mod.select_montage_case(t.iloc[::-1], True, False, "median") == "d"
    with pytest.raises(ValueError, match="pick"):
        mod.select_montage_case(t, True, True, "mean")


def _montage_case(tmp_path, name="case1"):
    import numpy as np
    from omegaconf import OmegaConf

    size = 16
    label = np.zeros((size, size, size), dtype=np.int64)
    label[4:12, 4:12, 4:12] = 2  # WT only (edema)
    label[5:11, 5:11, 5:11] = 1  # TC (necrotic core)
    label[6:10, 6:10, 6:10] = 3  # ET, 64 voxels >= min_component_size 50
    prep = tmp_path / "prep" / name
    prep.mkdir(parents=True)
    np.save(prep / "label.npy", label.astype(np.uint8))
    np.save(prep / "image.npy", np.random.default_rng(0).normal(size=(4, size, size, size)))
    regions = np.stack([label == 3, (label == 1) | (label == 3), label > 0]).astype(np.float32)
    logits = np.where(regions > 0, 10.0, -10.0).astype(np.float16)  # prediction == reference
    (tmp_path / "ev" / "logits").mkdir(parents=True)
    np.save(tmp_path / "ev" / "logits" / f"{name}.npy", logits)
    cohort = {
        "name": "Synthetic",
        "eval_dir": str(tmp_path / "ev"),
        "prep_dir": str(tmp_path / "prep"),
    }
    pp = dict(
        threshold=0.5, enforce_nesting=True, min_component_size=50, connectivity=1,
        keep_largest_only=False, et_min_volume=0,
    )  # fmt: skip
    cfg = OmegaConf.create({"inference": {"postprocess": pp}})
    return cohort, cfg


def test_failure_montage_draws_and_checks_dice(tmp_path):
    cohort, cfg = _montage_case(tmp_path)
    row = pd.Series({"case_id": "case1", "dice_ET": 1.0, "dice_TC": 1.0, "dice_WT": 1.0,
                     "decision": "proceed"})  # fmt: skip
    table = pd.DataFrame([row])
    fig, records = mod.plot_failure_montage(
        [cohort], [{"typical": "case1", "refused": None}], [table],
        [("typical", "Typical"), ("refused", "Refused")], cfg,
    )  # fmt: skip
    assert records[0]["case_id"] == "case1" and records[0]["dice_WT"] == pytest.approx(1.0)
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert any("none in this cohort" in t for t in texts)  # the role with no case
    assert any("case1" in t and "proceed" in t for t in texts)
    # wrong table Dice -> the sanity check must fail loudly
    bad = table.assign(dice_WT=0.5)
    with pytest.raises(AssertionError, match="Dice sanity check"):
        mod.plot_failure_montage(
            [cohort], [{"typical": "case1"}], [bad], [("typical", "Typical")], cfg
        )


def test_failure_montage_skips_without_local_data(tmp_path, caplog):
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "out_dir": str(tmp_path),
            "dpi": 50,
            "failure_montage": {
                "stem": "m",
                "dice_col": "dice_WT",
                "cohorts": [
                    {"name": "X", "per_case": str(tmp_path / "nope.csv"),
                     "eval_dir": str(tmp_path / "ev"), "prep_dir": str(tmp_path / "prep")}
                ],
                "roles": [],
            },
        }
    )  # fmt: skip
    with caplog.at_level("WARNING"):
        assert mod.run_failure_montage(cfg) == []
    assert "SKIPPED" in caplog.text and "local" in caplog.text
    assert not list(tmp_path.glob("m.*"))
