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
