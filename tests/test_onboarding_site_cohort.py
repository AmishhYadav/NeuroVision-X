"""Tests for neurovision.onboarding.site_cohort. Tiny synthetic (3, 6, 6, 6) cases, CPU only.

On-disk format (as scripts/evaluate.py and scripts/preprocess.py write it):
  <eval>/logits/<case>.npy        fp16 (3, D, H, W), channels (ET, TC, WT)
  <eval>/per_case_metrics.csv     case_id, dice_WT, dice_TC, dice_ET
  <prep>/<case>/{image,label}.npy, meta.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurovision.onboarding.site_cohort import SiteCohort, load_site_cohort

SHAPE = (6, 6, 6)


def _label(with_et: bool = True) -> np.ndarray:
    lab = np.zeros(SHAPE, dtype=np.uint8)
    lab[1, 1, :4] = 2  # edema (WT only)
    lab[2, 2, :2] = 1  # necrotic core (TC, WT)
    if with_et:
        lab[3, 3, :2] = 3  # enhancing (ET, TC, WT)
    return lab


def _logits(lab: np.ndarray) -> np.ndarray:
    out = np.full((3,) + SHAPE, -6.0, dtype=np.float32)
    out[0][lab == 3] = 3.0
    out[1][(lab == 1) | (lab == 3)] = 3.0
    out[2][lab > 0] = 2.0
    return out.astype(np.float16)


def _build(
    root: Path,
    n: int = 12,
    no_et: tuple[str, ...] = (),
    no_label: tuple[str, ...] = (),
    no_logits: tuple[str, ...] = (),
    drop_metrics: tuple[str, ...] = (),
    empty_wt: tuple[str, ...] = (),
    bad_label: tuple[str, ...] = (),
) -> tuple[Path, Path, list[str]]:
    """Writes a site; the keyword arguments each break one thing."""
    ids = [f"s{i:02d}" for i in range(n)]
    prep, ev = root / "prep", root / "eval"
    (ev / "logits").mkdir(parents=True)
    for cid in ids:
        lab = _label(with_et=cid not in no_et)
        if cid in empty_wt:
            lab = np.zeros(SHAPE, dtype=np.uint8)
        if cid in bad_label:
            lab[0, 0, 0] = 4  # raw BraTS label that should have been remapped
        (prep / cid).mkdir(parents=True)
        np.save(prep / cid / "image.npy", np.zeros((1,) + SHAPE, dtype=np.float32))
        if cid not in no_label:
            np.save(prep / cid / "label.npy", lab)
            (prep / cid / "meta.json").write_text(json.dumps({"spacing": [1.0, 1.0, 1.0]}))
        if cid not in no_logits:
            np.save(ev / "logits" / f"{cid}.npy", _logits(lab))
    metric_ids = [c for c in ids if c not in drop_metrics]
    pd.DataFrame({"case_id": metric_ids, "dice_WT": 0.9, "dice_TC": 0.8, "dice_ET": 0.7}).to_csv(
        ev / "per_case_metrics.csv", index=False
    )
    return prep, ev, ids


def _load(root: Path, prep: Path, ev: Path, **kw) -> SiteCohort:
    return load_site_cohort(prep, ev, model="neurovision", curves_cache_dir=root / "cache", **kw)


def test_happy_path_aligned(tmp_path: Path) -> None:
    prep, ev, ids = _build(tmp_path, no_et=("s03", "s07"))
    cohort = _load(tmp_path, prep, ev)
    assert cohort.case_ids == tuple(ids)
    assert list(cohort.dice.index) == ids and list(cohort.dice.columns) == [
        "dice_WT",
        "dice_TC",
        "dice_ET",
    ]
    assert list(cohort.ent.index) == ids and np.isfinite(cohort.ent).all()
    for region in ("WT", "TC", "ET"):
        assert [c.case_id for c in cohort.curves[region]] == ids  # aligned, none dropped
        assert all(c.region == region for c in cohort.curves[region])
    assert cohort.sha256_inputs["logits_n_files"] == "12"
    assert len(cohort.sha256_inputs["per_case_metrics.csv"]) == 64
    assert cohort.model == "neurovision"


def test_et_empty_handled_under_zero(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, no_et=("s03", "s07"))
    cohort = _load(tmp_path, prep, ev)
    et = {c.case_id: c for c in cohort.curves["ET"]}
    assert et["s03"].empty_gt and et["s07"].empty_gt
    assert np.all(et["s03"].miss_rate_with("zero") == 0.0)  # kept in the list, scored as zero
    assert cohort.n_excluded_empty == {"WT": 0, "TC": 0, "ET": 0}  # zero rule: nothing excluded
    # Under "exclude" the same two cases are counted as excluded.
    cohort2 = _load(tmp_path, prep, ev, empty={"ET": "exclude", "TC": "exclude", "WT": "exclude"})
    assert cohort2.n_excluded_empty["ET"] == 2


def test_k_below_minimum_refused(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, n=9)
    with pytest.raises(ValueError, match=r"k=9 < 10: CRC at alpha 0.10 is infeasible below 9"):
        _load(tmp_path, prep, ev)


def test_logits_without_label(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, no_label=("s04",))
    with pytest.raises(ValueError, match="have logits but are missing.*s04"):
        _load(tmp_path, prep, ev)


def test_label_without_logits_lists_ids(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, no_logits=("s02", "s05"))
    with pytest.raises(ValueError, match=r"no logits.*s02.*s05"):
        _load(tmp_path, prep, ev)


def test_metrics_logits_mismatch(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, drop_metrics=("s06",))
    with pytest.raises(ValueError, match=r"different cases.*s06"):
        _load(tmp_path, prep, ev)


def test_empty_wt_reference_is_error(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, empty_wt=("s08",))
    with pytest.raises(ValueError, match=r"empty whole-tumour.*s08"):
        _load(tmp_path, prep, ev)


def test_label_values_outside_set(tmp_path: Path) -> None:
    prep, ev, _ = _build(tmp_path, bad_label=("s01",))
    with pytest.raises(ValueError, match=r"outside \{0,1,2,3\}.*s01"):
        _load(tmp_path, prep, ev)
