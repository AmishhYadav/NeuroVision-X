"""Hydra entry point: which tissue are the missed paediatric tumour-core voxels? (exploratory)

Adult-trained models miss part of the paediatric tumour core (TC) at every threshold. The adult
training labels have ONE class for the non-enhancing core. A newer paediatric release splits it into
non-enhancing tumour (NET) and cyst (CC). For the patients present in both releases, this script
counts which of the two (or enhancing tumour, ET) the missed TC voxels are.

The order of work, each step stopping the run if it fails:

  1. Check the new masks against their committed SHA-256 hashes.
  2. Rebuild the patient match between the two releases from the labels alone (patient numbers were
     reassigned) and require it to equal the committed table.
  3. "Bridge": with the OLD labels, reproduce the published per-case TC voxel and missed-voxel
     counts as exact integers. Only then is this script reading the logits as the paper did.
  4. Count missed voxels per tissue, with a case-level bootstrap. No threshold is chosen here; all
     of them were published before.

Protocol: docs/research_docs/preregistrations/preregistration_ped_decomposition.md (binding).

Run:  python scripts/ped_decomposition.py
Then: python scripts/sync_results.py   (mirrors outputs/ped_decomposition/ into results/)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from neurovision.analysis.replay import available_logit_cases, load_case_logits
from neurovision.data.transforms import REGION_NAMES
from neurovision.uncertainty.conformal import CaseLossCurve, load_curves_npz
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging
from neurovision.utils.seed import set_seed

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = str(_REPO_ROOT / "configs")


def _load_script(name: str) -> Any:
    """Loads `scripts/<name>.py` by path (scripts/ is not a package); reuses a loaded copy."""
    key = f"{name}_script"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _REPO_ROOT / "scripts" / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import plumbing
        raise ImportError(f"ped_decomposition: cannot import scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


_cd = _load_script("conformal_calibration_draw")  # sister script: path and git helpers
_resolve = _cd._resolve
_rel = _cd._rel
git_sha = _cd.git_sha

_SEG_SUFFIX = "-seg.nii.gz"
_TC_CHANNEL = REGION_NAMES.index("TC")
_WT_CHANNEL = REGION_NAMES.index("WT")

# Columns of every per-tissue count array, in this order.
TISSUES = ("ET", "NET", "CC", "unassigned")
# New label value (0 background, 1 ET, 2 NET, 3 CC, 4 oedema) -> column of TISSUES. Inside the old
# tumour core, a voxel the new mask calls background or oedema belongs to no core tissue.
_TISSUE_OF_NEW_LABEL = np.array([3, 0, 1, 2, 3])
# New label value -> old scheme (0 background, 1 NCR/NET, 2 oedema, 3 ET).
_OLD_OF_NEW_LABEL = np.array([0, 3, 1, 1, 2], dtype=np.uint8)
# What is reported: each tissue alone, the two halves of the old non-enhancing class, and all TC.
_GROUPS: dict[str, tuple[int, ...]] = {
    "ET": (0,),
    "NET": (1,),
    "CC": (2,),
    "unassigned": (3,),
    "NET_or_CC": (1, 2),
    "TC": (0, 1, 2, 3),
}
# The protocol's third condition: MORE than this share of missed voxels lies inside the model's WT.
_INSIDE_WT_BAR = 0.5
_CROSSWALK_COLUMNS = (
    "id_2023",
    "id_tcia_v1",
    "dice_wt",
    "dice_tc",
    "dice_et",
    "runner_up_wt",
    "identical_after_merge",
    "accepted",
    "reason",
)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(mask_dir: Path, manifest: Path) -> list[str]:
    """Checks every mask file against the committed SHA-256 list.

    Args:
        mask_dir: Folder of `<id>-seg.nii.gz` files.
        manifest: Lines of `<sha256>  <path>`; `#` starts a comment line. Matched by file name.

    Returns:
        The file names, sorted.

    Raises:
        ValueError: A file is missing, unlisted, or its hash differs.
    """
    expected: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, path_text = line.split(maxsplit=1)
        name = Path(path_text.strip()).name
        if name in expected:
            raise ValueError(f"manifest lists {name} twice")
        expected[name] = digest
    # Hidden files (macOS drops .DS_Store into folders) are not data.
    found = {p.name for p in mask_dir.iterdir() if not p.name.startswith(".")}
    missing, extra = sorted(set(expected) - found), sorted(found - set(expected))
    if missing or extra:
        raise ValueError(
            f"{mask_dir} does not match the manifest: missing {missing[:5]} ({len(missing)}), "
            f"extra {extra[:5]} ({len(extra)})"
        )
    wrong = [n for n, d in sorted(expected.items()) if _sha256(mask_dir / n) != d]
    if wrong:
        raise ValueError(f"hash mismatch against the manifest: {wrong[:5]} ({len(wrong)} files)")
    return sorted(expected)


def load_mask(path: Path, shape: tuple[int, ...], affine: np.ndarray) -> np.ndarray:
    """Reads one four-label mask, shape `(D, H, W)`, on the uncropped grid.

    Raises:
        ValueError: Shape or affine differ from the old cases' grid, or a value is not 0..4.
    """
    image = nib.load(path)
    if tuple(image.shape) != tuple(shape):
        raise ValueError(f"{path.name}: shape {image.shape} differs from the cases' {tuple(shape)}")
    if not np.allclose(image.affine, affine, rtol=0.0, atol=1e-4):
        raise ValueError(f"{path.name}: affine differs from the cases' affine")
    data = np.asanyarray(image.dataobj)
    if not np.isin(data, (0, 1, 2, 3, 4)).all():
        raise ValueError(f"{path.name}: label values outside 0..4: {np.unique(data)[:10]}")
    return data.astype(np.uint8)


def crop_slices(meta: dict[str, Any]) -> tuple[slice, ...]:
    """The preprocessing crop `meta["bbox"]` as slices into the uncropped grid."""
    return tuple(slice(int(a), int(b)) for a, b in meta["bbox"])


def load_old_label(case_dir: Path, meta: dict[str, Any]) -> np.ndarray:
    """Reads one cropped old-scheme label, `(D, H, W)`, values 0..3.

    Raises:
        ValueError: Its shape is not the bbox extent, or a value is not 0..3.
    """
    label = np.load(case_dir / "label.npy")
    extent = tuple(int(b) - int(a) for a, b in meta["bbox"])
    if label.shape != extent:
        raise ValueError(f"{case_dir.name}: label shape {label.shape} != bbox extent {extent}")
    if not np.isin(label, (0, 1, 2, 3)).all():
        raise ValueError(f"{case_dir.name}: old label values outside 0..3")
    return label


def read_case_metas(prep_dir: Path) -> dict[str, dict[str, Any]]:
    """Reads `<prep_dir>/<id>/meta.json` for every case folder, sorted by id.

    All cases must share one uncropped grid, because every old case is compared with every new mask.

    Raises:
        ValueError: A case was reoriented, or the grids differ.
    """
    metas: dict[str, dict[str, Any]] = {}
    for case_dir in sorted(p for p in prep_dir.iterdir() if p.is_dir()):
        meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
        # A flipped array would still have the right shape, so check the orientation explicitly.
        if meta["source_axcodes"] != "LPS" or meta["target_axcodes"] != "LPS":
            raise ValueError(f"{case_dir.name}: preprocessing reoriented this case (not LPS)")
        metas[case_dir.name] = meta
    if not metas:
        raise ValueError(f"no case folders under {prep_dir}")
    first = next(iter(metas.values()))
    for case_id, meta in metas.items():
        if meta["original_shape"] != first["original_shape"] or not np.allclose(
            meta["affine"], first["affine"]
        ):
            raise ValueError(f"{case_id}: shape or affine differs from the other cases")
    return metas


# ---------------------------------------------------------------------------
# Step 1: which new mask is which old patient
# ---------------------------------------------------------------------------


def merge_to_old_scheme(new: np.ndarray) -> np.ndarray:
    """Maps four-label values to the old ones: ET to 3, NET and CC to 1, oedema to 2."""
    return _OLD_OF_NEW_LABEL[new]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice overlap of two boolean arrays; 1.0 when both are empty (they agree)."""
    total = int(a.sum()) + int(b.sum())
    return 2.0 * int((a & b).sum()) / total if total else 1.0


def build_crosswalk(
    old_ids: Sequence[str],
    load_old: Callable[[str], np.ndarray],
    new_ids: Sequence[str],
    load_new: Callable[[str], np.ndarray],
    accept_dice: float,
) -> list[dict[str, Any]]:
    """Matches each old case to the new mask of highest whole-tumour Dice, by shape alone.

    Args:
        old_ids: Old case ids; processed in sorted order, so the lower id wins a shared mask.
        load_old: Old label of a case on the FULL grid, `(D, H, W)`, old scheme.
        new_ids: New mask ids.
        load_new: New mask, `(D, H, W)`, new scheme.
        accept_dice: Bar for both whole-tumour and tumour-core Dice.

    Returns:
        One row per old case with the columns of the committed table; Dice values unrounded.
    """
    new_sorted = sorted(new_ids)
    # Only the positions of each mask's tumour voxels are kept (a few hundred kB per mask), so all
    # masks fit in memory at once; full volumes would need gigabytes.
    new_wt = [np.flatnonzero(load_new(i)).astype(np.int32) for i in new_sorted]
    new_sizes = np.array([w.size for w in new_wt], dtype=np.int64)

    rows: list[dict[str, Any]] = []
    claimed: dict[str, str] = {}
    for old_id in sorted(old_ids):
        old = load_old(old_id)
        old_wt = (old > 0).ravel()
        inter = np.array([np.count_nonzero(old_wt[w]) for w in new_wt], dtype=np.int64)
        total = new_sizes + int(old_wt.sum())
        wt_dice = np.where(total > 0, 2.0 * inter / np.maximum(total, 1), 1.0)
        order = np.argsort(-wt_dice, kind="stable")
        best = new_sorted[int(order[0])]
        merged = merge_to_old_scheme(load_new(best))
        row: dict[str, Any] = {
            "id_2023": old_id,
            "id_tcia_v1": best,
            "dice_wt": float(wt_dice[order[0]]),
            "dice_tc": dice((old == 1) | (old == 3), (merged == 1) | (merged == 3)),
            "dice_et": dice(old == 3, merged == 3),
            "runner_up_wt": float(wt_dice[order[1]]) if len(new_sorted) > 1 else 0.0,
            "identical_after_merge": bool(np.array_equal(old, merged)),
            "accepted": False,
            "reason": "",
        }
        if row["dice_wt"] < accept_dice or row["dice_tc"] < accept_dice:
            row["id_tcia_v1"] = ""  # not a match at all, so no id and no claim on the mask
            row["reason"] = f"below {accept_dice}"
        elif best in claimed:
            row["reason"] = f"exact duplicate of {claimed[best]}"  # the id is still reported
        else:
            claimed[best] = old_id
            row["accepted"] = True
        rows.append(row)
        logger.info(
            "crosswalk %s -> %s (WT Dice %.4f)", old_id, row["id_tcia_v1"], row["dice_wt"]
        )  # fmt: skip
    return rows


def compare_crosswalk(rows: Sequence[dict[str, Any]], committed: Path) -> None:
    """Requires the rebuilt match table to equal the committed csv, column by column.

    Dice columns are compared after rounding to 4 decimals, which is how they were stored.

    Raises:
        ValueError: The columns, the case ids, or any value differ; the message names the column.
    """
    table = pd.read_csv(committed, dtype=str, keep_default_na=False)
    if tuple(table.columns) != _CROSSWALK_COLUMNS:
        raise ValueError(f"crosswalk columns are {list(table.columns)}")
    old = {r["id_2023"]: r for r in table.to_dict("records")}
    new = {r["id_2023"]: r for r in rows}
    if len(old) != len(table) or set(old) != set(new):
        raise ValueError(
            f"crosswalk column id_2023 differs: only committed {sorted(set(old) - set(new))[:5]}, "
            f"only rebuilt {sorted(set(new) - set(old))[:5]}"
        )
    for column in _CROSSWALK_COLUMNS[1:]:
        bad = []
        for case_id in sorted(new):
            have, want = new[case_id][column], old[case_id][column]
            if column.startswith(("dice_", "runner_up")):
                same = round(float(have), 4) == float(want)
            else:
                same = str(have) == want
            if not same:
                bad.append(f"{case_id}: rebuilt {have!r}, committed {want!r}")
        if bad:
            raise ValueError(
                f"crosswalk column {column} is not reproduced ({len(bad)} cases): {bad[:5]}"
            )


# ---------------------------------------------------------------------------
# Thresholds and the bridge
# ---------------------------------------------------------------------------


def published_threshold(path: Path, model: str, alpha: float) -> float:
    """Reads the published CRC tumour-core threshold at `alpha` from `fits.csv` or `fit.json`.

    Raises:
        ValueError: No unique row / key, or the published fit was infeasible.
    """
    if path.suffix == ".json":
        fit = json.loads(path.read_text(encoding="utf-8")).get(f"TC__alpha_{alpha}")
        if fit is None or fit["threshold"] is None:
            raise ValueError(f"{path}: no feasible TC__alpha_{alpha} fit")
        return float(fit["threshold"])
    table = pd.read_csv(path)
    rows = table[
        (table["model"] == model)
        & (table["region"] == "TC")
        & np.isclose(table["alpha"], alpha)
        & (table["empty"] == "exclude")
        & (table["grid"] == "extended")
        & (table["guarantee"] == "crc")
    ]
    if len(rows) != 1 or pd.isna(rows["threshold"].iloc[0]):
        raise ValueError(f"{path}: expected one feasible TC row for {model}, found {len(rows)}")
    return float(rows["threshold"].iloc[0])


def check_threshold(model: str, configured: float, published: float) -> None:
    """Raises `ValueError` if the config's t(alpha) is not the published one."""
    if abs(configured - published) > 1e-9:
        raise ValueError(
            f"{model}: config t_alpha {configured} differs from the published {published}"
        )


def grid_index(grid: Sequence[float], value: float) -> int:
    """Position of `value` in a published threshold grid (tolerance 1e-9).

    Raises:
        ValueError: The grid does not contain it.
    """
    hits = np.flatnonzero(np.abs(np.asarray(grid, dtype=np.float64) - value) <= 1e-9)
    if hits.size != 1:
        raise ValueError(f"threshold {value} is not on the published grid")
    return int(hits[0])


def tc_missed(prob: np.ndarray, threshold: float) -> np.ndarray:
    """True where the probability does NOT reach the threshold (the mask is `prob >= t`)."""
    # np.float64 matters: the probabilities are float32, and against a plain Python float NumPy
    # would round the THRESHOLD to float32. The published counts compared in float64.
    return ~(prob >= np.float64(threshold))


def load_probabilities(logit_dir: Path, case_id: str) -> np.ndarray:
    """Sigmoid of one case's saved logits, float32 `(3, D, H, W)`, channels (ET, TC, WT).

    Computed exactly as for the published curves (torch sigmoid on float32 logits), so that a voxel
    sitting right at a threshold falls on the same side.
    """
    return torch.sigmoid(torch.from_numpy(load_case_logits(logit_dir, case_id))).numpy()


def bridge_case(
    model: str,
    old_tc: np.ndarray,
    prob_tc: np.ndarray,
    curve: CaseLossCurve,
    thresholds: dict[str, float],
) -> list[str]:
    """Recomputes one case's published TC integers with the OLD labels.

    Args:
        model: Model name, for the messages.
        old_tc: Boolean `(D, H, W)`.
        prob_tc: TC probability, `(D, H, W)`.
        curve: The published curve of this case.
        thresholds: `{operating point: threshold}`, all on the published grid.

    Returns:
        One message per integer that differs (empty when all `1 + len(thresholds)` agree).
    """
    out: list[str] = []
    gt = int(old_tc.sum())
    if gt != curve.gt_voxels:
        out.append(f"{model}/{curve.case_id}: gt_voxels {gt} != published {curve.gt_voxels}")
    probs = prob_tc[old_tc]
    for point, t in thresholds.items():
        fn = int(tc_missed(probs, t).sum())
        want = curve.fn_voxels[grid_index(curve.thresholds, t)]
        if fn != want:
            out.append(f"{model}/{curve.case_id}/{point}: fn_voxels {fn} != published {want}")
    return out


# ---------------------------------------------------------------------------
# Step 3: counts
# ---------------------------------------------------------------------------


def count_case(
    old_tc: np.ndarray,
    new: np.ndarray,
    prob_tc: np.ndarray,
    prob_wt: np.ndarray,
    threshold: float,
    wt_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts one case's OLD tumour-core voxels by the tissue the new mask gives them.

    Args:
        old_tc: Boolean old tumour core, `(D, H, W)` (cropped grid).
        new: Four-label mask on the same cropped grid, `(D, H, W)`.
        prob_tc: TC probability, `(D, H, W)`.
        prob_wt: WT probability, `(D, H, W)`.
        threshold: TC operating threshold.
        wt_threshold: WT threshold that means "the model saw tumour here".

    Returns:
        `(n_voxels, n_missed, n_missed_inside_wt)`, each shape `(4,)` in `TISSUES` order.
    """
    tissue = _TISSUE_OF_NEW_LABEL[new[old_tc]]  # (n_tc,)
    missed = tc_missed(prob_tc[old_tc], threshold)
    inside = missed & (prob_wt[old_tc] >= np.float64(wt_threshold))
    n = len(TISSUES)
    return (
        np.bincount(tissue, minlength=n),
        np.bincount(tissue[missed], minlength=n),
        np.bincount(tissue[inside], minlength=n),
    )


def count_new_tc(
    new_full: np.ndarray, crop: tuple[slice, ...], prob_tc: np.ndarray, threshold: float
) -> tuple[int, int, int]:
    """TC voxels and misses against the MERGED NEW mask's tumour core (ET, NET or CC).

    A new-TC voxel outside the preprocessing crop has no prediction at all, so it counts as missed.

    Returns:
        `(n_voxels, n_missed, n_outside_crop)`.
    """
    full_tc = (new_full >= 1) & (new_full <= 3)
    inside_tc = full_tc[crop]
    total = int(full_tc.sum())
    outside = total - int(inside_tc.sum())
    return total, int(tc_missed(prob_tc[inside_tc], threshold).sum()) + outside, outside


# ---------------------------------------------------------------------------
# Step 4: statistics
# ---------------------------------------------------------------------------


def bootstrap_counts(n_cases: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each case is drawn in each resample, `(n_boot, n_cases)`.

    One matrix is used for everything, so two quantities are always compared on the same patients.
    """
    idx = np.random.default_rng(seed).integers(0, n_cases, (n_boot, n_cases))
    flat = (np.arange(n_boot)[:, None] * n_cases + idx).ravel()
    return np.bincount(flat, minlength=n_boot * n_cases).reshape(n_boot, n_cases).astype(float)


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """`num / den`, NaN where `den` is 0."""
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den > 0)


def _summary(estimate: float, boot: np.ndarray, n_cases: int, ci_level: float) -> dict[str, Any]:
    defined = boot[~np.isnan(boot)]
    lo = hi = float("nan")
    if defined.size and not np.isnan(estimate):
        tail = (1.0 - ci_level) / 2.0
        lo, hi = (float(v) for v in np.quantile(defined, [tail, 1.0 - tail]))
    return {
        "estimate": float(estimate),
        "ci_lo": lo,
        "ci_hi": hi,
        "n_cases": int(n_cases),
        "n_undefined_resamples": int(boot.size - defined.size),
    }


def ratio_estimate(
    num: np.ndarray, den: np.ndarray, counts: np.ndarray, ci_level: float
) -> dict[str, Any]:
    """`sum(num) / sum(den)` over cases, with a case-level bootstrap percentile interval.

    With voxel counts this is a POOLED rate. With `num` = per-case rates (0 where undefined) and
    `den` = 0/1 "the case has the tissue", it is the CASE-MEAN rate.

    Args:
        num: Per-case numerator, shape `(n,)`.
        den: Per-case denominator, shape `(n,)`.
        counts: Resample counts, `(B, n)`.
        ci_level: Interval level.

    Returns:
        `estimate`, `ci_lo`, `ci_hi`, `n_cases` (cases with a non-zero denominator) and
        `n_undefined_resamples` (resamples whose denominator was 0; left out of the interval).
    """
    estimate = _ratio(num.sum(), den.sum())
    boot = _ratio(counts @ num, counts @ den)
    return _summary(float(estimate), boot, np.count_nonzero(den), ci_level)


def difference_estimate(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
    counts: np.ndarray,
    ci_level: float,
) -> dict[str, Any]:
    """Pooled rate of `first` minus pooled rate of `second`, paired over the same resamples.

    Args:
        first: `(num, den)` per case, each `(n,)`.
        second: The same for the rate that is subtracted.
        counts: Resample counts, `(B, n)`.
        ci_level: Interval level.
    """
    (a, da), (b, db) = first, second
    estimate = _ratio(a.sum(), da.sum()) - _ratio(b.sum(), db.sum())
    boot = _ratio(counts @ a, counts @ da) - _ratio(counts @ b, counts @ db)
    return _summary(float(estimate), boot, np.count_nonzero(da + db), ci_level)


def tissue_rates(
    voxels: np.ndarray,
    missed: np.ndarray,
    inside: np.ndarray,
    new_voxels: np.ndarray,
    new_missed: np.ndarray,
    counts: np.ndarray,
    ci_level: float,
) -> list[dict[str, Any]]:
    """All statistics of one model at one operating point.

    Args:
        voxels: Old-TC voxels per case and tissue, `(n, 4)` in `TISSUES` order.
        missed: Missed ones, `(n, 4)`.
        inside: Missed but inside the model's whole-tumour mask, `(n, 4)`.
        new_voxels: New-label TC voxels per case, `(n,)`.
        new_missed: Missed ones, `(n,)`.
        counts: Resample counts, `(B, n)`.
        ci_level: Interval level.

    Returns:
        Rows with `quantity`, `tissue` and the `ratio_estimate` fields.
    """
    rows: list[dict[str, Any]] = []

    def add(quantity: str, tissue: str, result: dict[str, Any]) -> None:
        rows.append({"quantity": quantity, "tissue": tissue, **result})

    def case_mean(num: np.ndarray, den: np.ndarray) -> dict[str, Any]:
        has = den > 0
        rate = np.where(has, _ratio(num, den), 0.0)
        return ratio_estimate(rate, has.astype(float), counts, ci_level)

    total_voxels, total_missed = voxels.sum(axis=1), missed.sum(axis=1)
    pooled: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, cols in _GROUPS.items():
        v, m, i = (a[:, list(cols)].sum(axis=1) for a in (voxels, missed, inside))
        pooled[name] = (m, v)
        add("miss_rate", name, ratio_estimate(m, v, counts, ci_level))
        add("case_mean_miss_rate", name, case_mean(m, v))
        add("inside_wt_share", name, ratio_estimate(i, m, counts, ci_level))
        if name != "TC":  # TC's share of TC is 1 by definition
            add("missed_share", name, ratio_estimate(m, total_missed, counts, ci_level))
            add("voxel_share", name, ratio_estimate(v, total_voxels, counts, ci_level))
    for name in ("NET_or_CC", "CC"):
        add(
            "miss_rate_difference",
            f"{name}-ET",
            difference_estimate(pooled[name], pooled["ET"], counts, ci_level),
        )
    add("miss_rate", "TC_new_labels", ratio_estimate(new_missed, new_voxels, counts, ci_level))
    add("case_mean_miss_rate", "TC_new_labels", case_mean(new_missed, new_voxels))
    return rows


def prediction_flags(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The protocol's three conditions for one model and operating point, with their numbers.

    An interval that could not be computed (NaN) fails its condition.
    """
    by_key = {(r["quantity"], r["tissue"]): r for r in rows}

    def numbers(quantity: str, tissue: str) -> dict[str, float]:
        r = by_key[(quantity, tissue)]
        return {k: r[k] for k in ("estimate", "ci_lo", "ci_hi")}

    diff = numbers("miss_rate_difference", "NET_or_CC-ET")
    cc, et = numbers("miss_rate", "CC"), numbers("miss_rate", "ET")
    inside = numbers("inside_wt_share", "TC")
    return {
        "p1": {"holds": bool(diff["ci_lo"] > 0), "net_or_cc_minus_et": diff},
        "p2": {"holds": bool(cc["ci_lo"] > et["ci_hi"]), "cc": cc, "et": et},
        "p3": {"holds": bool(inside["ci_lo"] > _INSIDE_WT_BAR), "inside_wt_share": inside},
    }


def verdict(p1: bool, p2: bool, p3: bool) -> str:
    """ "supported" if all three hold, "not supported" if none, else "partly supported"."""
    n = sum((p1, p2, p3))
    return "supported" if n == 3 else "not supported" if n == 0 else "partly supported"


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _logit_dir_of_case(
    model: str, dirs: Sequence[Path], case_ids: Sequence[str]
) -> dict[str, Path]:
    """`{case_id: eval dir holding its logits}`; the dirs must split the cases between them."""
    out: dict[str, Path] = {}
    for d in dirs:
        for case_id in available_logit_cases(d):
            if case_id in out:
                raise ValueError(f"{model}: logits of {case_id} are in two directories")
            out[case_id] = d
    missing, extra = sorted(set(case_ids) - set(out)), sorted(set(out) - set(case_ids))
    if missing or extra:
        raise ValueError(f"{model}: logits missing for {missing[:5]}, unexpected {extra[:5]}")
    return out


def run(cfg: DictConfig) -> list[Path]:
    """Runs the decomposition and writes the outputs.

    Returns:
        Paths written: `per_case.csv`, `rates.csv`, `merged_check.csv`, `summary.json`.

    Raises:
        FileExistsError: `out_dir` is not empty and `overwrite` is false.
        ValueError: A hash, the patient match, a threshold or a published count is not reproduced.
    """
    out_dir = _resolve(cfg.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not bool(cfg.overwrite):
        raise FileExistsError(f"{out_dir} is not empty; pass overwrite=true to replace its files")

    prep_dir = _resolve(cfg.paths.prep_dir)
    mask_dir = _resolve(cfg.paths.mask_dir)
    manifest = _resolve(cfg.paths.manifest)
    crosswalk_path = _resolve(cfg.paths.crosswalk)
    alpha, wt_threshold = float(cfg.alpha), float(cfg.wt_inside_threshold)
    primary = str(cfg.primary_model)
    if primary not in cfg.models:
        raise ValueError(f"primary_model {primary} is not one of the models")
    point_alpha = f"t_alpha_{alpha:.2f}"
    tracked_inputs = [manifest, crosswalk_path]

    # --- cheap checks first: thresholds, published grids, logit files ----------------------
    metas = read_case_metas(prep_dir)
    case_ids = list(metas)
    models: dict[str, dict[str, Any]] = {}
    for name, mcfg in cfg.models.items():
        model = str(name)
        published_path = _resolve(mcfg.published_threshold)
        check_threshold(
            model, float(mcfg.t_alpha), published_threshold(published_path, model, alpha)
        )
        curves_path = _resolve(mcfg.curves)
        curves = {c.case_id: c for c in load_curves_npz(curves_path, ["TC"])["TC"]}
        if set(curves) != set(case_ids):
            raise ValueError(f"{model}: the published curves hold a different set of cases")
        thresholds = {
            "t_min": float(cfg.t_min),
            point_alpha: float(mcfg.t_alpha),
            "default": float(cfg.default_threshold),
        }
        for t in thresholds.values():
            grid_index(curves[case_ids[0]].thresholds, t)
        dirs = [_resolve(d) for d in mcfg.logit_dirs]
        models[model] = {
            "curves": curves,
            "thresholds": thresholds,
            "dirs": _logit_dir_of_case(model, dirs, case_ids),
        }
        tracked_inputs += [curves_path, published_path]

    # --- step 1: hashes, then the patient match --------------------------------------------
    names = verify_manifest(mask_dir, manifest)
    logger.info("all %d masks match the manifest", len(names))
    grid_shape = tuple(int(v) for v in metas[case_ids[0]]["original_shape"])
    affine = np.asarray(metas[case_ids[0]]["affine"], dtype=np.float64)
    new_ids = [n.removesuffix(_SEG_SUFFIX) for n in names]

    def load_new(new_id: str) -> np.ndarray:
        return load_mask(mask_dir / f"{new_id}{_SEG_SUFFIX}", grid_shape, affine)

    def load_old_full(case_id: str) -> np.ndarray:
        full = np.zeros(grid_shape, dtype=np.uint8)
        full[crop_slices(metas[case_id])] = load_old_label(prep_dir / case_id, metas[case_id])
        return full

    rows = build_crosswalk(case_ids, load_old_full, new_ids, load_new, float(cfg.accept_dice))
    compare_crosswalk(rows, crosswalk_path)
    match = {r["id_2023"]: r["id_tcia_v1"] for r in rows if r["accepted"]}
    accepted = sorted(match)
    logger.info("patient match reproduced: %d of %d cases accepted", len(accepted), len(case_ids))
    if not accepted:
        raise ValueError("no case accepted: nothing to decompose")

    # --- steps 2 and 3: one case in memory at a time ----------------------------------------
    position = {case_id: i for i, case_id in enumerate(accepted)}
    n_acc, n_tissue = len(accepted), len(TISSUES)
    voxels = np.zeros((n_acc, n_tissue), dtype=np.int64)
    new_voxels = np.zeros(n_acc, dtype=np.int64)
    new_outside = np.zeros(n_acc, dtype=np.int64)
    missed = {(m, p): np.zeros_like(voxels) for m in models for p in models[m]["thresholds"]}
    inside = {k: np.zeros_like(voxels) for k in missed}
    new_missed = {k: np.zeros(n_acc, dtype=np.int64) for k in missed}
    mismatches: list[str] = []
    n_compared = dict.fromkeys(models, 0)

    for k, case_id in enumerate(case_ids, start=1):
        meta = metas[case_id]
        crop = crop_slices(meta)
        label = load_old_label(prep_dir / case_id, meta)
        old_tc = (label == 1) | (label == 3)
        row = position.get(case_id)  # None for a case the patient match did not accept
        new_full = load_new(match[case_id]) if row is not None else None
        for model, md in models.items():
            prob = load_probabilities(md["dirs"][case_id], case_id)  # (3, D, H, W)
            if prob.shape != (len(REGION_NAMES), *label.shape):
                raise ValueError(f"{model}/{case_id}: logits {prob.shape} vs label {label.shape}")
            prob_tc, prob_wt = prob[_TC_CHANNEL], prob[_WT_CHANNEL]
            mismatches += bridge_case(
                model, old_tc, prob_tc, md["curves"][case_id], md["thresholds"]
            )
            n_compared[model] += 1 + len(md["thresholds"])
            if row is None:
                continue
            for point, t in md["thresholds"].items():
                key = (model, point)
                voxels[row], missed[key][row], inside[key][row] = count_case(
                    old_tc, new_full[crop], prob_tc, prob_wt, t, wt_threshold
                )
                new_voxels[row], new_missed[key][row], new_outside[row] = count_new_tc(
                    new_full, crop, prob_tc, t
                )
        logger.info("counted %d/%d: %s", k, len(case_ids), case_id)

    if mismatches:
        raise ValueError(
            f"bridge failed: {len(mismatches)} published integers are not reproduced, e.g. "
            f"{mismatches[:5]}"
        )
    logger.info("bridge passed: %s integers compared", n_compared)

    # --- step 4: statistics -----------------------------------------------------------------
    counts = bootstrap_counts(n_acc, int(cfg.n_boot), int(cfg.seed))
    ci_level = float(cfg.ci_level)
    per_case: list[dict[str, Any]] = []
    merged_check: list[dict[str, Any]] = []
    rates: list[dict[str, Any]] = []
    prediction: dict[str, Any] = {}
    missed_shares: dict[str, dict[str, Any]] = {}
    for (model, point), m in missed.items():
        t = models[model]["thresholds"][point]
        head = {"model": model, "operating_point": point, "threshold": t}
        for i, case_id in enumerate(accepted):
            for j, tissue in enumerate(TISSUES):
                per_case.append(
                    {
                        **head,
                        "case_id": case_id,
                        "tissue": tissue,
                        "n_voxels": int(voxels[i, j]),
                        "n_missed": int(m[i, j]),
                        "n_missed_inside_wt": int(inside[(model, point)][i, j]),
                    }
                )
            merged_check.append(
                {
                    **head,
                    "case_id": case_id,
                    "n_voxels_new_tc": int(new_voxels[i]),
                    "n_missed_new_tc": int(new_missed[(model, point)][i]),
                    "n_new_tc_outside_crop": int(new_outside[i]),
                }
            )
        stats = tissue_rates(
            voxels,
            m,
            inside[(model, point)],
            new_voxels,
            new_missed[(model, point)],
            counts,
            ci_level,
        )
        flags = prediction_flags(stats)
        # The same three conditions go in the table for every model and point, as description only.
        for flag, tissue in (("p1", "NET_or_CC-ET"), ("p2", "CC_vs_ET"), ("p3", "TC")):
            stats.append(
                {
                    "quantity": f"{flag}_holds",
                    "tissue": tissue,
                    "estimate": float(flags[flag]["holds"]),
                    "n_cases": n_acc,
                    "n_undefined_resamples": 0,
                }
            )
        rates += [{**head, **s} for s in stats]
        missed_shares.setdefault(model, {})[point] = {
            s["tissue"]: s["estimate"] for s in stats if s["quantity"] == "missed_share"
        }
        if model == primary and point == "t_min":
            prediction = {
                "model": model,
                "operating_point": point,
                "threshold": t,
                "verdict": verdict(*(flags[f]["holds"] for f in ("p1", "p2", "p3"))),
                **flags,
            }

    # --- write ------------------------------------------------------------------------------
    ensure_dir(out_dir)
    written: list[Path] = []
    for file_name, table in (
        ("per_case.csv", per_case),
        ("rates.csv", rates),
        ("merged_check.csv", merged_check),
    ):
        path = out_dir / file_name
        pd.DataFrame(table).to_csv(path, index=False)
        written.append(path)

    total = int(voxels.sum())
    summary_path = out_dir / "summary.json"
    write_json(
        {
            "label": "exploratory",
            "protocol": str(cfg.protocol),
            "git_sha": git_sha(),
            "config": OmegaConf.to_container(cfg, resolve=True),
            "prediction": prediction,
            "bridge": {
                "passed": True,
                "n_cases": len(case_ids),
                "n_integers_compared": n_compared,
            },
            "crosswalk": {
                "matches_committed": True,
                "n_masks_verified": len(names),
                "n_cases": len(case_ids),
                "n_accepted": n_acc,
                "not_accepted": [r for r in rows if not r["accepted"]],
            },
            "tissue_shares": {
                "tc_voxels": {
                    name: {
                        "n_voxels": int(voxels[:, list(cols)].sum()),
                        "share": float(voxels[:, list(cols)].sum() / total) if total else None,
                    }
                    for name, cols in _GROUPS.items()
                },
                "missed_voxels": missed_shares,
            },
            "inputs_sha256": {_rel(p): _sha256(p) for p in sorted(set(tracked_inputs))},
        },
        summary_path,
    )
    written.append(summary_path)
    return written


@hydra.main(
    version_base="1.3",
    config_path=_CONFIG_DIR,
    config_name="analysis/ped_decomposition",
)
def main(cfg: DictConfig) -> None:
    """Runs the analysis per `configs/analysis/ped_decomposition.yaml`."""
    setup_logging(level="INFO")
    set_seed(int(cfg.seed))
    for path in run(cfg):
        logger.info("wrote %s", path)


if __name__ == "__main__":
    main()
