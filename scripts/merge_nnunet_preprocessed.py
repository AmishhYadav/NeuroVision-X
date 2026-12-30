"""Joins two nnU-Net preprocessed datasets into one training set, by links, without copying images.

Why: the model for scans before AND after treatment trains on two sources. The scans from before
surgery were preprocessed long ago (15 GB, a read-only Kaggle output); the scans from after
treatment are new. Both were preprocessed with the SAME nnU-Net plans, so their files can simply
stand side by side in one folder.

Two details decide whether this is right:

  * nnU-Net draws training cases with equal chance. There are fewer after-treatment scans, so each
    of them can be listed several times (`--extra-repeat`) under a second name. That raises their
    weight without touching a loss or a sampler.
  * nnU-Net reads the output folder's name from the plans file, so the plans must carry the new
    dataset's name, and nothing else in them may change.

Run (on Kaggle, before scripts/nnunet_session.py):

    python scripts/merge_nnunet_preprocessed.py --base <Dataset901 dir> --extra <Dataset902 dir> \\
        --extra-repeat 2 --out-root /tmp/merged --dataset-folder Dataset902_NeuroVisionXPrePost \\
        --expect-base 875 --expect-extra 357 --summary-json merge_summary.json
"""

from __future__ import annotations

import argparse
import copy
import logging
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from neurovision.utils.io import ensure_dir, read_json, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# One preprocessed case is three files. `_seg.b2nd` must be tested before `.b2nd`: every label file
# also ends in `.b2nd`, and a case called "x_seg" would otherwise be invented for each of them.
_SUFFIXES = ("_seg.b2nd", ".b2nd", ".pkl")


def list_cases(config_dir: Path) -> list[str]:
    """Case names in one preprocessed configuration folder, sorted.

    Args:
        config_dir: e.g. `.../Dataset901_X/nnUNetPlans_3d_fullres`.

    Returns:
        Names of the cases that have all three files.

    Raises:
        ValueError: If a case lacks one of its three files, or the folder holds anything else.
    """
    parts: dict[str, set[str]] = {}
    for path in config_dir.iterdir():
        if path.name.startswith("."):
            continue
        suffix = next((s for s in _SUFFIXES if path.name.endswith(s)), None)
        if suffix is None:
            raise ValueError(f"{config_dir}: unexpected file {path.name}")
        parts.setdefault(path.name[: -len(suffix)], set()).add(suffix)
    broken = sorted(c for c, have in parts.items() if have != set(_SUFFIXES))
    if broken:
        raise ValueError(f"{config_dir}: incomplete cases {broken[:5]} ({len(broken)})")
    return sorted(parts)


def check_same_plans(base: dict[str, Any], extra: dict[str, Any]) -> None:
    """Raises `ValueError` unless the two plans differ in the dataset name only.

    Different plans would mean different spacing, normalisation or patch size, and the merged
    training set would silently mix two kinds of input.
    """
    a, b = copy.deepcopy(base), copy.deepcopy(extra)
    a.pop("dataset_name", None)
    b.pop("dataset_name", None)
    if a != b:
        keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise ValueError(f"the two datasets were preprocessed with different plans: {keys}")


def check_labels(base: dict[str, Any], extra: dict[str, Any]) -> None:
    """Raises `ValueError` unless `extra` keeps every label of `base` and the same channels.

    `extra` may ADD a label (the resection cavity). A case from `base` then simply has none of it.
    """
    for name, value in base["labels"].items():
        if extra["labels"].get(name) != value:
            raise ValueError(f"label {name!r}: base {value}, extra {extra['labels'].get(name)}")
    if base["channel_names"] != extra["channel_names"]:
        raise ValueError(f"channels differ: {base['channel_names']} vs {extra['channel_names']}")
    order = extra["regions_class_order"]
    if order[: len(base["regions_class_order"])] != base["regions_class_order"]:
        raise ValueError(f"region order {order} does not start with the base order")


def merge(
    base: Path,
    extra: Path,
    out_root: Path,
    dataset_folder: str,
    *,
    extra_repeat: int = 1,
    plans: str = "nnUNetPlans",
    configuration: str = "3d_fullres",
    expect_base: int | None = None,
    expect_extra: int | None = None,
) -> dict[str, Any]:
    """Builds `<out_root>/<dataset_folder>/` as a folder of links to both datasets.

    Args:
        base: Preprocessed dataset folder whose plans and fingerprint are kept.
        extra: Preprocessed dataset folder to add; its `dataset.json` (which may define one more
            label) becomes the merged one.
        out_root: Writable root, later nnU-Net's own `nnUNet_preprocessed` or a source for it.
        dataset_folder: Name of the merged dataset, `DatasetNNN_Name`.
        extra_repeat: How many times each extra case is listed (1 = once).
        plans: Plans identifier.
        configuration: Configuration name.
        expect_base: Required number of base cases, or None.
        expect_extra: Required number of extra cases, or None.

    Returns:
        Counts and names for the log.

    Raises:
        ValueError: Wrong counts, different plans or labels, a shared case name, or a bad repeat.
        FileExistsError: The merged folder already exists.
    """
    if extra_repeat < 1:
        raise ValueError(f"extra_repeat must be at least 1, got {extra_repeat}")
    config_name = f"{plans}_{configuration}"
    base_plans, extra_plans = read_json(base / f"{plans}.json"), read_json(extra / f"{plans}.json")
    check_same_plans(base_plans, extra_plans)
    base_json, extra_json = read_json(base / "dataset.json"), read_json(extra / "dataset.json")
    check_labels(base_json, extra_json)

    base_cases, extra_cases = list_cases(base / config_name), list_cases(extra / config_name)
    for name, cases, expected in (
        ("base", base_cases, expect_base),
        ("extra", extra_cases, expect_extra),
    ):
        if expected is not None and len(cases) != expected:
            raise ValueError(f"{name}: {len(cases)} cases, expected {expected}")

    # Every listed name, with the case whose files it points to.
    listed = [(c, base, c) for c in base_cases]
    for turn in range(1, extra_repeat + 1):
        listed += [(c if turn == 1 else f"{c}__r{turn}", extra, c) for c in extra_cases]
    names = [name for name, _, _ in listed]
    if len(set(names)) != len(names):
        raise ValueError("the two datasets share a case name")

    out = out_root / dataset_folder
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    config_out = ensure_dir(out / config_name)
    for name, source, case in listed:
        for suffix in _SUFFIXES:
            # Link the real file, not a link to a link: Kaggle mounts are themselves linked.
            (config_out / f"{name}{suffix}").symlink_to(
                (source / config_name / f"{case}{suffix}").resolve()
            )

    write_json({**base_plans, "dataset_name": dataset_folder}, out / f"{plans}.json")
    write_json({**extra_json, "numTraining": len(listed)}, out / "dataset.json")
    shutil.copyfile(base / "dataset_fingerprint.json", out / "dataset_fingerprint.json")
    return {
        "dataset_folder": dataset_folder,
        "n_base": len(base_cases),
        "n_extra": len(extra_cases),
        "extra_repeat": extra_repeat,
        "n_listed": len(listed),
        "share_extra": round(extra_repeat * len(extra_cases) / len(listed), 4),
        "labels": extra_json["labels"],
        "out": str(out),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--dataset-folder", required=True)
    parser.add_argument("--extra-repeat", type=int, default=1)
    parser.add_argument("--plans", default="nnUNetPlans")
    parser.add_argument("--configuration", default="3d_fullres")
    parser.add_argument("--expect-base", type=int, default=None)
    parser.add_argument("--expect-extra", type=int, default=None)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Merges, writes the summary, prints one line a Kaggle log can be searched for."""
    args = parse_args(argv)
    setup_logging(level="INFO")
    try:
        summary = merge(
            args.base,
            args.extra,
            args.out_root,
            args.dataset_folder,
            extra_repeat=args.extra_repeat,
            plans=args.plans,
            configuration=args.configuration,
            expect_base=args.expect_base,
            expect_extra=args.expect_extra,
        )
    except (OSError, ValueError, KeyError) as exc:
        logger.exception("merge failed")
        print(f"NVX_MERGE: FAIL {exc}")
        return 1
    if args.summary_json is not None:
        write_json(summary, args.summary_json)
    print(
        f"NVX_MERGE: OK base={summary['n_base']} extra={summary['n_extra']} "
        f"listed={summary['n_listed']} share_extra={summary['share_extra']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
