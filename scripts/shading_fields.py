"""Estimates and saves the uneven-brightness field of every scan of a split. Runs no model.

Protocol: docs/research_docs/protocols/shading_protocol.md ("Method (fixed)").

A condition `kind:level` is the image the severity ladder scored, rebuilt from the same
generator, seed rule and severity; `none:0` is the clean image. The brain mask is always the
clean image's. Written: `<out>/<kind>/level<k>/<case>.npz` and `<out>/strength.csv`. CPU only;
can be killed and restarted.

Example:

    python scripts/shading_fields.py --prep <prepared cases> --splits <splits.yaml> \\
        --split test --out <dir> --conditions none:0 bias:2 bias:3 bias:4
"""

from __future__ import annotations

import argparse
import csv
import functools
import logging
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from neurovision.data.corruptions import brain_mask, case_seed, corrupt_image
from neurovision.data.shading import estimate_shading, load_shading, save_shading
from neurovision.utils.io import ensure_dir, read_yaml
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
# The ladder's seed and severities are read from its own config, so they cannot drift apart.
LADDER_CONFIG = REPO_ROOT / "configs" / "analysis" / "default.yaml"
SEQUENCES = ("t1", "t1ce", "t2", "flair")  # channel order of image.npy
LOG_EVERY = 25  # cases


def parse_condition(text: str) -> tuple[str, int]:
    """Turns `bias:4` into `("bias", 4)`."""
    kind, _, level = text.partition(":")
    if not kind or not level.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r} is not of the form kind:level")
    return kind, int(level)


def severity_of(kinds: dict[str, list[float]], kind: str, level: int) -> float:
    """The ladder's severity for one condition; `none:0` (the clean image) has 0.

    Raises:
        ValueError: The ladder has no such condition.
    """
    if kind == "none" and level == 0:
        return 0.0
    if kind in kinds and 1 <= level <= len(kinds[kind]):
        return float(kinds[kind][level - 1])
    raise ValueError(f"the severity ladder has no condition {kind}:{level}")


def field_path(out_dir: Path, kind: str, level: int, case_id: str) -> Path:
    """Where the field of one case under one condition is kept."""
    return out_dir / kind / f"level{level}" / f"{case_id}.npz"


def _loads(path: Path) -> bool:
    """Whether a saved field is there and readable."""
    if not path.is_file():
        return False
    try:
        load_shading(path)
    except Exception:  # a cut-off file can fail in several ways; all of them mean "make again"
        logger.warning("%s does not load and is made again", path)
        return False
    return True


def process_case(
    case_id: str,
    prep_dir: Path,
    out_dir: Path,
    conditions: Sequence[tuple[str, int, float]],
    base_seed: int,
) -> int:
    """Makes the missing fields of one case.

    Args:
        case_id: Case to process.
        prep_dir: Folder with `<case>/image.npy` `(4, H, W, D)`.
        out_dir: Where the fields go.
        conditions: `(kind, level, severity)` triples.
        base_seed: The ladder's base seed.

    Returns:
        Number of fields computed (0 if all were there already).
    """
    missing = [
        (kind, level, severity)
        for kind, level, severity in conditions
        if not _loads(field_path(out_dir, kind, level, case_id))
    ]
    if not missing:
        return 0

    clean = np.load(prep_dir / case_id / "image.npy").astype(np.float32)
    mask = brain_mask(clean)  # always the clean image's, whatever was done to the brightness
    for kind, level, severity in missing:
        image = corrupt_image(clean, kind, severity, case_seed(base_seed, case_id, kind, level))
        path = field_path(out_dir, kind, level, case_id)
        ensure_dir(path.parent)
        # Written under another name first: a killed run never leaves half a file in place.
        partial = path.with_name(path.name + ".tmp")
        save_shading(partial, estimate_shading(image, mask))
        partial.replace(path)
    return len(missing)


def write_strength_table(out_dir: Path) -> Path:
    """Rebuilds `strength.csv` from every field saved under `out_dir`."""
    rows = []
    for path in out_dir.glob("*/level*/*.npz"):
        try:
            shading = load_shading(path)
        except Exception:  # one unreadable file must not lose the whole table
            logger.warning("%s does not load and is not in the table", path)
            continue
        row = {
            "case_id": path.stem,
            "kind": path.parent.parent.name,
            "level": int(path.parent.name.removeprefix("level")),
            "strength": shading.scan_strength,
        }
        row.update(zip(SEQUENCES, shading.strength, strict=True))
        rows.append(row)
    rows.sort(key=lambda row: (row["kind"], row["level"], row["case_id"]))

    table = out_dir / "strength.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["case_id", "kind", "level", *SEQUENCES, "strength"])
        writer.writeheader()
        writer.writerows(rows)
    return table


def _each_case(
    task: Callable[[str], int], case_ids: Sequence[str], workers: int
) -> Iterator[tuple[str, Callable[[], int]]]:
    """Yields `(case id, function that returns the case's result or raises its error)`."""
    if workers == 1:  # no extra processes: simpler to debug
        for case_id in case_ids:
            yield case_id, functools.partial(task, case_id)
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = {pool.submit(task, case_id): case_id for case_id in case_ids}
        for future in as_completed(futures):
            yield futures[future], future.result


def run(args: argparse.Namespace) -> int:
    """Makes all requested fields, then the table.

    Returns:
        Number of fields computed in this call.

    Raises:
        ValueError: A condition the ladder does not have.
        RuntimeError: One or more cases failed; all the others were finished first.
    """
    # N4's inner filters take every core they find. One core per worker keeps `--workers` honest
    # and the numbers the same on any machine. Workers inherit it; ITK reads it when it loads.
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    ladder = OmegaConf.load(LADDER_CONFIG).severity_ladder
    conditions = [
        (kind, level, severity_of(ladder.kinds, kind, level)) for kind, level in args.conditions
    ]
    case_ids = read_yaml(args.splits)[args.split][: args.limit]
    ensure_dir(args.out)
    task = functools.partial(
        process_case,
        prep_dir=args.prep,
        out_dir=args.out,
        conditions=conditions,
        base_seed=int(ladder.base_seed),
    )

    computed, failed = 0, []
    start = time.monotonic()
    for done, (case_id, result) in enumerate(_each_case(task, case_ids, args.workers), start=1):
        try:
            computed += result()
        except Exception:
            logger.exception("case %s failed", case_id)
            failed.append(case_id)
        if done % LOG_EVERY == 0:
            logger.info("%d/%d cases, %.0f s", done, len(case_ids), time.monotonic() - start)

    table = write_strength_table(args.out)
    logger.info(
        "%d fields computed for %d cases in %.0f s; table in %s",
        computed,
        len(case_ids),
        time.monotonic() - start,
        table,
    )
    if failed:
        raise RuntimeError(f"failed cases: {', '.join(sorted(failed))}")
    return computed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command line of the script."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prep", type=Path, required=True, help="holds <case>/image.npy")
    parser.add_argument("--splits", type=Path, required=True, help="splits YAML")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--conditions", type=parse_condition, nargs="+", required=True, help="e.g. none:0 bias:4"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="first N cases only")
    return parser.parse_args(argv)


if __name__ == "__main__":
    setup_logging(level="INFO")
    run(parse_args())
    sys.exit(0)
