"""Builds the offline reading kit for radiologists, and scores the answers that come back.

    .venv/bin/python scripts/reader_kit.py build --cases list.csv --out outputs/reader_kit/NAME \\
        --credit "UPenn-GBM, The Cancer Imaging Archive, CC BY 4.0"
    .venv/bin/python scripts/reader_kit.py score --key outputs/reader_kit/NAME/key.csv \\
        --answers answers_R1.csv answers_R2.csv --out results/reader_kit/NAME

`list.csv` has one line per patient with the columns `case_id`, `images` (folder with `t1ce`,
`flair`, `t2` and `t1` as `.nii.gz`), `tool` and `reference` (label volumes on the same grid).
Further columns go into the key; `verdict` (PROCEED, PROCEED_WITH_CAUTION, REFUSE) is used by the
scoring.

Give the reader ONLY the folder `kit/`. `key.csv` says which outline is the tool's and which patient
a case is. Protocol (draft): docs/research/reader_study_protocol_draft.md.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from neurovision.reader_kit.build import build_kit, read_case_list
from neurovision.reader_kit.score import read_answers, score, unblind
from neurovision.utils.io import ensure_dir, write_json
from neurovision.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    build = steps.add_parser("build", help="write the kit and its key")
    build.add_argument("--cases", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--credit", required=True, help="source and licence of the images")
    build.add_argument("--title", default="Two outlines of one brain tumour")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--overwrite", action="store_true")
    count = steps.add_parser("score", help="join answers and key, and count")
    count.add_argument("--key", type=Path, required=True)
    count.add_argument("--answers", type=Path, nargs="+", required=True)
    count.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    setup_logging()

    if args.step == "build":
        key = build_kit(
            read_case_list(args.cases),
            args.out,
            title=args.title,
            credit=args.credit,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        logger.info("%d cases in %s; the key stays here: %s", len(key), args.out / "kit", args.out)
        return

    key = pd.read_csv(args.key, dtype={"case": str, "kit": str, "case_id": str})
    answers = read_answers(args.answers, key)
    rows = unblind(answers, key)
    if rows.empty:
        raise SystemExit("No case has all four questions answered.")
    summary = {"answered_in_part": len(answers) - len(rows), **score(rows)}
    ensure_dir(args.out)
    rows.to_csv(args.out / "answers_unblinded.csv", index=False)
    write_json(summary, args.out / "summary.json")
    both = summary["all_readers"]
    logger.info("NVX_READERS cases=%d %s", both["cases"], both["tool_minus_reference"])


if __name__ == "__main__":
    main()
