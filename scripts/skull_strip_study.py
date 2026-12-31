"""Which brain mask keeps the tumour? Compares ways of skull-stripping on DICOM studies.

Why: the clinical tool cut part of the tumour away in about a quarter of 90 RSNA-MICCAI studies.
Those studies had no skull any more, which was found only after this script had run (Amendment 2 of
the protocol); whole heads are measured by scripts/hospital_studies.py. This script gives every
candidate the same registered volumes and measures how much of the reference tumour each brain mask
loses.

Protocol: docs/research_docs/protocols/skull_strip_protocol.md (binding; candidates, choice rule
and measures are fixed there).

Four stages, because they need different machines:

  register  CPU, .venv-clinical. DICOM -> the tool's own ingest and registration, WITHOUT the skull-
            stripping step -> four registered volumes per study. Also carries the reference
            tumour and the benchmark brain into the tool's frame.
  masks     GPU. Runs the HD-BET networks on those volumes and saves the seven candidate masks.
  bridge    GPU. Checks on a few studies that the mask called "today" is HD-BET's own output.
  cases     CPU. For every candidate: apply its mask and write the study in the project's array
            format, exactly as the tool does after skull-stripping. scripts/severity_ladder.py with
            clean_only=true then scores each candidate with the deployed segmentation model.

The masks themselves come from `neurovision.data.brain_mask`, which the tool uses too.

Scoring is a separate script (scripts/skull_strip_score.py), so that nothing is judged while the
expensive part runs. Every stage skips finished studies, so a killed run can simply be restarted.

    .venv-clinical/bin/python scripts/skull_strip_study.py register --shard 0/3
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
import sys
import tempfile
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurovision.data.brain_mask import (  # noqa: E402
    CANDIDATES,
    SEQUENCES,
    brain_masks,
    own_outline,
    strip_and_normalise,
)
from neurovision.utils.io import ensure_dir, read_json, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

_ROLE_BY_FOLDER = {"FLAIR": "flair", "T1w": "t1", "T1wCE": "t1ce", "T2w": "t2"}
_DONE = "DONE"


# ---------------------------------------------------------------------------
# Stage 1: registered volumes with their skull
# ---------------------------------------------------------------------------


def read_studies(per_case_csv: Path) -> list[tuple[str, str]]:
    """`(BraTS case id, RSNA study id)` of the 90 studies, sorted."""
    with per_case_csv.open(encoding="utf-8", newline="") as handle:
        rows = [(r["case_id"], str(r["rsna_id"]).zfill(5)) for r in csv.DictReader(handle)]
    return sorted(rows)


def _clinical_cfg(role_overrides: dict[str, str]) -> Any:
    """The deployed clinical config, with skull-stripping switched off."""
    import hydra
    from omegaconf import OmegaConf

    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "device=cpu",
                "clinical.preprocess.brain_extraction=false",
                # The deployed setting is seeded, for bit-exact repeats. ANTs then runs on one
                # thread and needs about 5 minutes a study instead of half a minute. Here every
                # candidate gets the SAME registered volumes, so repeating them exactly is not
                # needed (protocol, "Changed before the run").
                "clinical.preprocess.registration_seed=null",
                "clinical.preprocess.registration_threads=null",
                "clinical.preprocess.registration_workers=1",
            ],
        )
    OmegaConf.set_struct(cfg, False)
    cfg.clinical.ingest.role_overrides = role_overrides
    return cfg


def carry_reference(gt_dir: Path, tool_t1ce: np.ndarray, seed: int) -> dict[str, Any]:
    """Moves the benchmark label and brain into the tool's frame (rigid, T1CE to T1CE).

    Same registration as `neurovision.analysis.carried_reference.carry_label`; it also moves the
    image, so the fit can be checked inside the brain, where the skull of the tool's image does
    not matter.

    Returns:
        `label` uint8, `brain` bool, `correlation` (of the two T1CE images inside the carried
        brain), `translation_mm`, `rotation_deg`.
    """
    from neurovision.analysis.carried_reference import brats_reference_on_grid, carry_label

    moving, label = brats_reference_on_grid(gt_dir)
    carried = carry_label(moving, label, tool_t1ce, seed=seed)
    # A second carry of the same pair, image instead of label: identical transform (same seed),
    # nearest neighbour is good enough for a correlation.
    scaled = np.zeros(moving.shape, dtype=np.uint8)
    inside = moving != 0
    lo, hi = np.percentile(moving[inside], [1, 99])
    scaled[inside] = 1 + np.clip((moving[inside] - lo) / (hi - lo), 0, 1) * 253
    image = carry_label(moving, scaled, tool_t1ce, seed=seed).carried_label
    brain = carried.carried_brain_mask
    both = brain & (image > 0)
    corr = float(np.corrcoef(image[both].astype(float), tool_t1ce[both].astype(float))[0, 1])
    return {
        "label": carried.carried_label.astype(np.uint8),
        "brain": brain,
        "correlation": corr,
        "translation_mm": [float(v) for v in carried.translation_mm],
        "rotation_deg": float(carried.rotation_deg),
    }


def _dicom_folder(rsna_id: str, zips_dir: Path | None, dicom_root: Path | None, tmp: Path) -> Path:
    """The study's DICOM folder: given as a folder, or unpacked from `<zips_dir>/<id>.zip`."""
    if dicom_root is not None:
        return dicom_root / rsna_id
    root = (tmp / "dicom").resolve()
    with zipfile.ZipFile(zips_dir / f"{rsna_id}.zip") as archive:
        for member in archive.namelist():  # our own files, but never write outside
            if root not in (root / member).resolve().parents:
                raise ValueError(f"{rsna_id}.zip: unsafe member {member!r}")
        archive.extractall(root)
    return root


def register_study(
    case_id: str,
    rsna_id: str,
    zips_dir: Path | None,
    gt_root: Path,
    out_dir: Path,
    seed: int,
    dicom_root: Path | None = None,
) -> dict[str, Any]:
    """Runs one study through ingest and registration and saves what the candidates need.

    Writes `<out_dir>/<case_id>/{t1,t1ce,t2,flair}.nii.gz` (the volumes HD-BET would get),
    `carried_label.nii.gz`, `carried_brain.nii.gz`, `info.json` and `DONE`.
    """
    from neurovision.data.clinical_preprocess import preprocess_clinical_study
    from neurovision.data.dicom_ingest import ingest_study, read_series_headers

    started = time.monotonic()
    case_dir = out_dir / case_id
    shutil.rmtree(case_dir, ignore_errors=True)
    ensure_dir(case_dir)
    with tempfile.TemporaryDirectory(prefix="skull_strip_") as tmp_text:
        tmp = Path(tmp_text)
        root = _dicom_folder(rsna_id, zips_dir, dicom_root, tmp)
        # The folder name says which sequence it is, as in the earlier validation runs.
        role_of: dict[str, str] = {}
        for folder in sorted(p for p in root.rglob("*") if p.is_dir()):
            if folder.name in _ROLE_BY_FOLDER:
                headers = read_series_headers(folder)
                best = max(headers, key=lambda h: h.n_instances)
                role_of[best.series_uid] = _ROLE_BY_FOLDER[folder.name]
        cfg = _clinical_cfg(role_of)
        ingest = ingest_study(cfg, root, tmp / "ingest")
        if set(ingest.paths) != set(SEQUENCES):
            raise RuntimeError(f"{case_id}: ingest found only {sorted(ingest.paths)}")
        preprocess_clinical_study(cfg, ingest.paths, out_dir=tmp / "prep")
        # brainles hands HD-BET these files: registered, atlas-corrected, not yet normalised.
        stage = tmp / "prep" / "_brainles_tmp" / "atlas-correction"
        for sequence in SEQUENCES:
            name = (
                "atlas_corrected__t1ce.nii.gz"
                if sequence == "t1ce"
                else f"atlas_corrected__t1ce__{sequence}.nii.gz"
            )
            shutil.copyfile(stage / name, case_dir / f"{sequence}.nii.gz")

    image = nib.load(str(case_dir / "t1ce.nii.gz"))
    reference = read_json(gt_root / case_id / "meta.json")
    if image.shape != tuple(reference["original_shape"]) or not np.allclose(
        image.affine, np.asarray(reference["affine"]), atol=1e-3
    ):
        raise RuntimeError(f"{case_id}: registered grid differs from the benchmark grid")
    carried = carry_reference(gt_root / case_id, np.asarray(image.dataobj, dtype=np.float32), seed)
    for name in ("label", "brain"):
        array = np.asarray(carried.pop(name), dtype=np.uint8)
        nib.save(nib.Nifti1Image(array, image.affine), str(case_dir / f"carried_{name}.nii.gz"))
    info = {
        "case_id": case_id,
        "rsna_id": rsna_id,
        "seed": seed,
        **carried,
        "seconds": round(time.monotonic() - started, 1),
    }
    write_json(info, case_dir / "info.json")
    (case_dir / _DONE).write_text("done\n", encoding="utf-8")
    return info


def stage_register(args: argparse.Namespace) -> int:
    """Registers this shard's studies; one study's failure does not stop the others."""
    index, total = (int(v) for v in args.shard.split("/"))
    studies = [s for i, s in enumerate(read_studies(args.studies)) if i % total == index]
    failed = 0
    for n, (case_id, rsna_id) in enumerate(studies, start=1):
        if (args.out / case_id / _DONE).is_file():
            continue
        try:
            info = register_study(
                case_id, rsna_id, args.zips, args.gt_root, args.out, args.seed, args.dicom_root
            )
            logger.info(
                "%d/%d %s: %.0f s, correlation %.3f", n, len(studies), case_id,
                info["seconds"], info["correlation"],
            )  # fmt: skip
        except Exception:  # noqa: BLE001 - recorded, the other studies go on
            failed += 1
            logger.exception("%s failed", case_id)
    print(f"NVX_REGISTER shard {args.shard}: {len(studies)} studies, {failed} failed")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Stage 2: network passes
# ---------------------------------------------------------------------------


def save_masks(path: Path, masks: dict[str, np.ndarray]) -> None:
    """Writes boolean masks bit-packed (about 1 MB a mask before zip compression)."""
    shape = next(iter(masks.values())).shape
    packed = {name: np.packbits(np.asarray(m, dtype=bool).ravel()) for name, m in masks.items()}
    np.savez_compressed(path, shape=np.asarray(shape), **packed)


def load_masks(path: Path) -> dict[str, np.ndarray]:
    """Inverse of `save_masks`."""
    with np.load(path) as data:
        shape = tuple(int(v) for v in data["shape"])
        n = int(np.prod(shape))
        return {
            name: np.unpackbits(data[name], count=n).astype(bool).reshape(shape)
            for name in data.files
            if name != "shape"
        }


def candidate_masks(
    files: dict[str, Path], names: Sequence[str], device: str
) -> dict[str, np.ndarray]:
    """The masks of the named candidates; passes are shared where HD-BET is fed the same way."""
    masks: dict[str, np.ndarray] = {}
    settings = {(CANDIDATES[n].to_template, CANDIDATES[n].mirroring) for n in names}
    for to_template, mirroring in sorted(settings):
        group = [
            n
            for n in names
            if (CANDIDATES[n].to_template, CANDIDATES[n].mirroring) == (to_template, mirroring)
        ]
        by_method = brain_masks(
            files,
            [CANDIDATES[n].method for n in group],
            device,
            to_template=to_template,
            mirroring=mirroring,
        )
        masks |= {n: by_method[CANDIDATES[n].method] for n in group}
    return {n: masks[n] for n in names}


def stage_masks(args: argparse.Namespace) -> int:
    """Runs the network passes of the chosen candidates for every registered study."""
    studies = sorted(p.parent for p in args.registered.glob(f"*/{_DONE}"))
    index, total = (int(v) for v in args.shard.split("/"))
    studies = studies[index::total]
    ensure_dir(args.out)
    for n, case_dir in enumerate(studies, start=1):
        path = args.out / f"{case_dir.name}.npz"
        if path.is_file():
            continue
        started = time.monotonic()
        files = {s: case_dir / f"{s}.nii.gz" for s in SEQUENCES}
        masks = candidate_masks(files, args.candidates, args.device)
        partial = path.with_name(f"{case_dir.name}.partial.npz")
        save_masks(partial, masks)
        partial.replace(path)
        logger.info("%d/%d %s: %.1f s", n, len(studies), case_dir.name, time.monotonic() - started)
    print(f"NVX_MASKS {len(studies)} studies")
    return 0


def stage_outline(args: argparse.Namespace) -> int:
    """The images' own outline as brain mask ("S0"), for studies that arrived without a skull."""
    studies = sorted(p.parent for p in args.registered.glob(f"*/{_DONE}"))
    ensure_dir(args.out)
    for case_dir in studies:
        path = args.out / f"{case_dir.name}.npz"
        if not path.is_file():
            volumes = {
                s: np.asarray(nib.load(str(case_dir / f"{s}.nii.gz")).dataobj, dtype=np.float32)
                for s in SEQUENCES
            }
            save_masks(path, {"S0": own_outline(volumes)})
    print(f"NVX_OUTLINE {len(studies)} studies")
    return 0


def stage_bridge(args: argparse.Namespace) -> int:
    """Checks that today's mask (B1) is what HD-BET's own command writes, voxel for voxel.

    The passes above call HD-BET's parts one by one. If that differed from the command the tool
    runs, every comparison with "today" would be about something else.
    """
    from brainles_hd_bet.run import run_hd_bet

    cases = sorted(p.stem for p in args.masks.glob("*.npz"))[: args.studies]
    different = 0
    for name in cases:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bet.nii.gz"
            source = args.registered / name / "t1ce.nii.gz"
            device = "cpu" if args.device == "cpu" else 0
            run_hd_bet(str(source), str(out), mode="fast", device=device, do_tta=False)
            theirs = np.asarray(nib.load(str(out.with_name("bet_mask.nii.gz"))).dataobj) > 0
        ours = load_masks(args.masks / f"{name}.npz")["B1"]
        voxels = int((theirs != ours).sum())
        different += voxels > 0
        logger.info("%s: %d voxels differ", name, voxels)
    print(f"NVX_BET_BRIDGE {'FAIL' if different or not cases else 'PASS'} studies={len(cases)}")
    return 1 if different or not cases else 0


# ---------------------------------------------------------------------------
# Stage 4: one preprocessed case per study and candidate
# ---------------------------------------------------------------------------


def write_case(case_dir: Path, brain: np.ndarray, out_dir: Path) -> None:
    """Writes `<out_dir>/<case>/{image,label}.npy, meta.json` for one brain mask.

    The label is the reference carried into the tool's frame, so the scoring driver can report
    Dice as well as volumes.
    """
    from neurovision.data.brats import BratsCase
    from neurovision.data.preprocessing import preprocess_case

    with tempfile.TemporaryDirectory() as tmp_text:
        tmp = Path(tmp_text)
        paths = {}
        for sequence in SEQUENCES:
            image = nib.load(str(case_dir / f"{sequence}.nii.gz"))
            data = strip_and_normalise(np.asarray(image.dataobj, dtype=np.float32), brain)
            paths[sequence] = tmp / f"{sequence}.nii"
            nib.save(nib.Nifti1Image(data, image.affine), str(paths[sequence]))
        case = BratsCase(case_id=case_dir.name, seg=case_dir / "carried_label.nii.gz", **paths)
        preprocess_case(case, out_dir, overwrite=True, label_convention="brats2023")


def _write_case_job(job: tuple[Path, Path, Path]) -> str:
    """One study, every candidate (a top-level function, so a process pool can run it)."""
    case_dir, masks_dir, out = job
    for name, brain in load_masks(masks_dir / f"{case_dir.name}.npz").items():
        target = out / name / "preprocessed"
        if not (target / case_dir.name / "meta.json").is_file():
            write_case(case_dir, brain, target)
    return case_dir.name


def stage_cases(args: argparse.Namespace) -> int:
    """Writes the seven preprocessed cohorts and one split file for all of them."""
    ensure_dir(args.out)
    from concurrent.futures import ProcessPoolExecutor

    studies = sorted(p.parent for p in args.registered.glob(f"*/{_DONE}"))
    jobs = [(d, args.masks, args.out) for d in studies]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, name in enumerate(pool.map(_write_case_job, jobs), start=1):
            if n % 10 == 0 or n == len(jobs):
                logger.info("%d/%d %s", n, len(jobs), name)
    ids = [d.name for d in studies]
    # The scoring driver reads a split file; every study is in "test".
    lines = ["train: []", "val: []", "test:"] + [f"- {i}" for i in ids]
    (args.out / "splits.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"NVX_CASES {len(ids)} studies")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    reg = sub.add_parser("register", help="CPU: DICOM to registered volumes with skull")
    default_out = REPO_ROOT / "outputs" / "skull_strip" / "registered"
    reg.add_argument(
        "--studies", type=Path, default=REPO_ROOT / "results/real_dicom_v2/per_case.csv"
    )
    reg.add_argument("--zips", type=Path, default=REPO_ROOT / "data/rsna/studies")
    reg.add_argument(
        "--dicom-root", type=Path, default=None, help="folder of study folders, instead of --zips"
    )
    reg.add_argument("--gt-root", type=Path, default=REPO_ROOT / "data/preprocessed/brats")
    reg.add_argument("--out", type=Path, default=default_out)
    reg.add_argument("--shard", default="0/1", help="index/total, to run several in parallel")
    reg.add_argument("--seed", type=int, default=42)

    mask = sub.add_parser("masks", help="GPU: every HD-BET pass, saved as candidate masks")
    mask.add_argument("--registered", type=Path, default=default_out)
    mask.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/skull_strip/masks")
    mask.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    mask.add_argument(
        "--candidates",
        nargs="+",
        choices=sorted(CANDIDATES),
        default=[f"B{i}" for i in range(1, 8)],
    )
    mask.add_argument("--shard", default="0/1", help="index/total, to run several in parallel")

    outline = sub.add_parser("outline", help="CPU: the images' own outline as brain mask")
    outline.add_argument("--registered", type=Path, default=default_out)
    outline.add_argument("--out", type=Path, required=True)

    check = sub.add_parser("bridge", help="GPU: B1 must equal HD-BET's own output")
    check.add_argument("--registered", type=Path, default=default_out)
    check.add_argument("--masks", type=Path, default=REPO_ROOT / "outputs/skull_strip/masks")
    check.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    check.add_argument("--studies", type=int, default=3)

    case = sub.add_parser("cases", help="CPU: one preprocessed cohort per candidate")
    case.add_argument("--registered", type=Path, default=default_out)
    case.add_argument("--masks", type=Path, default=REPO_ROOT / "outputs/skull_strip/masks")
    case.add_argument("--out", type=Path, required=True)
    case.add_argument("--workers", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one stage."""
    args = parse_args(argv)
    setup_logging(level="INFO")
    # The tools installed next to Python (dcm2niix) must be found, as app/start.sh arranges.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    stages = {
        "register": stage_register,
        "masks": stage_masks,
        "outline": stage_outline,
        "bridge": stage_bridge,
        "cases": stage_cases,
    }
    return stages[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
