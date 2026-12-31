"""Runs a hospital's folder of examinations through the clinical tool and scores the answers.

    .venv-clinical/bin/python scripts/audit_studies.py run --studies <folder> --out <audit> \\
        --prior-treatment none --diagnosis glioma
    .venv-clinical/bin/python scripts/audit_studies.py compare --out <audit> --references <folder>

`run` reads every sub-folder or .zip of `--studies` as one examination; its name is the study
number. Call it again and it reads only what is new (delete `studies/<number>.json` to read one
again). The radiologist outlines on `<audit>/for_reader/<number>/` and names the file
`<number>.nii.gz`. `<audit>/jobs/` holds patient identifiers; nothing else written here does.
Specification: docs/research/hospital_audit_commands_spec.md.
"""

from __future__ import annotations

import os

# ITK reads this only if set before `ants` is first imported; see
# neurovision.utils.ants_determinism.
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")

import argparse
import contextlib
import dataclasses
import json
import logging
import shutil
import sys
import time
import traceback
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from neurovision.onboarding import audit
from neurovision.utils.logging import setup_logging
from neurovision.utils.provenance import file_sha256, git_revision

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DICOM_COPIES = ("raw_dicom", "ingest", "clinical_prep/_brainles_tmp", "clinical_prep/intermediate")
# The sequences registered to the atlas, skull still on, as brainles names them.
_REGISTERED = {
    "t1ce": "atlas_corrected__t1ce.nii.gz",
    **{s: f"atlas_corrected__t1ce__{s}.nii.gz" for s in ("t1", "t2", "flair")},
}


def _prepare_environment(job_root: Path) -> None:
    """Must run before anything in `app.backend` is imported; see `run_clinical_study.run_study`."""
    # The job store reads this variable directly, not from its settings.
    os.environ["NVX_JOB_DIR"] = str(job_root)
    # dcm2niix lives in the environment's bin folder and is only searched for on PATH.
    # sys.prefix, not sys.executable: the latter is a symlink that leads out of the venv.
    bin_dir = str(Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin"))
    entries = [e for e in os.environ.get("PATH", "").split(os.pathsep) if e]
    if bin_dir not in entries:
        os.environ["PATH"] = os.pathsep.join([bin_dir, *entries])
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


@contextlib.contextmanager
def _output_to(log_path: Path) -> Iterator[None]:
    """Sends all output of the pipeline to a file inside `jobs/`, because it can name patients.

    The file descriptors are redirected, not only Python's logging: ANTs, HD-BET and dcm2niix
    print on their own.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    with log_path.open("a", encoding="utf-8") as log_file:
        os.dup2(log_file.fileno(), 1)
        os.dup2(log_file.fileno(), 2)
        try:
            yield
        except Exception:
            traceback.print_exc(file=log_file)  # the only place the full error text is kept
            raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for original, descriptor in zip(saved, (1, 2), strict=True):
                os.dup2(original, descriptor)
                os.close(original)


def _pack(folder: Path, target: Path) -> Path:
    """Zips a study folder without compressing: it is unpacked again straight away."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, strict_timestamps=False) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder).as_posix())
    return target


def _copy_for_reader(job_dir: Path, target: Path) -> None:
    """Writes the four registered volumes, skull still on, for the radiologist to outline on."""
    source = job_dir / "clinical_prep" / "_brainles_tmp" / "atlas-correction"
    target.mkdir(parents=True, exist_ok=True)
    for sequence, name in _REGISTERED.items():
        image = nib.load(source / name)
        # A new header: free-text fields of the old one must not travel to the reader.
        clean = nib.Nifti1Image(np.asanyarray(image.dataobj), image.affine)
        nib.save(clean, target / f"{sequence}.nii.gz")


def _remove_dicom_copies(job_dir: Path) -> None:
    for name in _DICOM_COPIES:
        if (job_dir / name).is_dir():
            shutil.rmtree(job_dir / name)


def _current_setup(clinical_jobs: Any) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """The program as it is now, for `frozen.json`, and what the volume ranges need.

    Returns:
        `(state, ranges, code_revision)`; `ranges` holds the arguments of `audit.make_record`.
    """
    cfg = clinical_jobs._compose_clinical_cfg()
    vi_cfg = cfg.clinical.volume_interval
    settings = clinical_jobs.clinical_segmentation_settings(Path(), Path())
    if not settings.checkpoint.is_file():
        raise ValueError(f"no weights at {settings.checkpoint}; set NVX_CLINICAL_CHECKPOINT.")
    fits_path = Path(str(vi_cfg.fits))
    fits_path = fits_path if fits_path.is_absolute() else _REPO_ROOT / fits_path
    fits = json.loads(fits_path.read_text(encoding="utf-8"))
    applies = clinical_jobs._fits_match_this_setup(settings, vi_cfg)
    if not applies:
        logger.warning("The volume ranges were fitted for another setup: none will be given.")
    revision, modified = git_revision(_REPO_ROOT)
    state = {
        "code": {"revision": revision, "modified": modified},
        "checkpoint_sha256": file_sha256(settings.checkpoint),
        "config_sha256": audit.config_sha256(OmegaConf.to_container(cfg.clinical, resolve=True)),
        "volume_range": {
            "fits": str(vi_cfg.fits),
            "fits_sha256": file_sha256(fits_path),
            "level": float(vi_cfg.level),
            "fit": str(vi_cfg.fit),
            "window_overlap": float(settings.demo_overlap),
            "applies": applies,
        },
    }
    ranges = {
        "fits": fits if applies else None,
        "level": float(vi_cfg.level),
        "fit_name": str(vi_cfg.fit),
    }
    return state, ranges, revision


def _load_records(out: Path) -> list[dict[str, Any]]:
    paths = (out / "studies").glob("*.json")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return sorted(records, key=lambda record: record["study"])


def _write_table(out: Path) -> None:
    rows = [{**r, "reasons": " | ".join(r["reasons"])} for r in _load_records(out)]
    pd.DataFrame(rows, columns=list(audit.RECORD_COLUMNS)).to_csv(out / "studies.csv", index=False)


def run(args: argparse.Namespace) -> None:
    """Reads every examination that has no record yet."""
    folder, out = args.studies.resolve(), args.out.resolve()
    if out == folder or folder in out.parents:
        raise ValueError("--out must not be inside the folder of examinations.")
    studies = audit.find_studies(folder)
    ages = audit.read_ages(args.ages) if args.ages else {}
    if unknown := sorted(set(ages) - set(studies)):
        logger.warning("Ages given for studies that are not in the folder: %s", ", ".join(unknown))

    _prepare_environment(out / "jobs")
    from app.backend import clinical_jobs
    from app.backend.config import get_settings

    settings = get_settings()
    state, ranges, revision = _current_setup(clinical_jobs)
    frozen_path = out / "frozen.json"
    frozen = json.loads(frozen_path.read_text("utf-8")) if frozen_path.is_file() else None
    if updated := audit.check_frozen(frozen, state, args.accept_new_version):
        audit.save_json(updated, frozen_path)

    new = [name for name in studies if not (out / "studies" / f"{name}.json").is_file()]
    new = new if args.limit is None else new[: max(args.limit, 0)]
    for index, name in enumerate(new, start=1):
        logger.info("Reading study %s (%d of %d)", name, index, len(new))
        source, upload = studies[name], out / f"{name}.upload.zip"
        job_dir, job_id, started = None, None, time.monotonic()
        try:
            try:
                with _output_to(out / "jobs" / "pipeline.log"):
                    job_id = clinical_jobs.create_clinical_job(
                        settings,
                        source if source.is_file() else _pack(source, upload),
                        entered_age_years=ages.get(name),
                        prior_treatment=args.prior_treatment,
                        diagnosis=args.diagnosis,
                    ).job_id
                    job_dir = clinical_jobs.jobs.job_root(settings) / job_id
                    job = clinical_jobs.run_clinical_job(settings, job_id)
                    record = audit.make_record(
                        name,
                        dataclasses.asdict(job),
                        job_dir,
                        seconds=time.monotonic() - started,
                        code_revision=revision,
                        **ranges,
                    )
                    if record["has_mask"]:  # nothing to compare an outline with otherwise
                        _copy_for_reader(job_dir, out / "for_reader" / name)
            except Exception as exc:  # noqa: BLE001 - one bad study must not end the audit
                logger.error(
                    "study %s: the program failed (%s); see jobs/pipeline.log",
                    name,
                    type(exc).__name__,
                )
                failed = {"state": "failed", "job_id": job_id, "entered_age_years": ages.get(name)}
                record = audit.make_record(
                    name,
                    failed,
                    None,
                    seconds=time.monotonic() - started,
                    code_revision=revision,
                    **ranges,
                )
        finally:  # also on Ctrl-C: no copy of the patient's files stays behind
            upload.unlink(missing_ok=True)
            if job_dir is not None and not args.keep_dicom:
                _remove_dicom_copies(job_dir)
        audit.save_json(record, out / "studies" / f"{name}.json")
        _write_table(out)
        logger.info("Study %s: %s", name, record["state"])
    states = Counter(record["state"] for record in _load_records(out))
    logger.info("All records: %s", dict(states))
    if states["failed"]:
        logger.info("To read a failed study again, delete its file in %s.", out / "studies")


def _reference_files(folder: Path, problems: list[str]) -> dict[str, Path]:
    """study number -> outline file; anything else in the folder is a problem."""
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder.")
    files: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if path.name.startswith("."):
            continue
        suffix = next((s for s in (".nii.gz", ".nii") if path.name.endswith(s)), None)
        if suffix is None:
            problems.append(f"{path.name}: not a .nii or .nii.gz file")
        elif (number := path.name.removesuffix(suffix)) in files:
            problems.append(f"study {number}: two outline files")
        else:
            files[number] = path
    return files


def _outline_problems(files: dict[str, Path], out: Path, records: dict) -> list[str]:
    """Reads every outline once, so that all problems can be reported together."""
    problems = []
    for number, path in files.items():
        grid = out / "for_reader" / number / "t1ce.nii.gz"
        if not records.get(number, {}).get("has_mask"):
            problems.append(f"study {number}: there is no record with a mask for this outline")
        elif not grid.is_file():
            problems.append(f"study {number}: {grid} is missing")
        else:
            try:
                audit.read_reference(path, grid)
            except ValueError as exc:
                problems.append(f"study {number}: {exc}")
            except Exception as exc:  # noqa: BLE001 - a broken file is one more problem to list
                problems.append(f"study {number}: cannot be read ({type(exc).__name__})")
    return problems


def compare(args: argparse.Namespace) -> None:
    """Compares the outlines with the program and writes the site folder and the report."""
    out = args.out.resolve()
    if not (out / "frozen.json").is_file():
        raise ValueError(f"{out} holds no audit; use `run` first.")
    frozen = json.loads((out / "frozen.json").read_text(encoding="utf-8"))
    records = {record["study"]: record for record in _load_records(out)}
    problems: list[str] = []
    first = _reference_files(args.references, problems)
    second = _reference_files(args.second_references, problems) if args.second_references else {}
    problems += _outline_problems(first, out, records)
    problems += [f"second reader, {p}" for p in _outline_problems(second, out, records)]
    if problems:
        raise ValueError("The outlines cannot be used:\n  " + "\n  ".join(problems))

    site = out / "site"
    if site.exists():
        shutil.rmtree(site)  # a case left from an earlier call would break the onboarding kit
    rows, metrics = [], []
    case_ids = audit.site_case_ids(sorted(first))
    for number, case_id in case_ids.items():
        row, arrays = audit.compare_study(
            records[number],
            out / "jobs" / records[number]["job_id"],
            out / "for_reader" / number / "t1ce.nii.gz",
            first[number],
            second.get(number),
            case_id,
        )
        rows.append(row)
        metrics.append({"case_id": case_id, **{k: v for k, v in row.items() if "dice" in k}})
        case = site / "prep" / case_id
        case.mkdir(parents=True)
        np.save(case / "image.npy", arrays["image"])
        np.save(case / "label.npy", arrays["label"])
        audit.save_json(arrays["meta"], case / "meta.json")
        (site / "eval" / "logits").mkdir(parents=True, exist_ok=True)
        np.save(site / "eval" / "logits" / f"{case_id}.npy", arrays["logits"])

    summary = audit.summarise(list(records.values()), rows)
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    audit.save_json({**summary, "written_utc": audit.utc_now()}, out / "audit_summary.json")
    report = audit.render_report(summary, frozen, args.site_name)
    (out / "audit_report.md").write_text(report, encoding="utf-8")
    logger.info("Compared %d studies; report: %s", len(rows), out / "audit_report.md")
    if not rows:
        return
    pd.DataFrame(metrics).to_csv(site / "eval" / "per_case_metrics.csv", index=False)
    logger.info(
        "Next, the onboarding kit:\n.venv/bin/python scripts/onboard_site.py site_name=%s "
        "site_prep_dir=%s eval_dir=%s",
        args.site_name,
        site / "prep",
        site / "eval",
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    read = steps.add_parser("run", help="put every new examination through the program")
    read.add_argument("--studies", type=Path, required=True, help="one folder or .zip per study")
    read.add_argument("--out", type=Path, required=True)
    read.add_argument("--prior-treatment", choices=("none", "yes", "unknown"), required=True)
    read.add_argument("--diagnosis", choices=("glioma", "other", "unknown"), required=True)
    read.add_argument("--ages", type=Path, help="CSV with the columns study,age_years")
    read.add_argument("--limit", type=int, help="stop after this many new studies")
    read.add_argument("--keep-dicom", action="store_true")
    read.add_argument("--accept-new-version", action="store_true")
    score = steps.add_parser("compare", help="compare with the radiologist's outlines")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--references", type=Path, required=True)
    score.add_argument("--second-references", type=Path)
    score.add_argument("--site-name", default="site")
    args = parser.parse_args(argv)
    setup_logging()
    {"run": run, "compare": compare}[args.step](args)


if __name__ == "__main__":
    main()
