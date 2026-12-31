"""Runs the clinical front end's independent registrations side by side, same results.

The front end makes seven ANTs registrations: T1, T2 and FLAIR to the T1CE, the T1CE to the
atlas, then those three again in atlas space (brainles' "atlas correction"). The first three
do not depend on each other, and neither do the last three.

To get the same result on every run, ANTs must be seeded and run on ONE ITK thread (see
`neurovision.utils.ants_determinism`); more threads are faster but never repeat. So the speed
comes from processes instead: every registration runs in its own child process, with one ITK
thread and the same seed. ANTs takes the seed per call, so the order they finish in does not
matter.

This file is also the child's program (`python -P -m` on this module). It imports nothing
heavy at module level, so a child starts quickly and never loads torch or MONAI.
`brainles_preprocessing` exists only in `.venv-clinical` and is imported inside functions.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

from neurovision.utils.ants_determinism import ants_seed

logger = logging.getLogger(__name__)

# `make_parallel_preprocessor_class` repeats a few lines of this version of brainles.
TESTED_BRAINLES_VERSION = "0.6.13"
_CHILD_MODULE = "neurovision.data.parallel_registration"
_THREAD_ENV = "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"
_ERROR_LINES = 15


def register_in_child(
    *,
    fixed_image_path: str | Path,
    moving_image_path: str | Path,
    transformed_image_path: str | Path,
    matrix_path: str | Path,
    log_file_path: str | Path,
    seed: int | None,
    threads: int | None,
) -> None:
    """Runs one `ANTsRegistrator().register(...)` in a new Python process and waits for it.

    Args:
        fixed_image_path: The image registered to.
        moving_image_path: The image being registered.
        transformed_image_path: Where the warped image is written.
        matrix_path: Where the transform is written (brainles gives it the suffix `.mat`).
        log_file_path: Where the registration's log is written.
        seed: ANTs random seed, or `None` for unseeded.
        threads: ITK threads in the child, or `None` to inherit this process's environment.

    Raises:
        RuntimeError: If the child fails. Its warped image and matrix are removed first.
    """
    job = {
        "fixed_image_path": str(fixed_image_path),
        "moving_image_path": str(moving_image_path),
        "transformed_image_path": str(transformed_image_path),
        "matrix_path": str(matrix_path),
        "log_file_path": str(log_file_path),
        "seed": seed,
    }
    env = dict(os.environ)
    # ITK reads this only if it is there before `ants` is imported, so it has to be in the
    # environment the child starts with.
    if threads is not None:
        env[_THREAD_ENV] = str(threads)
    # The child must import this same copy of neurovision. No empty entry may end up in the
    # list: Python reads an empty entry as "the current folder".
    source_root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, env.get("PYTHONPATH")]))

    # -P: do not add the current folder to the import path.
    command = [sys.executable, "-P", "-m", _CHILD_MODULE, json.dumps(job)]
    done = subprocess.run(command, env=env, capture_output=True, text=True, errors="replace")
    if done.returncode == 0:
        return

    # A child that died may have left half a file; no later step may take it for a result.
    Path(transformed_image_path).unlink(missing_ok=True)
    Path(matrix_path).with_suffix(".mat").unlink(missing_ok=True)
    tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-_ERROR_LINES:])
    raise RuntimeError(
        f"registration child for {Path(transformed_image_path).name} ended with code "
        f"{done.returncode}:\n{tail}"
    )


def register_side_by_side(calls: Sequence[tuple[str, Callable[[], Any]]], workers: int) -> None:
    """Runs one group of registrations at the same time and waits for all of them.

    Args:
        calls: (sequence name, function that registers that sequence) pairs.
        workers: How many may run at once.

    Raises:
        RuntimeError: If any call failed, naming the first failed sequence in `calls` order.
    """
    # Threads are enough: each one only waits for its child process.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(name, pool.submit(call)) for name, call in calls]
    # Leaving the block above waited for every child, so none is still writing by now.
    for name, future in futures:
        error = future.exception()
        if error is not None:
            raise RuntimeError(f"registration of {name!r} failed: {error}") from error


def make_child_registrator(seed: int | None, threads: int | None) -> Any:
    """Builds brainles' `ANTsRegistrator` with `register` moved into a child process.

    `transform` is inherited unchanged and runs in this process.

    Args:
        seed: ANTs random seed for every registration, or `None`.
        threads: ITK threads per child, or `None` to inherit this process's environment.

    Returns:
        A brainles `Registrator`.
    """
    from brainles_preprocessing.registration import ANTsRegistrator

    class _ChildProcessRegistrator(ANTsRegistrator):
        """`ANTsRegistrator` whose `register` runs in its own process."""

        def __init__(self) -> None:
            super().__init__()
            self.seed = seed
            self.threads = threads

        def register(
            self,
            fixed_image_path: str | Path,
            moving_image_path: str | Path,
            transformed_image_path: str | Path,
            matrix_path: str | Path,
            log_file_path: str | Path,
        ) -> None:
            register_in_child(
                fixed_image_path=fixed_image_path,
                moving_image_path=moving_image_path,
                transformed_image_path=transformed_image_path,
                matrix_path=matrix_path,
                log_file_path=log_file_path,
                seed=self.seed,
                threads=self.threads,
            )

    return _ChildProcessRegistrator()


def make_parallel_preprocessor_class(workers: int) -> type:
    """Builds an `AtlasCentricPreprocessor` that registers the moving sequences side by side.

    Only the two loops over the moving sequences differ from brainles. The rest of those two
    methods is repeated from the library, which is why the version is checked.

    Args:
        workers: How many registrations may run at once.

    Returns:
        A subclass of `AtlasCentricPreprocessor`, built with the same arguments.

    Raises:
        RuntimeError: If the installed brainles is not the version this was written for.
    """
    installed = metadata.version("brainles_preprocessing")
    if installed != TESTED_BRAINLES_VERSION:
        raise RuntimeError(
            f"parallel registration was written for brainles_preprocessing "
            f"{TESTED_BRAINLES_VERSION}, but {installed} is installed. Compare its "
            "run_coregistration and run_atlas_correction with this module, or set "
            "clinical.preprocess.registration_workers to 1."
        )

    from brainles_preprocessing.constants import PreprocessorSteps
    from brainles_preprocessing.preprocessor import AtlasCentricPreprocessor

    # brainles logs with loguru; using it keeps these lines in the run's preprocess.log.
    from loguru import logger as brainles_log

    class _ParallelAtlasCentricPreprocessor(AtlasCentricPreprocessor):
        """`AtlasCentricPreprocessor` with each group of registrations run at once."""

        def run_coregistration(self, save_dir_coregistration: str | Path | None = None) -> None:
            coregistration_dir = self.temp_folder / "coregistration"
            coregistration_dir.mkdir(exist_ok=True, parents=True)

            brainles_log.info(
                f"Coregistering {len(self.moving_modalities)} moving modalities to center "
                "modality..."
            )
            calls = []
            for moving in self.moving_modalities:
                file_name = f"co__{self.center_modality.modality_name}__{moving.modality_name}"
                brainles_log.info(
                    f"Registering modality {moving.modality_name} (file={file_name}) to "
                    "center modality..."
                )
                call = partial(
                    moving.register,
                    registrator=self.registrator,
                    fixed_image_path=self.center_modality.current,
                    registration_dir=coregistration_dir,
                    moving_image_name=file_name,
                    step=PreprocessorSteps.COREGISTERED,
                )
                calls.append((moving.modality_name, call))
            register_side_by_side(calls, workers)

            self.center_modality.steps[PreprocessorSteps.COREGISTERED] = self.center_modality.steps[
                PreprocessorSteps.INPUT
            ]
            shutil.copyfile(
                src=str(self.center_modality.input_path),
                dst=str(
                    coregistration_dir / f"native__{self.center_modality.modality_name}.nii.gz"
                ),
            )
            self._save_output(src=coregistration_dir, save_dir=save_dir_coregistration)

        def run_atlas_correction(self, save_dir_atlas_correction: str | Path | None = None) -> None:
            atlas_correction_dir = self.temp_folder / "atlas-correction"
            atlas_correction_dir.mkdir(exist_ok=True, parents=True)

            calls = []
            for moving in self.moving_modalities:
                if moving.atlas_correction:
                    brainles_log.info(
                        f"Applying optional atlas correction for modality {moving.modality_name}"
                    )
                    call = partial(
                        moving.register,
                        registrator=self.registrator,
                        fixed_image_path=self.center_modality.current,
                        registration_dir=atlas_correction_dir,
                        moving_image_name=(
                            f"atlas_corrected__{self.center_modality.modality_name}"
                            f"__{moving.modality_name}"
                        ),
                        step=PreprocessorSteps.ATLAS_CORRECTED,
                    )
                    calls.append((moving.modality_name, call))
                else:
                    brainles_log.info(
                        "Skipping optional atlas correction for Modality "
                        f"{moving.modality_name}."
                    )
            register_side_by_side(calls, workers)

            if self.center_modality.atlas_correction:
                center_path = atlas_correction_dir / (
                    f"atlas_corrected__{self.center_modality.modality_name}.nii.gz"
                )
                shutil.copyfile(src=str(self.center_modality.current), dst=str(center_path))
                self.center_modality.steps[PreprocessorSteps.ATLAS_CORRECTED] = center_path

            self._save_output(src=atlas_correction_dir, save_dir=save_dir_atlas_correction)

    logger.info("Registering up to %d sequences side by side, one process each", workers)
    return _ParallelAtlasCentricPreprocessor


def _run_child(argument: str) -> None:
    """The child's whole job: one seeded registration, described by a JSON string."""
    from brainles_preprocessing.registration import ANTsRegistrator

    job = json.loads(argument)
    seed = job.pop("seed")
    with ants_seed(seed):
        ANTsRegistrator().register(**job)


if __name__ == "__main__":
    _run_child(sys.argv[1])
