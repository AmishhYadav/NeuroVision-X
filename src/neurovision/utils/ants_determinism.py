"""Make ANTs (antspyx 0.6.3) registration reproducible.

Two independent sources of run-to-run difference, both measured:

- ANTs' metric sampling is random. The ONLY seed route is the private module
  global `ants.config._random_seed`; `ants.registration(..., random_seed=...)`
  silently ignores unknown kwargs. `ants_seed` sets and restores it.
- ITK multithreaded reductions. `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` is only
  honoured if set BEFORE `ants` is first imported and kept set while ANTs runs.
  `itk_threads` sets and restores it; it is useless after `import ants`.

Both are needed for bit-identical results. `ants` is imported lazily inside
`ants_seed`, so importing this module never requires `.venv-clinical`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def ants_seed(seed: int | None) -> Iterator[None]:
    """Seed ANTs registration for the body, then restore the previous state.

    Rigid + mutual information samples voxels randomly, so without a seed the
    same study registers differently on every run. In antspyx 0.6.3,
    `ants.registration(..., **kwargs)` silently IGNORES unknown kwargs, so
    `registration_params={"random_seed": ...}` is a no-op. The only seed route
    is the module global `ants.config._random_seed`, read at call time. The
    public `ants.config.set_ants_deterministic` sets it too, but also
    permanently changes the thread env var and seeds numpy/random globally, so
    we set the private attribute directly and restore it in a `finally`.

    Imports `ants` inside the body (not at module scope, see module docstring).

    Args:
        seed: ANTs random seed, or `None` to leave ANTs unseeded.

    Raises:
        RuntimeError: If `ants.config` has no `_random_seed` attribute (an
            antspyx upgrade moved it), so the seed can never be silently lost.
    """
    if seed is None:
        yield
        return
    import ants.config as ants_config

    if not hasattr(ants_config, "_random_seed"):
        import ants

        raise RuntimeError(
            f"antspyx {getattr(ants, '__version__', '?')} has no ants.config._random_seed; "
            "the seeding route this module relies on (verified on 0.6.3) has changed. "
            "Registration would be unseeded."
        )
    previous = ants_config._random_seed
    ants_config._random_seed = seed
    try:
        yield
    finally:
        ants_config._random_seed = previous


@contextmanager
def itk_threads(threads: int | None) -> Iterator[None]:
    """Set `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` for the body, then restore it.

    Multithreaded metric reductions in ITK/ANTs are a second source of
    run-to-run differences. `None` leaves the environment untouched. The
    previous value (or its absence) is restored even if the body raises.

    Measured on antspyx 0.6.3: ITK only honours this variable if it is set
    BEFORE `ants` is first imported in the process (and still set while ANTs
    runs). Setting it after `import ants` changes nothing. So this manager
    must enter before any `import ants` (see `clinical_preprocess.run_plan`), and has no effect
    in a process that already imported ants.

    Args:
        threads: Thread count to set, or `None` to do nothing.
    """
    if threads is None:
        yield
        return
    name = "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"
    previous = os.environ.get(name)
    os.environ[name] = str(threads)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous
