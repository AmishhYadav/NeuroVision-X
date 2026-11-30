"""Tests for `neurovision.utils.ants_determinism` (seed + thread pinning for ANTs).

The determinism tests need antspyx (`.venv-clinical`) and skip elsewhere.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from neurovision.utils.ants_determinism import ants_seed, itk_threads

_THREADS_ENV = "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"


def testitk_threads_sets_and_restores_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_THREADS_ENV, "8")
    with itk_threads(1):
        assert os.environ[_THREADS_ENV] == "1"
    assert os.environ[_THREADS_ENV] == "8"


def testitk_threads_unsets_when_previously_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_THREADS_ENV, raising=False)
    with itk_threads(1):
        assert os.environ[_THREADS_ENV] == "1"
    assert _THREADS_ENV not in os.environ


def testitk_threads_restores_when_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_THREADS_ENV, "8")
    with pytest.raises(RuntimeError):
        with itk_threads(1):
            raise RuntimeError("boom")
    assert os.environ[_THREADS_ENV] == "8"


def testitk_threads_none_leaves_env_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_THREADS_ENV, "8")
    with itk_threads(None):
        assert os.environ[_THREADS_ENV] == "8"
    monkeypatch.delenv(_THREADS_ENV)
    with itk_threads(None):
        assert _THREADS_ENV not in os.environ


# Run in a FRESH process because ITK only honours the thread variable if it is
# set before `ants` is first imported (measured, antspyx 0.6.3) -- an
# in-process test cannot control that. Each case registers twice and prints
# both Rigid parameter vectors.
_REGISTER_TWICE = """
import json, os, sys, tempfile
import numpy as np
import ants
from scipy.ndimage import shift
from neurovision.utils.ants_determinism import ants_seed
z, y, x = np.mgrid[:32, :32, :32]
base = (np.exp(-(((z-14)/6)**2 + ((y-16)/4)**2 + ((x-15)/8)**2)) * 100).astype("float32")
fixed = ants.from_numpy(base)
moving = ants.from_numpy(shift(base, (1.5, -1.0, 0.5), order=1))
seed = None if sys.argv[1] == "none" else int(sys.argv[1])
out = []
for _ in range(2):
    with ants_seed(seed):
        r = ants.registration(fixed, moving, type_of_transform="Rigid",
                              outprefix=tempfile.mkdtemp() + "/r_")
    out.append([float(v) for v in ants.read_transform(r["fwdtransforms"][0]).parameters])
import ants.config as c
print(json.dumps({"runs": out, "seed_after": c._random_seed}))
"""


def _register_twice(seed: str) -> dict[str, Any]:
    import json
    import subprocess
    import sys

    env = {**os.environ, _THREADS_ENV: "1"}
    done = subprocess.run(
        [sys.executable, "-c", _REGISTER_TWICE, seed],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def testants_seed_makes_rigid_registration_reproducible() -> None:
    pytest.importorskip("ants")
    seeded = _register_twice("42")
    assert seeded["runs"][0] == seeded["runs"][1]
    assert seeded["seed_after"] is None  # restored


def test_unseeded_rigid_registration_differs() -> None:
    """The defect itself: with threads pinned but no seed, two runs differ."""
    pytest.importorskip("ants")
    unseeded = _register_twice("none")
    assert unseeded["runs"][0] != unseeded["runs"][1]


def testants_seed_none_leaves_state_alone() -> None:
    pytest.importorskip("ants")
    import ants.config as ants_config

    with ants_seed(None):
        assert ants_config._random_seed is None


def testants_seed_restores_when_body_raises() -> None:
    pytest.importorskip("ants")
    import ants.config as ants_config

    with pytest.raises(RuntimeError):
        with ants_seed(5):
            assert ants_config._random_seed == 5
            raise RuntimeError("boom")
    assert ants_config._random_seed is None


def testants_seed_tripwire_when_attribute_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("ants")
    import ants.config as ants_config

    monkeypatch.delattr(ants_config, "_random_seed")
    with pytest.raises(RuntimeError, match="antspyx"):
        with ants_seed(1):
            pass


def test_backend_entry_pins_itk_threads_before_ants() -> None:
    """Importing the server entry in a fresh process sets the thread variable to 1."""
    import subprocess
    import sys

    pytest.importorskip("fastapi")
    env = {k: v for k, v in os.environ.items() if k != _THREADS_ENV}
    code = (
        "import os, sys; import app.backend.main; "
        f"print(os.environ.get('{_THREADS_ENV}'), 'ants' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        pytest.skip(f"backend not importable here: {done.stderr.strip().splitlines()[-1:]}")
    value, ants_loaded = done.stdout.split()[-2:]
    assert value == "1"
    assert ants_loaded == "False"  # nothing pulled ants in before the variable was set
