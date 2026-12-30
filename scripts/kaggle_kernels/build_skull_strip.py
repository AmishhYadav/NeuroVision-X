"""Builds the Kaggle GPU run of the brain-mask study: HD-BET passes, then the segmentation model.

Protocol: docs/research_docs/protocols/skull_strip_protocol.md. Input is the output of
the `register` stage of scripts/skull_strip_study.py (three CPU notebooks), plus HD-BET's weights.

usage: python scripts/kaggle_kernels/build_skull_strip.py GIT_SHA OWNER
"""

from __future__ import annotations

import sys

from notebook import (
    FINISH_CELL,
    HELPERS_CELL,
    INSTALL_CELL,
    checkpoints_cell,
    clone_cell,
    cohort_cell,
    write_kernel,
)

sha, owner = sys.argv[1], sys.argv[2]
CANDIDATES = [f"B{i}" for i in range(1, 8)]
REGISTER_PARTS = 3

MASKS = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                "brainles_hd_bet==0.0.11"], check=True)
import importlib.util
pkg = Path(importlib.util.find_spec("brainles_hd_bet").origin).parent
IN = Path("/kaggle/input")
# Three CPU notebooks each registered a share of the studies; put them side by side.
REG = Path("/tmp/registered"); REG.mkdir()
for done in sorted(IN.rglob("registered/*/DONE")):
    (REG / done.parent.name).symlink_to(done.parent)
n = len(list(REG.glob("*/DONE"))); print("registered", n); assert n == 90, n
(pkg / "model_weights").mkdir(exist_ok=True)
for w in near("hd_bet/*.model"):
    check_public(w); shutil.copyfile(w, pkg / "model_weights" / w.name)
assert len(list((pkg / "model_weights").glob("*.model"))) == 5
def stage(name, *more):
    cmd = [sys.executable, str(REPO / "scripts/skull_strip_study.py"), name,
           "--registered", str(REG), "--masks" if name != "masks" else "--out",
           "/kaggle/working/masks", *more]
    t = time.time(); r = subprocess.run(cmd, env=ENV, cwd=REPO)
    print("NVX_STAGE", name, r.returncode, f"{(time.time()-t)/60:.1f} min", flush=True)
    assert r.returncode == 0
stage("masks")
# Today's mask must equal HD-BET's own command, or nothing below describes the tool.
stage("bridge", "--studies", "3")
stage("cases", "--out", "/tmp/ss_cases")
sh("du -sh /tmp/ss_cases; df -h /tmp | tail -1")
"""

jobs = [
    {
        "name": name,
        "prep": f"'/tmp/ss_cases/{name}/preprocessed'",
        "splits": "'/tmp/ss_cases/splits.yaml'",
        "split": "test",
        "models": ["neurovision"],
    }
    for name in CANDIDATES
]
out = write_kernel(
    slug="neurovision-skull-strip",
    owner=owner,
    title_md="# Which brain mask keeps the tumour?\n\nProtocol: "
    "`docs/research_docs/protocols/skull_strip_protocol.md`.",
    cells=[
        clone_cell(sha, watchdog_hours=3.5),
        INSTALL_CELL,
        HELPERS_CELL,
        checkpoints_cell(
            ["outputs/neurovision/checkpoints/best.pt", "outputs/neurovision/qc/best.pt"]
        ),
        MASKS,
        cohort_cell(jobs, hours=1.0),
        FINISH_CELL,
    ],
    gpu=True,
    dataset_sources=[f"{owner}/neurovision-checkpoints"],
    kernel_sources=[f"{owner}/neurovision-ss-register-{k}" for k in range(REGISTER_PARTS)],
)
print("wrote", out)
