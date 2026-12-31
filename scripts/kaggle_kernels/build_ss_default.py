"""Builds one Kaggle CPU notebook of candidate B8: HD-BET as the preprocessing toolkit runs it.

Protocol: docs/research_docs/protocols/skull_strip_protocol.md, Amendment 1. Five networks, each on
the head and its seven mirror images: 40 passes a study. That is too slow for the author's Mac and
costs GPU quota on Kaggle, so it runs on CPU machines, a share of the 90 studies per notebook. Each
study is saved on its own, and the notebook ends by itself after 11 hours: what is done is kept.

usage: python scripts/kaggle_kernels/build_ss_default.py PART PARTS GIT_SHA OWNER
"""

from __future__ import annotations

import sys

from notebook import HELPERS_CELL, INSTALL_CELL, clone_cell, write_kernel

part, parts, sha, owner = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
REGISTER_PARTS = 3

RUN = f"""
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                "brainles_hd_bet==0.0.11"], check=True)
import importlib.util
pkg = Path(importlib.util.find_spec("brainles_hd_bet").origin).parent
REG = Path("/tmp/registered"); REG.mkdir()
for done in sorted(I.rglob("registered/*/DONE")):
    (REG / done.parent.name).symlink_to(done.parent)
n = len(list(REG.glob("*/DONE"))); print("registered", n); assert n == 90, n
(pkg / "model_weights").mkdir(exist_ok=True)
for w in near("hd_bet/*.model"):
    check_public(w); shutil.copyfile(w, pkg / "model_weights" / w.name)
assert len(list((pkg / "model_weights").glob("*.model"))) == 5
OUT = Path("/kaggle/working/masks")
log = open("/kaggle/working/masks.log", "w")
run = subprocess.Popen([sys.executable, str(REPO / "scripts/skull_strip_study.py"), "masks",
    "--registered", str(REG), "--out", str(OUT), "--device", "cpu", "--candidates", "B8",
    "--shard", "{part}/{parts}"], env=ENV, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
while run.poll() is None and time.time() - T0 < 11 * 3600:
    time.sleep(120)
    done = len([p for p in OUT.glob("*.npz") if "partial" not in p.name])
    print(f"{{(time.time()-T0)/60:.0f}} min: {{done}} studies done", flush=True)
if run.poll() is None: run.terminate(); run.wait()
for p in OUT.glob("*.partial.npz"): p.unlink()
print("\\n".join(Path("/kaggle/working/masks.log").read_text().splitlines()[-25:]))
print("NVX_SS_DEFAULT", run.returncode, "done", len(list(OUT.glob("*.npz"))),
      f"{{(time.time()-T0)/60:.0f}} min")
shutil.rmtree(REPO, ignore_errors=True); sh("du -sh /kaggle/working")
"""

out = write_kernel(
    slug=f"neurovision-ss-default-{part}",
    owner=owner,
    title_md=f"# HD-BET as the toolkit runs it: part {part + 1} of {parts} (CPU)",
    cells=[clone_cell(sha), INSTALL_CELL, HELPERS_CELL, RUN],
    gpu=False,
    kernel_sources=[f"{owner}/neurovision-ss-register-{k}" for k in range(REGISTER_PARTS)],
)
print("wrote", out)
