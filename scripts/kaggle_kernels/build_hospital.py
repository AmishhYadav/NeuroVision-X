"""Builds one Kaggle CPU notebook that takes a share of the whole hospital studies through the tool.

Protocol: docs/research_docs/protocols/hospital_studies_protocol.md; the work is done by
scripts/hospital_studies.py. The examinations come from the public mirror of the US National Cancer
Institute, the reference from our private dataset. No GPU quota. No new patient is started after
10 hours, so the notebook always ends by itself and keeps what it has.

usage: python scripts/kaggle_kernels/build_hospital.py SPLIT PART PARTS GIT_SHA OWNER [CANDIDATE...]
"""

from __future__ import annotations

import sys

from notebook import HELPERS_CELL, clone_cell, write_kernel

split, part, parts, sha, owner = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:6]
names = sys.argv[6:]
candidates = f', "--candidates", *{names!r}' if names else ""

INSTALL = """
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "brainles-preprocessing==0.6.13",
    "brainles-hd-bet==0.0.11", "antspyx==0.6.3", "dcm2niix==1.0.20260724", "pydicom==3.0.2",
    "hydra-core==1.3.4", "monai==1.6.0", "einops"], check=True)
import importlib.metadata as im, importlib.util
print(sys.version.split()[0], {p: im.version(p) for p in
      ("brainles-preprocessing", "brainles-hd-bet", "antspyx", "pydicom", "numpy", "torch")})
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1")
# Download once and accept only the bytes the tool has always used.
for atlas in ("BRATS_SRI24", "BRATS_SRI24_SKULLSTRIPPED"):
    r = subprocess.run([sys.executable, "-c", "from brainles_preprocessing.constants import Atlas;"
        "from neurovision.data.clinical_preprocess import resolve_atlas_image as r;"
        f"print(r(Atlas.{atlas}))"], env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    check_public(r.stdout.strip().splitlines()[-1])
pkg = Path(importlib.util.find_spec("brainles_hd_bet").origin).parent
(pkg / "model_weights").mkdir(exist_ok=True)
for w in near("hd_bet/*.model"):
    check_public(w); shutil.copyfile(w, pkg / "model_weights" / w.name)
assert len(list((pkg / "model_weights").glob("*.model"))) == 5
"""

RUN = f"""
GT = only(near("BraTS2021_00724/label.npy"), "benchmark cases").parent.parent
OUT = Path("/kaggle/working/hospital"); LOG = Path("/kaggle/working/run.log")
run = subprocess.Popen([sys.executable, str(REPO / "scripts/hospital_studies.py"),
    "--split", "{split}", "--shard", "{part}/{parts}", "--gt-root", str(GT), "--out", str(OUT),
    "--max-hours", "10"{candidates}], env=ENV, cwd=REPO, stdout=LOG.open("w"),
    stderr=subprocess.STDOUT)
while run.poll() is None:
    time.sleep(300)
    n = len(list(OUT.glob("registered/*/DONE")))
    print(f"{{(time.time()-T0)/60:.0f}} min: {{n}} patients done", flush=True)
keep = [ln[:260] for ln in LOG.read_text().splitlines()
        if any(w in ln for w in ("missing", "NVX", "failed", "Error"))]
print("\\n".join(keep)[-9000:])
print("NVX_HOSPITAL_DONE", run.returncode, f"{{(time.time()-T0)/60:.0f}} min")
shutil.rmtree(REPO, ignore_errors=True); sh("du -sh /kaggle/working")
"""

out = write_kernel(
    slug=f"neurovision-hospital-{split}-{part}",
    owner=owner,
    title_md=f"# Whole hospital studies, {split} patients: part {part + 1} of {parts} (CPU)",
    cells=[clone_cell(sha), HELPERS_CELL, INSTALL, RUN],
    gpu=False,
    dataset_sources=[f"{owner}/neurovision-brats-prep"],
    kernel_sources=[f"{owner}/neurovision-ss-register-0"],
)
print("wrote", out)
