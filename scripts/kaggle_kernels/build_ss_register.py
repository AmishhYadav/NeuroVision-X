"""Builds one Kaggle CPU notebook that registers a share of the 90 real DICOM studies.

Protocol: docs/research_docs/protocols/skull_strip_protocol.md, stage `register` of
scripts/skull_strip_study.py. The studies are read from the competition's own copy on Kaggle; none
is uploaded. CPU only, no GPU quota. Two workers with two threads each: one large study needs about
8 GB of memory. Part 0 also saves HD-BET's five networks, so the GPU run needs no download.

usage: python scripts/kaggle_kernels/build_ss_register.py PART PARTS GIT_SHA OWNER
"""

from __future__ import annotations

import sys

from notebook import HELPERS_CELL, clone_cell, write_kernel

part, parts, sha, owner = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]

INSTALL = f"""
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "brainles-preprocessing==0.6.13",
    "brainles-hd-bet==0.0.11", "antspyx==0.6.3", "dcm2niix==1.0.20260724", "pydicom==3.0.2",
    "hydra-core==1.3.4", "monai==1.6.0", "einops"], check=True)
import importlib.metadata as im
print(sys.version.split()[0], {{p: im.version(p) for p in
      ("brainles-preprocessing", "brainles-hd-bet", "antspyx", "pydicom", "numpy", "torch")}})
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONUNBUFFERED="1",
           ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2")
def ask(code):
    r = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout.strip().splitlines()
# Download once, before the workers start, and only accept the bytes the tool has always used.
check_public(ask("from brainles_preprocessing.constants import Atlas;"
                 "from neurovision.data.clinical_preprocess import resolve_atlas_image as r;"
                 "print(r(Atlas.BRATS_SRI24))")[-1])
if {part} == 0:
    keep = Path("/kaggle/working/hd_bet"); keep.mkdir()
    for f in ask("from brainles_hd_bet.utils import get_params_fname as g, "
                 "maybe_download_parameters as m\\nfor k in range(5): m(k); print(g(k))"):
        if f.endswith(".model"): check_public(f); shutil.copyfile(f, keep / Path(f).name)
    assert len(list(keep.iterdir())) == 5
"""

RUN = f"""
PART, PARTS = {part}, {parts}
DICOM = only(near("train_labels.csv"), "competition").parent / "train"
GT = only(near("BraTS2021_00724/label.npy"), "benchmark cases").parent.parent
assert (DICOM / "00724").is_dir()
print("DICOM", DICOM, "GT", GT, flush=True)
procs = []
for k in range(2):
    log = open(f"/kaggle/working/register_{{PART}}_{{k}}.log", "w")
    procs.append(subprocess.Popen([sys.executable, str(REPO / "scripts/skull_strip_study.py"),
        "register", "--shard", f"{{PART * 2 + k}}/{{PARTS * 2}}", "--dicom-root", str(DICOM),
        "--gt-root", str(GT), "--out", "/kaggle/working/registered"], env=ENV, cwd=REPO,
        stdout=log, stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(300)
    n = len(list(Path("/kaggle/working/registered").glob("*/DONE")))
    print(f"{{(time.time()-T0)/60:.0f}} min: {{n}} studies done", flush=True)
codes = [p.returncode for p in procs]
for f in sorted(Path("/kaggle/working").glob("register_*.log")):
    keep = [ln[:170] for ln in f.read_text().splitlines()
            if any(w in ln for w in ("correlation", "NVX", "failed", "Error"))]
    print(f.name); print("\\n".join(keep)[-6000:])
n = len(list(Path("/kaggle/working/registered").glob("*/DONE")))
print("NVX_SS_REGISTER", codes, "done", n, f"{{(time.time()-T0)/60:.0f}} min")
shutil.rmtree(REPO, ignore_errors=True); sh("du -sh /kaggle/working")
assert codes == [0, 0]
"""

out = write_kernel(
    slug=f"neurovision-ss-register-{part}",
    owner=owner,
    title_md=f"# Real DICOM studies, registered with their skull: part {part + 1} of {parts} (CPU)",
    cells=[clone_cell(sha), HELPERS_CELL, INSTALL, RUN],
    gpu=False,
    dataset_sources=[f"{owner}/neurovision-brats-prep"],
    competition_sources=["rsna-miccai-brain-tumor-radiogenomic-classification"],
)
print("wrote", out)
