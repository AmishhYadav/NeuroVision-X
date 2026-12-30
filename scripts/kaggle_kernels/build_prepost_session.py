"""Builds one Kaggle GPU session that trains the model for scans before and after treatment.

Protocol: docs/research_docs/protocols/after_treatment_protocol.md. nnU-Net 3d_fullres with the
existing plans, started from the pre-treatment model's weights, 250 epochs, on the 875 BraTS 2021
training scans plus every after-treatment training visit twice. All logic is in tested scripts.

usage: python scripts/kaggle_kernels/build_prepost_session.py N GIT_SHA OWNER START_EPOCH [HOURS]
N is the session number; START_EPOCH is 0 for the first, else the epoch the previous one ended at.
"""

from __future__ import annotations

import sys

from notebook import INSTALL_CELL, clone_cell, write_kernel

number, sha, owner, start = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
hours = float(sys.argv[5]) if len(sys.argv) > 5 else 11.0
previous = f"{owner}/neurovision-prepost-s{number - 1}" if number > 1 else None

MERGE = """
def only(paths, what):
    paths = sorted(set(paths)); assert len(paths) == 1, (what, paths); return paths[0]
I = Path("/kaggle/input")
PLANS = "/nnUNetPlans.json"
base = only(I.glob("**/Dataset901_NeuroVisionXBraTS21" + PLANS), "base").parent
extra = only(I.glob("**/Dataset902_NeuroVisionXPrePost" + PLANS), "extra").parent
r = subprocess.run([sys.executable, str(REPO / "scripts/merge_nnunet_preprocessed.py"),
    "--base", str(base), "--extra", str(extra), "--extra-repeat", "2", "--out-root", "/tmp/merged",
    "--dataset-folder", "Dataset902_NeuroVisionXPrePost",
    "--expect-base", "875", "--expect-extra", "357",
    "--summary-json", "/kaggle/working/merge_summary.json"], env=ENV, cwd=REPO)
assert r.returncode == 0
# The weights to start from: the finished pre-treatment model, checked against the committed hash.
NAME = "nnUNetTrainer__nnUNetPlans__3d_fullres/fold_all/checkpoint_final.pth"
weights = only(I.glob("**/Dataset901_NeuroVisionXBraTS21/" + NAME), "weights")
h = hashlib.sha256()
with open(weights, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
manifest = (REPO / "docs/data_manifests/checkpoints.sha256").read_text()
assert h.hexdigest() in manifest and "Dataset901" in manifest, "weights are not the committed ones"
print("weights ok", weights)
"""

TRAIN = f"""
N, START, HOURS = {number}, {start}, {hours}
cmd = [sys.executable, str(REPO / "scripts/nnunet_session.py"),
       "--raw-root", "/tmp/nnUNet_raw", "--preprocessed-root", "/tmp/nnUNet_preprocessed",
       "--results-root", "/kaggle/working/nnUNet_results", "--dataset-id", "902",
       "--dataset-folder", "Dataset902_NeuroVisionXPrePost", "--trainer", "nnUNetTrainer_250epochs",
       "--preprocessed-src", "/tmp/merged/Dataset902_NeuroVisionXPrePost",
       "--pretrained-weights", str(weights), "--budget-hours", str(HOURS),
       "--expect-start-epoch", str(START), "--device", "cuda", "--require-cuda",
       "--summary-json", f"/kaggle/working/prepost_session{{N}}_summary.json"]
if START > 0: cmd += ["--prev-results-search-root", "/kaggle/input"]
os.makedirs("/tmp/nnUNet_raw", exist_ok=True)
proc = subprocess.Popen(cmd, env=ENV, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1)
# The session script stops by itself between epochs; this only catches a hang.
dog = threading.Timer((HOURS + 0.5) * 3600, proc.kill); dog.daemon = True; dog.start()
for line in proc.stdout: print(line, end="", flush=True)
proc.wait(); dog.cancel(); print("NVX_PREPOST exit", proc.returncode, flush=True)
"""

REPORT = """
for s in Path("/kaggle/working").glob("prepost_session*_summary.json"): print(s.read_text()[:2500])
for p in sorted(Path("/kaggle/working/nnUNet_results").rglob("*")):
    if p.is_file(): print(f"{p.stat().st_size/2**20:9.1f} MB  {p}")
shutil.rmtree(REPO, ignore_errors=True)
print(f"NVX_SESSION_END {(time.time()-T0)/3600:.2f} h")
"""

out = write_kernel(
    slug=f"neurovision-prepost-s{number}",
    owner=owner,
    title_md=(
        f"# One model for scans before and after treatment: session {number}\n\nProtocol: "
        "`docs/research_docs/protocols/after_treatment_protocol.md`. Resumes through nnU-Net's own "
        f"path; starts at epoch {start}, stops itself after {hours} h."
    ),
    cells=[clone_cell(sha, watchdog_hours=hours + 0.8), INSTALL_CELL, MERGE, TRAIN, REPORT],
    gpu=True,
    kernel_sources=[
        f"{owner}/neurovision-gatea-prep",
        f"{owner}/neurovision-mu-prep",
        f"{owner}/neurovision-gatea-s7",
        *([previous] if previous else []),
    ],
)
print("wrote", out)
