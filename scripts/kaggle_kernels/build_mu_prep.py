"""Builds the Kaggle CPU notebook that prepares MU-Glioma-Post (no GPU quota).

The logic lives in tested scripts; the notebook only wires them together:
download and check (scripts/prepare_mu_glioma_post.py), then nnU-Net preprocessing of the training
visits with the EXISTING plans, never re-planned, so both training sources share one recipe.

usage: python scripts/kaggle_kernels/build_mu_prep.py GIT_SHA OWNER [--limit-visits N]
Writes outputs/kaggle_kernels/mu-prep/; then: kaggle kernels push -p outputs/kaggle_kernels/mu-prep
"""

from __future__ import annotations

import argparse

from notebook import INSTALL_CELL, clone_cell, write_kernel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("git_sha")
parser.add_argument("owner", help="Kaggle user that owns the attached kernels")
parser.add_argument("--limit-visits", type=int, default=None)
args = parser.parse_args()
slug = "neurovision-mu-prep" + ("-smoke" if args.limit_visits else "")

RUN = f"""
cmd = [sys.executable, str(REPO / "scripts/prepare_mu_glioma_post.py"),
       "--download-root", "/tmp/mu_raw", "--prep-out", "/kaggle/working/mu_post",
       "--nnunet-raw-out", "/tmp/nnUNet_raw", "--report-dir", "/kaggle/working/mu_report"]
limit = {args.limit_visits!r}
if limit: cmd += ["--limit-visits", str(limit)]
r = subprocess.run(cmd, env=ENV, cwd=REPO); print("prepare exit", r.returncode, flush=True)
assert r.returncode == 0
print((Path("/kaggle/working/mu_report") / "prepare_summary.json").read_text()[:3000])
sh("df -h /tmp /kaggle/working; du -sh /tmp/mu_raw /kaggle/working/mu_post")
"""

PREPROCESS = """
# The Gate A plans, renamed for the new dataset. Nothing else in them changes.
hits = sorted(Path("/kaggle/input").glob("**/Dataset901_NeuroVisionXBraTS21/nnUNetPlans.json"))
assert len(hits) == 1, hits
D = "Dataset902_NeuroVisionXPrePost"
os.environ.update(nnUNet_raw="/tmp/nnUNet_raw", nnUNet_preprocessed="/tmp/nnUNet_preprocessed",
                  nnUNet_results="/tmp/nnUNet_results")
dst = Path("/tmp/nnUNet_preprocessed") / D; dst.mkdir(parents=True, exist_ok=True)
plans = json.loads(hits[0].read_text()); plans["dataset_name"] = D
(dst / "nnUNetPlans.json").write_text(json.dumps(plans, indent=1))
shutil.copyfile(Path("/tmp/nnUNet_raw") / D / "dataset.json", dst / "dataset.json")
t0 = time.time()
r = subprocess.run(
    ["nnUNetv2_preprocess", "-d", "902", "-plans_name", "nnUNetPlans", "-c", "3d_fullres",
     "-np", "4"],
    env=dict(os.environ), capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-2500:])
print("preprocess rc", r.returncode, f"{(time.time()-t0)/60:.1f} min")
assert r.returncode == 0
full = dst / "nnUNetPlans_3d_fullres"
want = len(list((Path("/tmp/nnUNet_raw") / D / "labelsTr").glob("*.nii.gz")))
got = len(list(full.glob("*.pkl"))); size = sum(p.stat().st_size for p in full.iterdir()) / 1e9
print("NVX_MU_NNUNET", got, "of", want, f"cases, {size:.2f} GB"); assert got == want
out = Path("/kaggle/working/nnUNet_preprocessed") / D; out.mkdir(parents=True)
for f in ("nnUNetPlans.json", "dataset.json"): shutil.copyfile(dst / f, out / f)
shutil.copytree(full, out / "nnUNetPlans_3d_fullres")
"""

CLEAN = """
shutil.rmtree(REPO, ignore_errors=True)
sh("du -sh /kaggle/working/*; df -h /kaggle/working")
tot = sum(p.stat().st_size for p in Path("/kaggle/working").rglob("*") if p.is_file()) / 1e9
print(f"NVX_MU_PREP_DONE output {tot:.2f} GB"); assert tot < 19.5
"""

out = write_kernel(
    slug=slug,
    owner=args.owner,
    title_md=(
        "# MU-Glioma-Post: download, check, prepare (CPU)\n\nProtocol: "
        "`docs/research_docs/protocols/after_treatment_protocol.md`. Data: TCIA "
        "10.7937/7K9K-3C83, CC BY 4.0, from a pinned public copy. No model runs here."
    ),
    cells=[clone_cell(args.git_sha), INSTALL_CELL, RUN, PREPROCESS, CLEAN],
    gpu=False,
    kernel_sources=[f"{args.owner}/neurovision-gatea-prep"],
)
print("wrote", out)
