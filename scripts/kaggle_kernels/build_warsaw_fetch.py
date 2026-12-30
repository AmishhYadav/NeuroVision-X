"""Builds the Kaggle CPU notebook that downloads the sealed Warsaw cohort and checks its files.

The cohort (Zenodo 22205631, CC BY 4.0) is kept sealed: this notebook compares checksums, reads the
tables, the masks' label values and the images' headers. It never reads an image intensity and runs
no model. Its output (the two image archives, the two mask archives and the reports) is the input of
the one scoring pass, after the protocol has been deposited.

usage: python scripts/kaggle_kernels/build_warsaw_fetch.py OWNER
"""

from __future__ import annotations

import sys

from notebook import write_kernel

owner = sys.argv[1]

FETCH = r"""
import csv, hashlib, json, re, time, urllib.request, zipfile
from html import unescape
from pathlib import Path
T0 = time.time(); OUT = Path("/kaggle/working/warsaw"); OUT.mkdir()
def get(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            return urllib.request.urlopen(req, timeout=120)
        except Exception as e:
            print("retry", k, repr(e)[:120], flush=True); time.sleep(30 * (k + 1))
    raise RuntimeError(url)
record = json.load(get("https://zenodo.org/api/records/22205631"))
(OUT / "record.json").write_text(json.dumps(record))
m = record["metadata"]
print(m["title"], "|", m.get("publication_date"), "|", m.get("license"), "|", record.get("doi"))
print([c["name"] for c in m.get("creators", [])])
print(re.sub(r"\s+", " ", unescape(re.sub("<[^>]+>", " ", m.get("description", ""))))[:9000])
WANT = r"(coreg\.zip|masks\.zip|coreg_meta\.csv|clinical_molecular\w*\.csv)$"
rows = []
for f in sorted(record["files"], key=lambda f: f["size"]):
    if not re.search(WANT, f["key"]): continue
    md5, sha, n = hashlib.md5(), hashlib.sha256(), 0
    with get(f["links"]["self"]) as r, open(OUT / f["key"], "wb") as out:
        while chunk := r.read(1 << 22):
            md5.update(chunk); sha.update(chunk); out.write(chunk); n += len(chunk)
    ok = n == f["size"] and "md5:" + md5.hexdigest() == f["checksum"]
    rows.append(f"{sha.hexdigest()}  {n}  {f['key']}  {f['checksum']}")
    took = f"{time.time()-T0:.0f} s"
    print("NVX_FILE", f["key"], n, "OK" if ok else "MISMATCH", took, flush=True)
    assert ok, f["key"]
assert len(rows) == 8, rows
(OUT / "sha256.txt").write_text("\n".join(rows) + "\n")
"""

LOOK = r"""
import collections, gzip, numpy as np, nibabel as nib
def table(path):
    text = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    return list(csv.reader(text, delimiter=";" if text[0].count(";") > text[0].count(",") else ","))
for f in sorted(OUT.glob("*.csv")):
    t = table(f); print("\nTABLE", f.name, len(t) - 1, "rows"); print(t[0])
    if "dictionary" in f.name: [print("  ", r) for r in t[1:]]
report = []
for z in sorted(OUT.glob("*.zip")):
    a = zipfile.ZipFile(z); names = [n for n in a.namelist() if not n.endswith("/")]
    print("\nARCHIVE", z.name, len(names), "files; first:", names[:6])
    ends = collections.Counter(re.sub(r"^.*/", "", n).split("_")[-1] for n in names)
    print("  endings", ends.most_common(12))
    for n in names:
        if not re.search(r"\.nii(\.gz)?$", n): continue
        raw = a.read(n); raw = gzip.decompress(raw) if n.endswith(".gz") else raw
        img = nib.Nifti1Image.from_bytes(raw); head = img.header
        row = {"archive": z.name, "file": n, "shape": "x".join(map(str, img.shape)),
               "spacing": "x".join(f"{v:.3f}" for v in head.get_zooms()[:3]),
               "affine": json.dumps(np.round(img.affine, 3).tolist()),
               "dtype": str(img.get_data_dtype())}
        if "mask" in z.name:  # label values and counts; an image is never read past its header
            v, c = np.unique(np.asarray(img.dataobj), return_counts=True)
            row["labels"] = json.dumps({f"{float(x):g}": int(k) for x, k in zip(v, c)})
        report.append(row)
keys = ["archive", "file", "shape", "spacing", "affine", "dtype", "labels"]
with open(OUT / "headers.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(report)
for z in sorted({r["archive"] for r in report}):
    part = [r for r in report if r["archive"] == z]
    print("\n", z, len(part), "volumes")
    for k in ("shape", "spacing", "affine", "dtype"):
        print("  ", k, collections.Counter(r[k] for r in part).most_common(3))
    if "mask" in z:
        seen = collections.Counter(tuple(sorted(json.loads(r["labels"]))) for r in part)
        print("   label sets", seen.most_common(12))
print("NVX_WARSAW_FETCH done", f"{(time.time()-T0)/60:.1f} min")
"""

out = write_kernel(
    slug="neurovision-warsaw-fetch",
    owner=owner,
    title_md="# The sealed Warsaw cohort: download and file checks only (CPU)\n\n"
    "No image intensity is read and no model runs. Rules: "
    "`docs/research/phase2_measurement_plan.md`.",
    cells=[FETCH, LOOK],
    gpu=False,
)
print("wrote", out)
