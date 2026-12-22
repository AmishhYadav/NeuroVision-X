# Getting the four-label paediatric masks (MasterPlan W3.3)

**Done on 2026-12-22 by route C.** 257 masks are in `data/raw/brats_ped_2024/`. **Patient numbers differ between the
2023 and the TCIA release: never match by ID**, use `docs/data_manifests/brats_ped_2023_to_tcia_v1_crosswalk.csv`.
Route A is still wanted once, to check the copy against TCIA's own files.

Checked on the live pages on 2026-12-22. This replaces the Synapse route in the older notes.

## What changed

- Synapse no longer has the data. The BraTS 2024 paediatric page says it is archived and no longer downloadable
  there. The public folder (`syn68156871`) holds a README and a citation file.
- The BraTS 2025 and 2026 pages point to The Cancer Imaging Archive (TCIA), which published the collection as
  version 1 on 2025-12-19, licence CC BY 4.0. No Synapse account, form or terms click is involved.
- TCIA offers one package of 32.7 GB. The masks have no download of their own. The Mac has 17 GB free, so the
  whole package does not fit. Only the files ending in `-seg.nii.gz` are needed.

## Tried on 2026-12-22: TCIA's server does not deliver

`aspera-cli` 4.28.0 and its transfer program are installed on the Mac (the program had to be installed from IBM's
file with `--sdk-url`, because the tool's own download timed out). Then:

- Listing the package fails with error 500 from TCIA, for this collection and for UCSF-PDGM alike.
- The transfer port (33001) on TCIA's server does not answer. The same port answers on two other Aspera servers
  from the same Mac, so the block is on TCIA's side. Another group reported the same ports closed on 2026-09-27
  (GitHub, `AurelienCD/CFB-GBM` issue 1), so waiting may not help soon.

Routes A and B both depend on that server. Help desk: help@cancerimagingarchive.net.

## Route C: public copy on Hugging Face (used)

`Astride1/brats-peds-v1`, revision `803bb170b678e4bb0cb2e4b2ffc74b01735b6edc`, labelled CC BY 4.0, no login. It is
one user's upload, not TCIA's. What supports it: the same number of image files as TCIA lists (1,649), the same
total size (32.75 GiB against 32.7), and 257 training masks. Every mask can be fetched alone: 257 files, 14.7 MB.
By file name 97 of our 99 IDs are there, but the numbers were reassigned; by shape, 91 of 99 match.
The alignment check against our 2023 labels confirms the merged labels (median Dice 0.9998). It cannot confirm the
split between non-enhancing tumour and cyst.

## Route A: command line, once TCIA's server works

TCIA's own notebook shows this method: list a package, then fetch chosen files. It needs `aspera-cli`, a
free IBM tool. The Mac has Ruby 3.2.0, which version 4.28.0 accepts; newer versions want Ruby 3.3.

1. Install the tool and its transfer program:

   ```bash
   gem install aspera-cli -v 4.28.0
   rbenv rehash
   ascli --version
   ascli conf ascp install      # if it times out: download the macos-arm64 zip named at https://ibm.biz/sdk_location, add --sdk-url=file:////full/path.zip
   ```

2. Get the package link. Open https://www.cancerimagingarchive.net/collection/brats-peds/, go to **Data
   Access**, find the row **Images (Training and Validation)**, right-click **Download (32.7gb)** and copy the
   link address. Do not click it. Then, with the quotes:

   ```bash
   LINK='paste the link here'
   ```

3. List the package without downloading it:

   ```bash
   ascli --format=csv faspex5 packages browse --query=@json:'{"recursive":true}' --url="$LINK" > listing.csv
   grep -c -- '-seg.nii.gz' listing.csv     # expect about 257
   ```

4. Fetch one mask first, using its path from the list:

   ```bash
   mkdir -p data/raw/brats_ped_2024
   ascli faspex5 packages receive --url="$LINK" --to-folder=data/raw/brats_ped_2024 'PATH/BraTS-PED-00002-000-seg.nii.gz'
   ```

5. If its shape is 240 x 240 x 155 and its labels are 0 to 4, fetch the rest the same way, several paths per call.

Steps 1 and 2 work. Step 3 fails for now, see above.

## Route B: browser

1. Install **IBM Aspera Client** from https://www.ibm.com/products/aspera/downloads (IBM says it replaces Aspera
   Connect; the TCIA page still names Connect).
2. On the TCIA page click **Download (32.7gb)**. A package page opens.
3. Click into the package and look for the case folders. **Do not press Download on the whole package.** Pick the
   `-seg.nii.gz` files. IBM's guide says single files can be downloaded from the package details, but does not name
   the buttons, and the page did not finish loading in an automated browser, so this part is unconfirmed (the listing error above explains why).

With about 257 folders this means hundreds of clicks. Use it only if route A fails.

## After the masks are here

1. File hashes go to `docs/data_manifests/` before any analysis reads a mask.
2. The number of our 99 patients found in the package is written into the protocol draft
   (`docs/research_docs/preregistrations/preregistration_ped_decomposition.md`).
3. The protocol is deposited (GitHub release, then Zenodo). This is public, so the author says yes first.
4. Alignment check, then the analysis. CPU only, from saved outputs.

If TCIA is down: help@cancerimagingarchive.net.
