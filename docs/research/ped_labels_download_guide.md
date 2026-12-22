# Getting the four-label paediatric masks (MasterPlan W3.3)

Checked on the live pages on 2026-12-22. This replaces the Synapse route in the older notes.

## What changed

- Synapse no longer has the data. The BraTS 2024 paediatric page says it is archived and no longer downloadable
  there. The public folder (`syn68156871`) holds a README and a citation file.
- The BraTS 2025 and 2026 pages point to The Cancer Imaging Archive (TCIA), which published the collection as
  version 1 on 2025-12-19, licence CC BY 4.0. No Synapse account, form or terms click is involved.
- TCIA offers one package of 32.7 GB. The masks have no download of their own. The Mac has 17 GB free, so the
  whole package does not fit. Only the files ending in `-seg.nii.gz` are needed.

## Route A: command line (recommended)

TCIA's own notebook shows this method: list a package, then fetch chosen files. It needs `aspera-cli`, a
free IBM tool. The Mac has Ruby 3.2.0, which version 4.28.0 accepts; newer versions want Ruby 3.3.

1. Install the tool and its transfer program:

   ```bash
   gem install aspera-cli -v 4.28.0
   rbenv rehash
   ascli --version
   ascli conf ascp install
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

Not tested here: the tool is not installed, so steps 1 to 5 come from TCIA's notebook and the tool's manual.

## Route B: browser

1. Install **IBM Aspera Client** from https://www.ibm.com/products/aspera/downloads (IBM says it replaces Aspera
   Connect; the TCIA page still names Connect).
2. On the TCIA page click **Download (32.7gb)**. A package page opens.
3. Click into the package and look for the case folders. **Do not press Download on the whole package.** Pick the
   `-seg.nii.gz` files. IBM's guide says single files can be downloaded from the package details, but does not name
   the buttons, and the page did not finish loading in an automated browser, so this part is unconfirmed.

With about 257 folders this means hundreds of clicks. Use it only if route A fails.

## After the masks are here

1. File hashes go to `docs/data_manifests/` before any analysis reads a mask.
2. The number of our 99 patients found in the package is written into the protocol draft
   (`docs/research_docs/preregistrations/preregistration_ped_decomposition.md`).
3. The protocol is deposited (GitHub release, then Zenodo). This is public, so the author says yes first.
4. Alignment check, then the analysis. CPU only, from saved outputs.

If TCIA is down: help@cancerimagingarchive.net.
