# Specification: estimate and remove uneven brightness

Protocol (binding): `docs/research_docs/protocols/shading_protocol.md`, section "Method (fixed)". Read it first. This module makes the fields; it runs no model and judges nothing.

Files to write, no others: `src/neurovision/data/shading.py`, `scripts/shading_fields.py`, `tests/test_shading.py`. Do not commit. Do not touch other files.

## 1. `src/neurovision/data/shading.py`

Image layout everywhere: `(C, H, W, D)`, channels T1, T1CE, T2, FLAIR, z-scored inside the brain, exactly 0 outside. The brain is `neurovision.data.corruptions.brain_mask(image)`.

```python
STEP = 4  # the field is estimated on, and kept at, every 4th voxel

@dataclass(frozen=True)
class Shading:
    log_field: np.ndarray      # (C, ceil(H/4), ceil(W/4), ceil(D/4)) float32: natural log of the field at voxels 0, 4, 8, ...
    shape: tuple[int, int, int]   # (H, W, D) of the image
    strength: tuple[float, ...]   # per channel: SD of the log field over the brain, from the full-resolution field

    @property
    def scan_strength(self) -> float   # the largest channel

def estimate_shading(image, mask=None) -> Shading
def full_log_field(shading) -> np.ndarray            # (C, H, W, D) float32
def remove_shading(image, shading, mask=None) -> np.ndarray   # float32
def save_shading(path, shading) -> None               # .npz, log_field as float16, shape, strength
def load_shading(path) -> Shading                     # log_field back as float32
```

**`estimate_shading`**, per channel:
1. brightness `m = x - x[mask].min()` in the brain, 0 outside; N4 may use only voxels in the brain with `m > 0` (the logarithm of 0 does not exist).
2. `sitk.Shrink` of image and mask by 4 in every direction, `sitk.N4BiasFieldCorrectionImageFilter` with `SetMaximumNumberOfIterations([50, 50, 50, 50])`, `SetConvergenceThreshold(0.001)`,
   one thread on the filter itself (`SetNumberOfThreads(1)`), so that a repeat gives the same numbers. Everything else at its default.
3. `GetLogBiasFieldAsImage(full-resolution image)`, minus its mean over the brain. Strength = its SD over the brain. Kept: `field[::4, ::4, ::4]`.
4. A channel with fewer than 1,000 usable voxels at every 4th voxel... see "Edge cases".

SimpleITK is imported inside the function that needs it (the package must import without it). Mind the axis order: `GetImageFromArray` reads arrays as (z, y, x). As the same convention
is used in both directions, the field must come back in the array's own order; a test must show it.

**`full_log_field`**: linear between the kept voxels, constant beyond the last kept voxel. Write it with explicit index and weight arrays in numpy, one axis after the other
(see `thick_slice` in `corruptions.py` for the pattern). No scipy zoom: its grid convention is easy to get wrong.

**`remove_shading`**: `m = x - x[mask].min()`, times `exp(-log field)`, then z-scored over the brain, 0 outside, with the function that `corruptions.py` uses for this
(`_zscore_in_mask`; import it as it is). Raises `ValueError` if the image's shape is not `shading.shape`.

**Edge cases:** an empty brain, a constant channel, or a channel where fewer than 100 voxels are left for N4 after shrinking: field 0, strength 0.0, no exception; `remove_shading` then returns that channel
unchanged up to rounding. Never NaN or infinity in any output.

## 2. `scripts/shading_fields.py`

Command line (argparse; follow `scripts/prepare_brain_mets.py` for style, logging and the `REPO_ROOT` lines):

```
python scripts/shading_fields.py --prep <dir with <case>/image.npy> --splits <yaml> --split test --out <dir> \
    --conditions none:0 bias:2 bias:3 bias:4 [--workers 4] [--limit N]
```

- Case ids: `yaml[split]` of the splits file, in its order (`--limit`: the first N).
- A condition `kind:level` means the image the ladder scored: `corrupt_image(clean, kind, severity, case_seed(base_seed, case_id, kind, level))`, with `base_seed` and `kinds[kind][level - 1]` read from
  `configs/analysis/default.yaml` (`severity_ladder` block; plain `OmegaConf.load`, no interpolation is needed for these two). `none:0` is the clean image.
- The brain mask is always the CLEAN image's.
- Output `<out>/<kind>/level<k>/<case>.npz` (`save_shading`, written to a temporary name and renamed) and, at the end, `<out>/strength.csv` with one row per case and condition:
  `case_id, kind, level, t1, t1ce, t2, flair, strength` (strength = the largest of the four), rebuilt from the `.npz` files, sorted by kind, level, case.
- Can be killed and restarted: a condition whose file loads is skipped. A file that does not load is made again.
- `--workers` processes (`concurrent.futures.ProcessPoolExecutor`, "spawn" is fine), one case per task. One failing case raises at the end with its id, after the others are finished.
- Logs one line per 25 cases with the elapsed time.

## 3. `tests/test_shading.py`

Each test under a second, CPU, synthetic volumes only (for example 40 x 36 x 32 with an ellipsoid brain, smooth "anatomy" plus noise). At least:
1. A known smooth field (multiply the brightness by exp of a slow cosine with SD 0.4) is mostly removed: the correlation of the estimated with the true log field in the brain is above 0.9, and
   `remove_shading` brings the image at least twice as close (mean absolute difference) to the unshaded one. Use a different slope per axis, so that a swapped axis order fails the test.
2. Strength is larger with the field than without; `scan_strength` is the largest channel.
3. Same input, same output, twice (exact).
4. `full_log_field` by hand on a small case: equals the kept values at 0, 4, 8, is linear in between, constant beyond the last.
5. Outside the brain the repaired image is 0; inside mean 0 and SD 1.
6. Save and load.
7. Edge cases above; wrong shape raises.
8. The script on two tiny cases with `none:0 bias:4` and one worker: files, `strength.csv`, a second call computes nothing new, a damaged file is made again, and the `bias:4` image is the ladder's (compare with
   `corrupt_image` called with the config's numbers).

Run: `.venv/bin/python -m pytest tests/test_shading.py` (plain, no extra -q), `.venv/bin/ruff check`, `.venv/bin/black --check` on the three files.

## Rules of the project that matter here

- No new dependency. No hardcoded paths. Python 3.11, type hints, short Google-style docstrings, `logging` not `print`. Tensor or array shapes in comments. Randomness only through the given seeds.
- Prefer clear code over clever code; the author is new to deep learning and will read it. Comments only where the reason is not obvious.
- One heavy job at a time on this machine: another one is running. Do not run the script on real data; the synthetic tests are enough.
