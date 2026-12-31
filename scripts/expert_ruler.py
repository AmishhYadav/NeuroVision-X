"""Our two diameters against the two diameters a neuroradiologist wrote down (EXPLORATORY).

LUMIERE holds follow-up scans of glioblastoma patients, masks from two published programs and, for
many visits, the two diameters an expert drew. This script measures those masks with
`neurovision.anatomy.diameters` by two rules and compares.

Stage `fetch` downloads the ratings file and only the masks that are needed out of one 32.5 GB zip.
Stage `measure` measures every mask by rule `ends` (only the ends of a line must be tumour) and rule
`inside` (the whole line stays in the lesion). Stage `read` writes the comparison, chooses the rule
on one half of the patients and checks it on the other. No model runs.

Protocol: docs/research_docs/protocols/expert_ruler_protocol.md (binding).

Run:  python scripts/expert_ruler.py stage=fetch
      python scripts/expert_ruler.py            (measure and read)
      python scripts/expert_ruler.py stage=read overwrite=true
"""

from __future__ import annotations

import http.client
import io
import logging
import math
import os
import re
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import nibabel as nib
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.after_treatment import _resolve  # noqa: E402
from scripts.volume_endpoint import _atomic_csv  # noqa: E402
from scripts.warsaw_apply import _plain  # noqa: E402

from neurovision.anatomy.diameters import measure_region  # noqa: E402
from neurovision.utils.io import ensure_dir, write_json  # noqa: E402
from neurovision.utils.logging import setup_logging  # noqa: E402
from neurovision.utils.provenance import file_sha256, git_revision  # noqa: E402

logger = logging.getLogger(__name__)

PROTOCOL = "docs/research_docs/protocols/expert_ruler_protocol.md"
RULES = ("ends", "inside")  # the first one wins a tie
GROUPS = ("all", "choice", "confirm")
CLASSES = ("growth", "shrinkage", "neither")
USED = ("written", "complete_response", "cret")  # the kinds of visit that are compared
COLUMNS = (
    "patient",
    "visit",
    "rule",
    "slice_axis",
    "thick",
    "slice_mm",
    "in_plane_mm",
    "et_voxels",
    "long_mm",
    "short_mm",
    "slice_index",
    "measurable",
    "n_measurable",
    "spd_mm2",
)
# "12mm x 13mm", "10 x 16 mm", "15mm x 29m": the expert's typing varies.
_PAIR = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m{1,2})?\s*x\s*(\d+(?:\.\d+)?)\s*m{1,2}")
_VISIT = re.compile(r"week-(\d+)(?:-(\d+))?")
_MAX_TARGETS = 3
_GROWTH = 1.25  # RANO: the sum of products grew by at least 25%
_SHRINKAGE = 0.5  # RANO: it shrank by at least 50%
_TOLERANCE = 1e-9  # a value exactly on a limit is inside it
_SAVE_EVERY = 25
_LOG_FETCH_EVERY = 50
_ATTEMPTS = 4
_TIMEOUT_S = 60
_PAUSE_S = 5.0
_SLACK_BYTES = 2048  # room for a member's local header, whose length is not known in advance
_LOCAL_HEADER = struct.Struct("<4s5H3I2H")  # 30 bytes; the last two are name and extra length
_RATINGS_MAX_BYTES = 10_000_000


# ---------------------------------------------------------------------------
# The ratings table
# ---------------------------------------------------------------------------


def written_pairs(rationale: str) -> list[tuple[float, float]]:
    """Every pair of diameters written in a rationale, each as `(longer, shorter)` in mm."""
    pairs = []
    for first, second in _PAIR.findall(rationale):
        a, b = float(first), float(second)
        pairs.append((max(a, b), min(a, b)))
    return pairs


def visit_order(visit: str) -> tuple[int, int]:
    """Sort key of a visit name such as `week-061` or `week-061-1`: week, then suffix."""
    match = _VISIT.fullmatch(visit)
    if match is None:
        raise ValueError(f"not a visit name: '{visit}'")
    return int(match[1]), int(match[2] or 0)


def _names(visits: pd.DataFrame) -> list[str]:
    """The distinct visits of a table as `patient/visit`, sorted."""
    return sorted({f"{p}/{v}" for p, v in zip(visits["patient"], visits["visit"])})


def load_ratings(path: Path, expected: Mapping[str, int]) -> pd.DataFrame:
    """Reads the ratings file.

    Args:
        path: The LUMIERE ratings CSV. Columns are used by position.
        expected: Numbers the file must give: `visits_with_pairs`, `pairs`,
            `complete_response` and `patients`.

    Returns:
        One row per line of the file with `patient`, `visit`, `pairs` and `kind`
        (`written`, `complete_response`, `cret`, `other`, or `ambiguous` for a visit name that
        stands twice), in patient and visit order.

    Raises:
        ValueError: Other counts than expected, or a bad visit name.
    """
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rows = []
    for values in table.itertuples(index=False):
        rating, rationale = values[4].strip(), values[5]
        pairs = written_pairs(rationale)
        # A visit with written diameters has something to measure, whatever its rating says.
        if pairs:
            kind = "written"
        elif rating == "CR":
            kind = "complete_response"
        elif rating.startswith("Post-Op") and "CRET" in rationale:
            kind = "cret"
        else:
            kind = "other"
        rows.append(
            {"patient": values[0].strip(), "visit": values[1].strip(), "pairs": pairs, "kind": kind}
        )
    ratings = pd.DataFrame(rows, columns=["patient", "visit", "pairs", "kind"])

    found = {
        "visits_with_pairs": int((ratings["kind"] == "written").sum()),
        "pairs": int(sum(len(p) for p in ratings["pairs"])),
        "complete_response": int((ratings["kind"] == "complete_response").sum()),
        "patients": int(ratings["patient"].nunique()),
    }
    wanted = {key: int(value) for key, value in expected.items()}
    if found != wanted:
        raise ValueError(f"{path}: expected {wanted}, found {found}")
    # Two examinations of one week share a name here, but the images have one folder for it.
    # Nobody can tell which of the two the images show, so neither line is used.
    twice = ratings.duplicated(["patient", "visit"], keep=False)
    if twice.any():
        logger.warning("left out, named twice: %s", _names(ratings[twice]))
        ratings.loc[twice, "kind"] = "ambiguous"

    order = sorted(
        range(len(ratings)),
        key=lambda i: (ratings["patient"].iat[i], visit_order(ratings["visit"].iat[i])),
    )
    return ratings.iloc[order].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage "fetch"
# ---------------------------------------------------------------------------


def read_range(url: str, start: int, stop: int) -> bytes:
    """Bytes `start` to `stop - 1` of a file on the web; the only function that uses the network.

    Args:
        url: Address of the file.
        start: First byte.
        stop: One past the last byte. A server clips it to the end of the file.

    Returns:
        The bytes sent.

    Raises:
        OSError: The server did not answer with a partial response after all attempts.
    """
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
                # 200 would mean the server ignores the range and sends the whole file.
                if response.status != 206:
                    raise OSError(f"{url}: HTTP status {response.status}, expected 206")
                return response.read()
        except (OSError, http.client.HTTPException) as error:
            if attempt == _ATTEMPTS:
                raise
            logger.warning("attempt %d of %d failed: %s", attempt, _ATTEMPTS, error)
            time.sleep(_PAUSE_S * attempt)
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """A file on the web that `zipfile` can seek in, so only what it reads is downloaded."""

    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self.url, self.size, self.position = url, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise OSError("seek before the start of the file")
        self.position = base + offset
        return self.position

    def read(self, size: int = -1) -> bytes:
        stop = self.size if size < 0 else min(self.position + size, self.size)
        if stop <= self.position:
            return b""
        data = read_range(self.url, self.position, stop)
        if len(data) != stop - self.position:
            raise OSError(f"{self.url}: {len(data)} bytes instead of {stop - self.position}")
        self.position = stop
        return data


def fetch_member(url: str, info: zipfile.ZipInfo, zip_bytes: int) -> bytes:
    """Downloads and unpacks one member of a remote zip, with one request where possible.

    Args:
        url: Address of the zip.
        info: The member's entry from the central directory.
        zip_bytes: Size of the zip.

    Returns:
        The member's content.

    Raises:
        ValueError: No local header where expected, an unknown compression, or a wrong size
            or CRC32.
    """
    start = info.header_offset
    data = read_range(url, start, min(start + info.compress_size + _SLACK_BYTES, zip_bytes))
    header = _LOCAL_HEADER.unpack_from(data)
    if header[0] != b"PK\x03\x04":
        raise ValueError(f"{info.filename}: no local header at byte {start}")
    begin = _LOCAL_HEADER.size + header[-2] + header[-1]  # behind the name and the extra field
    end = begin + info.compress_size
    if end > len(data):  # the header was longer than the slack allowed for
        data = read_range(url, start, start + end)
    payload = data[begin:end]
    if info.compress_type == zipfile.ZIP_STORED:
        content = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        try:
            content = zlib.decompress(payload, -zlib.MAX_WBITS)  # raw deflate, as in a zip
        except zlib.error as error:
            raise ValueError(f"{info.filename}: cannot decompress ({error})") from error
    else:
        raise ValueError(f"{info.filename}: unknown compression {info.compress_type}")
    if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
        raise ValueError(f"{info.filename}: wrong size or CRC32 after download")
    return content


def _write_bytes(data: bytes, path: Path) -> None:
    """Writes to a temporary file and renames it, so a kill never leaves a half file."""
    ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def fetch(cfg: DictConfig) -> None:
    """Downloads the ratings file and the masks that are needed, then writes the manifest.

    Files already on disk are kept, so an interrupted run can be started again.
    """
    ratings_path = _resolve(cfg.ratings_csv)
    if not ratings_path.is_file():
        data = read_range(cfg.ratings_url, 0, _RATINGS_MAX_BYTES)
        if len(data) >= _RATINGS_MAX_BYTES:
            raise ValueError(f"{cfg.ratings_url}: larger than a ratings file can be")
        _write_bytes(data, ratings_path)
    ratings = load_ratings(ratings_path, cfg.expected)
    visits = ratings.loc[ratings["kind"].isin(USED), ["patient", "visit"]].values.tolist()

    masks_dir = _resolve(cfg.masks_dir)
    zip_bytes = int(cfg.zip_bytes)
    with zipfile.ZipFile(RemoteFile(cfg.zip_url, zip_bytes)) as archive:
        members = {info.filename: info for info in archive.infolist()}

    wanted, absent = [], 0
    for program, spec in cfg.programs.items():
        if spec.member is None:
            continue
        for patient, visit in visits:
            info = members.get(f"Imaging/{patient}/{visit}/{spec.member}")
            if info is None:
                absent += 1
                continue
            path = masks_dir / program / f"{patient}_{visit}.nii.gz"
            if not path.exists():
                wanted.append((info, path))
    logger.info("%d files to fetch; %d do not exist in the zip", len(wanted), absent)
    for i, (info, path) in enumerate(wanted, start=1):
        _write_bytes(fetch_member(cfg.zip_url, info, zip_bytes), path)
        if i % _LOG_FETCH_EVERY == 0:
            logger.info("fetched %d/%d", i, len(wanted))

    present = sorted(
        (f"{program}/{path.name}", path)
        for program, spec in cfg.programs.items()
        if spec.member is not None
        for path in (masks_dir / program).glob("*.nii.gz")
    )
    lines = "".join(f"{file_sha256(path)}  {name}\n" for name, path in present)
    _write_bytes(lines.encode(), _resolve(cfg.manifest))


# ---------------------------------------------------------------------------
# Stage "measure"
# ---------------------------------------------------------------------------


def _is_thick(spacing: Sequence[float], ratio: float) -> bool:
    return max(spacing) >= ratio * min(spacing) - _TOLERANCE


def slice_axis_of(affine: np.ndarray, spacing: Sequence[float], thick_ratio: float = 2.0) -> int:
    """The array axis that steps from slice to slice of the slices a reader looks at.

    Args:
        affine: `(4, 4)` matrix from voxel indices to world mm (z points to the head).
        spacing: Voxel spacing in mm, in array axis order.
        thick_ratio: From this ratio of the longest to the shortest voxel edge the image has
            thick slices, which are measured as they were acquired.

    Returns:
        With thick slices the axis of the largest spacing, otherwise the axis closest to
        head-foot.
    """
    if _is_thick(spacing, thick_ratio):
        return int(np.argmax(spacing))
    columns = np.asarray(affine, dtype=float)[:3, :3]
    directions = columns / np.linalg.norm(columns, axis=0)  # one unit vector per array axis
    return int(np.argmax(np.abs(directions[2])))


def classes_of(data: np.ndarray, labels: Mapping[int, int], path: Path) -> np.ndarray:
    """Translates a mask file's label codes into our class codes.

    Args:
        data: The file's array `(D, H, W)`.
        labels: `{code in the file: our class}`.
        path: The file, for the message.

    Returns:
        `(D, H, W)` uint8 with values 0 background, 1 necrosis, 2 oedema, 3 enhancing.

    Raises:
        ValueError: The file holds a code that `labels` does not name.
    """
    codes = {int(code): int(ours) for code, ours in labels.items()}
    unknown = sorted(set(np.unique(data).tolist()) - set(codes))
    if unknown:
        raise ValueError(f"{path}: unknown label codes {unknown}")
    classes = np.zeros(data.shape, dtype=np.uint8)
    for code, ours in codes.items():
        classes[data == code] = ours
    return classes


def measure_mask(path: Path, labels: Mapping[int, int], thick_ratio: float) -> list[dict[str, Any]]:
    """Measures the enhancing tumour of one mask file, one row per rule."""
    image = nib.load(path)
    data = np.asanyarray(image.dataobj)
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3-D mask, got shape {data.shape}")
    classes = classes_of(data, labels, path)
    spacing = [float(z) for z in image.header.get_zooms()[:3]]
    axis = slice_axis_of(image.affine, spacing, thick_ratio)

    rows = []
    for rule in RULES:
        measured = measure_region(
            classes, "ET", spacing, axis, _MAX_TARGETS, stay_inside=rule == "inside"
        )
        largest = measured.largest  # None when there is no enhancing tumour
        rows.append(
            {
                "rule": rule,
                "slice_axis": axis,
                "thick": _is_thick(spacing, thick_ratio),
                "slice_mm": spacing[axis],
                "in_plane_mm": float(np.mean(np.delete(spacing, axis))),
                "et_voxels": int((classes == 3).sum()),
                "long_mm": largest.long_mm if largest else 0.0,
                "short_mm": largest.perpendicular_mm if largest else 0.0,
                "slice_index": largest.slice_index if largest else -1,
                "measurable": measured.measurable,
                "n_measurable": measured.n_measurable,
                "spd_mm2": measured.sum_of_products_mm2,
            }
        )
    return rows


def _read_measured(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"patient": str, "visit": str})


def measure(cfg: DictConfig) -> None:
    """Measures every mask on disk, one at a time; rows already in a table are kept."""
    out = _resolve(cfg.out_dir) / "measured"
    for program, spec in cfg.programs.items():
        path = out / f"{program}.csv"
        rows: list[dict[str, Any]] = []
        if path.is_file() and not cfg.overwrite:
            rows = _read_measured(path).to_dict("records")
        done = {(row["patient"], row["visit"]) for row in rows}

        files = sorted((_resolve(cfg.masks_dir) / program).glob("*.nii.gz"))
        todo = []
        for file in files:
            patient, visit = file.name.removesuffix(".nii.gz").rsplit("_", 1)
            if (patient, visit) not in done:
                todo.append((patient, visit, file))
        logger.info("%s: %d masks on disk, %d to measure", program, len(files), len(todo))

        for i, (patient, visit, file) in enumerate(todo, start=1):
            for row in measure_mask(file, spec.labels, float(cfg.thick_slice_ratio)):
                rows.append({"patient": patient, "visit": visit, **row})
            if i % _SAVE_EVERY == 0:
                _atomic_csv(pd.DataFrame(rows, columns=COLUMNS), path)
                logger.info("%s: measured %d/%d", program, i, len(todo))
        _atomic_csv(pd.DataFrame(rows, columns=COLUMNS), path)


# ---------------------------------------------------------------------------
# Stage "read": the numbers
# ---------------------------------------------------------------------------


def split_halves(patients: Iterable[str], seed: int) -> tuple[list[str], list[str]]:
    """Cuts the patients at random into the half that chooses the rule and the half that checks it.

    Args:
        patients: Patient names, repeats allowed.
        seed: Seed of the cut.

    Returns:
        `(choice, confirm)`, each sorted; the choice half gets the extra patient.
    """
    names = sorted(set(patients))
    order = np.random.default_rng(seed).permutation(len(names))
    half = math.ceil(len(names) / 2)
    return sorted(names[i] for i in order[:half]), sorted(names[i] for i in order[half:])


def concordance(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's concordance correlation: 1 only if `x` equals `y`, not merely if they rise together."""
    if len(x) == 0:
        return np.nan
    covariance = ((x - x.mean()) * (y - y.mean())).mean()
    spread = x.var() + y.var() + (x.mean() - y.mean()) ** 2  # population variances
    return float(2 * covariance / spread) if spread > 0 else np.nan


def patient_interval(
    patients: np.ndarray,
    statistic: Callable[[np.ndarray], np.ndarray],
    n_resamples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """95% interval from resampling patients, since visits of one patient are not independent.

    Args:
        patients: The patient of each row, `(n,)`, at least one row.
        statistic: Takes row positions (with repeats) and returns a vector of numbers.
        n_resamples: Number of resamples.
        seed: A new generator is made from it here, so no result depends on the order of calls.

    Returns:
        The 2.5th and 97.5th percentile of each number.
    """
    names = np.unique(patients)
    rows_of = [np.flatnonzero(patients == name) for name in names]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(n_resamples, len(names)))
    # A patient drawn twice brings all their visits twice.
    values = np.stack([statistic(np.concatenate([rows_of[i] for i in draw])) for draw in draws])
    low, high = np.nanpercentile(values, [2.5, 97.5], axis=0)
    return low, high


def error_row(rows: pd.DataFrame, within_mm: float, n_resamples: int, seed: int) -> dict[str, Any]:
    """Mask against expert on the visits with a written pair.

    Args:
        rows: One row per visit with `patient`, `expert_long`, `expert_short`, `expert_spd`,
            `long_mm`, `short_mm`, `spd_mm2` and `measurable`.
        within_mm: Largest error that counts as close.
        n_resamples: Number of patient resamples.
        seed: Seed of the resamples.

    Returns:
        Counts, median errors (mask minus expert), the sum of products compared, each with its
        interval where the protocol gives one.
    """
    expert_long, expert_short, expert_spd, long, short, spd = (
        rows[c].to_numpy(dtype=float)
        for c in ("expert_long", "expert_short", "expert_spd", "long_mm", "short_mm", "spd_mm2")
    )
    long_error, short_error = long - expert_long, short - expert_short
    spd_percent = 100.0 * np.abs(spd - expert_spd) / expert_spd
    names = (
        "long_median_error_mm",
        "long_median_abs_error_mm",
        "short_median_error_mm",
        "short_median_abs_error_mm",
        "spd_median_abs_diff_percent",
        "spd_concordance",
    )

    def statistic(i: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.median(long_error[i]),
                np.median(np.abs(long_error[i])),
                np.median(short_error[i]),
                np.median(np.abs(short_error[i])),
                np.median(spd_percent[i]),
                concordance(spd[i], expert_spd[i]),
            ]
        )

    n = len(rows)
    point = low = high = np.full(len(names), np.nan)
    if n:
        point = statistic(np.arange(n))
        low, high = patient_interval(rows["patient"].to_numpy(), statistic, n_resamples, seed)
    row: dict[str, Any] = {"n_visits": n, "n_patients": int(rows["patient"].nunique())}
    for name, value, lo, hi in zip(names, point, low, high):
        row |= {name: value, f"{name}_lo": lo, f"{name}_hi": hi}
    for side, error in (("long", long_error), ("short", short_error)):
        close = np.abs(error) <= within_mm + _TOLERANCE
        row[f"{side}_share_within"] = close.mean() if n else np.nan
    row["mean_abs"] = (row["long_median_abs_error_mm"] + row["short_median_abs_error_mm"]) / 2
    row["share_measurable"] = rows["measurable"].to_numpy(dtype=bool).mean() if n else np.nan
    return row


def change_class(earlier: float, later: float) -> str:
    """`growth`, `shrinkage` or `neither` between two sums of products."""
    if later > 0 and later >= _GROWTH * earlier - _TOLERANCE:
        return "growth"
    if earlier > 0 and later <= _SHRINKAGE * earlier + _TOLERANCE:
        return "shrinkage"
    return "neither"


def change_row(rows: pd.DataFrame, n_resamples: int, seed: int) -> dict[str, Any]:
    """Change between two consecutive measured visits of a patient, expert against mask.

    Args:
        rows: One row per visit with `patient`, `expert_spd` and `spd_mm2`, in visit order
            inside each patient.
        n_resamples: Number of patient resamples.
        seed: Seed of the resamples.

    Returns:
        Counts, the share of pairs of the same class with its interval, the 3 x 3 table and
        Spearman's correlation of the two changes.
    """
    later = rows[["expert_spd", "spd_mm2"]].astype(float)
    earlier = later.groupby(rows["patient"]).shift()  # empty at a patient's first visit
    has = earlier["expert_spd"].notna()
    earlier, later, patients = earlier[has], later[has], rows.loc[has, "patient"].to_numpy()

    classes = {
        column: np.array(
            [change_class(a, b) for a, b in zip(earlier[column], later[column])], dtype=object
        )
        for column in ("expert_spd", "spd_mm2")
    }
    expert, mask = classes["expert_spd"], classes["spd_mm2"]
    same = (expert == mask).astype(float)
    expert_change = (later["expert_spd"] - earlier["expert_spd"]).to_numpy()
    mask_change = (later["spd_mm2"] - earlier["spd_mm2"]).to_numpy()

    n = len(same)
    share = low = high = rho = np.nan
    if n:
        share = same.mean()
        interval = patient_interval(
            patients, lambda i: np.array([same[i].mean()]), n_resamples, seed
        )
        low, high = (float(end[0]) for end in interval)
    # A correlation needs two pairs and something that varies on both sides.
    if n > 1 and np.ptp(expert_change) > 0 and np.ptp(mask_change) > 0:
        rho = float(stats.spearmanr(expert_change, mask_change).statistic)
    table = {
        f"expert_{a}_mask_{b}": int(((expert == a) & (mask == b)).sum())
        for a in CLASSES
        for b in CLASSES
    }
    return {
        "n_pairs": n,
        "n_patients": len(set(patients)),
        "n_same_class": int(same.sum()),
        "share_same_class": share,
        "share_same_class_lo": low,
        "share_same_class_hi": high,
        "spearman": rho,
        **table,
    }


def nothing_row(rows: pd.DataFrame, n_resamples: int, seed: int) -> dict[str, Any]:
    """How often the mask holds a measurable lesion where the expert had nothing to measure.

    Args:
        rows: One row per visit with `patient` and `measurable`.
        n_resamples: Number of patient resamples.
        seed: Seed of the resamples.
    """
    n = len(rows)
    found = rows["measurable"].to_numpy(dtype=bool).astype(float)
    share = low = high = np.nan
    if n:
        share = found.mean()
        interval = patient_interval(
            rows["patient"].to_numpy(),
            lambda i: np.array([found[i].mean()]),
            n_resamples,
            seed,
        )
        low, high = (float(end[0]) for end in interval)
    return {
        "n_visits": n,
        "n_patients": int(rows["patient"].nunique()),
        "n_measurable": int(found.sum()),
        "share_measurable": share,
        "share_lo": low,
        "share_hi": high,
    }


# ---------------------------------------------------------------------------
# Stage "read": decisions and files
# ---------------------------------------------------------------------------


def choose_rule(errors: pd.DataFrame, programs: Sequence[str]) -> dict[str, Any]:
    """Chooses the rule on one half of the patients and checks it on the other.

    Args:
        errors: One row per program, rule and group with `mean_abs`.
        programs: The programs that take part in the choice.

    Returns:
        `chosen`, `confirmed` and `mean_abs[half][rule]`, the mean over the programs.

    Raises:
        ValueError: A program has no measured visit in a half.
    """
    numbers: dict[str, dict[str, float]] = {}
    for half in ("choice", "confirm"):
        numbers[half] = {}
        for rule in RULES:
            cells = errors[
                (errors["rule"] == rule)
                & (errors["group"] == half)
                & errors["program"].isin(list(programs))
            ]
            values = cells["mean_abs"].to_numpy(dtype=float)
            if len(values) != len(programs) or not np.isfinite(values).all():
                raise ValueError(
                    f"rule '{rule}', {half} half: not every one of {list(programs)} has a "
                    "measured visit"
                )
            numbers[half][rule] = float(values.mean())

    first, second = RULES
    choice = numbers["choice"]
    chosen = second if choice[second] < choice[first] - _TOLERANCE else first  # tie: `ends`
    other = first if chosen == second else second
    confirmed = numbers["confirm"][chosen] <= numbers["confirm"][other] + _TOLERANCE
    return {"chosen": chosen, "confirmed": bool(confirmed), "mean_abs": numbers}


def expectations(
    choice: Mapping[str, Any], errors: pd.DataFrame, nothing: pd.DataFrame, programs: Sequence[str]
) -> list[dict[str, Any]]:
    """The protocol's five expectations for the chosen rule, over all patients."""
    rule = choice["chosen"]
    cells = errors[(errors["rule"] == rule) & (errors["group"] == "all")].set_index("program")
    complete = nothing[(nothing["rule"] == rule) & (nothing["kind"] == "complete_response")]
    share = complete.set_index("program")["share_measurable"]

    def per_program(column: str) -> dict[str, float]:
        return {p: float(cells.at[p, column]) for p in programs}

    long_abs = per_program("long_median_abs_error_mm")
    short_abs = per_program("short_median_abs_error_mm")
    long_error = per_program("long_median_error_mm")
    spd = per_program("spd_median_abs_diff_percent")
    drawn = {p: float(share.at[p]) for p in programs}
    checks = [
        (
            "Rule 2 (`inside`) is chosen and confirmed.",
            rule == "inside" and choice["confirmed"],
            dict(choice),
        ),
        (
            "The median absolute error is at most 6 mm for the longer and at most 5 mm for the "
            "shorter diameter, for both programs.",
            all(long_abs[p] <= 6.0 and short_abs[p] <= 5.0 for p in programs),
            {"long": long_abs, "short": short_abs},
        ),
        (
            "The mask's longer diameter is on the whole larger than the expert's.",
            all(long_error[p] > 0 for p in programs),
            long_error,
        ),
        (
            "The median absolute difference of the sum of products lies between 25% and 45%.",
            all(25.0 <= spd[p] <= 45.0 for p in programs),
            spd,
        ),
        (
            "In at least one complete response of five the programs draw a measurable lesion.",
            all(drawn[p] >= 0.20 for p in programs),
            drawn,
        ),
    ]
    return [
        {"number": i, "text": text, "met": bool(met), "value": value}
        for i, (text, met, value) in enumerate(checks, start=1)
    ]


def _expert_table(ratings: pd.DataFrame, choice_half: Sequence[str]) -> pd.DataFrame:
    """One row per visit with a written pair: the largest pair and the sum of products."""
    rows = []
    for visit in ratings[ratings["kind"] == "written"].itertuples(index=False):
        products = sorted((a * b for a, b in visit.pairs), reverse=True)
        long, short = max(visit.pairs, key=lambda p: p[0] * p[1])  # the first one wins a tie
        rows.append(
            {
                "patient": visit.patient,
                "visit": visit.visit,
                "half": "choice" if visit.patient in choice_half else "confirm",
                "expert_long": long,
                "expert_short": short,
                "expert_spd": sum(products[:_MAX_TARGETS]),
                "n_written": len(visit.pairs),
            }
        )
    return pd.DataFrame(rows)


def read(cfg: DictConfig) -> dict[str, Any]:
    """Turns the measured tables into the result files; `summary.json` is written last.

    Raises:
        ValueError: `summary.json` exists and `overwrite` is false, a program has not been
            measured, or the ratings file is not the expected one.
    """
    out = _resolve(cfg.out_dir)
    if (out / "summary.json").exists() and not cfg.overwrite:
        raise ValueError(f"{cfg.out_dir} already has a summary.json; set overwrite=true")

    ratings_path = _resolve(cfg.ratings_csv)
    ratings = load_ratings(ratings_path, cfg.expected)
    seed, n_resamples = int(cfg.seed), int(cfg.n_resamples)
    choice_half, confirm_half = split_halves(ratings["patient"], seed)
    written = _expert_table(ratings, choice_half)
    used = ratings[ratings["kind"].isin(USED)]

    hashes = {"ratings": file_sha256(ratings_path)}
    visits, errors, change, nothing = [], [], [], []
    no_mask: dict[str, list[str]] = {}
    for program in cfg.programs:
        path = out / "measured" / f"{program}.csv"
        if not path.is_file():
            raise ValueError(f"{program}: {path} is missing; run stage=measure first")
        hashes[program] = file_sha256(path)
        measured = _read_measured(path)
        on_disk = set(zip(measured["patient"], measured["visit"]))
        no_mask[program] = [
            f"{patient}/{visit}"
            for patient, visit in zip(used["patient"], used["visit"])
            if (patient, visit) not in on_disk
        ]
        for rule in RULES:
            logger.info("%s, rule %s", program, rule)
            head = {"program": program, "rule": rule}
            one = measured[measured["rule"] == rule].drop(columns="rule")
            merged = written.merge(one, on=["patient", "visit"], how="left")
            visits.append(merged.assign(**head))
            rows = merged[merged["long_mm"].notna()]
            for group in GROUPS:
                part = rows if group == "all" else rows[rows["half"] == group]
                row = error_row(part, float(cfg.within_mm), n_resamples, seed)
                errors.append({**head, "group": group, **row})
            change.append({**head, **change_row(rows, n_resamples, seed)})
            for kind in ("complete_response", "cret"):
                empty = used.loc[used["kind"] == kind, ["patient", "visit"]]
                found = empty.merge(one, on=["patient", "visit"], how="inner")
                nothing.append({**head, "kind": kind, **nothing_row(found, n_resamples, seed)})

    errors_table, nothing_table = pd.DataFrame(errors), pd.DataFrame(nothing)
    deciding = [p for p in cfg.choice_programs if cfg.programs[p].member is not None]
    choice = choose_rule(errors_table, deciding)
    checks = expectations(choice, errors_table, nothing_table, deciding)

    visits_table = pd.concat(visits, ignore_index=True)
    # Whole numbers stay whole although visits without a mask leave them empty.
    for column in ("slice_axis", "slice_index", "et_voxels", "n_measurable"):
        visits_table[column] = pd.to_numeric(visits_table[column]).astype("Int64")
    first = ["program", "rule"]
    visits_table = visits_table[first + [c for c in visits_table.columns if c not in first]]

    ensure_dir(out)
    _atomic_csv(visits_table, out / "visits.csv")
    _atomic_csv(errors_table, out / "errors.csv")
    _atomic_csv(pd.DataFrame(change), out / "change.csv")
    _atomic_csv(nothing_table, out / "nothing.csv")
    code, modified = git_revision(REPO_ROOT)
    summary = _plain(
        {
            "protocol": PROTOCOL,
            "label": "exploratory",
            "code": code,
            "code_modified": modified,
            "inputs_sha256": hashes,
            "choice": choice,
            "choice_programs": deciding,
            "expectations": checks,
            "counts": {
                "visits_with_pairs": len(written),
                "pairs": int(written["n_written"].sum()),
                "complete_response": int((used["kind"] == "complete_response").sum()),
                "cret": int((used["kind"] == "cret").sum()),
                "patients": int(ratings["patient"].nunique()),
                "choice_half_patients": len(choice_half),
                "confirm_half_patients": len(confirm_half),
            },
            "visits_named_twice": _names(ratings[ratings["kind"] == "ambiguous"]),
            "visits_without_mask": no_mask,
        }
    )
    write_json(summary, out / "summary.json")
    return summary


def run(cfg: DictConfig) -> None:
    """Runs the stages named by `cfg.stage`; `all` does not include `fetch`."""
    if cfg.stage not in ("fetch", "measure", "read", "all"):
        raise ValueError(f"stage must be fetch, measure, read or all, got '{cfg.stage}'")
    if cfg.stage == "fetch":
        fetch(cfg)
    if cfg.stage in ("measure", "all"):
        measure(cfg)
    if cfg.stage in ("read", "all"):
        read(cfg)


@hydra.main(
    version_base="1.3",
    config_path=str(REPO_ROOT / "configs"),
    config_name="analysis/expert_ruler",
)
def main(cfg: DictConfig) -> None:
    """Runs the study per `configs/analysis/expert_ruler.yaml`."""
    setup_logging(level="INFO")
    run(cfg)


if __name__ == "__main__":
    main()
