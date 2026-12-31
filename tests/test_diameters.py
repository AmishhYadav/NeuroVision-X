"""Tests for `neurovision.anatomy.diameters`, on small synthetic arrays.

Voxel indices are `(i, j, k)` with `k` (axis 2) the slice axis, and 1 mm voxels unless
a test says otherwise. A line of n voxels of 1 mm measures n mm (centre distance n - 1,
plus one voxel).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage

from neurovision.anatomy.diameters import (
    RegionMeasure,
    is_measurable,
    lesion_diameters,
    measure_region,
)

ISO = (1.0, 1.0, 1.0)


def add_cross(volume, centre, rows, columns, slices, value=3):
    """Draws two crossing lines, `rows` voxels long on axis 0 and `columns` on axis 1."""
    ci, cj = centre
    i0 = ci - (rows - 1) // 2
    j0 = cj - (columns - 1) // 2
    for k in slices:
        volume[i0 : i0 + rows, cj, k] = value
        volume[ci, j0 : j0 + columns, k] = value


def disc(radius, size=25):
    """A filled disc in the middle of a `(size, size)` slice, and its squared radii."""
    i, j = np.indices((size, size)) - size // 2
    squared = i**2 + j**2
    return squared <= radius**2, squared


def one_lesion(mask, spacing=ISO):
    result = lesion_diameters(mask, mask, spacing)
    assert len(result) == 1
    return result[0]


def test_cross_gives_arm_lengths_and_arm_tips():
    mask = np.zeros((31, 31, 10), dtype=bool)
    add_cross(mask, (15, 15), 21, 11, range(2, 8), value=True)

    found = one_lesion(mask)

    assert found.long_mm == pytest.approx(21.0)
    assert found.perpendicular_mm == pytest.approx(11.0)
    assert found.product_mm2 == pytest.approx(231.0)
    assert found.slice_index == 2  # all six slices tie, the lowest wins
    assert set(found.long_ends) == {(5, 15, 2), (25, 15, 2)}
    assert set(found.perpendicular_ends) == {(15, 10, 2), (15, 20, 2)}
    assert found.first_to_last_mm == pytest.approx(5.0)
    assert is_measurable(found, 1.0)


def test_diagonal_cross():
    mask = np.zeros((21, 21, 1), dtype=bool)
    for t in range(-7, 8):
        mask[10 + t, 10 + t, 0] = True
    for t in range(-4, 5):
        mask[10 + t, 10 - t, 0] = True

    found = one_lesion(mask)

    assert found.long_mm == pytest.approx(14 * math.sqrt(2) + 1)
    assert found.perpendicular_mm == pytest.approx(8 * math.sqrt(2) + 1)
    assert set(found.long_ends) == {(3, 3, 0), (17, 17, 0)}
    assert set(found.perpendicular_ends) == {(14, 6, 0), (6, 14, 0)}


def test_filled_square_measures_both_diagonals():
    mask = np.zeros((14, 14, 1), dtype=bool)
    mask[2:12, 2:12, 0] = True

    found = one_lesion(mask)

    assert found.long_mm == pytest.approx(9 * math.sqrt(2) + 1)
    assert found.perpendicular_mm == pytest.approx(9 * math.sqrt(2) + 1)
    assert found.long_ends == ((2, 2, 0), (11, 11, 0))  # first of the two tied diagonals


def test_perpendicular_ends_must_lie_in_one_strip():
    # A 21-voxel stem with a side arm to the right near the top and one to the left near
    # the bottom. The slice is 10 voxels wide in total, but no single strip is.
    mask = np.zeros((21, 21, 1), dtype=bool)
    mask[:, 10, 0] = True
    mask[5, 11:15, 0] = True  # 4 voxels to the right
    mask[15, 5:10, 0] = True  # 5 voxels to the left

    found = one_lesion(mask)

    assert found.long_mm == pytest.approx(21.0)
    assert found.perpendicular_mm == pytest.approx(6.0)
    assert set(found.perpendicular_ends) == {(15, 5, 0), (15, 10, 0)}


def test_disc_and_ring_with_necrotic_centre_measure_the_same():
    filled, squared = disc(10.5)
    solid = np.zeros((25, 25, 6), dtype=np.uint8)
    solid[filled] = 3
    ring = solid.copy()
    ring[squared <= 6**2] = 1

    a = measure_region(solid, "ET", ISO).largest
    b = measure_region(ring, "ET", ISO).largest

    # The farthest two disc voxels are (10, 3) and its mirror image: 2 * sqrt(109) apart.
    assert a.long_mm == pytest.approx(2 * math.sqrt(109) + 1)
    assert abs(a.long_mm - 21) < 1
    assert abs(a.perpendicular_mm - 21) < 1
    assert (b.long_mm, b.perpendicular_mm) == (a.long_mm, a.perpendicular_mm)


def test_broken_ring_is_one_lesion_because_of_the_necrosis():
    filled, squared = disc(10.5)
    classes = np.zeros((25, 25, 6), dtype=np.uint8)
    classes[filled] = 3
    classes[:, 11:14] = 0  # cut through the ring at top and bottom
    classes[squared <= 8**2] = 1  # the necrotic centre touches both halves
    enhancing = classes == 3
    assert ndimage.label(enhancing, structure=np.ones((3, 3, 3)))[1] == 2

    assert len(lesion_diameters(enhancing, enhancing, ISO)) == 2
    found = lesion_diameters(enhancing, classes > 0, ISO)

    assert len(found) == 1
    assert found[0].long_mm == pytest.approx(2 * math.sqrt(109) + 1)
    columns = sorted(end[1] for end in found[0].long_ends)
    assert columns[0] < 11 and columns[1] > 13  # one end in each half
    assert measure_region(classes, "ET", ISO).n_measurable == 1
    assert measure_region(classes, "TC", ISO).n_measurable == 1


def test_oedema_joins_lesions_for_whole_tumour_only():
    classes = np.zeros((60, 25, 6), dtype=np.uint8)
    classes[2:58, 4:21] = 2
    add_cross(classes, (15, 12), 15, 11, range(6))
    add_cross(classes, (42, 12), 15, 11, range(6))

    assert measure_region(classes, "ET", ISO).n_measurable == 2
    assert measure_region(classes, "TC", ISO).n_measurable == 2
    assert measure_region(classes, "WT", ISO).n_measurable == 1


def test_lesions_are_sorted_and_summed():
    classes = np.zeros((90, 25, 6), dtype=np.uint8)
    add_cross(classes, (10, 12), 15, 11, range(6))  # 165 mm^2, comes first in the array
    add_cross(classes, (32, 12), 21, 11, range(6))  # 231 mm^2
    et = classes == 3

    two = lesion_diameters(et, et, ISO)
    measure = measure_region(classes, "ET", ISO)

    assert [x.product_mm2 for x in two] == pytest.approx([231.0, 165.0])
    assert measure.n_measurable == 2
    assert measure.sum_of_products_mm2 == pytest.approx(396.0)
    assert measure.largest == two[0]


def test_sum_of_products_takes_the_three_largest():
    classes = np.zeros((90, 25, 6), dtype=np.uint8)
    add_cross(classes, (8, 12), 13, 11, range(6))  # 143
    add_cross(classes, (28, 12), 19, 13, range(6))  # 247
    add_cross(classes, (52, 12), 21, 11, range(6))  # 231
    add_cross(classes, (75, 12), 15, 11, range(6))  # 165

    measure = measure_region(classes, "ET", ISO)

    assert measure.n_measurable == 4
    assert measure.sum_of_products_mm2 == pytest.approx(247 + 231 + 165)
    assert measure_region(classes, "ET", ISO, max_targets=1).sum_of_products_mm2 == pytest.approx(
        247.0
    )


def test_measurable_lesion_beats_a_long_thin_one_with_a_larger_product():
    classes = np.zeros((70, 45, 6), dtype=np.uint8)
    add_cross(classes, (20, 5), 40, 6, range(6))  # 40 x 6 mm
    add_cross(classes, (55, 30), 14, 14, range(6))  # 14 x 14 mm
    et = classes == 3

    thin, round_one = lesion_diameters(et, et, ISO)
    measure = measure_region(classes, "ET", ISO)

    assert (thin.long_mm, thin.perpendicular_mm) == pytest.approx((40.0, 6.0))
    assert (round_one.long_mm, round_one.perpendicular_mm) == pytest.approx((14.0, 14.0))
    assert measure.largest == round_one
    assert measure.sum_of_products_mm2 == pytest.approx(196.0)


@pytest.mark.parametrize(
    ("width", "n_slices", "expected"),
    [(9, 6, False), (10, 6, True), (11, 4, False), (11, 5, True)],
)
def test_measurable_needs_10_mm_and_4_mm_between_slices(width, n_slices, expected):
    classes = np.zeros((31, 31, 8), dtype=np.uint8)
    add_cross(classes, (15, 15), 21, width, range(n_slices))

    measure = measure_region(classes, "ET", ISO)

    assert measure.largest.perpendicular_mm == pytest.approx(width)
    assert measure.largest.first_to_last_mm == pytest.approx(n_slices - 1)
    assert measure.measurable is expected
    assert measure.n_measurable == int(expected)
    assert measure.sum_of_products_mm2 == pytest.approx(21.0 * width if expected else 0.0)


@pytest.mark.parametrize(("slice_mm", "expected"), [(5.0, True), (6.5, False)])
def test_anisotropic_voxels(slice_mm, expected):
    classes = np.zeros((51, 51, 2), dtype=np.uint8)
    add_cross(classes, (25, 25), 41, 21, range(2))

    measure = measure_region(classes, "ET", (0.5, 0.5, slice_mm))

    assert measure.largest.long_mm == pytest.approx(20.5)
    assert measure.largest.perpendicular_mm == pytest.approx(10.5)
    assert measure.largest.first_to_last_mm == pytest.approx(slice_mm)
    assert measure.measurable is expected  # at 6.5 mm the limit is 13 mm


def test_slice_with_the_largest_product_wins():
    mask = np.zeros((41, 41, 5), dtype=bool)
    add_cross(mask, (20, 20), 31, 3, [1], value=True)  # longest, but only 93 mm^2
    add_cross(mask, (20, 20), 15, 13, [2, 3], value=True)  # 195 mm^2, twice

    found = one_lesion(mask)

    assert found.slice_index == 2
    assert (found.long_mm, found.perpendicular_mm) == pytest.approx((15.0, 13.0))
    assert found.first_to_last_mm == pytest.approx(2.0)


@pytest.mark.parametrize("slice_axis", [0, 1])
def test_slice_axis_moves_the_ends_with_the_volume(slice_axis):
    mask = np.zeros((31, 17, 9), dtype=bool)
    add_cross(mask, (16, 7), 21, 5, range(3, 7), value=True)
    spacing = (0.5, 1.0, 2.0)
    base = one_lesion(mask, spacing)
    # w = (0.5 + 1.0) / 2 = 0.75; arms are 20 * 0.5 = 10 mm and 4 * 1.0 = 4 mm.
    assert (base.long_mm, base.perpendicular_mm) == pytest.approx((10.75, 4.75))
    assert base.first_to_last_mm == pytest.approx(6.0)

    moved = np.moveaxis(mask, 2, slice_axis)
    moved_spacing = list(spacing[:2])
    moved_spacing.insert(slice_axis, spacing[2])
    found = lesion_diameters(moved, moved, moved_spacing, slice_axis=slice_axis)[0]

    def move(voxel):
        out = list(voxel[:2])
        out.insert(slice_axis, voxel[2])
        return tuple(out)

    assert found.long_mm == pytest.approx(base.long_mm)
    assert found.perpendicular_mm == pytest.approx(base.perpendicular_mm)
    assert found.first_to_last_mm == pytest.approx(base.first_to_last_mm)
    assert found.slice_index == base.slice_index == 3
    assert found.long_ends == tuple(move(v) for v in base.long_ends)
    assert found.perpendicular_ends == tuple(move(v) for v in base.perpendicular_ends)


def test_empty_region():
    empty = np.zeros((5, 5, 5), dtype=np.uint8)

    assert lesion_diameters(empty > 0, empty > 0, ISO) == []
    assert measure_region(empty, "ET", ISO) == RegionMeasure(None, False, 0, 0.0)


def test_one_voxel():
    classes = np.zeros((5, 5, 5), dtype=np.uint8)
    classes[1, 2, 3] = 3

    measure = measure_region(classes, "ET", ISO)

    assert measure.largest.long_mm == pytest.approx(1.0)
    assert measure.largest.perpendicular_mm == pytest.approx(1.0)
    assert measure.largest.slice_index == 3
    assert measure.largest.long_ends == ((1, 2, 3), (1, 2, 3))
    assert measure.largest.perpendicular_ends == ((1, 2, 3), (1, 2, 3))
    assert not measure.measurable


def test_long_diameter_matches_brute_force_on_random_blobs():
    rng = np.random.default_rng(0)
    spacing = (0.8, 1.2, 3.0)
    for _ in range(20):
        blob = np.zeros((12, 14, 3), dtype=bool)
        blob[1:11, 2:13] = rng.random((10, 11, 3)) < rng.uniform(0.2, 0.7)
        # One slice at a time, so that every slice is checked, not only the winning one.
        for k in range(3):
            single = blob[:, :, k : k + 1]
            labels, n = ndimage.label(single, structure=np.ones((3, 3, 3)))
            brute = []
            for label in range(1, n + 1):
                points = np.argwhere(labels == label)[:, :2] * np.array(spacing[:2])
                longest = max(math.dist(p, q) for p in points for q in points)
                brute.append(longest + 1.0)  # w = (0.8 + 1.2) / 2

            found = lesion_diameters(single, single, spacing)

            assert sorted(x.long_mm for x in found) == pytest.approx(sorted(brute))
            assert all(x.perpendicular_mm <= x.long_mm + 1e-9 for x in found)


@pytest.mark.parametrize(
    ("region", "lesion", "spacing", "slice_axis", "message"),
    [
        (np.zeros((4, 4)), np.zeros((4, 4)), ISO, 2, "one shape"),
        (np.zeros((4, 4, 4)), np.zeros((4, 4, 5)), ISO, 2, "one shape"),
        (np.ones((4, 4, 4)), np.zeros((4, 4, 4)), ISO, 2, "outside lesion"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), (1.0, 1.0), 2, "spacing"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), (1.0, 0.0, 1.0), 2, "spacing"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), (1.0, -1.0, 1.0), 2, "spacing"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), (1.0, 1.0, math.nan), 2, "spacing"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), (math.inf, 1.0, 1.0), 2, "spacing"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), ISO, 3, "slice_axis"),
        (np.ones((4, 4, 4)), np.ones((4, 4, 4)), ISO, -1, "slice_axis"),
    ],
)
def test_lesion_diameters_rejects_bad_input(region, lesion, spacing, slice_axis, message):
    with pytest.raises(ValueError, match=message):
        lesion_diameters(region, lesion, spacing, slice_axis)


def test_measure_region_rejects_bad_input():
    classes = np.zeros((4, 4, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="region must be one of"):
        measure_region(classes, "NCR", ISO)
    with pytest.raises(ValueError, match="max_targets"):
        measure_region(classes, "ET", ISO, max_targets=0)
    with pytest.raises(ValueError, match="slice_axis"):
        measure_region(classes, "ET", ISO, slice_axis=3)
    with pytest.raises(ValueError, match="outside"):
        measure_region(np.full((4, 4, 4), 4, dtype=np.uint8), "ET", ISO)
