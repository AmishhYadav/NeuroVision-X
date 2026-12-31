"""Tests for `neurovision.reporting.scan_diameters`, on small synthetic volumes.

Phantoms are built in a RAS grid (axis 0 towards the patient's right, 1 towards the
front, 2 towards the head) and then re-stored in other orientations. A line of n voxels
of 1 mm measures n mm (centre distance n - 1, plus one voxel). DICOM headers are
`types.SimpleNamespace` fakes.
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
from nibabel import orientations
from PIL import Image

from neurovision.reporting.scan_diameters import draw_diameters, measure_on_scan

SHAPE = (40, 48, 30)
WHITE = (255, 255, 255)
ORANGE = (255, 200, 90)


def affine_of(spacing=(1.0, 1.0, 1.0), origin=(-20.0, -30.0, 5.0)) -> np.ndarray:
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = origin
    return affine


def add_cross(classes, long_voxels=21, short_voxels=11, x=20, y=22, slices=range(10, 16)):
    """Two crossing lines of enhancing voxels: the long one front-back, the short one left-right."""
    for z in slices:
        y0 = y - (long_voxels - 1) // 2
        x0 = x - (short_voxels - 1) // 2
        classes[x, y0 : y0 + long_voxels, z] = 3
        classes[x0 : x0 + short_voxels, y, z] = 3
    return classes


def cross(long_voxels=21, short_voxels=11, shape=SHAPE, **where) -> np.ndarray:
    return add_cross(np.zeros(shape, dtype=np.uint8), long_voxels, short_voxels, **where)


def stored_as(codes: str, volume: np.ndarray, affine: np.ndarray):
    """The same RAS volume, stored with its axes pointing towards `codes`."""
    transform = orientations.ornt_transform(
        orientations.axcodes2ornt(("R", "A", "S")), orientations.axcodes2ornt(tuple(codes))
    )
    turned = np.ascontiguousarray(orientations.apply_orientation(volume, transform))
    return turned, affine @ orientations.inv_ornt_aff(transform, volume.shape)


def picture_of(tmp_path, image, classes, affine, found, longest_side=480, name="p.png"):
    path = tmp_path / "out" / name
    draw_diameters(image, classes, affine, found, path, longest_side=longest_side)
    with Image.open(path) as picture:
        assert picture.mode == "RGB"
        return np.array(picture)


def colour_at(pixels, x, y) -> tuple[int, ...]:
    return tuple(int(v) for v in pixels[y, x])


def length(line) -> float:
    return math.dist(*line)


# --- numbers -----------------------------------------------------------------------------


def test_known_cross_on_an_anisotropic_grid():
    spacing = (1.0, 1.25, 1.5)
    found = measure_on_scan(cross(), affine_of(spacing))

    # Width = mean of the in-plane spacings 1.25 (rows) and 1.0 (columns) = 1.125.
    assert found.status == "measurable"
    assert found.plane == "axial"
    assert found.long_mm == pytest.approx(20 * 1.25 + 1.125)
    assert found.across_mm == pytest.approx(10 * 1.0 + 1.125)
    assert found.n_measurable == 1
    assert found.sum_of_products_mm2 == pytest.approx(26.125 * 11.125)
    assert found.limit_mm == pytest.approx(10.0)
    assert (found.slice_index, found.n_slices) == (10, 30)
    assert found.image_number is None
    # Display row = 47 - y, column = 39 - x. Long ends: rows 15 and 35, column 19.
    np.testing.assert_allclose(found.long_line, [(18.1875, 19.0), (44.3125, 19.0)])
    # Across: row 25 (y = 22), from the voxel of column 14 (x = 25) towards column 24.
    np.testing.assert_allclose(found.across_line, [(31.25, 13.4375), (31.25, 24.5625)])


@pytest.mark.parametrize("codes", ["LPS", "PIR", "SRA", "AIL"])
def test_storage_orientation_changes_nothing(tmp_path, codes):
    classes, affine = cross(), affine_of((1.0, 1.25, 1.5))
    image = np.full(SHAPE, 100.0)
    image[35, 35, 10] = 1000.0
    expected = measure_on_scan(classes, affine)
    expected_picture = picture_of(tmp_path, image, classes, affine, expected, name="ras.png")

    turned_classes, turned_affine = stored_as(codes, classes, affine)
    turned_image, _ = stored_as(codes, image, affine)
    found = measure_on_scan(turned_classes, turned_affine)

    assert found == expected
    picture = picture_of(
        tmp_path, turned_image, turned_classes, turned_affine, found, name="turned.png"
    )
    np.testing.assert_array_equal(picture, expected_picture)


@pytest.mark.parametrize("codes", ["RAS", "PIR"])
def test_patients_right_is_left_in_the_picture_and_the_front_is_up(tmp_path, codes):
    classes, affine = cross(), affine_of()
    image = np.full(SHAPE, 100.0)
    image[35, 35, 10] = 1000.0  # far to the patient's right
    image[10, 44, 10] = 1000.0  # far to the front
    classes, turned_affine = stored_as(codes, classes, affine)
    image, _ = stored_as(codes, image, affine)

    found = measure_on_scan(classes, turned_affine)
    pixels = picture_of(tmp_path, image, classes, turned_affine, found)

    assert pixels.shape == (480, 400, 3)  # 48 mm high, 40 mm wide, 10 pixels per mm
    # Right marker: column 39 - 35 = 4, row 47 - 35 = 12.
    assert min(colour_at(pixels, 45, 125)) > 240  # enlarging softens a one-voxel dot
    assert colour_at(pixels, 400 - 45, 125) == (0, 0, 0)
    # Front marker: column 39 - 10 = 29, row 47 - 44 = 3.
    assert min(colour_at(pixels, 295, 35)) > 240
    assert colour_at(pixels, 295, 480 - 35) == (0, 0, 0)


@pytest.mark.parametrize("short_voxels, status", [(11, "below_limit"), (13, "measurable")])
def test_thick_coronal_slices_are_measured_coronally_with_a_higher_limit(short_voxels, status):
    classes = np.zeros((40, 8, 40), dtype=np.uint8)
    for y in (4, 5):  # two slices, 6 mm apart
        classes[20, y, 10:31] = 3  # 21 voxels head-foot
        x0 = 20 - (short_voxels - 1) // 2
        classes[x0 : x0 + short_voxels, y, 20] = 3

    found = measure_on_scan(classes, affine_of((1.0, 6.0, 1.0)))

    assert found.plane == "coronal"
    assert found.limit_mm == pytest.approx(12.0)
    assert found.status == status
    assert found.long_mm == pytest.approx(21.0)
    assert found.across_mm == pytest.approx(float(short_voxels))
    assert (found.slice_index, found.n_slices) == (4, 8)  # slices run from back to front


def test_no_enhancing_tumour():
    classes = np.zeros(SHAPE, dtype=np.uint8)
    classes[10:20, 10:20, 10:20] = 1
    classes[20:30, 10:20, 10:20] = 2
    classes[10:20, 20:30, 10:20] = 4

    found = measure_on_scan(classes, affine_of())

    assert found.status == "none"
    assert (found.long_mm, found.across_mm, found.sum_of_products_mm2) == (0.0, 0.0, 0.0)
    assert found.n_measurable == 0
    assert found.limit_mm == pytest.approx(10.0)
    assert (found.plane, found.n_slices) == ("axial", 30)
    assert found.slice_index is None
    assert found.image_number is None
    assert found.long_line is None
    assert found.across_line is None


def test_small_tumour_is_below_the_limit_but_still_given():
    found = measure_on_scan(cross(7, 5), affine_of())

    assert found.status == "below_limit"
    assert (found.long_mm, found.across_mm) == (pytest.approx(7.0), pytest.approx(5.0))
    assert found.n_measurable == 0
    assert found.sum_of_products_mm2 == 0.0
    assert found.slice_index == 10


def test_two_measurable_lesions_are_summed():
    classes = cross(21, 11, x=8)
    add_cross(classes, 13, 11, x=30)

    found = measure_on_scan(classes, affine_of())

    assert found.n_measurable == 2
    assert (found.long_mm, found.across_mm) == (pytest.approx(21.0), pytest.approx(11.0))
    assert found.sum_of_products_mm2 == pytest.approx(21 * 11 + 13 * 11)


def test_the_resection_cavity_is_background():
    without = cross()
    with_cavity = without.copy()
    with_cavity[20:30, 23:40, 10:16][with_cavity[20:30, 23:40, 10:16] == 0] = 4

    assert measure_on_scan(with_cavity, affine_of()) == measure_on_scan(without, affine_of())


def test_stay_inside_is_handed_through():
    classes = np.zeros(SHAPE, dtype=np.uint8)
    classes[10:25, 10:25, 10:16] = 3
    classes[11:24, 11:24, 10:16] = 0  # a square frame, 1 voxel thick, side 15

    across_the_hole = measure_on_scan(classes, affine_of())
    inside = measure_on_scan(classes, affine_of(), stay_inside=True)

    assert across_the_hole.long_mm == pytest.approx(14 * math.sqrt(2) + 1)  # a diagonal
    assert inside.long_mm == pytest.approx(15.0)  # one side of the frame
    assert inside.across_mm == pytest.approx(15.0)


# --- lines -------------------------------------------------------------------------------


def test_slanted_lines_have_the_printed_lengths_and_a_right_angle():
    classes = np.zeros(SHAPE, dtype=np.uint8)
    for z in range(10, 16):
        for t in range(-7, 8):
            classes[20 + t, 22 + t, z] = 3
        for t in range(-2, 7):  # longer on one side
            classes[20 + t, 22 - t, z] = 3
    spacing = (1.0, 1.25, 1.5)

    found = measure_on_scan(classes, affine_of(spacing))

    assert length(found.long_line) == pytest.approx(found.long_mm, abs=1e-9)
    assert length(found.across_line) == pytest.approx(found.across_mm, abs=1e-9)
    long_vector = np.subtract(found.long_line[1], found.long_line[0])
    across_vector = np.subtract(found.across_line[1], found.across_line[0])
    assert long_vector @ across_vector == pytest.approx(0.0, abs=1e-9)
    # The middle of the long line is the middle voxel of the long arm: row 25, column 19.
    np.testing.assert_allclose(np.mean(found.long_line, axis=0), (25 * 1.25, 19.0))


def test_single_voxel():
    classes = np.zeros(SHAPE, dtype=np.uint8)
    classes[20, 22, 10] = 3

    found = measure_on_scan(classes, affine_of())

    assert (found.status, found.long_mm, found.across_mm) == ("below_limit", 1.0, 1.0)
    np.testing.assert_allclose(found.long_line, [(24.5, 19.0), (25.5, 19.0)])
    np.testing.assert_allclose(found.across_line, [(25.0, 18.5), (25.0, 19.5)])


# --- image number ------------------------------------------------------------------------


def axial_headers(n=30, step=1.0, first_z=5.0, seed=3) -> list[SimpleNamespace]:
    """Headers of an axial series: InstanceNumber 1 at the top, files in shuffled order."""
    headers = [
        SimpleNamespace(
            ImageOrientationPatient=[1, 0, 0, 0, 1, 0],
            ImagePositionPatient=[20.0, 30.0, first_z + k * step],
            InstanceNumber=str(n - k),
        )
        for k in range(n)
    ]
    random.Random(seed).shuffle(headers)
    return headers


@pytest.mark.parametrize("codes", ["RAS", "RAI"])
def test_image_number_of_an_axial_series(codes):
    classes, affine = stored_as(codes, cross(), affine_of())

    found = measure_on_scan(classes, affine, axial_headers())

    # Slice 10 from the feet, and the scanner counts from the head: 30 - 10.
    assert found.slice_index == 10
    assert found.image_number == 20


def test_image_number_of_a_thick_sagittal_series():
    classes = np.zeros((8, 40, 40), dtype=np.uint8)
    for x in (2, 3):
        classes[x, 20, 10:31] = 3
        classes[x, 14:27, 20] = 3
    headers = [
        SimpleNamespace(
            ImageOrientationPatient=[0, 1, 0, 0, 0, -1],
            ImagePositionPatient=[20.0 - 5.0 * i, 30.0, 44.0],  # RAS x = -20 + 5 i
            InstanceNumber=i + 1,
        )
        for i in range(8)
    ]

    found = measure_on_scan(classes, affine_of((5.0, 1.0, 1.0)), headers)

    # The display runs from the patient's right to left: x = 3 is slice 4, image 4.
    assert (found.plane, found.slice_index, found.image_number) == ("sagittal", 4, 4)


def _without(name):
    def change(headers):
        for header in headers:
            delattr(header, name)
        return headers

    return change


def _with(**values):
    def change(headers):
        for header in headers:
            vars(header).update(values)
        return headers

    return change


@pytest.mark.parametrize(
    "change",
    [
        lambda headers: [],
        _with(NumberOfFrames=30),
        _with(ImageOrientationPatient=[0, 1, 0, 0, 0, -1]),  # sagittal, measured axially
        _with(InstanceNumber="abc"),
        _with(InstanceNumber=None),
        _with(ImagePositionPatient=None),
        _without("InstanceNumber"),
        _without("ImagePositionPatient"),
        _without("ImageOrientationPatient"),
    ],
)
def test_no_image_number(change):
    found = measure_on_scan(cross(), affine_of(), change(axial_headers()))

    assert found.status == "measurable"
    assert found.image_number is None


def test_two_images_at_one_position_give_no_number():
    headers = axial_headers()
    second = [SimpleNamespace(**{**vars(h), "InstanceNumber": 100}) for h in axial_headers()]

    assert measure_on_scan(cross(), affine_of(), headers + second).image_number is None


@pytest.mark.parametrize("offset, number", [(0.2, 20), (0.3, None)])
def test_an_image_must_lie_within_a_quarter_of_the_slice_distance(offset, number):
    headers = axial_headers(first_z=5.0 + offset * 2.0, step=2.0)

    found = measure_on_scan(cross(), affine_of((1.0, 1.0, 2.0), (-20.0, -30.0, 5.0)), headers)

    # 2 mm is twice the in-plane size, so these are thick slices, measured as acquired.
    assert found.slice_index == 10
    assert found.image_number == number


# --- picture -----------------------------------------------------------------------------


def test_lines_and_outline_are_drawn_where_the_numbers_say(tmp_path):
    classes, affine = cross(), affine_of((1.0, 1.25, 1.5))
    found = measure_on_scan(classes, affine)

    pixels = picture_of(tmp_path, np.zeros(SHAPE), classes, affine, found)

    # 60 mm high and 40 mm wide at 480 pixels: 10 pixels per row, 8 per column.
    assert pixels.shape == (480, 320, 3)
    # Long line: column 19 -> x = 156; rows 18.1875/1.25 to 44.3125/1.25 -> y = 150.5..359.5.
    assert all(colour_at(pixels, 156, y) == WHITE for y in range(152, 359))
    # Its dark edge, clear of the other line.
    assert colour_at(pixels, 153, 200) == (15, 15, 15)
    assert colour_at(pixels, 159, 200) == (15, 15, 15)
    # End bars stick out sideways, and nothing white goes on beyond the end.
    assert colour_at(pixels, 151, 150) == WHITE
    assert colour_at(pixels, 161, 150) == WHITE
    assert colour_at(pixels, 156, 144) != WHITE
    # Across line: row 25 -> y = 255; x from (13.4375 + .5) * 8 = 111.5 to 200.5.
    assert all(colour_at(pixels, x, 255) == WHITE for x in range(113, 200))
    assert colour_at(pixels, 230, 255) != WHITE
    # The outline of the left-right arm (y = 250..259) shows beside the white line.
    assert colour_at(pixels, 130, 250) == ORANGE
    assert colour_at(pixels, 130, 259) == ORANGE


def test_letters_at_the_edges_of_each_plane(tmp_path):
    def crops(plane_classes, affine):
        found = measure_on_scan(plane_classes, affine)
        pixels = picture_of(
            tmp_path, np.zeros(plane_classes.shape), plane_classes, affine, found, 480
        )
        height, width = pixels.shape[:2]
        boxes = {"left": (16, height // 2), "right": (width - 16, height // 2)}
        boxes["top"] = (width // 2, 16)
        crop = {k: pixels[y - 14 : y + 14, x - 14 : x + 14] for k, (x, y) in boxes.items()}
        return found.plane, crop

    cube = np.zeros((40, 40, 40), dtype=np.uint8)
    cube[18:23, 18:23, 18:23] = 3
    thick_coronal = np.zeros((40, 8, 40), dtype=np.uint8)
    thick_coronal[18:23, 3:5, 18:23] = 3
    thick_sagittal = np.zeros((8, 40, 40), dtype=np.uint8)
    thick_sagittal[3:5, 18:23, 18:23] = 3

    _, axial = crops(cube, affine_of())
    coronal_plane, coronal = crops(thick_coronal, affine_of((1.0, 5.0, 1.0)))
    sagittal_plane, sagittal = crops(thick_sagittal, affine_of((5.0, 1.0, 1.0)))

    assert (coronal_plane, sagittal_plane) == ("coronal", "sagittal")
    for plane in (axial, coronal, sagittal):
        for crop in plane.values():
            assert (crop == 255).all(axis=-1).any()  # a letter is there
    # Same letter, same pixels: R and L in both planes, H on top of the other two.
    np.testing.assert_array_equal(axial["left"], coronal["left"])
    np.testing.assert_array_equal(axial["right"], coronal["right"])
    np.testing.assert_array_equal(coronal["top"], sagittal["top"])
    np.testing.assert_array_equal(sagittal["left"], axial["top"])  # "A"
    # Different letters differ.
    assert (axial["left"] != axial["right"]).any()
    assert (coronal["top"] != axial["top"]).any()
    assert (sagittal["right"] != sagittal["left"]).any()


def test_default_size_and_repeatable_file(tmp_path):
    classes, affine = cross(), affine_of()
    found = measure_on_scan(classes, affine)
    image = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)

    draw_diameters(image, classes, affine, found, tmp_path / "a.png")
    draw_diameters(image, classes, affine, found, tmp_path / "b.png")

    with Image.open(tmp_path / "a.png") as picture:
        assert picture.size == (750, 900)  # width 40 mm, height 48 mm
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "b.png"]


def test_nothing_to_draw_is_an_error(tmp_path):
    empty = np.zeros(SHAPE, dtype=np.uint8)
    found = measure_on_scan(empty, affine_of())

    with pytest.raises(ValueError, match="nothing to draw"):
        draw_diameters(empty, empty, affine_of(), found, tmp_path / "p.png")


# --- validation --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "classes, affine, message",
    [
        (np.zeros((4, 4), dtype=np.uint8), np.eye(4), "3-D"),
        (np.full((4, 4, 4), 5), np.eye(4), "0 to 4"),
        (np.full((4, 4, 4), -1), np.eye(4), "0 to 4"),
        (np.zeros((4, 4, 4)), np.eye(3), r"\(4, 4\)"),
        (np.zeros((4, 4, 4)), np.diag([1.0, 0.0, 1.0, 1.0]), "not positive"),
    ],
)
def test_bad_input(classes, affine, message):
    with pytest.raises(ValueError, match=message):
        measure_on_scan(classes, affine)


def test_image_of_another_shape_is_an_error(tmp_path):
    classes = cross()
    found = measure_on_scan(classes, affine_of())

    with pytest.raises(ValueError, match="differ in shape"):
        draw_diameters(np.zeros((40, 48, 31)), classes, affine_of(), found, tmp_path / "p.png")
