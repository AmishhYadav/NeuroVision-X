"""Tests for neurovision.uncertainty.volume_interval. Hand-computed values, numpy only."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from neurovision.uncertainty import volume_interval as vi

LN2 = math.log(2.0)


def _vol(x: float | list[float]) -> np.ndarray:
    """The volume whose l(v) = ln(v + 0.5) equals x."""
    return np.exp(np.asarray(x, dtype=float)) - 0.5


def test_log_scale_by_hand_and_inverse_is_cut_at_zero() -> None:
    np.testing.assert_allclose(vi.log_volume([0.0, 0.5, 9.5]), [-LN2, 0.0, math.log(10)])
    np.testing.assert_allclose(vi.volume_from_log([0.0, math.log(10)]), [0.5, 9.5])
    # ln(0.25) would be a volume of -0.25: cut at 0. Infinities stay usable.
    out = vi.volume_from_log([math.log(0.25), -np.inf, np.inf])
    assert out[0] == 0.0 and out[1] == 0.0 and np.isinf(out[2])


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_log_volume_rejects_bad_volumes(bad: float) -> None:
    with pytest.raises(ValueError):
        vi.log_volume([1.0, bad])


def test_ratio_ranks_survive_floating_point() -> None:
    # Level 0.90. n = 19: floor(20 * 0.05) = 1 and ceil(20 * 0.95) = 19. In floating point
    # 20 * (1 - 0.9) / 2 is 0.9999999999999998, which would floor to 0 and open the lower side.
    q_lo, q_hi = vi.ratio_quantiles(np.arange(1.0, 20.0)[::-1], 0.9)
    assert (float(q_lo), float(q_hi)) == (1.0, 19.0)
    # n = 39: ranks 2 and 38.
    q_lo, q_hi = vi.ratio_quantiles(np.arange(1.0, 40.0), 0.9)
    assert (float(q_lo), float(q_hi)) == (2.0, 38.0)
    # n = 18: floor(0.95) = 0 and ceil(18.05) = 19 > 18, so both sides are open.
    q_lo, q_hi = vi.ratio_quantiles(np.arange(18.0), 0.9)
    assert float(q_lo) == -np.inf and float(q_hi) == np.inf


def test_symmetric_rank() -> None:
    # n = 9: ceil(10 * 0.9) = 9, the largest |e|. n = 8: ceil(8.1) = 9 > 8, open.
    errors = np.array([-9.0, 1, 2, 3, 4, 5, 6, 7, 8])
    q_lo, q_hi = vi.ratio_quantiles(errors, 0.9, symmetric=True)
    assert (float(q_lo), float(q_hi)) == (-9.0, 9.0)
    q_lo, q_hi = vi.ratio_quantiles(errors[:8], 0.9, symmetric=True)
    assert float(q_lo) == -np.inf and float(q_hi) == np.inf


def test_quantiles_of_many_calibration_sets_at_once() -> None:
    errors = np.stack([np.arange(1.0, 20.0), 10 * np.arange(1.0, 20.0)])
    q_lo, q_hi = vi.ratio_quantiles(errors, 0.9)
    np.testing.assert_allclose(q_lo, [1.0, 10.0])
    np.testing.assert_allclose(q_hi, [19.0, 190.0])


def test_fit_and_interval_on_simple_numbers() -> None:
    # Every case: l(V) = ln 10, l(G) = ln 20, so e = ln 2.
    fit = vi.fit_ratio(np.full(19, 9.5), np.full(19, 19.5), 0.9)
    assert fit.q_lo == pytest.approx(LN2) and fit.q_hi == pytest.approx(LN2) and fit.n == 19
    # A hand-made fit: V = 9.5 with [-ln 2, ln 2] gives 10/2 - 0.5 = 4.5 and 20 - 0.5 = 19.5.
    lower, upper = vi.ratio_interval(np.array([9.5]), vi.RatioFit(-LN2, LN2, 0.9, 19))
    np.testing.assert_allclose([lower[0], upper[0]], [4.5, 19.5])
    # Width factor (19.5 + 0.5) / (4.5 + 0.5) = 4.
    np.testing.assert_allclose(vi.width_factor(lower, upper), [4.0])


def test_empty_mask_and_empty_reference() -> None:
    # V = 0 (l = ln 0.5) with [-ln 2, ln 4]: lower 0.25 - 0.5 -> 0, upper 2 - 0.5 = 1.5.
    lower, upper = vi.ratio_interval(np.array([0.0]), vi.RatioFit(-LN2, 2 * LN2, 0.9, 19))
    np.testing.assert_allclose([lower[0], upper[0]], [0.0, 1.5])
    assert vi.covered(lower, upper, np.array([0.0])).all()
    # V = 0.5 but no tumour: e = ln 0.5 - ln 1 = -ln 2.
    np.testing.assert_allclose(vi.ratio_errors([0.5], [0.0]), [-LN2])
    np.testing.assert_allclose(vi.ratio_errors([0.0], [0.0]), [0.0])


def test_infinite_sides_cover_everything() -> None:
    lower, upper = vi.ratio_interval(np.array([3.0]), vi.RatioFit(-np.inf, np.inf, 0.9, 5))
    assert lower[0] == 0.0 and np.isinf(upper[0])
    assert vi.covered(lower, upper, np.array([1e9])).all()
    assert np.isinf(vi.width_factor(lower, upper)[0])


def test_covered_counts_an_exact_hit_but_not_a_real_miss() -> None:
    lower, upper = np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0])
    ref = np.array([2.0 + 1e-12, 1.0 - 1e-12, 2.001])
    np.testing.assert_array_equal(vi.covered(lower, upper, ref), [True, True, False])


def test_a_calibration_case_on_the_boundary_is_covered_after_the_round_trip() -> None:
    pred = np.linspace(0.0, 300.0, 19)
    ref = pred * np.linspace(0.7, 1.4, 19) + 0.1
    fit = vi.fit_ratio(pred, ref, 0.9)  # ranks 1 and 19: the two extreme cases ARE the ends
    lower, upper = vi.ratio_interval(pred, fit)
    assert vi.covered(lower, upper, ref).all()


def test_coverage_on_exchangeable_data() -> None:
    # Ratio with n = 39 covers (38 - 2) / 40 = 0.90 on average; band with n = 19 covers
    # 18 / 20 = 0.90. 400 repeats of 100 new patients give a standard error near 0.0025.
    rng = np.random.default_rng(0)
    ratio_cov, band_cov = [], []
    for _ in range(400):
        ref = rng.lognormal(3.0, 1.0, 139)
        pred = ref * rng.lognormal(0.0, 0.3, 139)
        fit = vi.fit_ratio(pred[:39], ref[:39], 0.9)
        ratio_cov.append(vi.covered(*vi.ratio_interval(pred[39:], fit), ref[39:]).mean())
        small, large = 0.8 * pred, 1.2 * pred
        band = vi.fit_band(small[:19], large[:19], ref[:19], 0.9)
        lower, upper = vi.band_interval(small[39:], large[39:], band)
        band_cov.append(vi.covered(lower, upper, ref[39:]).mean())
    assert np.mean(ratio_cov) == pytest.approx(0.9, abs=0.01)
    assert np.mean(band_cov) == pytest.approx(0.9, abs=0.01)


def test_band_fit_by_hand() -> None:
    # All cases: L = 0, U = 2 (log scale). References at 3, 1, -0.5:
    #   e = max(0 - 3, 3 - 2) = 1;  max(-1, -1) = -1;  max(0.5, -2.5) = 0.5.
    small, large = _vol([0, 0, 0]), _vol([2, 2, 2])
    ref = _vol([3, 1, -0.5])
    np.testing.assert_allclose(vi.band_errors(small, large, ref), [1.0, -1.0, 0.5])
    # Level 0.5: ceil(4 * 0.5) = 2nd smallest of {-1, 0.5, 1} = 0.5.
    fit = vi.fit_band(small, large, ref, 0.5)
    assert fit.q == pytest.approx(0.5) and fit.n == 3
    lower, upper = vi.band_interval(_vol([1]), _vol([2]), fit)
    np.testing.assert_allclose([lower[0], upper[0]], _vol([0.5, 2.5]))
    # Level 0.9: ceil(3.6) = 4 > 3, so q is infinite.
    assert vi.fit_band(small, large, ref, 0.9).q == np.inf


def test_band_negative_q_narrows_and_never_crosses() -> None:
    fit = vi.BandFit(q=-1.0, level=0.9, n=10)
    # Wide band [0, 3] narrows to [1, 2].
    lower, upper = vi.band_interval(_vol([0]), _vol([3]), fit)
    np.testing.assert_allclose([lower[0], upper[0]], _vol([1, 2]))
    # Thin band [0, 1] would become [1, 0]: both ends go to the middle, 0.5.
    lower, upper = vi.band_interval(_vol([0]), _vol([1]), fit)
    np.testing.assert_allclose([lower[0], upper[0]], _vol([0.5, 0.5]))


def test_band_lower_end_is_cut_at_zero() -> None:
    lower, upper = vi.band_interval(np.array([0.0]), np.array([0.0]), vi.BandFit(1.0, 0.9, 10))
    assert lower[0] == 0.0
    np.testing.assert_allclose(upper, [0.5 * math.e - 0.5])


def test_widest_combinations() -> None:
    fits = [vi.RatioFit(-1.0, 2.0, 0.9, 10), vi.RatioFit(-3.0, 1.0, 0.9, 20)]
    assert vi.widest_ratio(fits) == vi.RatioFit(-3.0, 2.0, 0.9, 30)
    bands = [vi.BandFit(-0.2, 0.9, 10), vi.BandFit(0.4, 0.9, 5)]
    assert vi.widest_band(bands) == vi.BandFit(0.4, 0.9, 15)
    with pytest.raises(ValueError, match="levels"):
        vi.widest_band([vi.BandFit(0.1, 0.9, 1), vi.BandFit(0.1, 0.8, 1)])


@pytest.mark.parametrize("n", [1, 5, 9, 19, 20, 39, 101])
@pytest.mark.parametrize("level", [0.8, 0.9, 0.95])
def test_weighted_fit_equals_plain_fit_with_one_visit_each(n: int, level: float) -> None:
    rng = np.random.default_rng(n)
    pred, ref = rng.lognormal(2, 1, n), rng.lognormal(2, 1, n)
    groups = np.array([f"p{i}" for i in range(n)])
    assert vi.weighted_ratio_fit(pred, ref, groups, level) == vi.fit_ratio(pred, ref, level)


def test_weighted_fit_three_patients_by_hand() -> None:
    # V = 0.5 (l = 0), so e = l(G). Patient A: 1 visit, B: 2, C: 4. In patient units the visit
    # weights are 1, 0.5, 0.5, 0.25 x4. Level 0.2: need (3 + 1) * 0.6 = 2.4 of them.
    errors = [0.1, 0.2, 0.5, -0.3, 0.3, 0.4, 0.6]
    groups = np.array(["A", "B", "B", "C", "C", "C", "C"])
    pred, ref = np.full(7, 0.5), _vol(errors)
    fit = vi.weighted_ratio_fit(pred, ref, groups, 0.2)
    # Ascending: -0.3 (.25), 0.1 (1.25), 0.2 (1.75), 0.3 (2.0), 0.4 (2.25), 0.5 (2.75) -> 0.5.
    assert fit.q_hi == pytest.approx(0.5)
    # Descending: 0.6 (.25), 0.5 (.75), 0.4 (1.0), 0.3 (1.25), 0.2 (1.75), 0.1 (2.75) -> 0.1.
    assert fit.q_lo == pytest.approx(0.1)
    assert fit.n == 3
    # The unweighted fit (7 "patients") gives other numbers: 3rd and 5th smallest.
    plain = vi.fit_ratio(pred, ref, 0.2)
    assert (plain.q_lo, plain.q_hi) == (pytest.approx(0.2), pytest.approx(0.4))
    # At level 0.9 three patients need 3.8 units but only have 3: both sides open.
    wide = vi.weighted_ratio_fit(pred, ref, groups, 0.9)
    assert wide.q_lo == -np.inf and wide.q_hi == np.inf


def test_clopper_pearson_known_values() -> None:
    assert vi.clopper_pearson(1, 60)[1] == pytest.approx(0.0894, abs=5e-5)
    # k = 0 and k = n have closed forms: 1 - 0.025**(1/n) and 0.025**(1/n).
    assert vi.clopper_pearson(0, 10) == (0.0, pytest.approx(1 - 0.025**0.1))
    assert vi.clopper_pearson(10, 10) == (pytest.approx(0.025**0.1), 1.0)
    with pytest.raises(ValueError):
        vi.clopper_pearson(3, 2)


def test_json_round_trip_keeps_infinity_as_a_string() -> None:
    ratio = vi.RatioFit(-np.inf, np.inf, 0.95, 4)
    band = vi.BandFit(np.inf, 0.9, 3)
    text = json.dumps([ratio.to_dict(), band.to_dict()], allow_nan=False)  # strict JSON
    assert '"-inf"' in text and '"inf"' in text
    loaded = json.loads(text)
    assert vi.RatioFit.from_dict(loaded[0]) == ratio
    assert vi.BandFit.from_dict(loaded[1]) == band
    with pytest.raises(ValueError, match="NaN"):
        vi.BandFit(float("nan"), 0.9, 3).to_dict()
