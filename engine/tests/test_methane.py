"""Offline tests with made-up scenes."""

from types import SimpleNamespace

import numpy as np
import pytest

from ch4se.images import load_scene
from ch4se.methane import Plume, _median3, find_plume, judge, methane_signal

SIZE = 200
SOURCE = (100, 100)


def scene(seed, brightness=1.0, plume=None, size=SIZE):
    """Textured ground seen in two bands, with sensor noise."""
    ground = np.random.default_rng(0).uniform(0.3, 0.5, (size, size))
    rng = np.random.default_rng(seed)
    b11 = brightness * ground * (1 + rng.normal(0, 0.005, ground.shape))
    b12 = brightness * 0.9 * ground * (1 + rng.normal(0, 0.005, ground.shape))
    if plume is not None:
        b12[plume] *= 0.9
    return SimpleNamespace(b11=b11, b12=b12, bad=np.zeros(ground.shape, bool))


def box(rows, cols):
    m = np.zeros((SIZE, SIZE), bool)
    m[rows, cols] = True
    return m


def distance():
    """Pixels from the source."""
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return np.hypot(yy - SOURCE[0], xx - SOURCE[1])


def noise_map(seed=5, offset=0.0):
    return offset + np.random.default_rng(seed).normal(0, 0.01, (SIZE, SIZE))


def test_signal_matches_hand_calculation():
    def pair(b11, b12):
        return SimpleNamespace(b11=np.array([b11]), b12=np.array([b12]), bad=np.zeros((1, 2), bool))

    day = pair([0.4, 0.2], [0.2, 0.2])    # c = 1.5, single pass -0.25 and 0.5
    clean = pair([0.4, 0.4], [0.4, 0.2])  # c = 1.2, single pass 0.2 and -0.4
    np.testing.assert_allclose(methane_signal(day, clean), [[-0.45, 0.9]])


def test_absorption_is_negative_and_overall_brightness_cancels():
    planted = box(slice(95, 105), slice(100, 130))
    signal = methane_signal(scene(1, brightness=0.6, plume=planted), scene(2))
    assert np.median(signal[planted]) == pytest.approx(-0.1, abs=0.005)
    assert np.median(signal[~planted]) == pytest.approx(0, abs=0.005)


def test_bad_pixels_in_either_scene_are_nan():
    day, clean = scene(1), scene(2)
    day.bad[0, 0] = True
    clean.b12[1, 1] = np.nan
    signal = methane_signal(day, clean)
    assert np.argwhere(np.isnan(signal)).tolist() == [[0, 0], [1, 1]]


@pytest.mark.parametrize("b11, b12, usable", [
    (0.03, 0.03, True), (0.01, 0.3, False), (0.3, 0.01, False),
    (0.021, 0.3, True), (0.3, 0.021, True), (0.019, 0.3, False), (0.3, 0.019, False),
    (0.002, 0.0, False), (0.01, -0.005, False), (np.inf, 0.3, False), (0.3, np.inf, False),
])
def test_too_dark_or_infinite_pixels_are_nan(b11, b12, usable):
    day = scene(1)
    day.b11[5, 5], day.b12[5, 5] = b11, b12
    for signal in (methane_signal(day, scene(2)), methane_signal(scene(2), day)):
        assert np.isfinite(signal[5, 5]) == usable
        assert np.isnan(signal).sum() == (not usable)


def test_all_bad_scene_gives_no_signal_at_all():
    day = scene(1)
    day.bad[:] = True
    assert np.isnan(methane_signal(day, scene(2))).all()


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        methane_signal(scene(1), scene(2, size=100))


@pytest.mark.parametrize("names", [("b11", "b12", "bad"), ("bad",)])
def test_shapes_that_would_broadcast_raise(names):
    day = scene(1)
    for name in names:
        setattr(day, name, getattr(day, name)[:1])
    with pytest.raises(ValueError, match="differ in shape"):
        methane_signal(day, scene(2))


@pytest.mark.parametrize("rows, cols, bearing", [
    (slice(95, 105), slice(100, 130), 90),    # east
    (slice(70, 100), slice(95, 105), 0),      # north
    (slice(95, 105), slice(70, 100), 270),    # west
])
def test_planted_plume_is_found(rows, cols, bearing):
    planted = box(rows, cols)
    signal = methane_signal(scene(1, plume=planted), scene(2))
    p = find_plume(signal, source=SOURCE)
    assert 285 <= p.pixels <= 360  # the 300 planted, plus a noise fringe
    assert (p.mask & planted).sum() >= 285
    assert abs((p.bearing - bearing + 180) % 360 - 180) < 5
    assert p.length_m == pytest.approx(30 * 20, abs=60)
    assert p.strength < -3
    assert judge(p) == "leaking"


def test_no_leak_is_seen_in_pure_noise():
    p = find_plume(methane_signal(scene(1), scene(2)))
    assert p.pixels < 20
    assert judge(p) == "no_leak_seen"


def test_plume_away_from_source_is_ignored():
    signal = methane_signal(scene(1, plume=box(slice(20, 40), slice(20, 40))), scene(2))
    p = find_plume(signal, source=SOURCE)
    assert p.pixels < 20
    assert judge(p) == "no_leak_seen"


@pytest.mark.parametrize("metres, found", [(80, True), (100, True), (120, False), (160, False)])
def test_plume_must_start_within_100_m(metres, found):
    signal = noise_map()
    start = SOURCE[1] + metres // 20
    signal[90:111, 90:start] = 0  # no noise that would join the plume to the source
    signal[95:106, start:start + 40] -= 0.1
    p = find_plume(signal, source=SOURCE)
    assert p.pixels > 400 if found else p.pixels < 20
    assert (judge(p) == "leaking") == found


@pytest.mark.parametrize("depth, found", [(1.9, False), (2.1, True)])
def test_plume_pixels_are_2_noise_units_below_the_median(depth, found):
    signal = noise_map()
    signal[95:106, 95:106] = np.median(signal) - depth * find_plume(signal).noise
    p = find_plume(signal, source=SOURCE)
    assert p.pixels > 80 if found else p.pixels < 20


def test_faint_wide_plume_is_found():
    signal = noise_map()
    noise = find_plume(signal, source=SOURCE).noise
    signal[90:111, 100:130] -= 3 * noise  # 630 pixels
    p = find_plume(signal, source=SOURCE)
    assert p.pixels > 400
    assert judge(p) == "leaking"


def test_one_pixel_wide_line_is_no_leak():
    signal = noise_map()
    signal[100, :] -= 0.1  # a faulty scan line, 200 pixels
    p = find_plume(signal, source=SOURCE)
    assert p.pixels < 50
    assert judge(p) != "leaking"


def test_patches_touching_at_a_corner_are_one_plume():
    signal = noise_map()
    signal[98:102, 98:102] = 0  # no noise where they touch
    signal[90:100, 90:100] -= 0.1
    signal[100:110, 100:110] -= 0.1
    assert find_plume(signal, source=SOURCE).pixels >= 185  # 200 planted, corners rounded


@pytest.mark.parametrize("changed_from", [90, 30])  # 55% or 85% of the map
def test_change_over_most_of_the_map_is_unclear(changed_from):
    day = scene(1)
    day.b12[:, changed_from:] *= 1.08
    p = find_plume(methane_signal(day, scene(2)), source=(100, changed_from // 2))
    assert p.pixels > 0.1 * SIZE ** 2
    assert judge(p) == "unclear"


def test_brightness_change_alone_is_no_plume():
    p = find_plume(methane_signal(scene(1, brightness=0.6), scene(2)))
    assert p.pixels < 20
    assert judge(p) == "no_leak_seen"


@pytest.mark.parametrize("b11, b12", [(0.002, 0.0), (0.01, -0.005)])
def test_dark_patch_at_source_is_unclear(b11, b12):
    day = scene(1)
    day.b11[90:110, 90:110], day.b12[90:110, 90:110] = b11, b12
    assert judge(find_plume(methane_signal(day, scene(2)), source=SOURCE)) == "unclear"


def test_median_skips_gaps():
    a = np.random.default_rng(3).normal(1, 0.1, (30, 30))
    a[np.random.default_rng(4).random(a.shape) < 0.6] = np.nan
    filtered = _median3(a)
    assert (np.isnan(filtered) == np.isnan(a)).all()
    for r, c in np.argwhere(np.isfinite(a[1:-1, 1:-1])) + 1:
        assert filtered[r, c] == pytest.approx(np.nanmedian(a[r - 1:r + 2, c - 1:c + 2]))


def patch(rows, cols):
    """A box without its corners, which the 3x3 median leaves exactly as it is."""
    m = box(rows, cols)
    m[np.ix_([rows.start, rows.stop - 1], [cols.start, cols.stop - 1])] = False
    return m


def map_with(*patches, depth=0.1):
    signal = noise_map()
    signal[60:140, 60:180] = 0  # no noise that would bridge or touch the patches
    for p in patches:
        signal[p] = -depth
    return signal


AT_SOURCE = patch(slice(95, 105), slice(96, 110))  # 136 pixels, the last in column 109


@pytest.mark.parametrize("metres, joined", [(60, True), (80, False)])
def test_patch_up_to_60_m_from_the_one_at_the_source_is_joined(metres, joined):
    start = 109 + metres // 20
    beside = patch(slice(85, 115), slice(start, start + 20))
    p = find_plume(map_with(AT_SOURCE, beside), source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE | beside if joined else AT_SOURCE)
    assert judge(p) == ("leaking" if joined else "unclear")


def test_gap_is_measured_in_a_straight_line():
    diagonal = patch(slice(106, 126), slice(111, 131))  # 3 rows and 3 columns away: 85 m
    p = find_plume(map_with(AT_SOURCE, diagonal), source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE)


def gap_m(signal, a, b, pixel_m):
    """Straight line between the nearest pixel centres of two patches the filter left alone."""
    np.testing.assert_array_equal(_median3(signal) < -0.05, a | b)
    apart = np.argwhere(a)[:, None] - np.argwhere(b)[None]
    return np.hypot(*apart.T).min() * pixel_m


def test_diagonal_patch_within_60_m_in_a_straight_line_is_joined():
    diagonal = patch(slice(105, 125), slice(110, 130))  # 2 rows and 2 columns: 80 m that way
    signal = map_with(AT_SOURCE, diagonal)
    assert gap_m(signal, AT_SOURCE, diagonal, 20) == pytest.approx(20 * np.hypot(2, 2))  # 57 m
    p = find_plume(signal, source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE | diagonal)


def test_patch_61_m_away_is_not_joined():
    beside = patch(slice(95, 105), slice(113, 133))
    signal = map_with(AT_SOURCE, beside)
    pixel_m = 15.25  # no gap between 60 and 62 m exists at 20 m, 4 of these pixels are 61 m
    assert gap_m(signal, AT_SOURCE, beside, pixel_m) == 61
    p = find_plume(signal, pixel_m=pixel_m, source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE)


def test_every_patch_close_to_the_one_at_the_source_is_joined():
    east = patch(slice(95, 105), slice(112, 130))
    west = patch(slice(95, 105), slice(70, 94))
    p = find_plume(map_with(AT_SOURCE, east, west), source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE | east | west)


@pytest.mark.parametrize("pixels, joined", [(19, False), (20, True)])
def test_patch_at_the_source_needs_20_pixels_to_join_others(pixels, joined):
    small = patch(slice(98, 102), slice(98, 104))
    beside = patch(slice(85, 115), slice(106, 126))  # too far to reach the source itself
    signal = map_with(small, beside)
    if pixels == 19:
        signal[99, 100] = np.nan
        small[99, 100] = False
    assert small.sum() == pixels
    p = find_plume(signal, source=SOURCE)
    np.testing.assert_array_equal(p.mask, small | beside if joined else small)


@pytest.mark.parametrize("pixels, joined", [(19, False), (20, True)])
def test_patch_needs_20_pixels_to_be_joined(pixels, joined):
    speck = patch(slice(98, 102), slice(112, 118))
    signal = map_with(AT_SOURCE, speck)
    if pixels == 19:
        signal[99, 114] = np.nan
        speck[99, 114] = False
    assert speck.sum() == pixels
    p = find_plume(signal, source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE | speck if joined else AT_SOURCE)


def test_patch_close_only_to_a_joined_one_is_not_joined():
    second = patch(slice(95, 105), slice(112, 122))
    third = patch(slice(95, 105), slice(124, 134))  # 60 m from the second
    p = find_plume(map_with(AT_SOURCE, second, third), source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE | second)


def test_nothing_is_joined_when_nothing_reaches_the_source():
    far = patch(slice(95, 105), slice(106, 120))  # starts 120 m away
    beside = patch(slice(95, 105), slice(122, 140))
    p = find_plume(map_with(far, beside), source=SOURCE)
    assert (p.pixels, p.length_m, p.strength, p.bearing) == (0, 0, 0, None)
    assert not p.mask.any()


@pytest.mark.parametrize("pixel_m, pixels_away, joined", [
    (10, 6, True), (10, 7, False), (15, 4, True), (15, 5, False), (30, 3, False),
])
def test_gap_uses_the_pixel_size(pixel_m, pixels_away, joined):
    start = 109 + pixels_away
    beside = patch(slice(95, 105), slice(start, start + 20))
    p = find_plume(map_with(AT_SOURCE, beside), pixel_m=pixel_m, source=SOURCE)
    np.testing.assert_array_equal(p.mask, AT_SOURCE | beside if joined else AT_SOURCE)


def test_all_numbers_cover_the_joined_patches():
    beside = patch(slice(90, 100), slice(112, 152))  # north-east of the source
    signal = map_with(AT_SOURCE, beside)
    signal[beside] = -0.2
    p = find_plume(signal, source=SOURCE)
    both = AT_SOURCE | beside
    rows, cols = np.nonzero(both)
    np.testing.assert_array_equal(p.mask, both)
    assert p.pixels == AT_SOURCE.sum() + beside.sum()
    assert p.length_m == pytest.approx(20 * np.hypot(rows - 100, cols - 100).max())
    assert p.bearing == pytest.approx(
        np.degrees(np.arctan2(cols.mean() - 100, 100 - rows.mean())))
    filtered = _median3(signal)
    assert p.strength == pytest.approx((signal[both].mean() - np.median(filtered)) / p.noise)


@pytest.mark.parametrize("seed", range(5))
def test_noise_alone_stays_no_leak_seen(seed):
    p = find_plume(noise_map(seed), source=SOURCE)
    assert p.pixels < 20
    assert judge(p) == "no_leak_seen"


def test_infinite_values_count_as_missing():
    signal = noise_map()
    signal[95:106, 100:130] -= 0.1
    holes = np.random.default_rng(6).random(signal.shape) < 0.1
    signal[holes] = np.nan
    expected = find_plume(signal, source=SOURCE)
    signal[holes] = -np.inf
    p = find_plume(signal, source=SOURCE)
    assert (p.mask == expected.mask).all()
    assert (p.pixels, p.strength, p.noise) == (expected.pixels, expected.strength, expected.noise)


@pytest.mark.parametrize("offset", [0.05, -0.05])
def test_masked_area_makes_no_false_plume(offset):
    signal = noise_map(offset=offset)
    signal[60:99, 60:140] = np.nan
    p = find_plume(signal, source=SOURCE)
    assert p.pixels < 20
    assert not (p.mask & np.isnan(signal)).any()


def test_plume_beside_masked_stripes_is_not_lost():
    signal = noise_map()
    signal[95:105, 100:130] -= 0.1
    signal[94, :] = signal[105, :] = np.nan
    signal[:, 112] = np.nan
    signal[100, 112] = -0.1  # bridge across the stripe
    p = find_plume(signal, source=SOURCE)
    assert p.pixels >= 280


def test_heavy_masking_near_source_is_unclear():
    signal = noise_map()
    signal[85:115, 85:115] = np.nan
    p = find_plume(signal, source=SOURCE)
    assert p.masked_near_source > 0.3
    assert p.masked_fraction < 0.5
    assert judge(p) == "unclear"


@pytest.mark.parametrize("metres", [100, 200, 260])
def test_hidden_source_is_unclear_even_with_a_plume(metres):
    signal = noise_map()
    signal[95:106, 100:160] -= 0.1
    signal[distance() * 20 <= metres] = np.nan
    p = find_plume(signal, source=SOURCE)
    assert p.masked_near_source < 0.3
    assert p.masked_at_source == 1
    assert judge(p) == "unclear"


def test_masked_ring_around_visible_source_is_unclear():
    signal = noise_map()
    metres = distance() * 20
    signal[(metres > 100) & (metres <= 500)] = np.nan
    p = find_plume(signal, source=SOURCE)
    assert p.masked_at_source == 0
    assert p.masked_near_source > 0.9
    assert judge(p) == "unclear"


def test_heavy_masking_of_the_map_is_unclear():
    signal = noise_map()
    signal[:, :60] = signal[:, 140:] = np.nan
    p = find_plume(signal, source=SOURCE)
    assert p.masked_near_source == 0
    assert judge(p) == "unclear"


def test_drop_of_any_size_stays_hidden_when_all_is_masked_near_the_source():
    signal = noise_map()
    signal[distance() * 20 <= 500] = np.nan
    p = find_plume(signal, source=SOURCE)
    assert p.hidden_drop == np.inf
    assert judge(p) == "unclear"


def faint_leak(noise=1.0):
    """A drop as deep as the weaker known leak."""
    signal = noise * noise_map(seed=6)
    signal[95:106, 100:130] -= 0.0155
    return signal


def test_faint_leak_shows_when_noise_is_low():
    assert judge(find_plume(faint_leak(), source=SOURCE)) == "leaking"


@pytest.mark.parametrize("noise", [3, 4, 8])
def test_leak_lost_in_noise_is_unclear(noise):
    p = find_plume(faint_leak(noise), source=SOURCE)
    assert p.pixels < 20 and p.strength > -3
    assert judge(p) == "unclear"


@pytest.mark.parametrize("lifted", [
    (slice(70, 130), slice(70, 130)),  # all around the source
    (slice(None), slice(100, 140)),    # only the side the plume is on
])
def test_leak_on_lifted_ground_is_unclear(lifted):
    signal = faint_leak()
    signal[lifted] += 0.03
    p = find_plume(signal, source=SOURCE)
    assert p.pixels < 20 and p.noise < 0.006
    assert judge(p) == "unclear"


@pytest.mark.parametrize("share, verdict", [(0.27, "no_leak_seen"), (0.33, "unclear")])
def test_no_leak_seen_needs_most_ground_near_the_source_to_show(share, verdict):
    signal = 0.1 * noise_map(seed=6)
    near = np.argwhere(distance() * 20 <= 500)  # row by row, from the top
    signal[tuple(near[:round(share * len(near))].T)] += 0.05
    assert judge(find_plume(signal, source=SOURCE)) == verdict


def test_hidden_drop_counts_noise_and_lifted_ground():
    signal = noise_map()
    p = find_plume(signal, source=SOURCE)
    assert p.hidden_drop == pytest.approx(2.52 * p.noise, rel=0.05)  # 2 + the 70% point
    signal[distance() * 20 <= 600] += 0.02
    lifted = find_plume(signal, source=SOURCE)
    assert lifted.hidden_drop == pytest.approx(p.hidden_drop + 0.02, abs=0.001)


@pytest.mark.parametrize("size", [3, 5, 10, 20])
@pytest.mark.parametrize("seed", [4, 10])  # no plume in any of these maps
def test_tiny_map_is_unclear(size, seed):
    signal = 0.1 * noise_map(seed)[:size, :size]
    assert judge(find_plume(signal)) == "unclear"


def test_ground_off_the_map_counts_as_unseen():
    p = find_plume(noise_map(), source=(0, 0))
    assert p.masked_fraction == 0
    assert p.masked_at_source == pytest.approx(1 - 26 / 81)  # 26 of 81 pixels are on the map
    assert p.masked_near_source == pytest.approx(0.74, abs=0.01)


def test_source_between_huge_pixels_is_unclear():
    p = find_plume(0.1 * noise_map(), pixel_m=1000)  # no pixel centre within 500 m
    assert p.masked_at_source == p.masked_near_source == 1
    assert judge(p) == "unclear"


@pytest.mark.parametrize("pixel_m", [10, 20, 60])
def test_length_uses_the_pixel_size(pixel_m):
    signal = noise_map()
    signal[95:106, 100:131] -= 0.1
    p = find_plume(signal, pixel_m=pixel_m, source=SOURCE)
    assert p.length_m == pytest.approx(30 * pixel_m, abs=3 * pixel_m)


@pytest.mark.parametrize("pixel_m, pixels_away, found", [
    (10, 8, True), (10, 12, False), (60, 1, True), (60, 3, False),
])
def test_source_reach_uses_the_pixel_size(pixel_m, pixels_away, found):
    signal = noise_map()
    start = SOURCE[1] + pixels_away
    signal[90:111, 90:start] = 0  # no noise that would join the plume to the source
    signal[95:106, start:start + 40] -= 0.1
    p = find_plume(signal, pixel_m=pixel_m, source=SOURCE)
    assert p.pixels > 400 if found else p.pixels < 20


def test_distances_near_the_source_use_the_pixel_size():
    signal = noise_map()
    plain = find_plume(signal, pixel_m=10, source=SOURCE)
    lifted = signal.copy()
    lifted[(distance() > 25) & (distance() <= 50)] += 0.02  # 250 to 500 m with 10 m pixels
    assert find_plume(lifted, pixel_m=10, source=SOURCE).hidden_drop > plain.hidden_drop + 0.01
    signal[(distance() > 5) & (distance() <= 50)] = np.nan  # 50 to 500 m
    p = find_plume(signal, pixel_m=10, source=SOURCE)
    assert p.masked_near_source == pytest.approx(0.99, abs=0.005)
    assert p.masked_at_source == pytest.approx(0.74, abs=0.02)


def test_default_source_is_the_map_centre():
    signal = noise_map()[:, :151]
    signal[95:106, 75:100] -= 0.1
    p = find_plume(signal)
    centre = find_plume(signal, source=(99.5, 75))
    assert p.pixels > 200
    assert (p.length_m, p.bearing) == (centre.length_m, centre.bearing)


def test_strength_is_measured_from_the_map_median():
    signal = noise_map()
    signal[95:106, 100:130] -= 0.1
    p = find_plume(signal, source=SOURCE)
    shifted = find_plume(signal + 0.05, source=SOURCE)
    assert p.strength < -3
    assert shifted.strength == pytest.approx(p.strength)


def test_strength_uses_the_unfiltered_signal():
    signal = noise_map()
    signal[95:106, 100:130] -= 0.1
    plain = find_plume(signal, source=SOURCE)
    signal[100, 115] -= 1  # one very low pixel, which the median filter removes
    p = find_plume(signal, source=SOURCE)
    assert (p.mask == plain.mask).all()
    assert p.strength - plain.strength == pytest.approx(-1 / p.pixels / p.noise, rel=0.05)


@pytest.mark.parametrize("signal", [
    np.empty((0, 0)),
    np.full((50, 50), np.nan),
    np.zeros((50, 50)),  # identical scenes: noise cannot be measured
    np.zeros(50),
])
def test_unusable_signal_raises(signal):
    with pytest.raises(ValueError):
        find_plume(signal)


def test_all_bad_scene_gets_no_verdict():
    day = scene(1)
    day.bad[:] = True
    with pytest.raises(ValueError):
        find_plume(methane_signal(day, scene(2)))


@pytest.mark.parametrize("pixel_m", [0, -20, np.nan, np.inf])
def test_impossible_pixel_size_raises(pixel_m):
    with pytest.raises(ValueError, match="pixel_m must be a positive number"):
        find_plume(noise_map(), pixel_m=pixel_m)


def test_source_outside_map_raises():
    with pytest.raises(ValueError):
        find_plume(noise_map(), source=(500, 500))


def test_source_may_be_on_the_last_pixel_but_not_past_it():
    signal = noise_map()[:, :151]
    find_plume(signal, source=(199, 150))
    for source in [(200, 150), (199, 151)]:
        with pytest.raises(ValueError, match="outside the map"):
            find_plume(signal, source=source)


@pytest.mark.parametrize("pixels, strength, near, at, whole, hidden, verdict", [
    (200, -1.0, 0.30, 0.30, 0.50, 0.0, "leaking"),
    (199, -4.0, 0.0, 0.0, 0.0, 0.0, "unclear"),
    (19, -2.9, 0.0, 0.0, 0.0, 0.0, "no_leak_seen"),
    (19, -3.0, 0.0, 0.0, 0.0, 0.0, "unclear"),
    (20, -1.0, 0.0, 0.0, 0.0, 0.0, "unclear"),
    (500, -5.0, 0.31, 0.0, 0.0, 0.0, "unclear"),
    (500, -5.0, 0.0, 0.31, 0.0, 0.0, "unclear"),
    (0, 0.0, 0.0, 0.31, 0.0, 0.0, "unclear"),
    (0, 0.0, 0.0, 0.0, 0.51, 0.0, "unclear"),
    (1000, -5.0, 0.0, 0.0, 0.0, 0.0, "leaking"),  # 10% of the map
    (1001, -5.0, 0.0, 0.0, 0.0, 0.0, "unclear"),
    (0, 0.0, 0.0, 0.0, 0.0, 0.0149, "no_leak_seen"),
    (0, 0.0, 0.0, 0.0, 0.0, 0.0151, "unclear"),
    (200, -3.5, 0.0, 0.0, 0.0, 0.05, "leaking"),  # a plume that shows is not hidden
])
def test_judge_limits(pixels, strength, near, at, whole, hidden, verdict):
    mask = np.arange(10_000).reshape(100, 100) < pixels
    p = Plume(pixels, 0.0, strength, None, 0.01, mask, whole, near, at, hidden)
    assert judge(p) == verdict


@pytest.mark.network
@pytest.mark.parametrize("day, clean, verdict", [
    ("2019-11-20", "2019-10-06", "leaking"), ("2019-10-31", "2019-10-06", "leaking"),
    ("2019-11-20", "2019-10-04", "leaking"), ("2019-10-31", "2019-10-04", "leaking"),
    ("2019-12-05", "2019-10-06", "leaking"), ("2019-12-05", "2019-10-04", "leaking"),
    ("2019-09-01", "2019-10-06", "no_leak_seen"), ("2020-10-20", "2019-10-06", "no_leak_seen"),
])
def test_real_days_at_a_known_leak(day, clean, verdict):
    place = 31.6585, 5.9053
    signal = methane_signal(load_scene(*place, day), load_scene(*place, clean))
    assert judge(find_plume(signal)) == verdict
