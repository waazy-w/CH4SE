"""Offline tests with made-up scenes."""

import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest

from ch4se.outline import CIRCLE_MARGIN, Outline, _circle, find_outline, leak_picture
from ch4se.wind import Wind

SIZE = 300                   # 6 km, so 2.4 km from the centre is still on the map
NORTH = Wind(0, 5, 5, 0)     # towards the top of the map
PLUME = np.s_[110:150, 146:154]  # from the source 800 m to the north


def scene(number, plume=None, drop=0.9):
    """Textured ground with sensor noise, number days after 1 June."""
    ground = np.random.default_rng(0).uniform(0.3, 0.5, (SIZE, SIZE))
    rng = np.random.default_rng(number)
    b11 = ground * (1 + rng.normal(0, 0.01, ground.shape))
    b12 = 0.9 * ground * (1 + rng.normal(0, 0.01, ground.shape))
    if plume is not None:
        b12[plume] *= drop
    return SimpleNamespace(day=str(dt.date(2024, 6, 1) + dt.timedelta(number)), tile="31SGR",
                           b11=b11, b12=b12, bad=np.zeros(ground.shape, bool))


def clear_days(numbers=(1, 2, 3, 4, 5, 6)):
    return [scene(n) for n in numbers]


def box(where):
    mask = np.zeros((SIZE, SIZE), bool)
    mask[where] = True
    return mask


def no_outline(outline, reason):
    assert reason in outline.why
    assert all(value is None for name, value in vars(outline).items() if name != "why")


def test_finds_the_planted_plume_and_its_numbers():
    outline = find_outline(scene(0, PLUME), clear_days(), NORTH)
    assert outline.why == ""
    assert (outline.mask & box(PLUME)).sum() > 0.97 * 320
    assert not (outline.mask & ~box(np.s_[107:153, 143:157])).any()
    assert outline.pixels == outline.mask.sum()
    assert outline.centre == pytest.approx((129.5, 149.5), abs=1)
    assert outline.radius == pytest.approx(1.18 * np.hypot(20.5, 4.5), abs=1.5)
    assert outline.length_m == pytest.approx(40 * np.hypot(20.5, 4.5), abs=50)
    assert outline.distance_m == pytest.approx(20 * np.hypot(.5, .5))
    assert outline.mean_strength == pytest.approx(outline.strength[outline.mask].mean())
    assert outline.strength[outline.mask].min() > 2.2
    assert outline.cut_off is False


def test_strength_is_in_noise_units():
    outline = find_outline(scene(0, PLUME), clear_days(), NORTH)
    around = outline.strength[75:225, 75:225]
    assert 1.4826 * np.median(abs(around - np.median(around))) == pytest.approx(1)


@pytest.mark.parametrize("seed", range(20, 26))
def test_a_day_without_a_plume_gets_no_circle(seed):
    no_outline(find_outline(scene(seed), clear_days(), NORTH), "no signal at the source")


def test_a_darker_day_gives_the_same_outline():
    day = scene(0, PLUME)
    expected = find_outline(day, clear_days(), NORTH).mask
    day.b11 *= 0.6
    day.b12 *= 0.7
    np.testing.assert_array_equal(find_outline(day, clear_days(), NORTH).mask, expected)


def test_takes_the_patch_nearest_the_source_not_the_biggest():
    day = scene(0, np.s_[151:158, 146:154])   # 2 pixels below the source
    day.b12[110:146, 140:160] *= 0.9          # larger, 4 pixels above it
    day.b12[40:100, 120:180] *= 0.9           # largest, far away
    outline = find_outline(day, clear_days(), NORTH)
    assert outline.mask[154, 150]
    assert not outline.mask[:146].any()


@pytest.mark.parametrize("gap, found", [(4, True), (10, False)])
def test_a_patch_must_come_within_100_m_of_the_source(gap, found):
    end = 150 - gap
    outline = find_outline(scene(0, np.s_[end - 40:end, 146:154]), clear_days(), NORTH)
    assert (outline.why == "") is found


@pytest.mark.parametrize("size, found", [(1, False), (4, True)])
def test_a_speck_gets_no_circle(size, found):
    outline = find_outline(scene(0, np.s_[147:147 + size, 147:147 + size]), clear_days(), NORTH)
    assert (outline.why == "") is found


@pytest.mark.parametrize("bearing, plume", [
    (0, np.s_[70:150, 146:154]), (90, np.s_[146:154, 150:230]),
    (180, np.s_[150:230, 146:154]), (270, np.s_[146:154, 70:150])])
def test_far_from_the_source_only_downwind_counts(bearing, plume):
    day = scene(0, plume)
    downwind = find_outline(day, clear_days(), Wind(0, 0, 5, bearing))
    assert downwind.length_m == pytest.approx(1600, abs=80)
    # The smoothing and the width of the plume add up to 100 m to the 600 m.
    upwind = find_outline(day, clear_days(), Wind(0, 0, 5, (bearing + 180) % 360))
    assert 580 < upwind.length_m < 700
    aside = find_outline(day, clear_days(), Wind(0, 0, 5, (bearing + 30) % 360))
    assert aside.length_m == pytest.approx(downwind.length_m)
    beside = find_outline(day, clear_days(), Wind(0, 0, 5, (bearing + 55) % 360))
    assert 580 < beside.length_m < 700


def test_stops_at_2400_m_and_says_so():
    outline = find_outline(scene(0, np.s_[10:150, 146:154]), clear_days(), NORTH)
    assert outline.length_m == pytest.approx(2400, abs=40)
    assert outline.cut_off is True


def test_changed_ground_gets_no_circle():
    day = scene(0)
    day.b11[PLUME] *= 1.1  # B12/B11 falls as under a plume, but methane leaves B11 alone
    no_outline(find_outline(day, clear_days(), NORTH), "ground itself changed")
    day = scene(0)
    day.b11[PLUME] *= 0.9  # and a wet patch darkens both bands, B12 more
    day.b12[PLUME] *= 0.8
    no_outline(find_outline(day, clear_days(), NORTH), "ground itself changed")


@pytest.mark.parametrize("hide", [
    np.s_[:, :],             # everything
    np.s_[133:167, 133:167],  # 46 % of the ground within 500 m of the source
    np.s_[:, 172:],          # 32 % within 1.5 km, but only 4 % within 500 m
])
@pytest.mark.parametrize("how", ["cloud", "missing", "one band", "dark", "infinite"])
def test_hidden_ground_gives_a_reason_not_a_circle(hide, how):
    day = scene(0, PLUME)
    if how == "cloud":
        day.bad[hide] = True
    elif how == "missing":
        day.b11[hide] = day.b12[hide] = np.nan
    elif how == "one band":
        day.b12[hide] = np.nan
    elif how == "dark":
        day.b11[hide] = 0
    else:
        day.b11[hide] = np.inf
    no_outline(find_outline(day, clear_days(), NORTH), "near the source is hidden")


@pytest.mark.parametrize("rows, found", [(2, True), (8, False)])
def test_little_of_the_patch_may_be_marked_as_cloud(rows, found):
    day = scene(0, PLUME)
    day.bad[120:120 + rows] = True
    outline = find_outline(day, clear_days(), NORTH)
    assert (outline.why == "") is found
    if not found:
        no_outline(outline, "under cloud or missing")
    else:
        assert outline.cut_off is False


@pytest.mark.parametrize("where", ["day", "clear day"])
def test_missing_ground_beside_the_patch_cuts_it_off(where):
    day, clear = scene(0, PLUME), clear_days()
    (day if where == "day" else clear[2]).b12[112:120, 140:160] = np.nan
    outline = find_outline(day, clear, NORTH)
    assert outline.cut_off is True
    assert outline.mask[122:148, 148:152].all()
    assert not outline.mask[:116].any()


def test_a_few_missing_pixels_elsewhere_change_nothing():
    day, clear = scene(0, PLUME), clear_days()
    expected = find_outline(day, clear, NORTH)
    day.b11[200, 200] = clear[0].b12[210, 90] = np.nan
    outline = find_outline(day, clear, NORTH)
    assert outline.pixels == pytest.approx(expected.pixels, abs=3)
    assert outline.cut_off is False


def test_needs_six_clear_days():
    day = scene(0, PLUME)
    no_outline(find_outline(day, [], NORTH), "only 0 clear days")
    no_outline(find_outline(day, clear_days(range(1, 6)), NORTH), "only 5 clear days")
    cloudy = scene(7)
    cloudy.bad[120:150, 120:150] = True  # 4 % of the ground around the source
    no_outline(find_outline(day, [*clear_days(range(1, 6)), cloudy], NORTH), "only 5 clear days")


def test_cloudy_days_are_left_out_of_the_comparison():
    day = scene(20, PLUME)
    cloudy = [scene(n, PLUME) for n in (17, 18, 19, 21)]  # would hide the plume
    for other in cloudy:
        other.bad[120:150, 120:150] = True
    outline = find_outline(day, [*cloudy, *clear_days()], NORTH)
    np.testing.assert_array_equal(outline.mask, find_outline(day, clear_days(), NORTH).mask)


@pytest.mark.parametrize("plume_on, found", [(range(60, 70), True), (range(21, 26), False)])
def test_compares_with_the_clear_days_nearest_in_time(plume_on, found):
    others = [scene(n, PLUME) for n in plume_on]
    far = clear_days(range(100, 110)) if not found else clear_days(range(14, 20))
    assert (find_outline(scene(20, PLUME), [*others, *far], NORTH).why == "") is found


@pytest.mark.parametrize("wind, reason", [
    (None, "not known"), (Wind(0, 0, 0, 0), "calm"), (Wind(0, 0.4, 0.4, 0), "calm")])
def test_no_or_calm_wind_gives_a_reason(wind, reason):
    no_outline(find_outline(scene(0, PLUME), clear_days(), wind), reason)


@pytest.mark.parametrize("speed, bearing", [
    (np.nan, 0), (5, np.nan), (-1, 0), (np.inf, 0), (5, -1), (5, 361)])
def test_impossible_wind_is_refused(speed, bearing):
    with pytest.raises(ValueError, match="wind"):
        find_outline(scene(0, PLUME), clear_days(), Wind(0, 0, speed, bearing))


def test_source_need_not_be_the_centre():
    day = scene(0, np.s_[130:170, 196:204])
    outline = find_outline(day, clear_days(), NORTH, source=(170, 200))
    assert outline.centre == pytest.approx((149.5, 199.5), abs=1)
    no_outline(find_outline(day, clear_days(), NORTH), "no signal at the source")


def test_a_source_at_the_edge_gives_a_reason():
    day = scene(0, np.s_[2:42, 146:154])
    no_outline(find_outline(day, clear_days(), Wind(0, 0, 5, 180), source=(2, 150)), "off the map")


def test_a_plume_cut_by_the_edge_gives_a_reason():
    day = scene(0, np.s_[0:60, 146:154])
    no_outline(find_outline(day, clear_days(), NORTH, source=(60, 150)), "runs off the map")


@pytest.mark.parametrize("source", [(-1, 5), (5, SIZE), (np.nan, 5)])
def test_source_outside_the_map_is_refused(source):
    with pytest.raises(ValueError, match="outside the map"):
        find_outline(scene(0, PLUME), clear_days(), NORTH, source)


def test_scenes_that_do_not_belong_together_are_refused():
    day, clear = scene(0, PLUME), clear_days()
    for band in ("b11", "b12", "bad"):
        small = scene(7)
        setattr(small, band, getattr(small, band)[1:])
        with pytest.raises(ValueError, match="one shape"):
            find_outline(day, [*clear, small], NORTH)
    other = scene(7)
    other.tile = "31SGS"
    with pytest.raises(ValueError, match="different tiles"):
        find_outline(day, [*clear, other], NORTH)
    with pytest.raises(ValueError, match="another day"):
        find_outline(day, [*clear, day], NORTH)
    with pytest.raises(ValueError, match="another day"):
        find_outline(day, [*clear, clear[0]], NORTH)


def test_scenes_without_noise_are_refused():
    scenes = [scene(n) for n in range(7)]
    for s in scenes:
        s.b11[:] = s.b12[:] = 0.5
    with pytest.raises(ValueError, match="no variation"):
        find_outline(scenes[0], scenes[1:], NORTH)


def test_the_circle_is_the_smallest_around_all_pixels():
    triangle = np.array([(0, 0), (0, 60), (60 * np.sqrt(0.75), 30)])
    centre, radius = _circle(triangle)
    assert radius == pytest.approx(60 / np.sqrt(3), rel=0.005)
    assert centre == pytest.approx((60 / np.sqrt(12), 30), abs=0.2)
    day = scene(0, np.s_[110:150, 146:154])
    day.b12[110:118, 120:146] *= 0.9  # bent, so its middle is not the circle's
    outline = find_outline(day, clear_days(), NORTH)
    away = np.hypot(*(np.argwhere(outline.mask) - outline.centre).T)
    assert away.max() * CIRCLE_MARGIN == pytest.approx(outline.radius)


def photo():
    return np.random.default_rng(1).integers(40, 255, (2 * SIZE, 2 * SIZE, 3), dtype=np.uint8)


def test_the_picture_is_dark_and_glows_inside_the_outline():
    outline = find_outline(scene(0, PLUME), clear_days(), NORTH)
    rgb = photo()
    before = rgb.copy()
    picture = leak_picture(rgb, outline)
    np.testing.assert_array_equal(rgb, before)
    assert picture.dtype == np.uint8 and picture.shape == rgb.shape
    near = np.zeros(rgb.shape[:2], bool)
    near[204:316, 276:324] = True
    grey = rgb.mean(axis=2, keepdims=True)
    np.testing.assert_allclose(picture[~near], (0.225 * rgb + 0.275 * grey)[~near], atol=0.51)
    glowing = picture[226:294, 296:304].astype(int)
    assert (glowing[..., 0] > 200).all()
    assert (glowing[..., 0] - glowing[..., 2]).min() > 40


def test_the_glow_lies_on_the_right_photo_pixels():
    mask = box(np.s_[60:80, 220:230])
    outline = Outline(mask=mask, strength=np.full(mask.shape, 6.0))
    glow = leak_picture(np.zeros((2 * SIZE, 2 * SIZE, 3), np.uint8), outline)[..., 0] > 100
    assert glow[120:160, 440:460].mean() > 0.98
    for axis, middle in enumerate((139.5, 449.5)):
        assert np.nonzero(glow)[axis].mean() == pytest.approx(middle, abs=0.05)


def test_the_picture_refuses_what_does_not_fit():
    outline = find_outline(scene(0, PLUME), clear_days(), NORTH)
    for wrong in (photo()[::2, ::2], photo()[..., 0], photo() / 255, photo()[:-1]):
        with pytest.raises(ValueError, match="photo"):
            leak_picture(wrong, outline)
    with pytest.raises(ValueError, match="no signal"):
        leak_picture(photo(), find_outline(scene(9), clear_days(), NORTH))
