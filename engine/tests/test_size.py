"""Offline tests of the leak size.

Most use a stand-in converter that keeps the numbers simple: a signal of -0.1
is 1000 ppb of methane, and its table ends at -0.3. The last ones use the real converter and are skipped
without marss2l.
"""

import dataclasses
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ch4se import size


def stand_in(ratio):
    assert ((ratio >= 0.7) & (ratio <= 1)).all(), "outside the table"
    return (1 - ratio) * 10000


@pytest.fixture
def simple(monkeypatch):
    """Uses the stand-in, and lists what it was made for."""
    made_for = []

    def converter(*scene):
        made_for.append(scene)
        return stand_in, -0.3

    monkeypatch.setattr(size, "_converter", converter)
    return made_for


def plume():
    """A clean 200 x 200 map but for 10 x 20 pixels of 1000 ppb methane."""
    signal = np.zeros((200, 200))
    mask = np.zeros((200, 200), dtype=bool)
    mask[50:60, 80:100] = True
    signal[mask] = -0.1
    return signal, mask


def run(signal, mask, wind=3.0, satellite="S2A", sun=40, view=5):
    return size.leak_size(signal, mask, wind, satellite, sun, view)


def test_matches_a_sum_done_by_hand(simple):
    # kg per m2 and ppb: 1e-9 * 101325 / (9.80665 * 0.0289647) * 0.016043
    #                    = 5.7229e-6
    # IME  = 1000 ppb * 5.7229e-6 * 200 pixels * 400 m2 = 457.83 kg
    # L    = sqrt(200 * 400 m2) = 282.84 m
    # Ueff = 0.33 * 3 m/s + 0.45 = 1.44 m/s
    # Q    = 1.44 * 457.83 / 282.84 * 3600 = 8391 kg/h = 8.391 t/h
    # Errors, t/h:
    #   wind      8.391 * 0.33 * 2.5 / 1.44 = 4.807
    #   edge      8 x 18 pixels hold 329.64 kg and L = 240 m: Q = 7.120,
    #             so 1.271 off (12 x 22 pixels is only 1.088 off)
    #   method    0.17 + 0.12 * 8.391 = 1.177
    #   clean day 0.20 * 8.391 = 1.678
    #   map noise 0
    # total = sqrt(4.807^2 + 1.271^2 + 1.177^2 + 1.678^2) = 5.378
    result = run(*plume())
    assert result.errors == pytest.approx({
        "wind": 4.807, "map noise": 0, "plume edge": 1.271,
        "method": 1.177, "clean day": 1.678}, abs=1e-3)
    assert (result.tonnes_low, result.tonnes_per_hour,
            result.tonnes_high) == (3.0, 8.4, 13.8)  # 8.391 -+ 5.378
    assert result.why == ""
    assert simple == [("S2A", 40, 5)]  # satellite, sun and view, in order


def test_every_number_comes_with_the_caution(simple):
    result = run(*plume())
    assert "dark patch of ground can look like methane" in result.caution
    assert "range does not cover" in result.caution
    assert "person must check the picture" in result.caution
    assert dataclasses.asdict(result)["caution"] == result.caution
    assert result.caution in repr(result)


def test_a_number_cannot_lose_its_caution(simple):
    result = run(*plume())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.caution = ""
    with pytest.raises(TypeError):
        size.Size(8.4, 3.0, 13.8, caution="")
    with pytest.raises(ValueError):
        dataclasses.replace(result, caution="")
    assert dataclasses.replace(result, why="x").caution == size.CAUTION
    for numbers in (0.0, None, None), (None, 3.0, None), (None, None, 13.8):
        assert size.Size(*numbers).caution == size.CAUTION


def test_no_size_needs_no_caution(simple):
    result = run(*plume(), wind=0)
    assert result.why
    assert result.caution == ""


@pytest.mark.parametrize("elsewhere", [-0.01, 0.01])
def test_a_noisy_or_tilted_map_widens_the_range(simple, elsewhere):
    signal, mask = plume()
    signal[~mask] = elsewhere  # 100 ppb, a tenth of the plume
    result = run(signal, mask)
    assert result.errors["map noise"] == pytest.approx(0.8391, abs=1e-3)


@pytest.mark.parametrize("unseen", [np.nan, -np.inf])
def test_unseen_places_do_not_pass_for_clean_ones(simple, unseen):
    signal, mask = plume()
    signal[~mask] = -0.01
    signal[100:] = unseen
    assert run(signal, mask).errors["map noise"] == pytest.approx(
        0.8391, abs=1e-3)


@pytest.mark.parametrize("row, col", [(190, 0), (0, 180)])
def test_noise_at_the_far_edges_of_the_map_counts(simple, row, col):
    signal, mask = plume()
    signal[row:row + 10, col:col + 20] = -0.1  # as much methane as the plume
    # in 1 of 199 places: 20 x 10 of them, less the plume's own
    assert run(signal, mask).errors["map noise"] == pytest.approx(
        8.391 * (1 / 199) ** 0.5, abs=1e-3)


def test_noise_is_measured_with_the_plumes_own_shape(simple):
    signal, mask = plume()
    notch = np.zeros_like(mask)
    for top in range(0, 200, 10):  # the places lie in a 10 x 20 grid
        for left in range(0, 200, 20):
            notch[top:top + 5, left + 10:left + 20] = True
    here = mask & notch
    mask[here] = False  # the plume is now L shaped
    signal[notch] = -0.1  # methane only where the L has its notch
    signal[here] = 0
    result = run(signal, mask)
    assert result.tonnes_per_hour > 0
    assert result.errors["map noise"] == 0


def test_methane_just_outside_the_mask_widens_the_edge_error(simple):
    signal, mask = plume()
    signal[49:61, 79:101] = -0.2
    signal[mask] = -0.1
    result = run(signal, mask)
    # 12 x 22 pixels: the plume's 200 loads of 1000 ppb and 64 of 2000 ppb
    # around it make 328 loads, over L = 324.96 m.
    assert result.errors["plume edge"] == pytest.approx(
        8.391 * (328 / 200 * 282.84 / 324.96 - 1), abs=1e-2)


def test_an_unseen_pixel_beside_the_plume_is_skipped(simple):
    signal, mask = plume()
    signal[49, 90] = np.nan
    assert run(signal, mask).tonnes_per_hour == 8.4


def test_a_bright_pixel_in_the_plume_counts_as_negative_methane(simple):
    signal, mask = plume()
    signal[55, 90:100] = 0.1  # 10 of 200 pixels: 180 loads are left
    assert run(signal, mask).errors["clean day"] == pytest.approx(
        0.2 * 8.391 * 180 / 200, abs=1e-3)


@pytest.mark.parametrize("dark", [-0.31, -0.9])
def test_pixels_past_the_table_count_as_its_end(simple, dark):
    signal, mask = plume()
    signal[55, 90:93] = dark  # 9 of 206 loads of 1000 ppb: 4.4 %
    signal[:20] = dark  # and outside the plume
    assert run(signal, mask).errors["clean day"] == pytest.approx(
        0.2 * 8.391 * 206 / 200, abs=1e-3)


def test_too_much_methane_past_the_table_gives_no_size(simple):
    signal, mask = plume()
    signal[55, 90:94] = -0.31  # 12 of 208 loads of 1000 ppb
    result = run(signal, mask)
    assert "6% of the methane is in pixels too dark" in result.why
    assert result.tonnes_per_hour is None
    signal[55, 90:94] = -0.3  # the very end is still in the table
    assert run(signal, mask).why == ""


@pytest.mark.parametrize("rows, cols", [(50, 0), (50, 180), (0, 80), (190, 80)])
def test_a_plume_at_the_edge_of_the_map_has_no_size(simple, rows, cols):
    signal, mask = plume()
    moved = (rows - 50, cols - 80)
    result = run(np.roll(signal, moved, (0, 1)), np.roll(mask, moved, (0, 1)))
    assert "edge of the map" in result.why
    assert result.tonnes_per_hour is None


def test_a_plume_just_inside_the_map_has_a_size(simple):
    signal, mask = plume()
    moved = (-49, -79)
    assert run(np.roll(signal, moved, (0, 1)),
               np.roll(mask, moved, (0, 1))).tonnes_per_hour == 8.4


def test_a_larger_unseen_patch_touching_the_plume_gives_no_size(simple):
    signal, mask = plume()
    signal[40:50, 79] = np.nan  # touches a corner: 10 pixels, 5 % of 200
    assert run(signal, mask).tonnes_per_hour == 8.4
    signal[39, 79] = np.nan
    result = run(signal, mask)
    assert "unseen ground touches" in result.why
    assert result.tonnes_per_hour is None


@pytest.mark.parametrize("row, col, down, right", [
    (49, 79, -1, -1), (49, 100, -1, 1), (60, 79, 1, -1), (60, 100, 1, 1)])
def test_an_unseen_patch_touching_only_diagonally_counts(
        simple, row, col, down, right):
    # A slanted line of single pixels that starts at a corner of the plume.
    signal, mask = plume()
    for step in range(10):  # 5 % of 200
        signal[row + step * down, col + step * right] = np.nan
    assert run(signal, mask).tonnes_per_hour == 8.4
    signal[row + 10 * down, col + 10 * right] = np.nan
    assert "unseen ground touches" in run(signal, mask).why


def change(signal, mask, what):
    if what == "empty":
        mask[:] = False
    elif what in ("nan", "inf"):
        signal[55, 90] = np.nan if what == "nan" else -np.inf
    elif what == "brighter":
        signal[mask] = 0.1
    elif what == "nothing":
        signal[mask] = 0
    elif what == "thin":
        mask[51:60] = False
    elif what == "few places":
        # Room for 9 places beside it, or for more if they could overlap.
        signal[:45] = signal[65:] = np.nan
    return signal, mask


@pytest.mark.parametrize("what, why", [
    ("empty", "mask is empty"),
    ("nan", "plume is unseen"),
    ("inf", "plume is unseen"),
    ("brighter", "no extra methane"),
    ("nothing", "no extra methane"),
    ("thin", "too thin"),
    ("few places", "only 9 places"),
])
def test_says_why_there_is_no_size(simple, what, why):
    result = run(*change(*plume(), what))
    assert why in result.why
    assert (result.tonnes_low, result.tonnes_per_hour,
            result.tonnes_high) == (None, None, None)


def test_ten_places_are_just_enough(simple):
    signal, mask = change(*plume(), "few places")  # 9 places
    signal[40:50, :20] = 0  # and one more
    assert run(signal, mask).tonnes_per_hour == 8.4


def test_a_leak_lost_in_the_noise_has_no_size(simple):
    signal, mask = plume()
    signal[:] = -0.01
    signal[mask] = -0.005
    result = run(signal, mask)
    assert "as large as the leak" in result.why
    assert result.tonnes_per_hour is None
    assert result.errors["map noise"] > 0


def test_a_low_end_that_rounds_to_zero_gives_no_size(simple):
    signal, mask = plume()
    signal[mask] = -0.0038
    result = run(signal, mask)
    low = result.errors["clean day"] / 0.2 - np.hypot.reduce(
        list(result.errors.values()))
    assert 0 < low < 0.05  # above zero, but shown as 0.0
    assert "as large as the leak" in result.why
    assert result.tonnes_low is None


@pytest.mark.parametrize("wind", [0, 0.8, 1.96, 1.999])
def test_light_wind_gives_no_size(simple, wind):
    result = run(*plume(), wind=wind)
    assert result.why == "the wind is too light: below 2.0 m/s"
    assert result.tonnes_per_hour is None


def test_the_lightest_wind_that_counts(simple):
    assert run(*plume(), wind=2.0).tonnes_per_hour is not None


def test_a_hurricane_gives_no_size(simple):
    assert "too strong" in run(*plume(), wind=32.7).why
    assert run(*plume(), wind=np.float32(32.6)).tonnes_per_hour is not None


@pytest.mark.parametrize("sun, view", [(70.5, 0), (85, 5), (60, 60), (5, 75)])
def test_light_paths_longer_than_the_table_give_no_size(simple, sun, view):
    result = run(*plume(), sun=sun, view=view)
    assert "sun is too low" in result.why
    assert result.tonnes_per_hour is None


def test_the_lowest_sun_that_counts(simple):
    assert run(*plume(), sun=69, view=10).tonnes_per_hour is not None


@pytest.mark.parametrize("name, bad", [
    ("wind_speed", {"wind": -1}),
    ("wind_speed", {"wind": float("nan")}),
    ("wind_speed", {"wind": float("inf")}),
    ("wind_speed", {"wind": None}),
    ("wind_speed", {"wind": "3"}),
    ("wind_speed", {"wind": True}),
    ("wind_speed", {"wind": np.array([3.0])}),
    ("satellite", {"satellite": "L8"}),
    ("satellite", {"satellite": None}),
    ("sun_zenith", {"sun": None}),
    ("view_zenith", {"view": "5"}),
    ("sun_zenith", {"sun": 90}),
    ("sun_zenith", {"sun": -1}),
    ("view_zenith", {"view": float("nan")}),
])
def test_bad_numbers_are_refused(simple, name, bad):
    with pytest.raises(ValueError, match=name):
        run(*plume(), **bad)


@pytest.mark.parametrize("signal, mask", [
    (np.zeros((200, 200)), np.zeros((200, 100), dtype=bool)),
    (np.zeros(200), np.zeros(200, dtype=bool)),
    (np.zeros((200, 200)), np.zeros((200, 200), dtype=int)),
])
def test_bad_maps_are_refused(simple, signal, mask):
    with pytest.raises(ValueError, match="one shape"):
        run(signal, mask)


def test_masked_arrays_are_refused(simple):
    signal, mask = plume()
    with pytest.raises(ValueError, match="masked"):
        run(np.ma.masked_less(signal, -0.05), mask)
    with pytest.raises(ValueError, match="masked"):
        run(signal, np.ma.masked_array(mask, ~mask))


def test_without_marss2l_it_loads_and_says_what_to_install():
    code = """
import sys
sys.modules["marss2l"] = None  # as if not installed
import numpy as np
from ch4se import size
size.leak_size(np.zeros((9, 9)), np.zeros((9, 9), bool), 3, "S2A", 40, 5)
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, cwd=Path(__file__).parents[1])
    assert "ImportError: leak size needs marss2l" in done.stderr
    assert "pip install -r requirements-size.txt" in done.stderr


def test_asks_marss2l_about_the_right_satellite_and_angles(monkeypatch):
    scene = ("S2B", 48, 10)

    class Table:
        background_concentration = 1800

        def air_mass_factor(self, sun, view):
            assert (sun, view) == scene[1:]
            return 2.5

        def f_ch4_mr(self, path):
            assert path == 2.5
            return np.array([1300, 8300])

        def transmittance_B12_B11(self, satellite, sun, view, ppb):
            assert (satellite, sun, view) == scene
            assert list(ppb) == [6500]
            return np.array([0.72]), np.array([0.8])

        def deltach4_from_ratio_transmittance(self, satellite, sun, view,
                                              ratio):
            assert (satellite, sun, view) == scene
            return ratio * 2

    part = SimpleNamespace(TransmittanceCH4InterpolationFromDict=Table)
    package = SimpleNamespace(transmittance_to_ch4=part)
    monkeypatch.setitem(sys.modules, "marss2l", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "marss2l.mars_sentinel2", package)
    convert, strongest = size._converter(*scene)
    assert strongest == pytest.approx(0.72 / 0.8 - 1)
    assert convert(3) == 6


@pytest.fixture
def real():
    return pytest.importorskip("marss2l.mars_sentinel2.transmittance_to_ch4")


def test_knows_where_the_real_table_ends(real):
    convert, strongest = size._converter("S2A", 48.2, 9.9)
    assert strongest == pytest.approx(-0.105, abs=0.002)
    # The last entry of marss2l's table. One step further is made up.
    assert convert(np.array([1 + strongest])) == pytest.approx(6478, abs=5)
    for other in ("S2B", 48.2, 9.9), ("S2A", 20, 9.9), ("S2A", 48.2, 40):
        assert abs(size._converter(*other)[1] - strongest) > 0.002
    table = real.TransmittanceCH4InterpolationFromDict()
    assert size.LONGEST_PATH <= table.amf_arr_max


@pytest.mark.parametrize("side, sized", [(1, True), (3, False)])
def test_dark_ground_does_not_make_a_large_size(real, side, sized):
    signal, mask = plume()
    signal[mask] = -0.05
    honest = run(signal, mask).tonnes_per_hour
    signal[54:54 + side, 90:90 + side] = -0.6
    result = run(signal, mask)
    if sized:
        assert result.tonnes_low < honest < result.tonnes_high
    else:
        assert "too dark" in result.why


def test_gets_a_planted_leak_back(real):
    # Find the signal the converter reads as 1500 ppb, then hide it in noise.
    convert, strongest = size._converter("S2A", 40, 5)
    ratios = np.linspace(1 + strongest, 1, 2001)
    wanted = np.interp(1500, convert(ratios)[::-1], ratios[::-1]) - 1
    mask = np.zeros((300, 300), dtype=bool)
    mask[100:120, 100:130] = True
    signal = np.random.default_rng(1).normal(0, 0.01, mask.shape)
    signal[mask] += wanted
    # 1500 ppb * 5.7229e-6 kg * 600 pixels * 400 m2 = 2060 kg over 489.9 m,
    # with Ueff = 0.33 * 4 + 0.45 = 1.77 m/s: 26.8 t/h
    planted = 1.77 * 2060.3 / 489.9 * 3.6
    result = run(signal, mask, wind=4)
    assert result.tonnes_low < planted < result.tonnes_high
    assert result.tonnes_per_hour == pytest.approx(planted, rel=0.05)
    assert result.errors["map noise"] > 0


def test_the_satellite_and_the_angles_change_the_size(real):
    signal, mask = plume()
    signal /= 2  # inside every table

    def q(**scene):
        return run(signal, mask, **scene).tonnes_per_hour

    # A longer light path meets more methane, so the same signal means less.
    assert 0 < q(sun=60) < q(sun=20)
    assert 0 < q(view=40) < q(view=5)
    assert q(satellite="S2B") != q(satellite="S2A")
