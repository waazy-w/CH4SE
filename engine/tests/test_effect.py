"""Offline tests of what a leak does to the climate.

The expected numbers are worked out by hand from the sources, not with the
constants in the code:

    1 tonne of fossil methane = 77.4 t of CO2 over 20 years, 28.1 over 100
    1 tonne of other methane  = 74.7 t of CO2 over 20 years, 25.3 over 100
    1 typical car             = 4.6 t of CO2 in a year
"""

import dataclasses
import json
import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from ch4se import effect
from ch4se.effect import Range, leak_effect, round_for_people, to_dict


def numbers(amount):
    return [amount.low, amount.middle, amount.high]


def near(*expected):
    return pytest.approx(list(expected), rel=1e-4)


def test_one_hour_matches_a_sum_done_by_hand():
    hour = leak_effect(4, 7, 10).if_it_keeps_leaking["hour"]
    assert numbers(hour.methane_tonnes) == near(4, 7, 10)
    # 4, 7 and 10 times 77.4, then divided by 4.6
    assert numbers(hour.over_20_years.co2_tonnes) == near(309.6, 541.8, 774)
    assert numbers(hour.over_20_years.cars_for_a_year) == near(
        67.304, 117.783, 168.261)
    # 4, 7 and 10 times 28.1, then divided by 4.6
    assert numbers(hour.over_100_years.co2_tonnes) == near(112.4, 196.7, 281)
    assert numbers(hour.over_100_years.cars_for_a_year) == near(
        24.435, 42.761, 61.087)


@pytest.mark.parametrize("name, methane, co2_20, cars_20, co2_100, cars_100", [
    # 24 hours: 7 * 24 = 168
    ("day", 168, 13003.2, 2826.78, 4720.8, 1026.26),
    # 720 hours: 7 * 720 = 5040
    ("days_30", 5040, 390096, 84803.5, 141624, 30787.8),
    # 8760 hours: 7 * 8760 = 61320
    ("year", 61320, 4746168, 1031776, 1723092, 374585),
])
def test_longer_times_match_sums_done_by_hand(name, methane, co2_20, cars_20,
                                              co2_100, cars_100):
    amounts = leak_effect(4, 7, 10).if_it_keeps_leaking[name]
    for amount, middle in (
            (amounts.methane_tonnes, methane),
            (amounts.over_20_years.co2_tonnes, co2_20),
            (amounts.over_20_years.cars_for_a_year, cars_20),
            (amounts.over_100_years.co2_tonnes, co2_100),
            (amounts.over_100_years.cars_for_a_year, cars_100)):
        # low and high are 4 and 10 tonnes per hour where the middle is 7
        assert numbers(amount) == near(middle * 4 / 7, middle, middle * 10 / 7)


def test_has_an_hour_a_day_30_days_and_a_year():
    result = leak_effect(4, 7, 10, days_seen=3, days_with_view=10)
    names = ["hour", "day", "days_30", "year"]
    assert list(result.if_it_keeps_leaking) == names
    assert list(result.if_only_on_the_share_of_days) == names


def test_methane_that_is_not_fossil_warms_a_little_less():
    result = leak_effect(4, 7, 10, fossil=False)
    hour = result.if_it_keeps_leaking["hour"]
    assert numbers(hour.over_20_years.co2_tonnes) == near(298.8, 522.9, 747)
    assert numbers(hour.over_100_years.co2_tonnes) == near(101.2, 177.1, 253)
    assert result.fossil is False
    assert leak_effect(4, 7, 10).fossil is True  # the default, and it shows


@pytest.mark.parametrize("fossil", [None, 0, 1, "False", "landfill", np.True_])
def test_fossil_must_be_true_or_false(fossil):
    with pytest.raises(ValueError, match="fossil"):
        leak_effect(4, 7, 10, fossil=fossil)


def test_says_in_words_what_the_numbers_leave_out():
    caution = leak_effect(4, 7, 10).caution
    assert "dark patch of ground can look like methane" in caution
    assert "person must check the picture" in caution
    assert "day, 30 days and a year are only true if the leak keeps" in caution
    assert "One picture cannot show that" in caution
    assert "covers only the size of the leak" in caution
    assert "not how unsure the warming figures are" in caution
    assert "77.4 plus or minus 24.3 tonnes of CO2 over 20 years" in caution
    assert "28.1 plus or minus 10.4 over 100 years" in caution
    assert "typical US car, with 4.6 tonnes of CO2" in caution
    assert "share of days" not in caution  # no days were given


def test_the_caution_names_the_figures_it_used():
    caution = leak_effect(4, 7, 10, fossil=False).caution
    assert "74.7 plus or minus 24.3 tonnes of CO2 over 20 years" in caution
    assert "25.3 plus or minus 10.4 over 100 years" in caution
    assert "77.4" not in caution and "28.1" not in caution


def test_numbers_cannot_lose_their_caution():
    result = leak_effect(4, 7, 10)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.caution = ""
    with pytest.raises(ValueError):
        dataclasses.replace(result, caution="")
    with pytest.raises(TypeError):
        effect.Effect(result.if_it_keeps_leaking, caution="")
    assert to_dict(result)["caution"] == result.caution
    assert to_dict(result, rounded=True)["caution"] == result.caution


def test_no_days_give_no_second_set():
    result = leak_effect(4, 7, 10)
    assert result.if_only_on_the_share_of_days is None
    assert result.share_of_days is None


def test_the_share_of_days_matches_a_sum_done_by_hand():
    # Wilson, 3 of 10 days, z = 1.96 and z^2 = 3.8415:
    # centre = (3 + 1.9207) / 13.8415 = 0.35551
    # half   = 1.96 * sqrt(3 * 7 / 10 + 0.9604) / 13.8415 = 0.24772
    result = leak_effect(4, 7, 10, days_seen=3, days_with_view=10)
    assert numbers(result.share_of_days) == pytest.approx(
        [0.10779, 0.3, 0.60322], abs=2e-5)
    year = result.if_only_on_the_share_of_days["year"]
    # 35040 * 0.10779, 61320 * 0.3 and 87600 * 0.60322
    assert numbers(year.methane_tonnes) == near(3777.0, 18396, 52842)
    # times 77.4, and times 28.1 / 4.6
    assert numbers(year.over_20_years.co2_tonnes) == near(
        292340, 1423850, 4089971)
    assert numbers(year.over_100_years.cars_for_a_year) == near(
        23072.5, 112376, 322796)


def test_the_first_set_does_not_change_when_days_are_given():
    with_days = leak_effect(4, 7, 10, days_seen=3, days_with_view=10)
    assert (with_days.if_it_keeps_leaking
            == leak_effect(4, 7, 10).if_it_keeps_leaking)


def test_one_of_one_day_is_not_a_certain_100_percent():
    # low = 1 / (1 + 3.8415)
    share = leak_effect(4, 7, 10, days_seen=1, days_with_view=1).share_of_days
    assert numbers(share) == pytest.approx([0.20655, 1, 1], abs=2e-5)
    # 20 of 20 days say more: 20 / (20 + 3.8415)
    share = leak_effect(4, 7, 10, days_seen=20, days_with_view=20).share_of_days
    assert numbers(share) == pytest.approx([0.83887, 1, 1], abs=2e-5)


def test_the_share_keeps_its_order_and_stays_between_0_and_1():
    for days in range(1, 150):
        for seen in range(1, days + 1):
            share = effect._share(seen, days)
            assert 0 < share.low < share.middle <= share.high <= 1
            assert share.middle == seen / days
            assert share.high > share.middle or seen == days


def test_the_second_set_says_what_it_assumes():
    caution = leak_effect(4, 7, 10, days_seen=3, days_with_view=10).caution
    assert "share of days with a clear view that showed the leak" in caution
    assert "fair sample" in caution
    assert "Wilson" in caution
    assert "range wide on purpose" in caution
    assert "One picture cannot show that" in caution  # the others stay


@pytest.mark.parametrize("seen, with_view", [
    (4, 3),
    (-1, 3),
    (-2, -1),
    (0, 0),
    (1, 0),
    (1, -1),
    (1.0, 3),
    (1, 3.0),
    (1.5, 3),
    (1, math.nan),
    (1, math.inf),
    ("1", 3),
    (1, "3"),
    (True, 3),
    (1, True),
    (Fraction(1), 3),
    (None, 3),
    (1, None),
])
@pytest.mark.parametrize("sizes", [(4, 7, 10), (None, None, None)])
def test_bad_days_are_refused_with_or_without_a_size(sizes, seen, with_view):
    with pytest.raises(ValueError, match="days_"):
        leak_effect(*sizes, days_seen=seen, days_with_view=with_view)


def test_a_size_contradicts_a_leak_never_seen():
    with pytest.raises(ValueError, match="seen on at least one day"):
        leak_effect(4, 7, 10, days_seen=0, days_with_view=3)
    nothing = leak_effect(None, None, None, days_seen=0, days_with_view=3)
    assert nothing.if_it_keeps_leaking is None


def test_no_size_gives_no_effect_and_says_why():
    result = leak_effect(None, None, None, days_seen=1, days_with_view=2,
                         size_note="the wind is too light: below 2.0 m/s")
    assert result.if_it_keeps_leaking is None
    assert result.if_only_on_the_share_of_days is None
    assert result.share_of_days is None
    assert result.why == ("there is no size, so no effect: "
                          "the wind is too light: below 2.0 m/s")
    assert result.caution == ""
    for note in None, "":
        assert (leak_effect(None, None, None, size_note=note).why
                == "there is no size, so no effect")


def test_an_effect_has_no_reason_for_being_absent():
    assert leak_effect(4, 7, 10, size_note="A dark patch of ground").why == ""


BAD_SIZES = [0, 0.0, -0.0, -1, math.nan, math.inf, -math.inf, True, False, "7",
             "", None, [7], np.array([7.0]), np.True_, 7 + 0j, Decimal(7),
             10**400]


@pytest.mark.parametrize("place, name", [
    (0, "tonnes_low"), (1, "tonnes_per_hour"), (2, "tonnes_high")])
@pytest.mark.parametrize("bad", BAD_SIZES, ids=lambda bad: repr(bad)[:20])
def test_bad_sizes_are_refused(place, name, bad):
    sizes = [4, 7, 10]
    sizes[place] = bad
    with pytest.raises(ValueError, match=f"{name}|far too large"):
        leak_effect(*sizes)


@pytest.mark.parametrize("sizes", [
    (7.1, 7, 10), (4, 10.1, 10), (10, 7, 4), (7, 4, 10), (4, 10, 7)])
def test_sizes_out_of_order_are_refused(sizes):
    with pytest.raises(ValueError, match="in that order"):
        leak_effect(*sizes)


def test_an_answer_too_large_for_a_computer_is_refused():
    with pytest.raises(ValueError, match="finite"):
        leak_effect(1e300, 1e305, 1e306)


def test_other_kinds_of_numbers_count_too():
    expected = leak_effect(4.0, 7.0, 10.0, days_seen=3, days_with_view=10)
    assert leak_effect(np.float32(4), Fraction(7), np.int64(10),
                       days_seen=np.int64(3),
                       days_with_view=np.uint8(10)) == expected
    assert leak_effect(7, 7, 7).if_it_keeps_leaking  # a range of one number


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("sizes, days", [
    ((4, 7, 10), {}),
    ((np.float32(4), np.float64(7), 10), {"days_seen": np.int64(3),
                                          "days_with_view": np.int64(10)}),
    ((None, None, None), {}),
])
def test_the_dict_can_go_into_json_and_back(sizes, days, rounded):
    plain = to_dict(leak_effect(*sizes, **days), rounded)
    assert json.loads(json.dumps(plain, allow_nan=False)) == plain
    assert list(plain) == ["if_it_keeps_leaking",
                           "if_only_on_the_share_of_days", "share_of_days",
                           "fossil", "why", "caution"]


def test_the_dict_holds_the_same_numbers():
    result = leak_effect(4, 7, 10, days_seen=3, days_with_view=10)
    year = to_dict(result)["if_it_keeps_leaking"]["year"]
    assert list(year) == ["methane_tonnes", "over_20_years", "over_100_years"]
    assert list(year["over_20_years"]) == ["co2_tonnes", "cars_for_a_year"]
    assert year["methane_tonnes"] == {"low": 35040, "middle": 61320,
                                      "high": 87600}
    share = to_dict(result)["share_of_days"]
    assert list(share.values()) == numbers(result.share_of_days)


def test_the_rounded_dict_has_two_digits_everywhere():
    result = leak_effect(4, 7, 10, days_seen=3, days_with_view=10)
    plain = to_dict(result, rounded=True)
    year = plain["if_it_keeps_leaking"]["year"]
    assert year == {
        "methane_tonnes": {"low": 35000, "middle": 61000, "high": 88000},
        "over_20_years": {
            "co2_tonnes": {"low": 2.7e6, "middle": 4.7e6, "high": 6.8e6},
            "cars_for_a_year": {"low": 590e3, "middle": 1e6, "high": 1.5e6}},
        "over_100_years": {
            "co2_tonnes": {"low": 980e3, "middle": 1.7e6, "high": 2.5e6},
            "cars_for_a_year": {"low": 210e3, "middle": 370e3,
                                "high": 540e3}}}
    assert plain["share_of_days"] == {"low": 0.11, "middle": 0.3, "high": 0.6}
    some_days = plain["if_only_on_the_share_of_days"]["year"]
    assert some_days["methane_tonnes"] == {"low": 3800, "middle": 18000,
                                           "high": 53000}


@pytest.mark.parametrize("exact, shown", [
    ((61320, 99499, 99500), (61000, 99000, 100000)),
    ((0.0123, 0.0999, 0.456), (0.012, 0.1, 0.46)),
    ((1, 9.94, 10), (1, 9.9, 10)),
    ((1e-9, 2.345e-9, 1), (1e-9, 2.3e-9, 1)),
    ((5e-324, 5e-324, 5e-324), (5e-324, 5e-324, 5e-324)),
])
def test_rounds_to_two_digits(exact, shown):
    assert numbers(round_for_people(Range(*exact))) == list(shown)


def test_rounding_keeps_the_order_and_never_gives_0():
    rng = np.random.default_rng(7)
    for scale in 10.0 ** np.arange(-12, 13):
        for _ in range(40):
            # close together, so they often round to the same number
            exact = sorted(scale * rng.uniform(1, 1.1, 3))
            shown = numbers(round_for_people(Range(*exact)))
            assert 0 < shown[0] <= shown[1] <= shown[2]
            assert shown == pytest.approx(exact, rel=0.0501)


@pytest.mark.parametrize("bad", [
    (0, 1, 2), (-1, 1, 2), (2, 1, 3), (1, 3, 2), (1, 2, math.inf),
    (math.nan, 1, 2), (1, math.nan, 2), (1, 2, math.nan)])
def test_a_range_out_of_order_cannot_exist(bad):
    with pytest.raises(ValueError, match="in that order"):
        Range(*bad)
