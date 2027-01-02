"""Offline tests of what a leak does to the climate.

The expected numbers are worked out by hand from the sources, not with the
constants in the code:

    1 tonne of fossil methane = 77.4 t of CO2 over 20 years, 28.1 over 100
    1 tonne of other methane  = 74.7 t of CO2 over 20 years, 25.3 over 100
    1 car                     = 4.6 t of CO2 in a year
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
from ch4se.size import CAUTION


def numbers(amount):
    return [amount.low, amount.middle, amount.high]


def near(*expected):
    return pytest.approx(list(expected), rel=1e-4)


def test_one_hour_matches_a_sum_done_by_hand():
    hour = leak_effect(4, 7, 10, fossil=True).if_it_keeps_leaking["hour"]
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
    amounts = leak_effect(4, 7, 10, fossil=True).if_it_keeps_leaking[name]
    for amount, middle in (
            (amounts.methane_tonnes, methane),
            (amounts.over_20_years.co2_tonnes, co2_20),
            (amounts.over_20_years.cars_for_a_year, cars_20),
            (amounts.over_100_years.co2_tonnes, co2_100),
            (amounts.over_100_years.cars_for_a_year, cars_100)):
        # low and high are 4 and 10 tonnes per hour where the middle is 7
        assert numbers(amount) == near(middle * 4 / 7, middle, middle * 10 / 7)


def test_has_an_hour_a_day_30_days_and_a_year():
    result = leak_effect(4, 7, 10, fossil=True, days_seen=3, days_with_view=10)
    names = ["hour", "day", "days_30", "year"]
    assert list(result.if_it_keeps_leaking) == names
    assert list(result.if_only_on_the_share_of_days) == names


def test_methane_that_is_not_fossil_warms_a_little_less():
    result = leak_effect(4, 7, 10, fossil=False)
    hour = result.if_it_keeps_leaking["hour"]
    assert numbers(hour.over_20_years.co2_tonnes) == near(298.8, 522.9, 747)
    assert numbers(hour.over_100_years.co2_tonnes) == near(101.2, 177.1, 253)
    assert result.fossil is False
    assert leak_effect(4, 7, 10, fossil=True).fossil is True


def test_a_landfill_stays_a_landfill_in_both_sets():
    result = leak_effect(4, 7, 10, fossil=False, days_seen=3,
                         days_with_view=10)
    hour = result.if_it_keeps_leaking["hour"]
    assert numbers(hour.over_20_years.co2_tonnes) == near(298.8, 522.9, 747)
    assert numbers(hour.over_100_years.co2_tonnes) == near(101.2, 177.1, 253)
    # 298.8 * 0.107789, 522.9 * 0.3 and 747 * 0.603222
    hour = result.if_only_on_the_share_of_days["hour"]
    assert numbers(hour.over_20_years.co2_tonnes) == near(
        32.2074, 156.87, 450.607)
    assert numbers(hour.over_100_years.co2_tonnes) == near(
        10.9083, 53.13, 152.615)
    assert result.fossil is False
    assert to_dict(result)["fossil"] is False
    assert "counted as non-fossil (landfills" in result.caution


def test_a_landfill_without_a_size_stays_a_landfill():
    with pytest.raises(TypeError, match="fossil"):
        leak_effect(None, None, None)
    for days in {}, {"days_seen": 0, "days_with_view": 3}:
        result = leak_effect(None, None, None, fossil=False, **days)
        assert result.fossil is False
        assert to_dict(result)["fossil"] is False


def test_the_kind_of_methane_must_be_said():
    with pytest.raises(TypeError, match="fossil"):
        leak_effect(4, 7, 10)
    with pytest.raises(TypeError, match="positional"):
        leak_effect(4, 7, 10, False)  # by name only, so nobody mixes it up
    amounts = leak_effect(4, 7, 10, fossil=True).if_it_keeps_leaking
    with pytest.raises(TypeError, match="fossil"):
        effect.Effect(amounts)


@pytest.mark.parametrize("fossil", [None, 0, 1, "False", "landfill", np.True_])
def test_fossil_must_be_true_or_false(fossil):
    with pytest.raises(ValueError, match="fossil"):
        leak_effect(4, 7, 10, fossil=fossil)


def test_says_in_words_what_the_numbers_leave_out():
    caution = leak_effect(4, 7, 10, fossil=True).caution
    assert "dark patch of ground can look like methane" in caution
    assert "person must check the picture" in caution
    assert "day, 30 days and a year are only true if the leak keeps" in caution
    assert "One picture cannot show that" in caution
    assert "Low to high covers only the size of the leak" in caution
    assert "Low to high leaves this plus or minus out" in caution
    assert "77.4 plus or minus 24.3 tonnes of CO2 over 20 years" in caution
    assert "28.1 plus or minus 10.4 over 100 years" in caution
    assert "typical US passenger car, van, pickup or SUV" in caution
    assert "with 4.6 tonnes of CO2 from its tailpipe in a year" in caution
    for second in "share", "second set", "first set", "Wilson", "unclear":
        assert second not in caution  # no days were given


@pytest.mark.parametrize("days", [{}, {"days_seen": 3, "days_with_view": 10}])
@pytest.mark.parametrize("fossil", [True, False])
def test_says_how_often_the_size_is_outside_its_range(fossil, days):
    caution = leak_effect(4, 7, 10, fossil=fossil, **days).caution
    assert "The size range is only about 68 %" in caution
    assert "one standard error each way" in caution
    assert "if the errors follow a bell curve" in caution
    assert "about 1 time in 3 the real size is outside it" in caution


def test_the_caution_names_the_kind_of_methane():
    fossil = leak_effect(4, 7, 10, fossil=True).caution
    other = leak_effect(4, 7, 10, fossil=False).caution
    assert "counted as fossil (oil, gas, coal)" in fossil
    assert "landfills" not in fossil
    assert "counted as non-fossil (landfills, farms, wetlands)" in other
    assert "oil, gas" not in other


def test_the_caution_names_the_figures_it_used():
    caution = leak_effect(4, 7, 10, fossil=False).caution
    assert "74.7 plus or minus 24.3 tonnes of CO2 over 20 years" in caution
    assert "25.3 plus or minus 10.4 over 100 years" in caution
    assert "77.4" not in caution and "28.1" not in caution


def test_numbers_cannot_lose_their_caution():
    result = leak_effect(4, 7, 10, fossil=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.caution = ""
    with pytest.raises(ValueError):
        dataclasses.replace(result, caution="")
    with pytest.raises(TypeError):
        effect.Effect(result.if_it_keeps_leaking, fossil=True, caution="")
    assert to_dict(result)["caution"] == result.caution
    assert to_dict(result, rounded=True)["caution"] == result.caution


DAYS = {"days_seen": 3, "days_with_view": 10}


@pytest.mark.parametrize("days", [{}, DAYS])
@pytest.mark.parametrize("name", ["if_it_keeps_leaking",
                                  "if_only_on_the_share_of_days", "caution"])
def test_what_is_worked_out_cannot_be_passed_in(name, days):
    result = leak_effect(4, 7, 10, fossil=True, **days)
    for value in None, getattr(result, name):
        with pytest.raises(ValueError, match=name):
            dataclasses.replace(result, **{name: value})
        with pytest.raises(TypeError, match=name):
            effect.Effect(Range(4, 7, 10), fossil=True, **{name: value})


@pytest.mark.parametrize("days", [{}, DAYS])
def test_a_changed_copy_gets_new_numbers_and_a_new_caution(days):
    gas = leak_effect(4, 7, 10, fossil=True, **days)
    landfill = leak_effect(4, 7, 10, fossil=False, **days)
    assert dataclasses.replace(gas, fossil=False) == landfill
    assert dataclasses.replace(landfill, fossil=True) == gas
    assert (dataclasses.replace(gas, tonnes_per_hour=Range(1, 2, 3))
            == leak_effect(1, 2, 3, fossil=True, **days))
    assert (dataclasses.replace(gas, share_of_days=None)
            == leak_effect(4, 7, 10, fossil=True))
    assert (dataclasses.replace(gas, size_note=f"{CAUTION}\nlight wind")
            == leak_effect(4, 7, 10, fossil=True, size_note="light wind",
                           **days))
    assert effect.Effect(gas.tonnes_per_hour, gas.share_of_days,
                         fossil=True) == gas


def test_an_effect_that_contradicts_itself_is_refused():
    both = leak_effect(4, 7, 10, fossil=True, **DAYS)
    nothing = leak_effect(None, None, None, fossil=True)
    for start, change, message in [
            (both, {"tonnes_per_hour": None}, "without a size"),
            (both, {"tonnes_per_hour": None, "why": "x"}, "without a size"),
            (both, {"why": "there is no size"}, "why is only for"),
            (both, {"fossil": None}, "fossil must be"),
            (both, {"fossil": 1}, "fossil must be"),
            (both, {"size_note": 5}, "size_note must be"),
            (both, {"share_of_days": Range(0.5, 1, 1.01)}, "at most 1"),
            (both, {"tonnes_per_hour": Range(1, 2, 1e7)}, "far too large"),
            (nothing, {"why": ""}, "without a size"),
            (nothing, {"size_note": "light wind"}, "without a size"),
            (nothing, {"share_of_days": Range(0.1, 0.3, 0.6)},
             "without a size"),
            (nothing, {"tonnes_per_hour": Range(4, 7, 10)},
             "why is only for")]:
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(start, **change)


def test_no_days_give_no_second_set():
    result = leak_effect(4, 7, 10, fossil=True)
    assert result.if_only_on_the_share_of_days is None
    assert result.share_of_days is None


def test_the_share_of_days_matches_a_sum_done_by_hand():
    # Wilson, 3 of 10 days, z = 1.96 and z^2 = 3.8415:
    # centre = (3 + 1.9207) / 13.8415 = 0.35551
    # half   = 1.96 * sqrt(3 * 7 / 10 + 0.9604) / 13.8415 = 0.24772
    result = leak_effect(4, 7, 10, fossil=True, days_seen=3, days_with_view=10)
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
    with_days = leak_effect(4, 7, 10, fossil=True, days_seen=3,
                            days_with_view=10)
    assert (with_days.if_it_keeps_leaking
            == leak_effect(4, 7, 10, fossil=True).if_it_keeps_leaking)


def test_one_of_one_day_is_not_a_certain_100_percent():
    # low = 1 / (1 + 3.8415)
    share = leak_effect(4, 7, 10, fossil=True, days_seen=1,
                        days_with_view=1).share_of_days
    assert numbers(share) == pytest.approx([0.20655, 1, 1], abs=2e-5)
    # 20 of 20 days say more: 20 / (20 + 3.8415)
    share = leak_effect(4, 7, 10, fossil=True, days_seen=20,
                        days_with_view=20).share_of_days
    assert numbers(share) == pytest.approx([0.83887, 1, 1], abs=2e-5)


def test_the_share_keeps_its_order_and_stays_between_0_and_1():
    for days in range(1, 150):
        for seen in range(1, days + 1):
            share = effect.seen_share(seen, days)
            assert 0 < share.low < share.middle <= share.high <= 1
            assert share.middle == seen / days
            assert share.high > share.middle or seen == days


def test_the_second_set_says_what_it_assumes():
    caution = leak_effect(4, 7, 10, fossil=True, days_seen=3,
                          days_with_view=10).caution
    assert "share of days with a clear view that showed the leak" in caution
    assert "fair sample" in caution
    assert "Wilson" in caution
    assert "range is wide on purpose" in caution
    assert "One picture cannot show that" in caution  # the others stay


def test_the_second_set_says_that_missed_leaks_make_it_too_low():
    caution = leak_effect(4, 7, 10, fossil=False, days_seen=1,
                          days_with_view=1).caution
    assert ("A day when we missed the leak counts as a day without it"
            in caution)
    assert "in our tests we missed many known leaks" in caution
    assert "can be far too low" in caution
    assert "its high is no real upper limit" in caution
    assert "95 % range (Wilson interval)" in caution
    assert "does not cover missed leaks" in caution


@pytest.mark.parametrize("fossil", [True, False])
@pytest.mark.parametrize("sentence", [
    "The second set counts only the share of days with a clear view that "
    "showed the leak, so its hour and day are averages.",
    'Days that are "unclear" or have no picture do not count, and leaving '
    "them out can push the share up or down.",
    "So this set can be far too low, but also too high: its low is no real "
    "lower limit and its high is no real upper limit.",
    "The share alone has a 95 % range (Wilson interval), which is wide when "
    "there are few days and does not cover missed leaks, false alarms or days "
    "left out.",
    "Low goes with low and high with high, so this set's range is wide on "
    "purpose.",
    "It takes the clear days as a fair sample of all days, and a day with a "
    "leak as leaking all day at this rate.",
])
def test_the_second_set_says_how_far_to_trust_it(sentence, fossil):
    with_days = leak_effect(4, 7, 10, fossil=fossil, **DAYS).caution
    second = with_days.split("In the first set, ")[1]
    assert second.count(sentence) == 1
    assert sentence not in leak_effect(4, 7, 10, fossil=fossil).caution


@pytest.mark.parametrize("days", [{}, DAYS])
@pytest.mark.parametrize("fossil, figures", [
    (True, "77.4 plus or minus 24.3 tonnes of CO2 over 20 years and 28.1 plus "
           "or minus 10.4 over 100 years"),
    (False, "74.7 plus or minus 24.3 tonnes of CO2 over 20 years and 25.3 "
            "plus or minus 10.4 over 100 years"),
])
def test_the_caution_says_how_unsure_the_ipcc_is(fossil, figures, days):
    caution = leak_effect(4, 7, 10, fossil=fossil, **days).caution
    assert (f"The IPCC gives 1 tonne of it as {figures} (its 5 to 95 % "
            "range). Low to high leaves this plus or minus out." in caution)


def test_the_second_set_says_which_days_count():
    caution = leak_effect(4, 7, 10, fossil=True, days_seen=3,
                          days_with_view=10).caution
    assert ('A clear view means we judged the day "leaking" or "no leak seen"'
            in caution)
    assert ('Days that are "unclear" or have no picture do not count'
            in caution)


def test_each_sentence_says_which_set_it_is_about():
    caution = leak_effect(4, 7, 10, fossil=True, days_seen=3,
                          days_with_view=10).caution
    shared, rest = caution.split("In the first set, ")
    first, second = rest.split("The second set ")
    assert first.startswith("the numbers for a day, 30 days and a year are "
                            "only true if the leak keeps going at this rate")
    assert "Its low to high covers only the size of the leak." in first
    assert "Its low to high covers the size and the share." in second
    assert "only true if" not in shared + second
    assert "covers only the size" not in shared + second


@pytest.mark.parametrize("seen, with_view", [
    (4, 3),
    (-1, 3),
    (-2, -1),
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
        leak_effect(*sizes, fossil=True, days_seen=seen,
                    days_with_view=with_view)


def test_a_place_with_only_unclear_days_and_no_size_has_no_effect():
    for fossil in True, False:
        result = leak_effect(None, None, None, fossil=fossil, days_seen=0,
                             days_with_view=0, size_note="no leak seen")
        assert result.if_it_keeps_leaking is None
        assert result.if_only_on_the_share_of_days is None
        assert result.share_of_days is None
        assert result.fossil is fossil
        assert result.why == "there is no size, so no effect: no leak seen"
        assert result.caution == ""


@pytest.mark.parametrize("with_view", [0, 3])
def test_a_size_contradicts_a_leak_never_seen(with_view):
    with pytest.raises(ValueError, match="seen on at least one day"):
        leak_effect(4, 7, 10, fossil=True, days_seen=0,
                    days_with_view=with_view)
    nothing = leak_effect(None, None, None, fossil=True, days_seen=0,
                          days_with_view=3)
    assert nothing.if_it_keeps_leaking is None


def test_no_size_gives_no_effect_and_says_why():
    result = leak_effect(None, None, None, fossil=True, days_seen=1,
                         days_with_view=2,
                         size_note="the wind is too light: below 2.0 m/s")
    assert result.if_it_keeps_leaking is None
    assert result.if_only_on_the_share_of_days is None
    assert result.share_of_days is None
    assert result.why == ("there is no size, so no effect: "
                          "the wind is too light: below 2.0 m/s")
    assert result.caution == ""
    for note in None, "", " \n":
        assert (leak_effect(None, None, None, fossil=True, size_note=note).why
                == "there is no size, so no effect")


def test_a_reason_for_no_effect_leaves_out_the_caution_of_a_size():
    for note in f"{CAUTION} light wind", f"light\nwind {CAUTION} {CAUTION}":
        assert (leak_effect(None, None, None, fossil=True, size_note=note).why
                == "there is no size, so no effect: light wind")


def test_an_effect_has_no_reason_for_being_absent():
    assert leak_effect(4, 7, 10, fossil=True,
                       size_note="A dark patch of ground").why == ""


@pytest.mark.parametrize("days", [{}, {"days_seen": 3, "days_with_view": 10}])
def test_a_note_that_comes_with_a_size_is_shown(days):
    plain = leak_effect(4, 7, 10, fossil=True, **days)
    light = "the wind is too light: below 2.0 m/s"
    for note in light, f" {light}\n", f"{CAUTION} {light}":
        noted = leak_effect(4, 7, 10, fossil=True, size_note=note, **days)
        assert (f'The size came with this note: "{light}". The size range'
                in noted.caution)
        assert noted.caution.count(CAUTION) == 1
        assert noted.size_note == to_dict(noted)["size_note"] == light
        assert dataclasses.replace(noted).caution == noted.caution
        assert noted.if_it_keeps_leaking == plain.if_it_keeps_leaking


# The caution of a size as other programs may hand it over.
ON_TWO_LINES = CAUTION.replace(". A person", ".\nA person")
SPACED_OUT = CAUTION.replace(" ", " \t\n ")
IN_ITSELF = CAUTION.replace(". A person", f". {CAUTION} A person")


@pytest.mark.parametrize("fossil", [True, False])
@pytest.mark.parametrize("note", [
    f"{CAUTION} {CAUTION} light wind",
    f"{CAUTION} light wind {CAUTION}",
    f"{CAUTION}{CAUTION}light\nwind",
    f"{ON_TWO_LINES}\n\nlight wind",
    f"light  wind\n{SPACED_OUT}",
    f"{SPACED_OUT} light wind {ON_TWO_LINES} {CAUTION}",
    f"{IN_ITSELF} light wind",
], ids=range(7))
def test_the_caution_of_the_size_is_shown_once(note, fossil):
    for days in {}, DAYS:
        noted = leak_effect(4, 7, 10, fossil=fossil, size_note=note, **days)
        assert noted.size_note == "light wind"
        assert noted == leak_effect(4, 7, 10, fossil=fossil,
                                    size_note="light wind", **days)
        words = " ".join(noted.caution.split())
        assert words.count(CAUTION) == 1
        assert words.count("A person must check the picture") == 1


@pytest.mark.parametrize("note", [
    None, "", " \t\n", CAUTION, f" {CAUTION}\n", f"{CAUTION} {CAUTION}",
    ON_TWO_LINES, SPACED_OUT], ids=range(8))
def test_a_note_without_news_changes_nothing(note):
    plain = leak_effect(4, 7, 10, fossil=True)
    assert plain.size_note == ""
    assert "came with this note" not in plain.caution
    assert plain.caution.count(CAUTION) == 1
    assert leak_effect(4, 7, 10, fossil=True, size_note=note) == plain


@pytest.mark.parametrize("sizes", [(4, 7, 10), (None, None, None)])
@pytest.mark.parametrize("note", [5, 0, False, True, 1.5, b"windy", [], ["a"],
                                  math.nan])
def test_a_note_that_is_not_text_is_refused(sizes, note):
    with pytest.raises(ValueError, match="size_note must be text or None"):
        leak_effect(*sizes, fossil=True, size_note=note)


BAD_SIZES = [0, 0.0, -0.0, -1, math.nan, math.inf, -math.inf, True, False, "7",
             "", None, [7], np.array([7.0]), np.True_, 7 + 0j, Decimal(7),
             10**400]


@pytest.mark.parametrize("place, name", [
    (0, "tonnes_low"), (1, "tonnes_per_hour"), (2, "tonnes_high")])
@pytest.mark.parametrize("bad", BAD_SIZES, ids=lambda bad: repr(bad)[:20])
def test_bad_sizes_are_refused(place, name, bad):
    sizes = [4, 7, 10]
    sizes[place] = bad
    with pytest.raises(ValueError, match=name):
        leak_effect(*sizes, fossil=True)


LONG = 10**5000  # Python itself refuses to print this


@pytest.mark.parametrize("bad, message", [
    ({"tonnes_low": LONG}, "tonnes_low is far too large"),
    ({"tonnes_per_hour": LONG}, "tonnes_per_hour is far too large"),
    ({"tonnes_high": LONG}, "tonnes_high is far too large"),
    ({"tonnes_high": -LONG}, "tonnes_high must be above 0 and finite"),
    ({"tonnes_low": Fraction(1, LONG)},
     "tonnes_low must be above 0 and finite"),
    ({"tonnes_low": [LONG]}, "tonnes_low must be a number"),
    ({"tonnes_low": "7" * 5000}, "tonnes_low must be a number"),
    ({"days_seen": LONG}, "days_seen must be from 0 to days_with_view"),
    ({"days_seen": -LONG}, "days_seen must be from 0 to days_with_view"),
    ({"days_with_view": -LONG}, "days_seen must be from 0 to days_with_view"),
    ({"days_with_view": LONG}, "days_with_view is far too large"),
    ({"days_seen": LONG, "days_with_view": LONG},
     "days_seen is far too large"),
    ({"days_seen": Fraction(LONG, 3)}, "days_seen must be a whole number"),
    ({"fossil": LONG}, "fossil must be True or False"),
    ({"size_note": LONG}, "size_note must be text or None"),
    ({"size_note": ["a" * 5000]}, "size_note must be text or None"),
], ids=range(16))
def test_a_message_names_the_input_and_stays_short(bad, message):
    good = {"tonnes_low": 4, "tonnes_per_hour": 7, "tonnes_high": 10,
            "fossil": True, "days_seen": 1, "days_with_view": 3}
    with pytest.raises(ValueError) as refused:
        leak_effect(**{**good, **bad})
    assert str(refused.value).startswith(message)
    assert len(str(refused.value)) < 160


def test_a_range_out_of_order_has_a_short_message_too():
    with pytest.raises(ValueError, match="in that order") as refused:
        Range(LONG, 7, 10)
    assert len(str(refused.value)) < 160


@pytest.mark.parametrize("sizes", [
    (7.1, 7, 10), (4, 10.1, 10), (10, 7, 4), (7, 4, 10), (4, 10, 7)])
def test_sizes_out_of_order_are_refused(sizes):
    with pytest.raises(ValueError, match="in that order"):
        leak_effect(*sizes, fossil=True)


def test_an_answer_too_large_for_a_computer_is_refused():
    with pytest.raises(ValueError, match="finite"):
        leak_effect(1e300, 1e305, 1e306, fossil=True)


@pytest.mark.parametrize("huge", [1e304, 2.65e302, 1e7, 1_000_001, 10**400,
                                  math.nextafter(1e6, 2e6), math.inf,
                                  np.float64(1e304), np.float16(math.inf)])
def test_a_size_far_too_large_has_one_clear_message(huge):
    for sizes, name in [((huge, huge, huge), "tonnes_low"),
                        ((4, huge, huge), "tonnes_per_hour"),
                        ((4, 7, huge), "tonnes_high")]:
        for days in {}, DAYS:
            with pytest.raises(ValueError) as refused:
                leak_effect(*sizes, fossil=True, **days)
            assert str(refused.value).startswith(f"{name} is far too large: ")
            assert str(refused.value).endswith("at most 1,000,000")


@pytest.mark.parametrize("seen, with_view, name", [
    (10**17 - 1, 10**17, "days_seen"), (10**17, 10**17, "days_seen"),
    (1, 10**17, "days_with_view"), (1_000_000, 1_000_001, "days_with_view")])
def test_far_too_many_days_are_refused(seen, with_view, name):
    for sizes in (4, 7, 10), (None, None, None):
        with pytest.raises(ValueError) as refused:
            leak_effect(*sizes, fossil=True, days_seen=seen,
                        days_with_view=with_view)
        assert str(refused.value).startswith(f"{name} is far too large: ")
        assert str(refused.value).endswith("at most 1,000,000")


def test_the_largest_size_and_the_most_days_still_work():
    most = 1_000_000
    result = leak_effect(most, most, most, fossil=True, days_seen=most - 1,
                         days_with_view=most)
    share = result.share_of_days
    # Wilson, n = 1,000,000 and 1 day without the leak, z^2 = 3.8415:
    # half   = 1.96 * sqrt(0.999999 + 0.9604) / 1000003.8415 = 0.0000027442
    # centre = (999999 + 1.9207) / 1000003.8415 = 1 - 0.0000029207
    assert [1 - share.low, 1 - share.middle, 1 - share.high] == pytest.approx(
        [5.6649e-6, 1e-6, 0.1765e-6], rel=1e-3)
    year = to_dict(result, rounded=True)["if_it_keeps_leaking"]["year"]
    # 8760 hours times 1,000,000
    assert year["methane_tonnes"]["middle"] == 8.8e9


@pytest.mark.filterwarnings("error")
def test_a_small_kind_of_number_gives_no_warning():
    assert (leak_effect(np.float16(4), np.float16(7), np.int8(10), fossil=True)
            == leak_effect(4, 7, 10, fossil=True))


def test_other_kinds_of_numbers_count_too():
    expected = leak_effect(4.0, 7.0, 10.0, fossil=True, days_seen=3,
                           days_with_view=10)
    assert leak_effect(np.float32(4), Fraction(7), np.int64(10), fossil=True,
                       days_seen=np.int64(3),
                       days_with_view=np.uint8(10)) == expected
    # a range of one number
    assert leak_effect(7, 7, 7, fossil=True).if_it_keeps_leaking


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("sizes, days", [
    ((4, 7, 10), {}),
    ((np.float32(4), np.float64(7), 10), {"days_seen": np.int64(3),
                                          "days_with_view": np.int64(10)}),
    ((None, None, None), {}),
])
def test_the_dict_can_go_into_json_and_back(sizes, days, rounded):
    plain = to_dict(leak_effect(*sizes, fossil=True, **days), rounded)
    assert json.loads(json.dumps(plain, allow_nan=False)) == plain
    assert list(plain) == ["if_it_keeps_leaking",
                           "if_only_on_the_share_of_days", "share_of_days",
                           "fossil", "why", "size_note", "caution"]


def test_the_dict_holds_the_same_numbers():
    result = leak_effect(4, 7, 10, fossil=True, days_seen=3, days_with_view=10)
    year = to_dict(result)["if_it_keeps_leaking"]["year"]
    assert list(year) == ["methane_tonnes", "over_20_years", "over_100_years"]
    assert list(year["over_20_years"]) == ["co2_tonnes", "cars_for_a_year"]
    assert year["methane_tonnes"] == {"low": 35040, "middle": 61320,
                                      "high": 87600}
    share = to_dict(result)["share_of_days"]
    assert list(share.values()) == numbers(result.share_of_days)


def test_the_rounded_dict_has_two_digits_everywhere():
    result = leak_effect(4, 7, 10, fossil=True, days_seen=3, days_with_view=10)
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
    # exact halves go up, also where the digit before them is even
    ((24.5, 25.5, 26.5), (25, 26, 27)),
    ((62_500, 63_500, 64_500), (63_000, 64_000, 65_000)),
    ((0.125, 0.135, 0.145), (0.13, 0.14, 0.15)),
    # a computer holds these a little below or above the half
    ((1.005, 1.15, 2.675), (1, 1.2, 2.7)),
    ((1.25e-9, 0.285, 8.345), (1.3e-9, 0.29, 8.3)),
    ((7 * 0.35, 2.45, 99.5), (2.5, 2.5, 100)),
    # below the half stays below
    ((24.49, 24.4999, 62_499), (24, 24, 62_000)),
])
def test_rounds_to_two_digits(exact, shown):
    assert numbers(round_for_people(Range(*exact))) == list(shown)


def test_every_half_goes_up():
    for digits in range(10, 100):
        for power in range(-12, 13):
            half = float(f"{digits}.5e{power}")
            up = float(f"{digits + 1}e{power}")
            assert numbers(round_for_people(Range(half, half, half))) == [
                up, up, up]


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
