"""Tests of the AI detector. The offline ones use a fake network, not torch."""

import subprocess
import sys

import numpy as np
import pytest

from ch4se import bands, detector


def make_bands(day, value=0.3, bad=None, **changes):
    values = np.full((6, 200, 200), value, "float32")
    bad = np.zeros((200, 200), bool) if bad is None else bad
    return bands.Bands(**{**dict(
        lat=31.6, lon=5.9, day=day, time=f"{day}T10:22:08Z", item_id=day,
        tile="31SGR", values=values, bad=bad), **changes})


def hide(rows, cols=slice(None)):
    bad = np.zeros((200, 200), bool)
    bad[rows, cols] = True
    return bad


@pytest.fixture
def calls(monkeypatch):
    """What a fake network was given. It sees a 200-pixel plume where clear."""
    seen = []

    def network(day, reference, wind, clear):
        seen.append((day, reference, wind, clear))
        prob = np.zeros((200, 200), "float32")
        prob[100:110, 100:120] = 0.9
        prob *= clear
        return prob, prob > 0.5, float(prob.max()), bool((prob > 0.5).sum() > 100)

    monkeypatch.setattr(detector, "load_network", lambda: network)
    return seen


def test_the_network_gets_its_own_units_and_gives_a_detection(calls):
    d = detector.detect(make_bands("2019-11-20", 0.3),
                        make_bands("2019-10-06", 0.4), -0.2, 0.5)

    day, reference, wind, clear = calls[0]
    np.testing.assert_allclose(day, 3000, rtol=1e-5)
    np.testing.assert_allclose(reference, 4000, rtol=1e-5)
    assert day.dtype == np.float32 and wind == (-0.2, 0.5) and clear.all()
    assert (d.day, d.reference_day) == ("2019-11-20", "2019-10-06")
    assert d.score == pytest.approx(0.9) and d.alarm is True and d.mask.sum() == 200
    assert d.prob.shape == (200, 200) and not d.hidden.any()


def test_pixels_hidden_on_either_day_are_marked(calls):
    day = make_bands("2019-11-20", bad=hide(slice(0, 20)))
    day.values[:, :20] = np.nan
    d = detector.detect(
        day, make_bands("2019-10-06", bad=hide(slice(180, 200))), 1, 2)

    given, _, _, clear = calls[0]
    assert (given[:, :20] == 0).all() and np.isfinite(given).all()
    assert clear[20:180].all() and not clear[:20].any() and not clear[180:].any()
    np.testing.assert_array_equal(d.hidden, ~clear)
    np.testing.assert_array_equal(np.isnan(d.prob), d.hidden)  # not "no leak"


@pytest.mark.parametrize("day_bad, reference_bad, message", [
    (hide(slice(0, 104)), None, "52% of the area on 2019-11-20"),
    (None, hide(slice(0, 72)), "36% of the reference 2019-10-06"),
    (hide(slice(0, 60)), hide(slice(140, 200)), "60% of the area"),
])
def test_too_much_cloud_is_an_error_not_a_no(calls, day_bad, reference_bad, message):
    with pytest.raises(detector.UnusableImageError, match=message):
        detector.detect(make_bands("2019-11-20", bad=day_bad),
                        make_bands("2019-10-06", bad=reference_bad), 1, 2)
    assert not calls


@pytest.mark.parametrize("cloud, message", [
    (hide(slice(95, 116)), "10% of the area"),
    (hide(slice(95, 115), slice(95, 125)), "24% of the middle"),
])
def test_a_plume_may_be_under_a_smaller_cloud(calls, cloud, message):
    with pytest.raises(detector.UnusableImageError, match=message):
        detector.detect(make_bands("2019-11-20", bad=cloud),
                        make_bands("2019-10-06"), 1, 2)
    assert len(calls) == 1


def test_a_clear_day_without_plume_is_a_no(monkeypatch):
    nothing = np.zeros((200, 200), "float32")
    monkeypatch.setattr(detector, "load_network", lambda: (
        lambda *given: (nothing, nothing > 0, 0.1, False)))
    d = detector.detect(make_bands("2019-09-01", bad=hide(slice(0, 20))),
                        make_bands("2019-10-06"), 1, 2)
    assert d.alarm is False and not d.mask.any()


@pytest.mark.parametrize("changes, wind, message", [
    ({"tile": "31SGS"}, (1, 2), "same place"),
    ({"lat": 31.7}, (1, 2), "same place"),
    ({"item_id": "2019-11-20"}, (1, 2), "another image"),
    ({"values": np.zeros((6, 100, 100))}, (1, 2), "size_km=2"),
    ({}, (float("nan"), 2), "wind"),
])
def test_wrong_input_is_an_error(calls, changes, wind, message):
    with pytest.raises(ValueError, match=message):
        detector.detect(make_bands("2019-11-20"),
                        make_bands("2019-10-06", **changes), *wind)
    assert not calls


def test_missing_packages_are_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "marss2l", None)
    monkeypatch.setitem(sys.modules, "georeader.geotensor", None)
    detector.load_network.cache_clear()
    with pytest.raises(ImportError, match="requirements-ai.txt"):
        detector.load_network()


def test_importing_the_engine_does_not_load_torch():
    code = ("import sys, ch4se.images, ch4se.bands, ch4se.detector;"
            "sys.exit('torch' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.network
@pytest.mark.parametrize("day, wind, alarm", [
    ("2019-11-20", (-0.202, 0.501), True),
    ("2019-09-01", (-1.786, -4.207), False),
])
def test_real_network_at_hassi_messaoud(day, wind, alarm):
    pytest.importorskip("marss2l", reason="needs requirements-ai.txt")
    place = (31.6585, 5.9053)
    d = detector.detect(bands.load_bands(*place, day, tile="31SGR"),
                        bands.load_bands(*place, "2019-10-06", tile="31SGR"), *wind)
    assert d.alarm is alarm
    assert d.score > 0.9 if alarm else d.score < 0.5
