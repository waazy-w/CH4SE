"""Tests of the AI detector. The offline ones use a fake network, not torch."""

import subprocess
import sys
from types import SimpleNamespace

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


def one_more(bad):
    bad = bad.copy()
    bad[199, 199] = True
    return bad


HALF, REFERENCE_LIMIT = hide(slice(0, 100)), hide(slice(0, 70))  # 50% and 35%


@pytest.mark.parametrize("day_bad, reference_bad, message", [
    (one_more(HALF), None, "20001 of 40000 pixels on 2019-11-20 or"),
    (None, one_more(REFERENCE_LIMIT), "14001 of 40000 pixels on the reference"),
    (hide(slice(0, 60)), hide(slice(140, 200)), "24000 of 40000"),
])
def test_too_much_cloud_is_never_an_alarm(calls, day_bad, reference_bad, message):
    with pytest.raises(detector.UnusableImageError, match=message):
        detector.detect(make_bands("2019-11-20", bad=day_bad),
                        make_bands("2019-10-06", bad=reference_bad), 1, 2)
    assert not calls


PIXEL = hide(5, 7)
HIDDEN = [(PIXEL, None), (None, PIXEL), (HALF, None), (None, REFERENCE_LIMIT)]


@pytest.mark.parametrize("day_bad, reference_bad", HIDDEN)
def test_an_alarm_counts_when_pixels_are_hidden(calls, day_bad, reference_bad):
    d = detector.detect(make_bands("2019-11-20", bad=day_bad),
                        make_bands("2019-10-06", bad=reference_bad), 1, 2)
    assert d.alarm is True and d.hidden.any()


@pytest.fixture
def no_plume(monkeypatch):
    nothing = np.zeros((200, 200), "float32")
    monkeypatch.setattr(detector, "load_network", lambda: (
        lambda *given: (nothing, nothing > 0, 0.1, False)))


@pytest.mark.parametrize("day_bad, reference_bad", HIDDEN)
def test_no_alarm_with_a_hidden_pixel_is_cannot_tell(no_plume, day_bad, reference_bad):
    with pytest.raises(detector.UnusableImageError, match="can't tell"):
        detector.detect(make_bands("2019-11-20", bad=day_bad),
                        make_bands("2019-10-06", bad=reference_bad), 1, 2)


def test_no_alarm_needs_every_pixel_clear(no_plume):
    d = detector.detect(make_bands("2019-09-01"), make_bands("2019-10-06"), 1, 2)
    assert d.alarm is False and not d.mask.any() and not d.hidden.any()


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


def test_the_real_network_is_called_as_the_un_does(monkeypatch):
    """Stand-ins for the AI packages, so this also runs without them."""
    got = {}
    un = {"weights": "best_epoch", "threshold_prediction": 0.5,
          "threshold_pixels": 100, "wind": True, "cloud_mask": True,
          **dict.fromkeys(("bands", "multipass", "cat_mbmp", "norm_wind", "norm_data"))}

    def download(repo, name, **options):
        got.update(options, repo=repo, name=name)
        return "file"

    class Model:
        def __init__(self, **settings):
            got["settings"] = settings

        def predict(self, image_predict, background_image, wind_vector, validmask):
            got.update(day=image_predict, reference=background_image,
                       wind=wind_vector, clear=validmask)
            prob = np.full((200, 200), 0.6)
            return on_map(prob > 0.5), 0.6, True, on_map(prob)

    def on_map(a, **_):
        return SimpleNamespace(values=a)

    for name, parts in {
        "georeader.geotensor": {"GeoTensor": on_map},
        "huggingface_hub": {"hf_hub_download": download},
        "marss2l.mars_sentinel2.plume_detection_model": {
            "MODELS": {"MARS-S2L": un}, "MARSS2LModel": Model},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**parts))

    clear = ~hide(slice(0, 20))
    day, reference = np.full((2, 6, 200, 200), [[[[3000]]], [[[4000]]]], "float32")
    network = detector.load_network.__wrapped__()  # not the cached one
    prob, mask, score, alarm = network(day, reference, (-0.2, 0.5), clear)

    assert (got["repo"], got["name"]) == ("UNEP-IMEO/MARS-S2L", "best_epoch")
    assert got["revision"] == "c26b1d7e31a0c5241fa37c9140802622c215eb32"
    assert got["settings"] == {**un, "weights": "file"}
    np.testing.assert_array_equal(got["day"].values, day)
    np.testing.assert_array_equal(got["reference"].values, reference)
    np.testing.assert_allclose(got["wind"], (-0.2, 0.5))
    np.testing.assert_array_equal(got["clear"].values, clear)
    assert (prob == 0.6).all() and mask.all() and (score, alarm) == (0.6, True)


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
