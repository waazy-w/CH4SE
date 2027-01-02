"""Tests of the AI detector. The offline ones use a fake network, not torch."""

import subprocess
import sys
import traceback
from pickle import UnpicklingError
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


def test_bands_and_pixels_keep_their_places(calls):
    values = np.arange(240000, dtype="float32").reshape(6, 200, 200) / 240000
    detector.detect(make_bands("2019-11-20", values),
                    make_bands("2019-10-06", values[::-1]), 1, 2)
    np.testing.assert_allclose(calls[0][0], values * 10000, rtol=1e-5)
    np.testing.assert_allclose(calls[0][1], values[::-1] * 10000, rtol=1e-5)


@pytest.mark.parametrize("score, alarm", [(0.9, False), (0.1, True)])
def test_the_alarm_is_the_networks_own(monkeypatch, score, alarm):
    nothing = np.zeros((200, 200), "float32")
    monkeypatch.setattr(detector, "load_network", lambda: (
        lambda *given: (nothing, nothing > 0, score, alarm)))
    d = detector.detect(make_bands("2019-11-20"), make_bands("2019-10-06"), 1, 2)
    assert (d.score, d.alarm) == (score, alarm)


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


PIXEL, TOP_LEFT, BOTTOM_RIGHT = hide(5, 7), hide(0, 0), hide(199, 199)
HIDDEN = [(PIXEL, None), (None, PIXEL), (HALF, None), (None, REFERENCE_LIMIT),
          (TOP_LEFT, None), (None, TOP_LEFT),
          (BOTTOM_RIGHT, None), (None, BOTTOM_RIGHT)]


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


def broken_pairs(f):
    """Run a test with one band of pixel (5, 7) broken, on one of the images."""
    for name, values in {
        "broken": ("day", "reference"),
        "band": (0, 5),
        # The last one is finite, but not any more in the network's units.
        "value": (np.nan, np.inf, -np.inf, 3e35),
    }.items():
        f = pytest.mark.parametrize(name, values)(f)
    return pytest.mark.filterwarnings("ignore:overflow")(f)


def break_pixel(broken, band, value):
    pair = {"day": make_bands("2019-11-20"), "reference": make_bands("2019-10-06")}
    pair[broken].values[band, 5, 7] = value
    return pair


@broken_pairs
def test_a_broken_pixel_is_hidden(calls, broken, band, value):
    pair = break_pixel(broken, band, value)
    d = detector.detect(**pair, u=1, v=2)

    day, reference, _, clear = calls[0]
    assert np.isfinite(day).all() and np.isfinite(reference).all()
    assert {"day": day, "reference": reference}[broken][band, 5, 7] == 0
    np.testing.assert_array_equal(clear, ~PIXEL)
    np.testing.assert_array_equal(d.hidden, PIXEL)
    np.testing.assert_array_equal(np.isnan(d.prob), PIXEL)
    for name, before in break_pixel(broken, band, value).items():
        np.testing.assert_array_equal(pair[name].values, before.values)
        np.testing.assert_array_equal(pair[name].bad, before.bad)


@broken_pairs
def test_no_alarm_with_a_broken_pixel_is_cannot_tell(no_plume, broken, band, value):
    with pytest.raises(detector.UnusableImageError, match="1 of 40000 .* can't tell"):
        detector.detect(**break_pixel(broken, band, value), u=1, v=2)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("day_bad, reference_bad, broken, message", [
    (HALF, None, "day", "20001 of 40000 pixels on 2019-11-20 or"),
    (HALF, None, "reference", "20001 of 40000 pixels on 2019-11-20 or"),
    (None, REFERENCE_LIMIT, "reference", "14001 of 40000 pixels on the reference"),
])
def test_broken_pixels_count_in_the_limits(
        calls, day_bad, reference_bad, broken, message, value):
    pair = {"day": make_bands("2019-11-20", bad=day_bad),
            "reference": make_bands("2019-10-06", bad=reference_bad)}
    pair[broken].values[3, 199, 199] = value
    with pytest.raises(detector.UnusableImageError, match=message):
        detector.detect(**pair, u=1, v=2)
    assert not calls


@pytest.mark.parametrize("changes, wind, message", [
    ({"tile": "31SGS"}, (1, 2), "same place"),
    ({"lat": 31.7}, (1, 2), "same place"),
    ({"item_id": "2019-11-20"}, (1, 2), "another image"),
    ({"values": np.zeros((6, 100, 100))}, (1, 2), "size_km=2"),
    ({}, (float("nan"), 2), "wind"),
    ({}, (float("inf"), 2), "wind"),
    ({}, (1, float("nan")), "wind"),
    ({}, (1, float("inf")), "wind"),
    ({}, (1, float("-inf")), "wind"),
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


@pytest.mark.parametrize("score, alarm", [(0.6, True), (0.9, False), (0.1, True)])
def test_the_real_network_is_called_as_the_un_does(monkeypatch, score, alarm):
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
            return on_map(plume), score, np.bool_(alarm), on_map(prob)

    def on_map(a, transform=None, **_):
        return SimpleNamespace(values=a, transform=transform)

    for name, parts in {
        "georeader.geotensor": {"GeoTensor": on_map},
        "huggingface_hub": {"hf_hub_download": download},
        "marss2l.mars_sentinel2.plume_detection_model": {
            "MODELS": {"MARS-S2L": un}, "MARSS2LModel": Model},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**parts))

    clear = ~hide(slice(0, 20))
    plume = np.zeros((200, 200), "uint8")
    plume[50:60], plume[60:70] = 1, 2
    day, reference = np.arange(480000, dtype="float32").reshape(2, 6, 200, 200)
    network = detector.load_network.__wrapped__()  # not the cached one
    prob, mask, *result = network(day, reference, (-0.2, 0.5), clear)

    assert (got["repo"], got["name"]) == ("UNEP-IMEO/MARS-S2L", "best_epoch")
    assert got["revision"] == "c26b1d7e31a0c5241fa37c9140802622c215eb32"
    assert got.get("repo_type") == "dataset"
    assert got["token"] is False  # never send the user's own login
    assert got["settings"] == {**un, "weights": "file"}
    np.testing.assert_array_equal(got["day"].values, day)
    np.testing.assert_array_equal(got["reference"].values, reference)
    np.testing.assert_allclose(got["wind"], (-0.2, 0.5))
    np.testing.assert_array_equal(got["clear"].values, clear)
    for name in ("day", "reference", "clear"):
        assert (got[name].transform.a, got[name].transform.e) == (10, -10)
    assert (prob == 0.6).all() and result == [score, alarm]
    np.testing.assert_array_equal(mask, hide(slice(50, 70)))


def fake_packages(monkeypatch, download, model=None):
    un = dict.fromkeys(("weights", "bands", "multipass", "wind", "cloud_mask", "cat_mbmp",
                        "norm_wind", "norm_data", "threshold_prediction", "threshold_pixels"))
    for name, parts in {
        "georeader.geotensor": {"GeoTensor": None},
        "huggingface_hub": {"hf_hub_download": download},
        "marss2l.mars_sentinel2.plume_detection_model": {
            "MODELS": {"MARS-S2L": un}, "MARSS2LModel": model},
    }.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**parts))


def failing(error):
    def fail(*args, **options):
        raise error
    return fail


@pytest.mark.parametrize("error", [OSError, RuntimeError, EOFError, KeyError, UnpicklingError])
def test_weights_that_cannot_be_loaded_have_their_own_error(monkeypatch, error):
    for parts in ((failing(error("x")),), (lambda *a, **o: "file", failing(error("x")))):
        fake_packages(monkeypatch, *parts)
        with pytest.raises(detector.WeightsError, match="weights could not be loaded"):
            detector.load_network.__wrapped__()


@pytest.mark.parametrize("error", [TypeError, AttributeError, NameError, ImportError])
def test_a_mistake_is_not_called_a_weights_problem(monkeypatch, error):
    fake_packages(monkeypatch, lambda *a, **o: "file", failing(error("x")))
    with pytest.raises(error, match="x"):
        detector.load_network.__wrapped__()


@pytest.mark.parametrize("error", ["OSError", "RuntimeError", "AttributeError"])
def test_a_damaged_package_is_an_import_error_without_its_path(tmp_path, monkeypatch, error):
    fake_packages(monkeypatch, None)
    for name in [n for n in sys.modules if n.split(".")[0] == "marss2l"]:
        monkeypatch.delitem(sys.modules, name)
    (tmp_path / "marss2l").mkdir()
    (tmp_path / "marss2l" / "__init__.py").write_text(f"raise {error}({str(tmp_path)!r})")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ImportError, match="requirements-ai.txt") as caught:
        detector.load_network.__wrapped__()
    assert str(tmp_path) not in "".join(traceback.format_exception(caught.value))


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
