"""Offline tests of the six-band reader, on the fake images of test_images."""

import numpy as np
import pytest

import test_images
from ch4se import bands, images
from test_images import LAT, LON, make_item, serve, write


@pytest.fixture(autouse=True)
def nir(monkeypatch):
    """Give the fake images the near-infrared band too."""
    monkeypatch.setitem(test_images.NAMES, "nir", 10)


def replace(item, name, data):
    write(item["assets"][name]["href"], data, test_images.NAMES[name])


def test_bands_are_in_network_order_and_match_the_scene(monkeypatch, tmp_path):
    item = make_item(tmp_path, "a", offset=-0.1, values={
        "blue": 2000, "green": 3000, "red": 4000,
        "nir": 5000, "swir16": 6000, "swir22": 7000})
    serve(monkeypatch, [item])

    b = bands.load_bands(LAT, LON, "2019-11-20", size_km=0.4)

    assert (b.lat, b.lon, b.day, b.tile, b.item_id) == (
        LAT, LON, "2019-11-20", "31SGR", "a")
    assert b.time == "2019-11-20T10:22:08Z"
    assert b.values.shape == (6, 40, 40) and b.values.dtype == np.float32
    for band, expected in zip(b.values, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)):
        np.testing.assert_allclose(band, expected, rtol=1e-5)
    assert b.bad.shape == (40, 40) and not b.bad.any()
    scene = images.load_scene(LAT, LON, "2019-11-20", size_km=0.4)
    np.testing.assert_allclose(b.values[4, ::2, ::2], scene.b11, rtol=1e-5)


def slope(res):
    """Brightness that grows steadily with the metres from the corner."""
    metres = np.arange(1200 // res) * res + res // 2
    return (3000 + metres[None, :] + 2 * metres[:, None]).astype("uint16")


@pytest.mark.parametrize("size_km", [0.4, 0.42])
def test_enlarged_bands_stay_in_their_true_position(monkeypatch, tmp_path, size_km):
    item = make_item(tmp_path, "a")
    for name in bands.NAMES:
        replace(item, name, slope(test_images.NAMES[name]))
    serve(monkeypatch, [item])

    b = bands.load_bands(LAT, LON, "2019-11-20", size_km=size_km)

    # On a slope every band must show the same value at the same spot.
    for band in b.values[1:]:
        np.testing.assert_allclose(band, b.values[0], atol=1e-6)


def test_cloud_and_missing_pixels_are_reported(monkeypatch, tmp_path):
    scl = np.full((60, 60), 5, "uint8")
    scl[22, 22] = 9  # cloud at window pixel 2, 2 (20 m)
    item = make_item(tmp_path, "a", scl=scl)
    gap10, gap20 = np.full((120, 120), 3000, "uint16"), np.full((60, 60), 3000, "uint16")
    gap10[50, 50] = 0  # window pixel 10, 10 (10 m)
    gap20[35, 35] = 0  # window pixel 15, 15 (20 m), so 30-31 at 10 m
    replace(item, "nir", gap10)
    replace(item, "swir22", gap20)
    serve(monkeypatch, [item])

    b = bands.load_bands(LAT, LON, "2019-11-20", size_km=0.4)

    expected = np.zeros((40, 40), bool)
    expected[4:6, 4:6] = expected[10, 10] = True
    expected[29:33, 29:33] = True  # one pixel wider: it cannot be enlarged
    np.testing.assert_array_equal(b.bad, expected)
    assert np.isnan(b.values[3, 10, 10]) and np.isnan(b.values[5, 30, 30])
    assert np.isfinite(b.values[3, 4, 4])  # cloudy pixels keep their values


def test_ground_past_the_edge_of_the_image_is_missing(monkeypatch, tmp_path):
    serve(monkeypatch, [make_item(tmp_path, "a")])
    b = bands.load_bands(LAT, LON, "2019-11-20", size_km=2)  # wider than tile
    # The tile is window pixels 40 to 159; its rim cannot be enlarged.
    assert not b.bad[41:159, 41:159].any()
    assert (~b.bad).sum() == 118 * 118


def test_no_image_is_the_same_error_as_for_a_scene(monkeypatch):
    serve(monkeypatch, [])
    with pytest.raises(images.NoImageError, match="2019-11-21"):
        bands.load_bands(LAT, LON, "2019-11-21")


@pytest.mark.network
def test_real_bands():
    b = bands.load_bands(31.6585, 5.9053, "2019-11-20", tile="31SGR")
    assert b.item_id.startswith("S2A_T31SGR_20191120")
    assert b.values.shape == (6, 200, 200) and not b.bad.any()
    # Desert sand: brighter from blue to short-wave infrared.
    medians = np.median(b.values, axis=(1, 2))
    assert (np.diff(medians[:5]) > 0).all() and 0.1 < medians[0] < medians[4] < 1
