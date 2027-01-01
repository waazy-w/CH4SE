"""Offline tests with fake catalogue answers and tiny GeoTIFFs."""

import datetime as dt
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import rasterio
import requests
from rasterio.transform import from_origin

from ch4se import images

LAT, LON = 32.513809, 5.135125
# The corner of the fake 1.2 km tile, 601 m left of and above LAT, LON.
CRS = "EPSG:32631"
X0, Y0 = 699960, 3600000
NAMES = {"swir16": 20, "swir22": 20, "scl": 20, "red": 10, "green": 10, "blue": 10}


def make_entry(name, tile="31SGR", day="2019-11-20", baseline="05.00"):
    """A fake catalogue item without its images."""
    return {
        "id": name,
        "properties": {
            "datetime": f"{day}T10:22:08Z",
            "grid:code": f"MGRS-{tile}",
            "eo:cloud_cover": 1.5,
            "s2:processing_baseline": baseline,
            "s2:product_uri": f"S2A_MSIL2A_X_N0500_R022_T{tile}_Y.SAFE",
        },
    }


def write(path, data, res):
    kind = data.dtype.name
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0],
                       width=data.shape[1], count=1, dtype=kind, crs=CRS,
                       transform=from_origin(X0, Y0, res, res)) as d:
        d.write(data, 1)


def make_item(folder, name, offset=-0.1, values=None, scl=None,
              missing_from_col=60, **entry):
    """A fake catalogue item whose images are columns 0..missing_from_col."""
    values = values or {}
    assets = {}
    for band, res in NAMES.items():
        n = 1200 // res
        if band == "scl":
            data = np.full((n, n), 5, "uint8") if scl is None else scl.copy()
        else:
            data = np.full((n, n), values.get(band, 3000), "uint16")
        data[:, missing_from_col * 20 // res:] = 0
        path = folder / f"{name}_{band}.tif"
        write(path, data, res)
        assets[band] = {"href": str(path)}
        if band != "scl":
            assets[band]["raster:bands"] = [{"scale": 0.0001, "offset": offset}]
    return {**make_entry(name, **entry), "assets": assets}


class Reply:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def json(self):
        return self.data


def serve(monkeypatch, *pages):
    """Answer searches with the given pages in turn, linked by "next"."""
    sent = []

    def post(url, json, timeout, headers):
        assert timeout and headers["User-Agent"] == "ch4se"
        sent.append(json)
        number = json.get("next", 0)
        links = []
        if number + 1 < len(pages):
            links = [{"rel": "next", "href": url,
                      "body": {**json, "next": number + 1}}]
        return Reply({"features": pages[number], "links": links})

    monkeypatch.setattr(images.requests, "post", post)
    return sent


def test_find_days_reads_all_pages_sorted_without_old_versions(monkeypatch):
    late = make_entry("late", day="2019-11-25")
    old = make_entry("old", baseline="02.13")
    new = make_entry("new")
    other = make_entry("other", tile="32SKA")
    sent = serve(monkeypatch, [late, old], [new, other])

    found = images.find_days(LAT, LON, "2019-11-01", "2019-11-30")

    assert len(sent) == 2
    assert [(f["day"], f["tile"], f["item_id"]) for f in found] == [
        ("2019-11-20", "31SGR", "new"),
        ("2019-11-20", "32SKA", "other"),
        ("2019-11-25", "31SGR", "late"),
    ]
    assert found[0]["cloud"] == 1.5


def test_load_scene_shapes_values_and_masks(monkeypatch, tmp_path):
    scl = np.full((60, 60), 5, "uint8")
    scl[30, 30], scl[25, 25], scl[26, 26] = 5, 9, 11
    item = make_item(tmp_path, "a", scl=scl, offset=-0.1,
                     values={"swir16": 5000, "swir22": 4000})
    serve(monkeypatch, [item])

    s = images.load_scene(LAT, LON, "2019-11-20", size_km=0.4)

    assert (s.day, s.tile, s.item_id, s.orbit) == ("2019-11-20", "31SGR", "a", 22)
    assert s.time == "2019-11-20T10:22:08Z"
    assert s.b11.dtype == s.b12.dtype == np.float32
    assert s.b11.shape == s.b12.shape == s.bad.shape == (20, 20)
    assert s.rgb.shape == (40, 40, 3) and s.rgb.dtype == np.uint8
    np.testing.assert_allclose(s.b11, 0.4, rtol=1e-6)
    np.testing.assert_allclose(s.b12, 0.3, rtol=1e-6)
    # The window starts at row and column 30 - 10 = 20.
    assert s.bad[5, 5] and s.bad[6, 6] and s.bad.sum() == 2


def test_missing_pixels_and_window_past_the_edge(monkeypatch, tmp_path):
    item = make_item(tmp_path, "a", missing_from_col=35)
    serve(monkeypatch, [item])

    s = images.load_scene(LAT, LON, "2019-11-20", size_km=2)  # wider than tile

    assert s.b11.shape == (100, 100)
    # Tile columns 0..34 are window columns 20..54; rows 0..59 are 20..79.
    assert np.isfinite(s.b11[20:80, 20:55]).all()
    assert np.isfinite(s.b11).sum() == 60 * 35
    np.testing.assert_array_equal(s.bad, np.isnan(s.b11))
    np.testing.assert_array_equal(s.rgb.any(axis=2), s.rgb[:, :, 0] > 0)
    assert s.rgb[:40].max() == 0


def test_rgb_uses_one_stretch_for_all_colours(monkeypatch, tmp_path):
    item = make_item(tmp_path, "a",
                     values={"red": 6000, "green": 4000, "blue": 2000})
    serve(monkeypatch, [item])

    s = images.load_scene(LAT, LON, "2019-11-20", size_km=0.4)

    assert s.rgb[0, 0].tolist() == [255, 128, 0]


def test_prefers_full_coverage_then_newest_version(monkeypatch, tmp_path):
    part = make_item(tmp_path, "part", tile="31SGR", missing_from_col=35)
    old = make_item(tmp_path, "old", tile="32SKA", baseline="02.13")
    new = make_item(tmp_path, "new", tile="32SKA")
    for order in ([part, old, new], [new, old, part]):
        serve(monkeypatch, order)
        assert images.load_scene(LAT, LON, "2019-11-20", size_km=0.4).item_id == "new"
        s = images.load_scene(LAT, LON, "2019-11-20", tile="31SGR", size_km=0.4)
        assert s.item_id == "part"


def test_no_image_for_the_day_or_tile(monkeypatch, tmp_path):
    serve(monkeypatch, [])
    with pytest.raises(images.NoImageError, match="2019-11-21"):
        images.load_scene(LAT, LON, "2019-11-21")
    serve(monkeypatch, [make_item(tmp_path, "a")])
    with pytest.raises(images.NoImageError, match="99XXX"):
        images.load_scene(LAT, LON, "2019-11-20", tile="99XXX")


@pytest.mark.parametrize("missing_from_col", [10, 0])
def test_place_outside_the_image(monkeypatch, tmp_path, missing_from_col):
    serve(monkeypatch, [make_item(tmp_path, "a", missing_from_col=missing_from_col)])
    with pytest.raises(images.NoImageError, match="outside"):
        images.load_scene(LAT, LON, "2019-11-20", size_km=0.4)


def test_search_retries_then_gives_a_clear_error(monkeypatch):
    calls = []
    monkeypatch.setattr(images.time, "sleep", lambda s: None)

    def post(url, **kwargs):
        calls.append(url)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(images.requests, "post", post)
    with pytest.raises(RuntimeError, match="catalogue"):
        images.find_days(LAT, LON, "2019-11-20", "2019-11-20")
    assert len(calls) == images.TRIES


def test_search_does_not_retry_a_bad_request(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        return Reply({}, status=400)

    monkeypatch.setattr(images.requests, "post", post)
    with pytest.raises(RuntimeError):
        images.find_days(LAT, LON, "2019-11-20", "2019-11-20")
    assert len(calls) == 1


@pytest.fixture
def web(tmp_path):
    """A real local server with one image; it answers 503 `failures` times."""
    write(tmp_path / "a.tif", np.full((60, 60), 7, "uint16"), 20)
    data = (tmp_path / "a.tif").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server.requests += 1
            if server.failures > 0:
                server.failures -= 1
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data)

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests = server.failures = 0
    server.image = f"http://127.0.0.1:{server.server_port}/a.tif"
    threading.Thread(target=server.serve_forever, args=(0.01,)).start()
    yield server
    server.shutdown()
    server.server_close()


def test_read_survives_one_failed_answer(monkeypatch, web):
    monkeypatch.setattr(images.time, "sleep", lambda s: None)
    web.failures = 1
    assert (images._read(web.image, LAT, LON, 10) == 7).all()


def test_read_asks_again_after_a_pause(monkeypatch, web):
    pauses = []

    def sleep(seconds):
        pauses.append(seconds)
        web.failures = 0  # the server recovers while we wait

    monkeypatch.setattr(images.time, "sleep", sleep)
    web.failures = 1000
    assert (images._read(web.image, LAT, LON, 10) == 7).all()
    assert len(pauses) == 1


def test_read_gives_up_clearly_and_works_later(monkeypatch, web):
    seen = [0]  # requests so far, at the end of each try
    monkeypatch.setattr(images.time, "sleep", lambda s: seen.append(web.requests))
    web.failures = 1000
    with pytest.raises(RuntimeError, match="could not read .*a.tif.*503"):
        images._read(web.image, LAT, LON, 10)
    seen.append(web.requests)
    assert len(seen) == images.TRIES + 1
    assert all(np.diff(seen) > 0)  # every try reached the server

    web.failures = 0
    assert (images._read(web.image, LAT, LON, 10) == 7).all()


def test_no_image_message_admits_the_catalogue_gaps(monkeypatch):
    serve(monkeypatch, [])
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    for day in ("2015-06-23", "2017-06-03", "2018-01-02", "2022-06-14", today):
        with pytest.raises(images.NoImageError) as e:
            images.load_scene(LAT, LON, day)
        for words in ("this catalogue has no", day, "one may still exist",
                      "before April 2019 and in 2022"):
            assert words in str(e.value)


@pytest.mark.parametrize("day, reason", [
    ("2015-06-22", "launched on 2015-06-23"),
    ("2999-01-01", "in the future"),
])
def test_no_image_message_for_days_without_any_image(monkeypatch, day, reason):
    serve(monkeypatch, [])
    with pytest.raises(images.NoImageError, match=reason) as e:
        images.load_scene(LAT, LON, day)
    assert "may still exist" not in str(e.value)


def test_no_image_message_names_the_tiles_of_that_day(monkeypatch):
    serve(monkeypatch, [make_entry("a", tile="32SKA"), make_entry("b"),
                        make_entry("c")])
    with pytest.raises(images.NoImageError) as e:
        images.load_scene(LAT, LON, "2019-11-20", tile="99XXX")
    assert str(e.value).endswith("in tile 99XXX; tiles with an image: 31SGR, 32SKA")


NAN, INF = float("nan"), float("inf")
BAD_PLACES = [
    *[("lat", v) for v in (90.1, -90.1, NAN, INF)],
    *[("lon", v) for v in (180.1, -180.1, NAN, -INF)],
]


@pytest.mark.parametrize("name, value", BAD_PLACES)
def test_find_days_refuses_bad_places_before_any_request(monkeypatch, name, value):
    sent = serve(monkeypatch, [])
    place = {"lat": LAT, "lon": LON, name: value}
    with pytest.raises(ValueError, match=name):
        images.find_days(start="2019-11-20", end="2019-11-20", **place)
    assert not sent


@pytest.mark.parametrize("name, value", [
    *BAD_PLACES,
    *[("size_km", v) for v in (0, -5, 221, NAN, INF)],
])
def test_load_scene_refuses_bad_numbers_before_any_request(monkeypatch, name, value):
    sent = serve(monkeypatch, [])
    place = {"lat": LAT, "lon": LON, name: value}
    with pytest.raises(ValueError, match=name):
        images.load_scene(day="2019-11-20", **place)
    assert not sent


def test_reversed_dates_are_refused_before_any_request(monkeypatch):
    sent = serve(monkeypatch, [])
    with pytest.raises(ValueError, match="start is after end"):
        images.find_days(LAT, LON, "2019-11-30", "2019-11-01")
    assert not sent


def test_tile_may_be_lower_case(monkeypatch, tmp_path):
    serve(monkeypatch, [make_item(tmp_path, "a")])
    s = images.load_scene(LAT, LON, "2019-11-20", tile="31sgr", size_km=0.4)
    assert s.tile == "31SGR"


def load_with(monkeypatch, tmp_path, properties):
    item = make_item(tmp_path, "a")
    item["properties"].update(properties)
    serve(monkeypatch, [item])
    return images.load_scene(LAT, LON, "2019-11-20", size_km=0.4)


@pytest.mark.parametrize("elevation, incidence, sun, view", [
    (36.25, 9.5, 53.75, 9.5),
    (90, 0, 0.0, 0.0),
])
def test_load_scene_gives_the_angles(monkeypatch, tmp_path, elevation, incidence,
                                     sun, view):
    s = load_with(monkeypatch, tmp_path, {"view:sun_elevation": elevation,
                                          "view:incidence_angle": incidence})
    assert (s.sun_zenith, s.view_zenith) == (sun, view)
    assert type(s.sun_zenith) is type(s.view_zenith) is float


def test_load_scene_without_angles(monkeypatch, tmp_path):
    s = load_with(monkeypatch, tmp_path, {})
    assert s.sun_zenith is None and s.view_zenith is None


@pytest.mark.parametrize("name, field, value", [
    *[("view:sun_elevation", "sun_zenith", v)
      for v in (None, NAN, INF, -INF, "36.3", True, [36.3], 0, -5, 90.1, 10**30)],
    *[("view:incidence_angle", "view_zenith", v)
      for v in (None, NAN, INF, -INF, "9.9", True, [9.9], 90, -0.1, 180, 10**30)],
])
def test_load_scene_leaves_a_bad_angle_empty(monkeypatch, tmp_path, name, field,
                                             value):
    good = {"view:sun_elevation": 36.25, "view:incidence_angle": 9.5}
    s = load_with(monkeypatch, tmp_path, {**good, name: value})
    assert getattr(s, field) is None
    other = "view_zenith" if field == "sun_zenith" else "sun_zenith"
    assert getattr(s, other) is not None
    assert s.b11.shape == (20, 20)


@pytest.mark.network
def test_real_scene():
    s = images.load_scene(31.6585, 5.9053, "2019-11-20", tile="31SGR")
    assert s.item_id.startswith("S2A_T31SGR_20191120")
    assert s.orbit == 22
    assert 53 < s.sun_zenith < 55
    assert 9 < s.view_zenith < 11
    assert s.b11.shape == s.b12.shape == s.bad.shape == (500, 500)
    assert s.rgb.shape == (1000, 1000, 3)
    assert 0.1 < np.nanmedian(s.b11) < 1
    assert s.bad.mean() < 0.5
