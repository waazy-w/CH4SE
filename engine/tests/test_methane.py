"""Offline tests with made-up scenes."""

from types import SimpleNamespace

import numpy as np
import pytest

from ch4se.methane import methane_signal

SIZE = 200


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
