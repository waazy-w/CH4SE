"""Offline tests of the methane picture."""

import numpy as np

from ch4se.pictures import methane_picture


def test_methane_picture():
    signal = np.full((6, 6), -0.04)
    signal[0, 0] = np.nan
    picture = methane_picture(signal)
    assert picture.shape == (12, 12, 3)
    assert (picture[:2, :2] == 0).all()
    # A gap must not change its neighbours: filling it with 0 would.
    assert (picture[0, 2] == picture[10, 10]).all()
    assert (picture[2, 2] == picture[10, 10]).all()


def test_picture_colours():
    # Half of full scale and full scale, as inferno colours.
    for signal, colour in ((-0.04, (188, 55, 84)), (-0.08, (252, 255, 164))):
        picture = methane_picture(np.full((4, 4), signal))
        assert (picture == colour).all()


def test_colour_scale_ends():
    # No methane (zero or above) is the darkest colour; anything past full scale is the brightest.
    for signal, colour in ((0.0, (0, 0, 4)), (0.5, (0, 0, 4)), (-0.5, (252, 255, 164))):
        picture = methane_picture(np.full((4, 4), signal))
        assert (picture == colour).all()


def test_picture_is_median_filtered():
    signal = np.zeros((6, 6))
    signal[3, 3] = -0.08  # one noisy pixel must not show
    picture = methane_picture(signal)
    assert (picture == picture[0, 0]).all()


def test_size_is_doubled_and_ready_for_png():
    signal = np.zeros((4, 7))
    signal[:, 4:] = -0.08
    picture = methane_picture(signal)
    assert picture.shape == (8, 14, 3) and picture.dtype == np.uint8
    assert (picture[0::2] == picture[1::2]).all()
    assert (picture[:, 0::2] == picture[:, 1::2]).all()


def test_all_missing_is_black():
    picture = methane_picture(np.full((4, 4), np.nan))
    assert picture.shape == (8, 8, 3) and (picture == 0).all()


def test_input_is_not_changed():
    signal = np.array([[np.nan, -0.5], [0.5, -0.04]])
    before = signal.copy()
    methane_picture(signal)
    np.testing.assert_array_equal(signal, before)
