"""Check the focal length with images displaced as a lens would displace them."""

import numpy as np
import pytest
from test_sensor import SIDE, speckle_pair

from continuwave.core.focal_length import focal_length_m, longest_focal_length_m
from continuwave.core.sensor import Region, SensorSettings, WavefrontSensor

SETTINGS = SensorSettings(pixel_size_um=4, wavelength_nm=532, diffuser_distance_mm=15)


def measure_lens(focus_distance_m: float, region: Region | None = None):
    """Wavefront of collimated light that converges to a focus at this distance."""
    # A ray at height x reaches the axis at the focus, so over the 15 mm it moves by -x 15 mm / R
    offset = np.arange(SIDE) - (SIDE - 1) / 2
    x, y = np.meshgrid(offset, offset)
    shrink = -SETTINGS.diffuser_distance_mm * 1e-3 / focus_distance_m
    reference, test = speckle_pair(x * shrink, y * shrink)

    sensor = WavefrontSensor(SETTINGS)
    sensor.set_reference(reference)
    sensor.set_region(region)
    return sensor.measure(test)


@pytest.mark.parametrize("true_m", [0.5, 2.0, -1.0])
def test_known_focal_lengths(true_m):
    """Converging lenses are positive and diverging ones negative."""
    assert focal_length_m(measure_lens(true_m), SETTINGS) == pytest.approx(true_m, rel=0.01)


def test_region_and_lens_distance():
    """Neither the size nor the position of the region matters. The gap to the lens is added."""
    wavefront = measure_lens(0.5, Region(left=100, top=300, side=600))
    assert focal_length_m(wavefront, SETTINGS) == pytest.approx(0.5, rel=0.02)
    assert focal_length_m(wavefront, SETTINGS, 100) == pytest.approx(0.6, rel=0.02)


def test_no_lens():
    """Without a lens there is no focal length, only a lower limit."""
    wavefront = measure_lens(1e9)
    assert focal_length_m(wavefront, SETTINGS) is None
    assert longest_focal_length_m(wavefront, SETTINGS) > 10
