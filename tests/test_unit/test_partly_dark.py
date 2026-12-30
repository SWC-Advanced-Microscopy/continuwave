"""Images that are not lit everywhere, as when the beam is off centre or smaller than the chip."""

import numpy as np
import pytest

from continuwave.core.diffuser import ArrivingRays, SimulatedDiffuser, collimated_rays
from continuwave.core.sensor import Region, SensorSettings, WavefrontSensor

SIDE = 1024
SETTINGS = SensorSettings(diffuser_distance_mm=10)
CHIP_MM = SIDE * SETTINGS.pixel_size_um / 1000
DEFOCUS = 3  # Index in ZERNIKE_TERMS


@pytest.fixture(scope="module")
def diffuser():
    return SimulatedDiffuser((SIDE, SIDE), SETTINGS.pixel_size_um, SETTINGS.diffuser_distance_mm)


def camera_image(light, dark_level=0):
    noise = np.random.default_rng(3).normal(dark_level, 2, light.shape)
    return np.clip(np.round(light * 60 + noise), 0, 255).astype(np.uint8)


def round_beam(diameter_mm, centre_x_mm=0.0, focal_length_mm=np.inf):
    """A round beam that converges a little."""
    axis = np.linspace(-1, 1, 71)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    inside = np.hypot(x, y) <= 1
    x, y = x[inside], y[inside]
    x_mm, y_mm = x * diameter_mm / 2, y * diameter_mm / 2
    return ArrivingRays(
        x, y, x_mm + centre_x_mm, y_mm, -x_mm / focal_length_mm, -y_mm / focal_length_mm
    )


@pytest.fixture
def sensor(diffuser):
    sensor = WavefrontSensor(SETTINGS)
    sensor.set_reference(camera_image(diffuser.image(collimated_rays(CHIP_MM, CHIP_MM))))
    return sensor


@pytest.mark.parametrize("dark_level", [0, 15])
@pytest.mark.parametrize("centre_x_mm", [0.7, 1.1, 2.0])
def test_beam_beside_the_circle_is_refused(diffuser, sensor, centre_x_mm, dark_level):
    """Values from where there is no light once gave a flat wavefront a Strehl ratio of 0."""
    beam = diffuser.image(round_beam(CHIP_MM * 1.06, centre_x_mm))
    with pytest.raises(ValueError, match="Light fills only"):
        sensor.measure(camera_image(beam, dark_level))


@pytest.mark.parametrize("diameter_mm", [CHIP_MM, CHIP_MM * 1.06])
def test_beam_that_fills_the_circle_is_measured(diffuser, sensor, diameter_mm):
    """Dark corners do not matter. Focus at 5 m: r^2 / (4 sqrt(3) f) waves RMS of defocus."""
    focal_length_mm = 5000
    beam = diffuser.image(round_beam(diameter_mm, focal_length_mm=focal_length_mm))
    zernikes = sensor.measure(camera_image(beam)).zernike_waves

    expected = np.zeros(len(zernikes))
    radius_mm = CHIP_MM / 2
    expected[DEFOCUS] = radius_mm**2 / (4 * 3**0.5 * focal_length_mm) / 635e-6
    np.testing.assert_allclose(zernikes, expected, atol=0.01)


def test_region_inside_an_off_centre_beam_is_measured(diffuser, sensor):
    beam = camera_image(diffuser.image(round_beam(3.5, 0.7)))
    sensor.set_region(Region(left=352, top=212, side=600))
    np.testing.assert_allclose(sensor.measure(beam).zernike_waves, 0, atol=0.01)


def test_dark_part_of_the_reference_is_refused(diffuser, sensor):
    everywhere = sensor.reference
    sensor.set_reference(camera_image(diffuser.image(round_beam(4, 0.5))))
    with pytest.raises(ValueError, match="in the reference"):
        sensor.measure(everywhere)
