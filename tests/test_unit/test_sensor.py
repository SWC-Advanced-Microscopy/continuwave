"""Check the calculation against wavefronts that are known exactly."""

import cv2
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from continuwave.core.integration import integrate_gradient
from continuwave.core.sensor import Region, WavefrontSensor
from continuwave.core.zernike import (
    ZERNIKE_TERMS,
    fit_zernikes,
    subtract_terms,
    zernike_surface,
    zernike_surface_at,
)

# Each window averages the curvature inside it, which biases the tilt in small images (about 0.4 rad for
# 8 rad of coma at 512 px), so the tests use the size of a real image.
SIDE = 1024


def speckle_pair(shift_x: np.ndarray, shift_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference and test images whose displacement field is the one given."""
    margin = 120
    random = np.random.default_rng(0)
    noise = random.standard_normal((SIDE + 2 * margin,) * 2).astype(np.float32)
    pattern = cv2.GaussianBlur(noise, (0, 0), 3)
    pattern = np.clip(100 + 40 * pattern / pattern.std(), 0, 255)

    columns, rows = np.meshgrid(np.arange(SIDE), np.arange(SIDE))
    # Not cv2.remap, which rounds positions to 1/32 pixel
    reference = map_coordinates(pattern, [rows + margin + shift_y, columns + margin + shift_x])
    test = pattern[margin:-margin, margin:-margin]
    return tuple(np.clip(np.round(image), 0, 255).astype(np.uint8) for image in (reference, test))


@pytest.mark.parametrize("index", range(1, len(ZERNIKE_TERMS)))
def test_every_zernike_survives_integration(index):
    """Tilt and oblique astigmatism included, which the MATLAB integration loses."""
    surface = zernike_surface(index, 128)
    slope_y, slope_x = np.gradient(surface)

    coefficients = fit_zernikes(integrate_gradient(slope_x, slope_y), len(ZERNIKE_TERMS))

    expected = np.zeros(len(ZERNIKE_TERMS))
    expected[index] = 1
    np.testing.assert_allclose(coefficients, expected, atol=0.02)


def test_only_tilt_is_subtracted():
    """Coma, which also varies linearly near the centre, is left alone."""
    coma = zernike_surface(7, 128)
    tilted = coma + 5 * zernike_surface(1, 128) - 3 * zernike_surface(2, 128)
    np.testing.assert_allclose(subtract_terms(tilted, [1, 2]), coma, atol=0.06)


@pytest.mark.parametrize("index", [3, 4, 5, 7])
def test_wavefront_of_known_images(index):
    """Images made from a known wavefront give it back, in waves RMS and with Zemax's sign."""
    sensor = WavefrontSensor()
    settings = sensor.settings
    amplitude_waves = 0.5

    # Displacement (px) = -slope of the path difference (waves / px) x wavelength x distance / px^2
    px_per_slope = -settings.wavelength_nm * settings.diffuser_distance_mm
    px_per_slope /= settings.pixel_size_um**2
    slope_y, slope_x = np.gradient(amplitude_waves * zernike_surface(index, SIDE))
    reference, test = speckle_pair(slope_x * px_per_slope, slope_y * px_per_slope)

    sensor.set_reference(reference)
    wavefront = sensor.measure(test)

    expected = np.zeros(settings.zernike_count)
    expected[index] = amplitude_waves
    np.testing.assert_allclose(wavefront.zernike_waves, expected, atol=0.015)
    assert wavefront.displacement.valid_fraction > 0.95


def test_large_shift_is_removed():
    """A movement of the whole pattern is found, reported and subtracted."""
    reference, test = speckle_pair(np.full((SIDE, SIDE), 45.0), np.full((SIDE, SIDE), -30.0))
    sensor = WavefrontSensor()
    sensor.update_settings(remove_shift=True)
    sensor.set_reference(reference)

    wavefront = sensor.measure(test)

    np.testing.assert_allclose(wavefront.displacement.shift_px, (45, -30), atol=0.5)
    np.testing.assert_allclose(wavefront.zernike_waves, 0, atol=0.04)


def test_brightness_and_bit_depth_do_not_matter():
    """A dimmer, 12-bit pair gives the same result as the 8-bit pair."""
    shift = np.tile(np.linspace(-3, 3, SIDE), (SIDE, 1))
    reference, test = speckle_pair(shift, np.zeros_like(shift))
    sensor = WavefrontSensor()
    sensor.set_reference(reference)
    expected = sensor.measure(test).zernike_waves

    sensor.set_reference(reference.astype(np.uint16) * 16)
    result = sensor.measure(test.astype(np.uint16) * 10).zernike_waves

    np.testing.assert_allclose(result, expected, atol=0.012)


def test_region_and_invalid_images():
    """A region is analysed alone; mismatched or missing images raise a clear error."""
    reference, test = speckle_pair(np.zeros((SIDE, SIDE)), np.zeros((SIDE, SIDE)))
    sensor = WavefrontSensor()
    with pytest.raises(ValueError, match="reference"):
        sensor.measure(test)

    sensor.set_reference(reference)
    sensor.set_region(Region(left=100, top=50, side=256))
    assert sensor.measure(test).displacement.spacing_px == pytest.approx(256 / 64)

    with pytest.raises(ValueError, match="size"):
        sensor.measure(test[:-1])


@pytest.mark.parametrize("stretch", [-0.16, 0.12])
def test_strong_lens_is_followed(stretch):
    """A pattern that shrinks or grows a lot, off centre, is tracked almost everywhere."""
    offset = np.arange(SIDE) - SIDE / 2
    x, y = np.meshgrid((offset - 60) * stretch, (offset + 40) * stretch)
    reference, test = speckle_pair(x, y)
    sensor = WavefrontSensor()
    sensor.set_reference(reference)

    displacement = sensor.measure(test).displacement

    assert displacement.valid_fraction > 0.95
    grid = (np.arange(64) + 0.5) * SIDE / 64 - 0.5
    expected = np.tile((grid - SIDE / 2 - 60) * stretch, (64, 1))
    np.testing.assert_allclose(displacement.x_px[8:-8, 8:-8], expected[8:-8, 8:-8], atol=0.1)


def test_missing_pattern_is_an_error():
    """A dark image, noise or another pattern gives an error, not a huge wavefront."""
    zeros = np.zeros((SIDE, SIDE))
    reference, _ = speckle_pair(zeros, zeros)
    sensor = WavefrontSensor()
    sensor.set_reference(reference)
    noise = np.random.default_rng(5).integers(0, 255, (SIDE, SIDE), dtype=np.uint8)
    for wrong in (np.zeros_like(reference), noise, np.rot90(reference).copy()):
        with pytest.raises(ValueError, match="not found"):
            sensor.measure(wrong)


def test_same_terms_as_raycrafter():
    """Order, names and scale, so that coefficients of both programs can be compared."""
    theirs = pytest.importorskip("raycrafter.core.zernike")
    axis = np.linspace(-0.7, 0.7, 21)
    x, y = np.meshgrid(axis, axis)
    for index, (term, (_, _, name)) in enumerate(zip(theirs.zernike_terms(), ZERNIKE_TERMS)):
        assert term.name == name
        np.testing.assert_allclose(
            zernike_surface_at(index, x, y), theirs.zernike_values(term, x, y)
        )
