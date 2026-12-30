"""Check the Strehl ratio and the point spread function against theory."""

import numpy as np
import pytest

from continuwave.core.psf import point_spread_function, strehl_ratio
from continuwave.core.zernike import ZERNIKE_TERMS, zernike_surface

FLAT = np.zeros((64, 64))


def edge_radian(index: int) -> np.ndarray:
    """One of the round Zernike terms, with a phase of one radian at the edge of the pupil."""
    radial_order = ZERNIKE_TERMS[index][0]
    return -zernike_surface(index, 128) / np.sqrt(radial_order + 1) / (2 * np.pi)


def full_width_half_maximum(positions: np.ndarray, profile: np.ndarray) -> float:
    """Width of a peak at half its height, on a finely interpolated grid."""
    fine = np.linspace(positions[0], positions[-1], 20001)
    above = fine[np.interp(fine, positions, profile) >= profile.max() / 2]
    return above[-1] - above[0]


def test_strehl_ratio_against_theory():
    """1 for a flat wavefront; (sin a / a)^2 for ``a`` radians of defocus."""
    assert strehl_ratio(FLAT) == pytest.approx(1)
    for amplitude in (0.3, 1.0, 2.0):
        expected = (np.sin(amplitude) / amplitude) ** 2
        assert strehl_ratio(amplitude * edge_radian(3)) == pytest.approx(expected, abs=0.01)


def test_diffraction_limited_widths():
    """0.51 wavelength / NA across the axis, 0.89 wavelength / (n - n cos) along it."""
    aperture, index, wavelength_um = 0.3, 1.33, 0.635
    spot = point_spread_function(FLAT, 635, aperture, index, field_scale=0.5)
    z, y, x = spot.brightest()

    assert (z, y, x) == (20, 40, 40) and spot.intensity.max() == pytest.approx(1)
    across = full_width_half_maximum(spot.lateral_um, spot.intensity[z, y, :])
    along = full_width_half_maximum(spot.z_um, spot.intensity[:, y, x])
    assert across == pytest.approx(0.51 * wavelength_um / aperture, rel=0.03)
    depth = 0.89 * wavelength_um / (index - np.sqrt(index**2 - aperture**2))
    assert along == pytest.approx(depth, rel=0.03)


def test_aberrations_change_the_spot_as_expected():
    """The nominal focus has the Strehl ratio; defocus moves the spot; spherical dims it."""
    spherical = 1.5 * edge_radian(10)
    spot = point_spread_function(spherical, 635, 0.5)
    assert spot.intensity[20, 40, 40] == pytest.approx(strehl_ratio(spherical), abs=0.02)

    # 2 a r^2 radians of defocus is cancelled by a shift of 2 a / (k (n - n cos)), at low NA
    amplitude, aperture = 4.0, 0.1
    spot = point_spread_function(amplitude * edge_radian(3), 635, aperture)
    z, _, _ = spot.brightest()
    shift_um = 2 * amplitude * 0.635 / (2 * np.pi * (1 - np.sqrt(1 - aperture**2)))
    assert spot.z_um[z] == pytest.approx(shift_um, abs=spot.z_um[1] - spot.z_um[0])
    assert spot.intensity.max() > 0.95


def test_impossible_aperture():
    """An NA above the refractive index is refused."""
    with pytest.raises(ValueError, match="aperture"):
        point_spread_function(FLAT, 635, 1.2, 1.0)
