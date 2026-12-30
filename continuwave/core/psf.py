"""Focal spots calculated from a wavefront: the Strehl ratio and the 3D point spread function.

Both take the circle inscribed in the wavefront as the pupil of a perfect objective, evenly
filled with light, and ignore polarisation.
"""

from dataclasses import dataclass

import cv2
import numpy as np

PUPIL_POINTS = 128  # Samples across the pupil
LATERAL_POINTS = 81  # Odd, so that the centre is a sample
AXIAL_POINTS = 41


@dataclass
class PointSpreadFunction:
    """Intensity around the focus, where 1 is the peak without aberrations."""

    intensity: np.ndarray  # Indexed as [z, y, x]
    z_um: np.ndarray
    lateral_um: np.ndarray  # Positions along both x and y

    def brightest(self) -> tuple[int, int, int]:
        """Indices (z, y, x) of the brightest point."""
        return np.unravel_index(self.intensity.argmax(), self.intensity.shape)


def strehl_ratio(opd_waves: np.ndarray) -> float:
    """Intensity at the nominal focus relative to that of a flat wavefront, from 0 to 1.

    Remove the tilt first: it only moves the spot sideways, but lowers this number.
    """
    inside = _pupil_radius(opd_waves.shape[0]) <= 1
    return float(np.abs(np.exp(-2j * np.pi * opd_waves[inside]).mean()) ** 2)


def point_spread_function(
    opd_waves: np.ndarray,
    wavelength_nm: float,
    numerical_aperture: float,
    refractive_index: float = 1.0,
    field_scale: float = 1.0,
) -> PointSpreadFunction:
    """Calculate the 3D point spread function of a square wavefront.

    Parameters
    ----------
    opd_waves : np.ndarray
        Wavefront at the pupil, with Zemax's sign.
    wavelength_nm : float
        Wavelength in vacuum.
    numerical_aperture, refractive_index : float
        Of the objective and of the medium at its focus.
    field_scale : float
        1 shows about four diffraction-limited spots each way. Larger values show more.
    """
    if not 0 < numerical_aperture < refractive_index:
        raise ValueError("The numerical aperture must be below the refractive index")

    size = (PUPIL_POINTS, PUPIL_POINTS)
    opd = cv2.resize(opd_waves.astype(np.float64), size, interpolation=cv2.INTER_CUBIC)
    radius = _pupil_radius(PUPIL_POINTS)
    pupil = np.where(radius <= 1, np.exp(-2j * np.pi * opd), 0)
    pupil /= np.count_nonzero(radius <= 1)  # A flat wavefront then has a peak of 1

    # Refractive index times the cosine of the angle of each ray to the axis
    axial_index = np.sqrt(np.maximum(refractive_index**2 - (numerical_aperture * radius) ** 2, 0))
    edge_index = np.sqrt(refractive_index**2 - numerical_aperture**2)

    wavelength_um = wavelength_nm / 1000
    lateral_reach = 4 * field_scale * wavelength_um / numerical_aperture
    axial_reach = 4 * field_scale * wavelength_um / (refractive_index - edge_index)
    lateral_um = np.linspace(-lateral_reach, lateral_reach, LATERAL_POINTS)
    z_um = np.linspace(-axial_reach, axial_reach, AXIAL_POINTS)

    # A Fourier transform written as matrix products gives just the small field that is needed
    wavenumber = 2 * np.pi / wavelength_um
    to_focus = np.exp(
        1j * wavenumber * numerical_aperture * np.outer(lateral_um, _pupil_axis(PUPIL_POINTS))
    )
    defocus = np.exp(1j * wavenumber * z_um[:, None, None] * axial_index)
    field = to_focus @ (pupil * defocus) @ to_focus.T
    return PointSpreadFunction(np.abs(field) ** 2, z_um, lateral_um)


def _pupil_axis(side: int) -> np.ndarray:
    return (np.arange(side) + 0.5) * 2 / side - 1


def _pupil_radius(side: int) -> np.ndarray:
    axis = _pupil_axis(side)
    return np.hypot(axis[None, :], axis[:, None])
