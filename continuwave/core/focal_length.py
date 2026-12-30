"""Focal length of whatever was added to the light path since the reference was taken."""

import numpy as np

from continuwave.core.sensor import SensorSettings, Wavefront
from continuwave.core.zernike import ZERNIKE_TERMS, fit_zernikes

DEFOCUS = 3  # Index in ZERNIKE_TERMS
SMALLEST_DEFOCUS_RAD = 0.2  # About the error of a measurement. Less than this may be noise


def _focus_distance_m(defocus_rad: float, wavefront: Wavefront, settings: SensorSettings) -> float:
    """Distance to the focus of a wavefront with this Zernike defocus.

    Light that converges to a focus at distance R has a phase of -pi r^2 / (wavelength R). The
    defocus term contributes 2 x defocus x (r / a)^2, where a is the radius of the circle.
    """
    side_px = wavefront.phase_rad.shape[0] * wavefront.displacement.spacing_px
    radius_m = side_px / 2 * settings.pixel_size_um * 1e-6
    return -np.pi * radius_m**2 / (2 * settings.wavelength_nm * 1e-9 * defocus_rad)


def focal_length_m(
    wavefront: Wavefront, settings: SensorSettings, lens_distance_mm: float = 0.0
) -> float | None:
    """Focal length in metres, positive if the light converges.

    Parameters
    ----------
    wavefront : Wavefront
        Measured with the lens in place, relative to a reference taken without it.
    settings : SensorSettings
        Those the wavefront was measured with.
    lens_distance_mm : float
        From the lens to the diffuser. Unless it is 0, the light of the reference must be
        collimated, so that the focus is one focal length behind the lens.

    Returns
    -------
    float or None
        None if there is too little defocus to tell (see ``longest_focal_length_m``).
    """
    defocus_rad = fit_zernikes(wavefront.phase_rad, len(ZERNIKE_TERMS))[DEFOCUS]
    if abs(defocus_rad) < SMALLEST_DEFOCUS_RAD:
        return None
    return _focus_distance_m(defocus_rad, wavefront, settings) + lens_distance_mm / 1000


def longest_focal_length_m(wavefront: Wavefront, settings: SensorSettings) -> float:
    """The focal length above which the defocus is lost in the noise."""
    return abs(_focus_distance_m(SMALLEST_DEFOCUS_RAD, wavefront, settings))
