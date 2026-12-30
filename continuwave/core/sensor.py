"""The wavefront sensor: a reference image, the settings, and the measurement."""

from dataclasses import dataclass, field, replace

import numpy as np

from continuwave.core.integration import integrate_gradient
from continuwave.core.registration import Displacement, PatternTracker
from continuwave.core.zernike import ZERNIKE_TERMS, fit_zernikes, zernike_names


@dataclass(frozen=True)
class SensorSettings:
    """Geometry of the sensor and options of the calculation."""

    pixel_size_um: float = 5.0
    wavelength_nm: float = 635.0
    diffuser_distance_mm: float = 10.0  # From the diffuser to the camera chip

    frame_scale: float = 0.5  # Images are resized by this factor before the pattern is tracked
    grid_points: int = 64  # Points along each side of the wavefront
    zernike_count: int = len(ZERNIKE_TERMS)
    remove_shift: bool = False  # Remove an overall movement of the pattern (loses the tilt)


# Lowest and highest value that each number may have
SETTING_LIMITS = {
    "pixel_size_um": (0.1, 100),
    "wavelength_nm": (200, 2000),
    "diffuser_distance_mm": (0.1, 1000),
    "frame_scale": (0.05, 1),
    "grid_points": (8, 256),
    "zernike_count": (1, len(ZERNIKE_TERMS)),
}


@dataclass(frozen=True)
class Region:
    """Square part of the image that is analysed, in pixels."""

    left: int
    top: int
    side: int

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Return this part of ``image``."""
        return image[self.top : self.top + self.side, self.left : self.left + self.side]


@dataclass
class Wavefront:
    """Result of one measurement, in Zemax's convention.

    The optical path difference (OPD) is positive where the light is behind, so it has the opposite
    sign of the phase. Converging light has a positive defocus.
    """

    opd_waves: np.ndarray
    displacement: Displacement
    zernike_waves: np.ndarray  # RMS of each of the ZERNIKE_TERMS, with its sign
    zernike_names: list[str] = field(default_factory=list)

    def circle_diameter_mm(self, pixel_size_um: float) -> float:
        """Diameter of the circle that the Zernike terms and the Strehl ratio are for."""
        return self.opd_waves.shape[0] * self.displacement.spacing_px * pixel_size_um / 1000


def square_crop(image: np.ndarray) -> np.ndarray:
    """Return the central square of an image. Zernike polynomials need a circular pupil."""
    side = min(image.shape)
    top, left = (image.shape[0] - side) // 2, (image.shape[1] - side) // 2
    return image[top : top + side, left : left + side]


def opd_from_displacement(displacement: Displacement, settings: SensorSettings) -> np.ndarray:
    """Optical path difference in waves, with Zemax's sign.

    A local tilt of the wavefront moves the pattern by tilt x distance to the diffuser.
    """
    pixel_size_m = settings.pixel_size_um * 1e-6
    distance_m = settings.diffuser_distance_mm * 1e-3
    wavelength_m = settings.wavelength_nm * 1e-9

    tilt_per_px = pixel_size_m / distance_m
    grid_step_m = displacement.spacing_px * pixel_size_m
    waves_per_px = -tilt_per_px * grid_step_m / wavelength_m

    return waves_per_px * integrate_gradient(displacement.x_px, displacement.y_px)


class WavefrontSensor:
    """Measure wavefronts relative to a reference image.

    Examples
    --------
    >>> sensor = WavefrontSensor(SensorSettings(pixel_size_um=3.45))
    >>> sensor.set_reference(reference_image)
    >>> wavefront = sensor.measure(test_image)
    """

    def __init__(self, settings: SensorSettings | None = None):
        self._settings = settings or SensorSettings()
        self._reference: np.ndarray | None = None
        self._region: Region | None = None
        self._tracker: PatternTracker | None = None

    @property
    def settings(self) -> SensorSettings:
        """Geometry and options. Change them with ``update_settings``."""
        return self._settings

    @property
    def reference(self) -> np.ndarray | None:
        """The reference image, or None."""
        return self._reference

    @property
    def region(self) -> Region | None:
        """The part of the image that is analysed, or None for all of it."""
        return self._region

    def update_settings(self, **changes) -> None:
        """Change some of the settings, by name."""
        self._settings = replace(self._settings, **changes)
        self._tracker = None

    def set_reference(self, image: np.ndarray | None) -> None:
        """Use a copy of ``image`` as the reference. None clears it."""
        self._reference = None if image is None else image.copy()
        self._tracker = None

    def set_region(self, region: Region | None) -> None:
        """Analyse only part of the image. None goes back to the whole image."""
        self._region = region
        self._tracker = None

    def measure(self, test: np.ndarray) -> Wavefront:
        """Calculate the wavefront of ``test`` relative to the reference."""
        if self._reference is None:
            raise ValueError("Set a reference image first")
        if test.shape != self._reference.shape:
            raise ValueError("The test image and the reference differ in size")

        if self._tracker is None:
            self._tracker = PatternTracker(
                self._crop(self._reference), self._settings.grid_points, self._settings.frame_scale
            )

        displacement = self._tracker.track(self._crop(test), self._settings.remove_shift)
        opd = opd_from_displacement(displacement, self._settings)
        count = self._settings.zernike_count
        return Wavefront(opd, displacement, fit_zernikes(opd, count), zernike_names(count))

    def _crop(self, image: np.ndarray) -> np.ndarray:
        return image if self._region is None else self._region.crop(image)
