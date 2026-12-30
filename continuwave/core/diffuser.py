"""Simulated camera images: the pattern that a diffuser in front of the chip would cast.

The light is given as rays that arrive at the chip. Each is followed back to the diffuser, whose
pattern at that point is what the ray carries to the chip. This is the geometry that the sensor
assumes (a tilt moves the pattern by tilt x distance), so it tests the calculation and the optics
in front, but not how a real diffuser departs from it: diffraction is left out.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial import Delaunay

from continuwave.core.zernike import zernike_surface_at

GRAIN_PX = 3.0  # Size of the speckles
PATTERN_SIDE_PX = 2048  # The pattern repeats after this
MEAN_LEVEL = 60  # Grey level at the default exposure where the light is as strong as average
COARSE_POINTS = 65  # The slopes are smooth, so they are worked out on this grid and interpolated
FEWEST_RAYS = 30  # On the chip
BEAM_REACHES = (1.05, 1.1, 1.15, 1.2, 1.3, 1.4, 1.6)  # Virtual optics: half-widths of the chip
BEAM_POINTS = 81  # Across the beam of virtual optics


@dataclass
class ArrivingRays:
    """Rays where they meet the chip, with its centre at (0, 0). All arrays have one value a ray."""

    pupil_x: np.ndarray  # Position in the beam where it was launched, evenly filled with light
    pupil_y: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    slope_x: np.ndarray  # Tangent of the angle to the axis
    slope_y: np.ndarray


@dataclass
class _BeamMesh:
    """The beam as triangles between neighbouring rays."""

    corners: np.ndarray  # Indices of the three rays of each triangle that has light in it
    launched_area: np.ndarray
    arrived_area: np.ndarray  # Negative where the beam is turned over


class SimulatedDiffuser:
    """A diffuser in front of a camera chip.

    Parameters
    ----------
    shape : tuple of int
        Rows and columns of the chip.
    pixel_size_um, distance_mm : float
        Of the chip, and from the diffuser to the chip.
    """

    def __init__(self, shape: tuple[int, int], pixel_size_um: float, distance_mm: float):
        self.shape = shape
        self.pixel_size_mm = pixel_size_um / 1000
        self.distance_mm = distance_mm

        random = np.random.default_rng(1)  # Always the same diffuser
        noise = random.standard_normal((2, PATTERN_SIDE_PX, PATTERN_SIDE_PX))
        # Smoothed in Fourier space, which makes opposite edges fit together
        frequency = np.fft.fftfreq(PATTERN_SIDE_PX)
        smoothing = np.exp(-2 * (np.pi * GRAIN_PX * frequency) ** 2)
        field = np.fft.ifft2(np.fft.fft2(noise) * smoothing[:, None] * smoothing).real
        pattern = field[0] ** 2 + field[1] ** 2
        self._pattern_spline = spline_filter(
            (pattern / pattern.mean()).astype(np.float32), mode="grid-wrap", output=np.float32
        )

    def image(self, rays: ArrivingRays) -> np.ndarray:
        """Brightness of every pixel, where 1 is the average of the light on the chip.

        Raises
        ------
        ValueError
            If too few rays reach the chip, or they cross each other in front of it, so that
            its light does not have one direction at each point.
        """
        rows, columns = self.shape
        half_width, half_height = columns * self.pixel_size_mm / 2, rows * self.pixel_size_mm / 2
        on_chip = (np.abs(rays.x_mm) < half_width) & (np.abs(rays.y_mm) < half_height)
        if on_chip.sum() < FEWEST_RAYS:
            raise ValueError("Hardly any light reaches the detector")

        mesh = _beam_mesh(rays, half_width, half_height)
        if len(mesh.corners) == 0:
            raise ValueError("Hardly any light reaches the detector")
        if 0.01 < np.mean(mesh.arrived_area < 0) < 0.99:
            raise ValueError("The rays cross in front of the detector: a focus is too close to it")

        interpolate = CloughTocher2DInterpolator(
            np.stack([rays.x_mm, rays.y_mm], axis=1),
            np.stack([rays.slope_x, rays.slope_y, _concentration(mesh, rays.x_mm.size)], axis=1),
        )
        grid = np.linspace(-1, 1, COARSE_POINTS)
        coarse = interpolate(*np.meshgrid(grid * half_width, grid * half_height))
        lit = np.isfinite(coarse[..., 0])
        coarse = np.where(lit[..., None], coarse, 0).astype(np.float32)

        # The coarse grid runs from edge to edge of the chip
        to_coarse_x = ((np.arange(columns) + 0.5) / columns * (COARSE_POINTS - 1)).astype("float32")
        to_coarse_y = ((np.arange(rows) + 0.5) / rows * (COARSE_POINTS - 1)).astype("float32")
        maps = np.meshgrid(to_coarse_x, to_coarse_y)
        slope_x, slope_y, light = cv2.split(cv2.remap(coarse, *maps, cv2.INTER_CUBIC))
        light *= cv2.remap(lit.astype(np.float32), *maps, cv2.INTER_LINEAR) > 0.99
        light *= self._lit_pixels(rays, mesh)

        # Back along each ray to the diffuser
        reach_px = self.distance_mm / self.pixel_size_mm
        from_x = np.arange(columns, dtype=np.float32)[None, :] - slope_x * reach_px
        from_y = np.arange(rows, dtype=np.float32)[:, None] - slope_y * reach_px
        pattern = self._pattern_at(from_x, from_y)
        return np.maximum(pattern * light, 0)

    def _lit_pixels(self, rays: ArrivingRays, mesh: _BeamMesh) -> np.ndarray:
        """1 where light arrives, 0 in shadows."""
        rows, columns = self.shape
        # Far outside the chip the exact position does not matter, but must fit in an integer
        x_px = np.clip(rays.x_mm / self.pixel_size_mm + (columns - 1) / 2, -1e6, 1e6)
        y_px = np.clip(rays.y_mm / self.pixel_size_mm + (rows - 1) / 2, -1e6, 1e6)
        triangles = np.round(np.stack([x_px, y_px], axis=1)[mesh.corners]).astype(np.int32)
        lit = np.zeros(self.shape, np.uint8)
        for triangle in triangles:
            cv2.fillConvexPoly(lit, triangle, 1)
        return lit

    def _pattern_at(self, x_px: np.ndarray, y_px: np.ndarray) -> np.ndarray:
        """The pattern at any position. Not ``cv2.remap``, which rounds positions by up to
        0.04 pixels: more than the sensor's own error."""

        def strip(rows: np.ndarray) -> np.ndarray:
            return map_coordinates(
                self._pattern_spline, [y_px[rows], x_px[rows]], mode="grid-wrap", prefilter=False
            )

        workers = os.cpu_count() or 1
        with ThreadPoolExecutor(workers) as pool:
            strips = pool.map(strip, np.array_split(np.arange(len(x_px)), 4 * workers))
            return np.concatenate(list(strips))


def _beam_mesh(rays: ArrivingRays, half_width: float, half_height: float) -> _BeamMesh:
    """The part of the beam that reaches the chip, without the shadows of blocked rays."""
    pupil = np.stack([rays.pupil_x, rays.pupil_y], axis=1)
    corners = Delaunay(pupil).simplices

    # Rays are launched on a regular grid, so a longer side means that some between are missing
    sides = pupil[corners] - pupil[np.roll(corners, 1, axis=1)]
    longest = np.hypot(sides[..., 0], sides[..., 1]).max(axis=1)
    has_light = longest < 1.2 * np.median(longest)

    x, y = rays.x_mm[corners], rays.y_mm[corners]
    on_chip = (x.min(1) < half_width) & (x.max(1) > -half_width)
    on_chip &= (y.min(1) < half_height) & (y.max(1) > -half_height)
    corners = corners[has_light & on_chip]

    def signed_areas(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        (x0, x1, x2), (y0, y1, y2) = x[corners].T, y[corners].T
        return (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

    launched = signed_areas(rays.pupil_x, rays.pupil_y)
    arrived = signed_areas(rays.x_mm, rays.y_mm) * np.sign(launched)
    return _BeamMesh(corners, np.abs(launched), arrived)


def _concentration(mesh: _BeamMesh, ray_count: int) -> np.ndarray:
    """Brightness at each ray relative to the average: how much the beam shrank around it."""
    launched, arrived = np.zeros(ray_count), np.zeros(ray_count)
    for corner in mesh.corners.T:
        np.add.at(launched, corner, mesh.launched_area)
        np.add.at(arrived, corner, np.abs(mesh.arrived_area))
    concentration = launched / np.maximum(arrived, 1e-12)
    return concentration / (launched.sum() / max(arrived.sum(), 1e-12))


def collimated_rays(width_mm: float, height_mm: float) -> ArrivingRays:
    """Light straight along the axis, over the whole chip."""
    return virtual_optics_rays(width_mm, height_mm, 0, 0, 0, 0, 635)


def virtual_optics_rays(
    width_mm: float,
    height_mm: float,
    distance_mm: float,
    focal_length_mm: float,
    lens_gap_mm: float,
    aberration_waves: float,
    wavelength_nm: float,
    aberration_index: int = 3,
) -> ArrivingRays:
    """Collimated light after a perfect thin lens and one Zernike aberration.

    Parameters
    ----------
    width_mm, height_mm : float
        Of the chip.
    distance_mm : float
        From the diffuser to the chip.
    focal_length_mm, lens_gap_mm : float
        Of the lens, and from the lens to the diffuser. A focal length of 0 is no lens.
    aberration_waves, wavelength_nm, aberration_index : float, float, int
        Size (RMS, with Zemax's sign) and index in ``ZERNIKE_TERMS`` of the aberration, over the circle that fits the
        smaller side of the chip, at the diffuser.
    """
    half_width, half_height = width_mm / 2, height_mm / 2
    # The beam must fill the chip, also if it converges. But aberrations are steepest far out, so
    # rays from there may come back across the chip: leave its edges dark rather than have that.
    chosen = None
    for reach in BEAM_REACHES:
        rays = _virtual_beam(
            reach,
            half_width,
            half_height,
            distance_mm,
            focal_length_mm,
            lens_gap_mm,
            -aberration_waves * wavelength_nm * 1e-6,
            aberration_index,
        )
        if chosen is not None and _folds(rays):
            break
        chosen = rays
        beside = (np.abs(rays.x_mm) >= half_width) | (np.abs(rays.y_mm) >= half_height)
        beside = beside.reshape(BEAM_POINTS, BEAM_POINTS)
        if beside[[0, -1]].all() and beside[:, [0, -1]].all():
            break
    return chosen


def _folds(rays: ArrivingRays) -> bool:
    """Whether part of a virtual beam is turned over compared with its centre."""
    x, y = (values.reshape(BEAM_POINTS, BEAM_POINTS) for values in (rays.x_mm, rays.y_mm))
    (x_down, x_across), (y_down, y_across) = np.gradient(x), np.gradient(y)
    area = x_across * y_down - x_down * y_across
    return bool(np.any(area * area[BEAM_POINTS // 2, BEAM_POINTS // 2] <= 0))


def _virtual_beam(
    reach: float,
    half_width: float,
    half_height: float,
    distance_mm: float,
    focal_length_mm: float,
    lens_gap_mm: float,
    phase_mm: float,
    aberration_index: int,
) -> ArrivingRays:
    """A beam that is ``reach`` times as wide as the chip where it passes the diffuser."""
    axis = np.linspace(-reach, reach, BEAM_POINTS)
    x, y = np.meshgrid(axis * half_width, axis * half_height)

    slope_x, slope_y = np.zeros_like(x), np.zeros_like(y)
    if focal_length_mm:
        to_focus_mm = focal_length_mm - lens_gap_mm
        if abs(to_focus_mm) < 1e-6:
            raise ValueError("The lens focuses on the diffuser")
        slope_x, slope_y = -x / to_focus_mm, -y / to_focus_mm
    if phase_mm:
        radius_mm = min(half_width, half_height)
        step = 1e-4
        for dx, dy, slope in ((step, 0, slope_x), (0, step, slope_y)):
            ahead, behind = (
                zernike_surface_at(
                    aberration_index, x / radius_mm + sign * dx, y / radius_mm + sign * dy
                )
                for sign in (1, -1)
            )
            slope += phase_mm * (ahead - behind) / (2 * step * radius_mm)

    return ArrivingRays(
        x.ravel(),
        y.ravel(),
        (x + distance_mm * slope_x).ravel(),
        (y + distance_mm * slope_y).ravel(),
        slope_x.ravel(),
        slope_y.ravel(),
    )
