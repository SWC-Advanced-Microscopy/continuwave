"""Where the simulated sensor stands behind a RayCrafter design, and the rays as it sees them.

RayCrafter gives the rays on one plane, square to the axis. Behind the last element they are straight
lines, so the sensor can stand anywhere there, at any angle: only the coordinates change.
"""

from dataclasses import dataclass

import numpy as np

from continuwave.core.diffuser import ArrivingRays

LARGEST_TILT_DEG = 80.0


@dataclass(frozen=True)
class SensorPlacement:
    """Position and angle of the chip. The default is centred on the axis and square to it.

    The offsets are of the chip's centre, from where the axis meets RayCrafter's image plane, along
    the axes of the design. The chip is turned about its centre, about x and then about y, each by
    the right-hand rule, as RayCrafter turns a plate.
    """

    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    offset_z_mm: float = 0.0  # Positive is further along the light
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0

    def centre_mm(self) -> np.ndarray:
        """The chip's centre (x, y, z)."""
        return np.array([self.offset_x_mm, self.offset_y_mm, self.offset_z_mm])

    def axes(self) -> np.ndarray:
        """Unit vectors along the chip's rows, along its columns, and away from the light."""
        about_x, about_y = np.radians([self.tilt_x_deg, self.tilt_y_deg])
        turn_x = np.array(
            [
                [1, 0, 0],
                [0, np.cos(about_x), -np.sin(about_x)],
                [0, np.sin(about_x), np.cos(about_x)],
            ]
        )
        turn_y = np.array(
            [
                [np.cos(about_y), 0, np.sin(about_y)],
                [0, 1, 0],
                [-np.sin(about_y), 0, np.cos(about_y)],
            ]
        )
        return (turn_y @ turn_x).T


@dataclass(frozen=True)
class CentralRay:
    """The ray in the middle of a beam, where it meets RayCrafter's image plane."""

    x_mm: float
    y_mm: float
    slope_x: float  # Tangent of the angle to the axis
    slope_y: float


def facing(ray: CentralRay, offset_z_mm: float = 0.0) -> SensorPlacement:
    """The placement that is centred on a ray and square to it, at this distance along the axis."""
    direction = np.array([ray.slope_x, ray.slope_y, 1.0])
    x, y, z = direction / np.linalg.norm(direction)
    return SensorPlacement(
        offset_x_mm=ray.x_mm + ray.slope_x * offset_z_mm,
        offset_y_mm=ray.y_mm + ray.slope_y * offset_z_mm,
        offset_z_mm=offset_z_mm,
        tilt_x_deg=float(np.degrees(-np.arcsin(y))),
        tilt_y_deg=float(np.degrees(np.arctan2(x, z))),
    )


def rays_on_chip(rays: ArrivingRays, placement: SensorPlacement) -> ArrivingRays:
    """Rays given on RayCrafter's image plane, where they meet the chip and in its own axes.

    Raises
    ------
    ValueError
        If light would reach the chip from behind.
    """
    along_rows, along_columns, normal = placement.axes()
    points = np.stack([rays.x_mm, rays.y_mm, np.zeros_like(rays.x_mm)], axis=1)
    directions = np.stack([rays.slope_x, rays.slope_y, np.ones_like(rays.slope_x)], axis=1)

    towards_chip = directions @ normal
    if np.any(towards_chip <= 0):
        raise ValueError("The sensor is turned so far that light reaches it from behind")
    from_centre = points - placement.centre_mm()
    distance = -(from_centre @ normal) / towards_chip
    on_chip = from_centre + distance[:, None] * directions
    return ArrivingRays(
        rays.pupil_x,
        rays.pupil_y,
        on_chip @ along_rows,
        on_chip @ along_columns,
        (directions @ along_rows) / towards_chip,
        (directions @ along_columns) / towards_chip,
    )


def front_z_mm(
    placement: SensorPlacement, width_mm: float, height_mm: float, diffuser_distance_mm: float
) -> float:
    """How far along the axis the foremost corner of the diffuser is, from the image plane.

    The diffuser is taken to be as large as the chip. Negative is in front of the image plane.
    """
    along_rows, along_columns, normal = placement.axes()
    middle_z = placement.offset_z_mm - diffuser_distance_mm * normal[2]
    to_corner_z = abs(along_rows[2]) * width_mm / 2 + abs(along_columns[2]) * height_mm / 2
    return float(middle_z - to_corner_z)
