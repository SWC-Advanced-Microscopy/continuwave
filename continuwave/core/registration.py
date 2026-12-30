"""Measure how the diffuser pattern moved between the reference image and the test image.

The wavefront is smooth, so its displacement field does not need to be found at every pixel (as
MATLAB's ``imregdemons`` does). A square grid of windows is tracked instead, with OpenCV's
pyramidal Lucas-Kanade method.
"""

from dataclasses import dataclass

import cv2
import numpy as np

WINDOW_PX = 31  # Side of each tracked window, in pixels of the downscaled image
PYRAMID_LEVELS = 3  # Halvings above the downscaled image. More levels follow larger movements
STOP_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.01)
OUTLIER_PX = 1.0  # A window this far from the median of its neighbours was tracked wrongly
CUBIC_TERMS = 10  # Terms of a cubic polynomial in x and y
EDGE_MOVEMENT_PX = 0.5  # Windows at the edge that moved further than this are not trusted


@dataclass
class Displacement:
    """Movement of the pattern on a regular grid, in pixels of the full-size image.

    The pattern at ``p`` in the reference is at ``p + (x_px, y_px)`` in the test image.
    """

    x_px: np.ndarray
    y_px: np.ndarray
    spacing_px: float  # Distance between grid points, in pixels of the full-size image
    valid_fraction: float  # Fraction tracked successfully, of the windows not cut off by the edge
    shift_px: tuple[float, float] = (0.0, 0.0)  # Overall (x, y) movement that was removed


class PatternTracker:
    """Track the pattern of one reference image in any number of test images.

    Everything that depends only on the reference is prepared once, here.

    Parameters
    ----------
    reference : np.ndarray
        Square monochrome image, of any integer type.
    grid_points : int
        Number of windows along each side of the image.
    frame_scale : float
        Images are resized by this factor before tracking (at most 1).
    """

    def __init__(self, reference: np.ndarray, grid_points: int = 64, frame_scale: float = 0.5):
        if reference.ndim != 2 or reference.shape[0] != reference.shape[1]:
            raise ValueError("The reference must be a square monochrome image")
        if not 0 < frame_scale <= 1:
            raise ValueError("frame_scale must be above 0 and at most 1")

        self.image_shape = reference.shape
        self._small_side = max(WINDOW_PX, round(reference.shape[0] * frame_scale))
        self._scale = self._small_side / reference.shape[0]
        self._mean = float(reference.mean())
        # OpenCV tracks 8-bit images only, so deeper ones are scaled to fill that range
        peak = max(float(reference.max()), 1.0)
        self._gain = 1.0 if reference.dtype == np.uint8 else 255 / peak

        self._small_reference = self._prepare(reference, self._gain)

        self._spacing = self._small_side / grid_points
        centres = (np.arange(grid_points, dtype=np.float32) + 0.5) * self._spacing - 0.5
        columns, rows = np.meshgrid(centres, centres)
        self._grid_shape = columns.shape
        self._points = np.stack([columns, rows], axis=-1).reshape(-1, 1, 2)

    def track(self, test: np.ndarray, remove_shift: bool = False) -> Displacement:
        """Find the displacement of the pattern in ``test``.

        Parameters
        ----------
        test : np.ndarray
            Image of the same size as the reference.
        remove_shift : bool
            Find the overall shift first (so that it may be large) and subtract it. Use it when
            the sensor has moved since the reference was taken.
        """
        if test.shape != self.image_shape:
            raise ValueError(f"Test image is {test.shape} but the reference is {self.image_shape}")

        # Matching the mean brightness makes the result independent of exposure and laser power
        small_test = self._prepare(test, self._gain * self._mean / max(float(test.mean()), 1e-6))

        shift = self._overall_shift(small_test) if remove_shift else np.zeros(2, np.float32)
        end_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._small_reference,
            small_test,
            self._points,
            self._points + shift,
            winSize=(WINDOW_PX, WINDOW_PX),
            maxLevel=PYRAMID_LEVELS,
            criteria=STOP_CRITERIA,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        movement = (end_points - self._points).reshape(*self._grid_shape, 2)
        tracked = status.reshape(self._grid_shape) == 1
        cut_off = self._cut_off_at_edge(end_points.reshape(movement.shape), movement)
        x, y, valid = _repair(movement, tracked, cut_off)

        removed = (0.0, 0.0)
        if remove_shift:
            removed = (float(x.mean()), float(y.mean()))
            x, y = x - removed[0], y - removed[1]

        return Displacement(
            x_px=x / self._scale,
            y_px=y / self._scale,
            spacing_px=self._spacing / self._scale,
            valid_fraction=float(valid[~cut_off].mean()) if not cut_off.all() else 0.0,
            shift_px=(removed[0] / self._scale, removed[1] / self._scale),
        )

    def _prepare(self, image: np.ndarray, gain: float) -> np.ndarray:
        """Downscale to the working size and convert to 8 bits."""
        size = (self._small_side, self._small_side)
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cv2.convertScaleAbs(small, alpha=gain)

    def _cut_off_at_edge(self, end_points: np.ndarray, movement: np.ndarray) -> np.ndarray:
        """Mask of the windows whose content partly left or entered the picture as it moved.

        Their movement is biased, because the two windows do not show the same thing.
        """
        half_window = WINDOW_PX / 2
        last = self._small_side - 1 - half_window
        start_points = self._points.reshape(movement.shape)
        over_edge = (np.minimum(start_points, end_points) < half_window) | (
            np.maximum(start_points, end_points) > last
        )
        return (over_edge & (np.abs(movement) > EDGE_MOVEMENT_PX)).any(axis=-1)

    def _overall_shift(self, small_test: np.ndarray) -> np.ndarray:
        """Shift (x, y) of the whole pattern, by phase correlation."""
        shift, _ = cv2.phaseCorrelate(
            self._small_reference.astype(np.float32), small_test.astype(np.float32)
        )
        return np.array(shift, np.float32)


def _repair(
    movement: np.ndarray, tracked: np.ndarray, cut_off: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace the windows that cannot be trusted with a smooth surface through the others.

    Returns
    -------
    tuple of np.ndarray
        The x and y movements and the mask of windows that were tracked correctly.
    """
    usable = tracked & ~cut_off
    if usable.sum() < 2 * CUBIC_TERMS:
        raise ValueError("The pattern of the reference was not found in the test image")

    # Wrongly tracked windows stand out from their neighbours. Lost ones have no meaningful
    # value, so they must not influence the median
    x, y = movement[..., 0].copy(), movement[..., 1].copy()
    for component in (x, y):
        component[~usable] = _cubic_surface(component, usable)[~usable]
    departure = np.hypot(x - cv2.medianBlur(x, 5), y - cv2.medianBlur(y, 5))
    valid = usable & (departure < OUTLIER_PX)

    if valid.sum() >= 2 * CUBIC_TERMS and not valid.all():
        for component in (x, y):
            component[~valid] = _cubic_surface(component, valid)[~valid]
    return x, y, valid


def _cubic_surface(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Least-squares cubic polynomial in x and y through the values inside ``mask``."""
    rows, columns = values.shape
    y, x = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, columns), indexing="ij")
    terms = np.stack([x**i * y**j for i in range(4) for j in range(4 - i)], axis=-1)
    coefficients, *_ = np.linalg.lstsq(terms[mask], values[mask], rcond=None)
    return (terms @ coefficients).astype(values.dtype)
