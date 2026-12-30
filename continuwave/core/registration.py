"""Measure how the diffuser pattern moved between the reference image and the test image.

The wavefront is smooth, so its displacement field does not need to be found at every pixel (as
MATLAB's ``imregdemons`` does). A square grid of windows is tracked instead, with OpenCV's
pyramidal Lucas-Kanade method.

That fails where the pattern moves far or is stretched, as strong lenses do. The part that was
tracked then predicts the movement of the rest. The test image is distorted to undo the predicted
movement, and what is left is tracked. This is repeated until the whole image is covered.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from continuwave.core.smooth_movement import CUBIC_POWERS, SmoothMovement

WINDOW_PX = 31  # Side of each tracked window, in pixels of the downscaled image
BLUR_PX = 1.0  # After downscaling. Halves the bias of movements by a fraction of a pixel
PYRAMID_LEVELS = 3  # Halvings above the downscaled image. More levels follow larger movements
STOP_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.01)
OUTLIER_PX = 1.0  # A window this far from the median of its neighbours was tracked wrongly
EDGE_MOVEMENT_PX = 0.5  # Windows at the edge that moved further than this are not trusted

GOOD_FRACTION = 0.95  # Refine the tracking if a smaller fraction of the windows was tracked
SMALLEST_FRACTION = 0.35  # Below this the pattern was not found. Chance gives about 0.2
SMALLEST_COVERAGE = 0.2  # The same, but of all windows, also those cut off by the edge
LARGEST_STRETCH = 0.03  # Windows that are stretched more than this are tracked less precisely
MOST_ROUNDS = 8  # Of refinement. Even the strongest lenses that work need about four
SEED_WINDOWS = 7  # Side, in windows, of the block that the refinement starts from
AGREEMENT_PX = 2.0  # Windows this close to the prediction are used for the next one
SEARCH_PATCH_PX = 64  # Side of the middle part that is looked for after a large movement
FEWEST_WINDOWS = 2 * len(CUBIC_POWERS)  # Needed to fit a cubic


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


@dataclass
class _Tracks:
    """Movement of every window (rows of x, y), in pixels of the downscaled image."""

    movement: np.ndarray
    valid: np.ndarray  # Tracked, in agreement with the neighbours and not cut off by the edge
    fraction: float  # Fraction tracked successfully, of the windows not cut off by the edge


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

        self._grid_points = grid_points
        self._spacing = self._small_side / grid_points
        centres = (np.arange(grid_points, dtype=np.float32) + 0.5) * self._spacing - 0.5
        columns, rows = np.meshgrid(centres, centres)
        self._points = np.stack([columns.ravel(), rows.ravel()], axis=1)

    def track(self, test: np.ndarray, remove_shift: bool = False) -> Displacement:
        """Find the displacement of the pattern in ``test``.

        Parameters
        ----------
        test : np.ndarray
            Image of the same size as the reference.
        remove_shift : bool
            Find the overall shift first (so that it may be large) and subtract it. Use it when
            the sensor has moved since the reference was taken.

        Raises
        ------
        ValueError
            If the pattern was not found in the test image.
        """
        if test.shape != self.image_shape:
            raise ValueError(f"Test image is {test.shape} but the reference is {self.image_shape}")

        # Matching the mean brightness makes the result independent of exposure and laser power
        small_test = self._prepare(test, self._gain * self._mean / max(float(test.mean()), 1e-6))

        tracks = self._track_windows(
            small_test, self._overall_shift(small_test) if remove_shift else None
        )
        if tracks.valid.mean() < 0.5:
            # A strong tilt moves everything too far to be followed: find the middle first
            moved = self._track_windows(small_test, self._movement_of_middle(small_test))
            if moved.valid.sum() > tracks.valid.sum():
                tracks = moved
        if tracks.fraction < GOOD_FRACTION or self._stretch(tracks) > LARGEST_STRETCH:
            tracks = self._refine(small_test, tracks)
        fewest = max(FEWEST_WINDOWS, SMALLEST_COVERAGE * tracks.valid.size)
        if tracks.fraction < SMALLEST_FRACTION or tracks.valid.sum() < fewest:
            raise ValueError("The pattern of the reference was not found in the test image")

        movement = self._fill_gaps(tracks)
        removed = movement.mean(axis=0) if remove_shift else np.zeros(2)
        grid = (self._grid_points, self._grid_points)
        x, y = ((movement - removed) / self._scale).T
        return Displacement(
            x_px=x.reshape(grid),
            y_px=y.reshape(grid),
            spacing_px=self._spacing / self._scale,
            valid_fraction=tracks.fraction,
            shift_px=tuple(float(value) for value in removed / self._scale),
        )

    def _prepare(self, image: np.ndarray, gain: float) -> np.ndarray:
        """Downscale to the working size and convert to 8 bits."""
        size = (self._small_side, self._small_side)
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cv2.convertScaleAbs(cv2.GaussianBlur(small, (0, 0), BLUR_PX), alpha=gain)

    def _overall_shift(self, small_test: np.ndarray) -> SmoothMovement:
        """Shift of the whole pattern, by phase correlation, in whole pixels."""
        (x, y), _ = cv2.phaseCorrelate(
            self._small_reference.astype(np.float32), small_test.astype(np.float32)
        )
        return SmoothMovement(self._small_side, (round(x), round(y)))

    def _movement_of_middle(self, small_test: np.ndarray) -> SmoothMovement:
        """Movement of the middle of the reference, wherever in the image it went.

        It is small, so that it can be found even if the pattern is also stretched.
        """
        side = min(SEARCH_PATCH_PX, self._small_side)
        start = (self._small_side - side) // 2
        patch = self._small_reference[start : start + side, start : start + side]
        match = cv2.matchTemplate(small_test, patch, cv2.TM_CCOEFF_NORMED)
        _, _, _, (x, y) = cv2.minMaxLoc(match)
        return SmoothMovement(self._small_side, (x - start, y - start))

    def _track_windows(self, small_test: np.ndarray, predicted: SmoothMovement | None) -> _Tracks:
        """Track every window once, after undoing the predicted movement if there is one."""
        if predicted is not None:
            # Repeated edge pixels, because a black border would mislead the windows next to it
            small_test = cv2.remap(
                small_test,
                *predicted.pixel_maps(),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        end_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._small_reference,
            small_test,
            self._points.reshape(-1, 1, 2),
            None,
            winSize=(WINDOW_PX, WINDOW_PX),
            maxLevel=PYRAMID_LEVELS,
            criteria=STOP_CRITERIA,
        )
        end_points = end_points.reshape(-1, 2)
        remainder = end_points - self._points
        movement = remainder if predicted is None else remainder + predicted.at(end_points)

        cut_off = self._cut_off_at_edge(movement, remainder)
        valid = (status.ravel() == 1) & self._agrees_with_neighbours(remainder) & ~cut_off
        fraction = float(valid[~cut_off].mean()) if not cut_off.all() else 0.0
        return _Tracks(movement, valid, fraction)

    def _cut_off_at_edge(self, movement: np.ndarray, remainder: np.ndarray) -> np.ndarray:
        """Mask of the windows whose content partly left or entered the picture as it moved.

        Their movement is biased, because the two windows do not show the same thing. A window
        over the edge of the reference is fine if hardly any movement remained to be tracked.
        """

        def over_edge(points: np.ndarray) -> np.ndarray:
            half_window = WINDOW_PX / 2
            return (points < half_window) | (points > self._small_side - 1 - half_window)

        starts_over = over_edge(self._points) & (np.abs(remainder) > EDGE_MOVEMENT_PX)
        ends_over = over_edge(self._points + movement) & (np.abs(movement) > EDGE_MOVEMENT_PX)
        return (starts_over | ends_over).any(axis=1)

    def _agrees_with_neighbours(self, movement: np.ndarray) -> np.ndarray:
        """Mask of the windows that moved like those around them."""
        departure = [
            component - cv2.medianBlur(component, 5).reshape(component.shape)
            for component in movement.T.reshape(2, self._grid_points, self._grid_points).copy()
        ]
        return np.hypot(*departure).ravel() < OUTLIER_PX

    def _refine(self, small_test: np.ndarray, first: _Tracks) -> _Tracks:
        """Extend the tracking from the part that worked to the rest of the image."""
        seed = self._most_regular_block(first.movement)
        predicted = SmoothMovement.fit(
            self._small_side, self._points[seed], first.movement[seed], plane=True
        )
        best = tracks = first
        for round_number in range(MOST_ROUNDS):
            error = np.hypot(*(tracks.movement - predicted.at(self._points)).T)
            agreeing = tracks.valid & (error < AGREEMENT_PX)
            if agreeing.sum() >= FEWEST_WINDOWS:
                covered = np.ptp(self._points[agreeing], axis=0).min() / self._small_side
                predicted = SmoothMovement.fit(
                    self._small_side,
                    self._points[agreeing],
                    tracks.movement[agreeing],
                    plane=covered < 0.6,
                )
            tracks = self._track_windows(small_test, predicted)
            improved = tracks.fraction > best.fraction + 0.01
            if tracks.fraction > best.fraction:
                best = tracks
            if best.fraction >= GOOD_FRACTION or (round_number >= 2 and not improved):
                break

        if best.valid.sum() < FEWEST_WINDOWS:
            return best
        # Once more, with the stretch of the whole image undone as well as it can be
        predicted = SmoothMovement.fit(
            self._small_side, self._points[best.valid], best.movement[best.valid]
        )
        final = self._track_windows(small_test, predicted)
        # It is far more precise, so it need not cover quite as much
        return final if final.fraction >= min(best.fraction, GOOD_FRACTION) else best

    def _stretch(self, tracks: _Tracks) -> float:
        """Roughly how much the pattern grew or shrank, as a fraction of its size."""
        return float(np.ptp(tracks.movement[tracks.valid], axis=0).max()) / self._small_side

    def _most_regular_block(self, movement: np.ndarray) -> np.ndarray:
        """Mask of the block of windows whose movements are closest to a plane.

        Windows that were tracked wrongly move at random, so this block was tracked correctly.
        """
        side = min(SEED_WINDOWS, self._grid_points)
        field = movement.reshape(self._grid_points, self._grid_points, 2)
        blocks = np.lib.stride_tricks.sliding_window_view(field, (side, side), axis=(0, 1))
        blocks = blocks.reshape(*blocks.shape[:3], side**2)

        rows, columns = np.indices((side, side)).reshape(2, -1)
        plane = np.stack([np.ones(side**2), columns, rows], axis=1)
        remove_plane = np.eye(side**2) - plane @ np.linalg.pinv(plane)
        departure = np.percentile(np.abs(blocks @ remove_plane).max(axis=2), 90, axis=-1)

        row, column = np.unravel_index(departure.argmin(), departure.shape)
        mask = np.zeros((self._grid_points, self._grid_points), bool)
        mask[row : row + side, column : column + side] = True
        return mask.ravel()

    def _fill_gaps(self, tracks: _Tracks) -> np.ndarray:
        """Movements, with a smooth surface in place of the windows that cannot be trusted."""
        movement, valid = tracks.movement.copy(), tracks.valid
        if not valid.all():
            smooth = SmoothMovement.fit(self._small_side, self._points[valid], movement[valid])
            movement[~valid] = smooth.at(self._points[~valid])
        return movement
