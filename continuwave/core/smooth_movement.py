"""A smooth movement of the pattern over the whole image, described by cubic polynomials."""

import numpy as np

CUBIC_POWERS = [(i, j) for i in range(4) for j in range(4 - i)]  # Of x and y
PLANE_POWERS = [(i, j) for i, j in CUBIC_POWERS if i + j <= 1]


class SmoothMovement:
    """Movement (x, y) in pixels at any point of a square image.

    Parameters
    ----------
    side_px : int
        Size of the image.
    shift_px : tuple of float
        The same movement everywhere, to start with.
    """

    def __init__(self, side_px: int, shift_px: tuple[float, float] = (0.0, 0.0)):
        self._side_px = side_px
        self._coefficients = np.zeros((2, 4, 4))  # Indexed as [x or y movement, y power, x power]
        self._coefficients[:, 0, 0] = shift_px

    @classmethod
    def fit(
        cls, side_px: int, points: np.ndarray, movement: np.ndarray, plane: bool = False
    ) -> "SmoothMovement":
        """Least-squares fit to the movements (rows of x, y) of some points (rows of x, y).

        A plane is safer than a cubic if the points cover only a small part of the image.
        """
        powers = PLANE_POWERS if plane else CUBIC_POWERS
        smooth = cls(side_px)
        x, y = smooth._normalise(points).T
        terms = np.stack([x**i * y**j for i, j in powers], axis=1)
        coefficients, *_ = np.linalg.lstsq(terms, movement, rcond=None)
        for (i, j), values in zip(powers, coefficients):
            smooth._coefficients[:, j, i] = values
        return smooth

    def at(self, points: np.ndarray) -> np.ndarray:
        """Movements of points, both as rows of x, y."""
        x, y = self._normalise(points).T
        return np.stack(
            [
                sum(component[j, i] * x**i * y**j for i, j in CUBIC_POWERS)
                for component in self._coefficients
            ],
            axis=1,
        )

    def pixel_maps(self) -> tuple[np.ndarray, np.ndarray]:
        """Where every pixel moves to (x and y), as ``cv2.remap`` takes them."""
        pixels = np.arange(self._side_px, dtype=np.float32)
        position = self._normalise(pixels)
        powers = np.stack([position**i for i in range(4)], axis=1).astype(np.float32)
        move_x, move_y = (
            powers @ component.astype(np.float32) @ powers.T for component in self._coefficients
        )
        return move_x + pixels[None, :], move_y + pixels[:, None]

    def _normalise(self, positions: np.ndarray) -> np.ndarray:
        """Pixels to the range -1 to 1, which keeps the fit well conditioned."""
        return (positions + 0.5) * 2 / self._side_px - 1
