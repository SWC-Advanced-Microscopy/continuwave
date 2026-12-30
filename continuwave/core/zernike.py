"""Zernike polynomials and their fit to a wavefront.

Same order, names and scaling as the MATLAB version: each polynomial reaches 1 at the edge of the
unit circle, and rows increase downwards (y is positive at the bottom of the image).
"""

import math
from collections.abc import Iterable
from functools import lru_cache

import numpy as np

# (radial order n, azimuthal order m, name)
ZERNIKE_TERMS = (
    (0, 0, "piston"),
    (1, -1, "vertical tilt"),
    (1, 1, "horizontal tilt"),
    (2, 0, "defocus"),
    (2, -2, "oblique astigmatism"),
    (2, 2, "vertical astigmatism"),
    (3, -1, "vertical coma"),
    (3, 1, "horizontal coma"),
    (3, -3, "vertical trefoil"),
    (3, 3, "oblique trefoil"),
    (4, 0, "primary spherical"),
    (4, -2, "oblique secondary astigmatism"),
    (4, 2, "vertical secondary astigmatism"),
    (4, -4, "oblique quadrafoil"),
    (4, 4, "vertical quadrafoil"),
)


def zernike_names(count: int) -> list[str]:
    """Names of the first ``count`` terms."""
    return [name for _, _, name in ZERNIKE_TERMS[:count]]


def edge_to_rms(name: str) -> float:
    """Factor from a coefficient here (the value at the edge) to that term's own RMS.

    RMS is what optical design programs such as Zemax and RayCrafter report.
    """
    n, m = next((n, m) for n, m, known in ZERNIKE_TERMS if known == name)
    return 1 / math.sqrt((n + 1) * (1 if m == 0 else 2))


def zernike_polynomial(n: int, m: int, radius: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Value of the polynomial of radial order ``n`` and azimuthal order ``m``."""
    order = abs(m)
    radial = np.zeros_like(radius)
    for k in range((n - order) // 2 + 1):
        coefficient = (-1) ** k * math.factorial(n - k)
        coefficient /= (
            math.factorial(k)
            * math.factorial((n + order) // 2 - k)
            * math.factorial((n - order) // 2 - k)
        )
        radial += coefficient * radius ** (n - 2 * k)

    return radial * (np.sin(order * angle) if m < 0 else np.cos(order * angle))


@lru_cache(maxsize=8)
def _fit_matrices(side: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Mask of the inscribed circle, and the matrix that turns its pixels into coefficients."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1  # Pixel centres; the image spans -1 to 1
    x, y = np.meshgrid(axis, axis)
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    inside = radius <= 1

    basis = np.stack(
        [
            zernike_polynomial(n, m, radius[inside], angle[inside])
            for n, m, _ in ZERNIKE_TERMS[:count]
        ],
        axis=1,
    )
    return inside, np.linalg.pinv(basis)


def zernike_surface(index: int, side: int) -> np.ndarray:
    """One term of ``ZERNIKE_TERMS`` over a whole square image, 1 at the edge of its circle."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1
    return zernike_surface_at(index, *np.meshgrid(axis, axis))


def zernike_surface_at(index: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One term of ``ZERNIKE_TERMS`` at positions where the circle has a radius of 1."""
    n, m, _ = ZERNIKE_TERMS[index]
    return zernike_polynomial(n, m, np.hypot(x, y), np.arctan2(y, x))


def subtract_terms(phase: np.ndarray, indices: Iterable[int]) -> np.ndarray:
    """Return a square phase image without some of the ``ZERNIKE_TERMS``, given by index."""
    coefficients = fit_zernikes(phase, len(ZERNIKE_TERMS))
    remaining = phase.copy()
    for index in indices:
        remaining -= coefficients[index] * zernike_surface(index, phase.shape[0])
    return remaining


def fit_zernikes(phase: np.ndarray, count: int = 13) -> np.ndarray:
    """Least-squares Zernike coefficients of the circle inscribed in a square phase image.

    The coefficients have the units of ``phase``. Piston is set to zero: it cannot be measured.
    """
    if phase.shape[0] != phase.shape[1]:
        raise ValueError("The phase image must be square")
    if not 1 <= count <= len(ZERNIKE_TERMS):
        raise ValueError(f"The number of terms must be from 1 to {len(ZERNIKE_TERMS)}")

    inside, fit_matrix = _fit_matrices(phase.shape[0], count)
    coefficients = fit_matrix @ phase[inside]
    coefficients[0] = 0
    return coefficients
