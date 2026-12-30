"""Zernike polynomials and their fit to a wavefront.

The convention is that of Zemax's "Zernike Standard Coefficients" and of RayCrafter: Noll's order,
each polynomial with an RMS of 1 over the unit circle, so that a coefficient is that term's own RMS.
Rows of an image are y, increasing downwards.
"""

import math
from collections.abc import Iterable
from functools import lru_cache

import numpy as np

# (radial order n, azimuthal order m: cos if positive and sin if negative, name)
ZERNIKE_TERMS = (
    (0, 0, "Piston"),
    (1, 1, "Tilt x"),
    (1, -1, "Tilt y"),
    (2, 0, "Defocus"),
    (2, -2, "Astigmatism 45°"),
    (2, 2, "Astigmatism 0°"),
    (3, -1, "Coma y"),
    (3, 1, "Coma x"),
    (3, -3, "Trefoil (sin 3θ)"),
    (3, 3, "Trefoil (cos 3θ)"),
    (4, 0, "Spherical"),
    (4, 2, "Secondary astigmatism 0°"),
    (4, -2, "Secondary astigmatism 45°"),
    (4, 4, "Quadrafoil (cos 4θ)"),
    (4, -4, "Quadrafoil (sin 4θ)"),
)
PISTON, TILT_X, TILT_Y, DEFOCUS = range(4)  # Indices in ZERNIKE_TERMS


def zernike_names(count: int) -> list[str]:
    """Names of the first ``count`` terms."""
    return [name for _, _, name in ZERNIKE_TERMS[:count]]


def short_name(name: str) -> str:
    """Abbreviate the longest names, for where there is little room."""
    return name.replace("Secondary", "2nd").replace("stigmatism", "stig.")


def zernike_polynomial(n: int, m: int, radius: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Value of the polynomial of radial order ``n`` and azimuthal order ``m``."""
    to_unit_rms = math.sqrt((n + 1) * (1 if m == 0 else 2))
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

    return to_unit_rms * radial * (np.sin(order * angle) if m < 0 else np.cos(order * angle))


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
    """One term of ``ZERNIKE_TERMS`` over a whole square image."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1
    return zernike_surface_at(index, *np.meshgrid(axis, axis))


def zernike_surface_at(index: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One term of ``ZERNIKE_TERMS`` at positions where the circle has a radius of 1."""
    n, m, _ = ZERNIKE_TERMS[index]
    return zernike_polynomial(n, m, np.hypot(x, y), np.arctan2(y, x))


def subtract_terms(wavefront: np.ndarray, indices: Iterable[int]) -> np.ndarray:
    """Return a square wavefront without some of the ``ZERNIKE_TERMS``, given by index."""
    coefficients = fit_zernikes(wavefront, len(ZERNIKE_TERMS))
    remaining = wavefront.copy()
    for index in indices:
        remaining -= coefficients[index] * zernike_surface(index, wavefront.shape[0])
    return remaining


def fit_zernikes(wavefront: np.ndarray, count: int = len(ZERNIKE_TERMS)) -> np.ndarray:
    """Least-squares Zernike coefficients of the circle inscribed in a square wavefront.

    The coefficients have the units of ``wavefront``. Piston is set to zero: it cannot be measured.
    """
    if wavefront.shape[0] != wavefront.shape[1]:
        raise ValueError("The wavefront must be square")
    if not 1 <= count <= len(ZERNIKE_TERMS):
        raise ValueError(f"The number of terms must be from 1 to {len(ZERNIKE_TERMS)}")

    inside, fit_matrix = _fit_matrices(wavefront.shape[0], count)
    coefficients = fit_matrix @ wavefront[inside]
    coefficients[0] = 0
    return coefficients
