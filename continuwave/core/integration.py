"""Turn a field of slopes into the surface that has those slopes."""

import numpy as np
from scipy.fft import dctn, idctn


def integrate_gradient(slope_x: np.ndarray, slope_y: np.ndarray) -> np.ndarray:
    """Find the surface whose slopes fit the given ones best, in the least-squares sense.

    The slopes are averaged between neighbouring grid points, which makes them differences of the
    surface. The least-squares surface then obeys a Poisson equation with free edges, which the
    cosine transform solves exactly. Unlike an ordinary Fourier integration this does not assume
    that the wavefront is periodic, and it keeps the tilt.

    Parameters
    ----------
    slope_x, slope_y : np.ndarray
        Change of the surface per grid step, along the columns and the rows.

    Returns
    -------
    np.ndarray
        The surface, with zero mean.
    """
    rows, columns = slope_x.shape
    step_x = (slope_x[:, 1:] + slope_x[:, :-1]) / 2
    step_y = (slope_y[1:, :] + slope_y[:-1, :]) / 2

    divergence = np.diff(step_x, axis=1, prepend=0, append=0)
    divergence += np.diff(step_y, axis=0, prepend=0, append=0)

    # Eigenvalues of the discrete Laplacian with free edges
    eigenvalues = (
        2 * np.cos(np.pi * np.arange(columns) / columns)[None, :]
        + 2 * np.cos(np.pi * np.arange(rows) / rows)[:, None]
        - 4
    )
    eigenvalues[0, 0] = 1  # The mean (piston) cannot be measured; it is set to zero below
    spectrum = dctn(divergence, norm="ortho") / eigenvalues
    spectrum[0, 0] = 0
    return idctn(spectrum, norm="ortho")
