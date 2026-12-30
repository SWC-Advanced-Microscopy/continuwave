"""Time the Python wavefront calculation and compare its results with MATLAB's and the truth.

Usage: ``uv run python benchmarks/benchmark_python.py <folder of the benchmark data>``
Run ``make_benchmark_data.py`` and then ``benchmark_matlab.m`` first.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from continuwave.core.integration import integrate_gradient
from continuwave.core.sensor import WavefrontSensor
from continuwave.core.zernike import fit_zernikes

REPEATS = 50


def rms_error_px(x_px: np.ndarray, y_px: np.ndarray, data: dict) -> float:
    """RMS distance from the true displacement, in full-size pixels, without the outer 5%."""
    side = x_px.shape[0]
    true_x, true_y = (
        cv2.resize(data[name], (side, side), interpolation=cv2.INTER_AREA)
        for name in ("trueX", "trueY")
    )
    edge = max(1, side // 20)
    error = np.hypot(x_px - true_x, y_px - true_y)[edge:-edge, edge:-edge]
    return float(np.sqrt(np.mean(error**2)))


def main() -> None:
    """Print one block of results per case."""
    folder = Path(sys.argv[1])
    for path in sorted(folder.glob("real_*.mat")) + sorted(folder.glob("synthetic_*.mat")):
        data = loadmat(path)
        matlab = loadmat(folder / f"matlab_{path.name}")
        sensor = WavefrontSensor()
        sensor.set_reference(data["refImage"])
        sensor.measure(data["testImage"])  # Prepares the reference

        times_ms = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            wavefront = sensor.measure(data["testImage"])
            times_ms.append((time.perf_counter() - start) * 1e3)

        matlab_ms = np.median(matlab["totalTime"]) * 1e3
        python_ms = np.median(times_ms)
        print(
            f"\n{path.stem}: MATLAB {matlab_ms:.0f} ms, Python {python_ms:.1f} ms (median), "
            f"{np.percentile(times_ms, 95):.1f} ms (95%): {matlab_ms / python_ms:.0f}x faster"
        )

        columns = {
            "MATLAB": matlab["zernCoefs"].ravel(),
            "Python": wavefront.zernike_rad,
        }
        if "trueX" in data:
            moved = wavefront.displacement
            demons = matlab["fullGradients"] * 2  # Found at half size
            print(
                f"  displacement error: MATLAB {rms_error_px(demons[..., 0], demons[..., 1], data):.3f} px, "
                f"Python {rms_error_px(moved.x_px, moved.y_px, data):.3f} px"
            )
            # The true wavefront, in the radians of the default settings
            settings = sensor.settings
            to_rad = (
                2
                * np.pi
                * settings.pixel_size_um**2
                / (settings.wavelength_nm * settings.diffuser_distance_mm)
            )
            columns["truth"] = fit_zernikes(
                to_rad * integrate_gradient(data["trueX"], data["trueY"])
            )

        print(f"  {'Zernike terms (rad)':32s}" + "".join(f"{name:>10s}" for name in columns))
        for index, name in enumerate(wavefront.zernike_names):
            print(
                f"  {name:32s}" + "".join(f"{values[index]:10.2f}" for values in columns.values())
            )


if __name__ == "__main__":
    main()
