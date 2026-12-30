"""Make the image pairs that both the MATLAB and the Python benchmarks read.

Usage: ``uv run python benchmarks/make_benchmark_data.py <output folder>``

Writes a ``.mat`` file per case. The real case is the example pair in this repository. The
synthetic cases are speckle images displaced by a known field, so that accuracy can be measured.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.io import savemat

EXAMPLE_FOLDER = Path(__file__).parents[1] / "continuwave" / "example_images"


def known_displacement(image_size: int, peak_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Displacement (x, y) in pixels: the gradient of defocus, astigmatism, coma and tilt."""
    axis = np.linspace(-1, 1, image_size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)

    # Gradient of W = 0.5 r^2 + 0.15 (x^2 - y^2) + 0.15 x r^2 + 0.1 y
    displacement_x = x + 0.3 * x + 0.15 * (3 * x**2 + y**2)
    displacement_y = y - 0.3 * y + 0.3 * x * y + 0.1

    scale = peak_px / np.hypot(displacement_x, displacement_y).max()
    return displacement_x * scale, displacement_y * scale


def synthetic_pair(image_size: int, peak_px: float, grain_px: float) -> dict:
    """Speckle images related by a known field: ``reference(p) = test(p + d(p))``."""
    random = np.random.default_rng(1)
    margin = int(2 * peak_px) + 20
    field_size = image_size + 2 * margin
    noise = random.standard_normal((2, field_size, field_size)).astype(np.float32)
    field = [cv2.GaussianBlur(plane, (0, 0), grain_px) for plane in noise]
    speckle = field[0] ** 2 + field[1] ** 2
    speckle *= 60 / speckle.mean()

    displacement_x, displacement_y = known_displacement(image_size, peak_px)
    pixels = np.arange(image_size, dtype=np.float32)
    columns, rows = np.meshgrid(pixels, pixels)
    test = speckle[margin:-margin, margin:-margin]
    reference = cv2.remap(
        speckle,
        columns + margin + displacement_x,
        rows + margin + displacement_y,
        cv2.INTER_CUBIC,
    )

    def as_camera_image(image: np.ndarray) -> np.ndarray:
        noisy = image + random.normal(0, 2, image.shape)
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    return {
        "refImage": as_camera_image(reference),
        "testImage": as_camera_image(test),
        "trueX": displacement_x,
        "trueY": displacement_y,
    }


def main() -> None:
    """Write every case to the folder given on the command line."""
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)

    # The centre square, as the live application crops it
    real = {}
    for name, file_name in (("refImage", "ref.png"), ("testImage", "lens.png")):
        image = cv2.imread(str(EXAMPLE_FOLDER / file_name), cv2.IMREAD_GRAYSCALE)
        real[name] = image[:, 128:1152]

    savemat(folder / "real_1024.mat", real)
    savemat(folder / "synthetic_1024.mat", synthetic_pair(1024, 12, 3))
    savemat(folder / "synthetic_3000.mat", synthetic_pair(3000, 25, 5))  # Basler acA4112


if __name__ == "__main__":
    main()
