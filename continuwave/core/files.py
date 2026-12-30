"""Measurement files and the settings file.

A measurement is a two-page TIFF (page 1 reference, page 2 test) whose ImageDescription holds
``key:value`` lines, the same as MATLAB's ``saveData`` writes, so files go both ways.
"""

import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

from continuwave.core.sensor import SensorSettings
from continuwave.core.zernike import ZERNIKE_TERMS

SETTINGS_PATH = Path.home() / ".continuwave_settings.json"
TIME_FORMAT = "%Y-%m-%d_%H-%M-%S"

# Metadata keys of MATLAB that correspond to settings
METADATA_SETTINGS = {
    "pixSize": "pixel_size_um",
    "lambda": "wavelength_nm",
    "camDistance": "diffuser_distance_mm",
}


@dataclass
class SavedMeasurement:
    """Contents of a measurement file."""

    reference: np.ndarray
    test: np.ndarray
    metadata: dict[str, float | str]
    zernike_rad: dict[str, float]

    def settings_changes(self) -> dict[str, float]:
        """The settings recorded in the file, ready for ``dataclasses.replace``."""
        return {
            name: self.metadata[key]
            for key, name in METADATA_SETTINGS.items()
            if isinstance(self.metadata.get(key), float) and self.metadata[key] > 0
        }


def default_file_name(acquired: datetime, name: str = "") -> str:
    """File name as MATLAB makes it: ``dws_DATE_TIME[_name].tiff``."""
    suffix = f"_{name}" if name else ""
    return f"dws_{acquired.strftime(TIME_FORMAT)}{suffix}.tiff"


def save_measurement(
    path: str | Path,
    reference: np.ndarray,
    test: np.ndarray,
    settings: SensorSettings,
    zernike_names: list[str],
    zernike_rad: np.ndarray,
    acquired: datetime,
    camera_name: str,
) -> None:
    """Write the two images and the metadata."""
    # A colon or a line break in the name would spoil MATLAB's parsing
    camera_name = camera_name.replace(":", " ").replace("\n", " ")
    camera_name = camera_name.encode("ascii", "replace").decode()
    lines = [
        f"pixSize:{settings.pixel_size_um:.2f}",
        f"lambda:{settings.wavelength_nm:.2f}",
        f"camDistance:{settings.diffuser_distance_mm:.2f}",
        f"time_acquired:{acquired.strftime(TIME_FORMAT)}",
        f"camera_name:{camera_name}",
        f"frameDownscaleFactor:{settings.frame_scale:.2f}",
        f"zernImSize:{settings.grid_points}",
    ]
    lines += [f"zernCoef {name}:{value:.3f}" for name, value in zip(zernike_names, zernike_rad)]

    with tifffile.TiffWriter(path) as tiff:
        for image_id, image in (("refImage", reference), ("testImage", test)):
            tiff.write(
                image,
                photometric="minisblack",
                description="\n".join([f"imageID:{image_id}", *lines]),
                metadata=None,
                software=False,
                contiguous=False,
            )


def parse_metadata(text: str) -> tuple[dict[str, float | str], dict[str, float]]:
    """Split ``key:value`` lines into the metadata and the Zernike coefficients.

    Lines that are not understood are ignored.
    """
    metadata: dict[str, float | str] = {}
    zernikes: dict[str, float] = {}
    for line in text.splitlines():
        key, colon, value = line.partition(":")
        if not colon:
            continue
        try:
            number = float(value)
        except ValueError:
            number = None

        if not key.startswith("zernCoef "):
            metadata[key] = value if number is None else number
        elif number is not None:
            zernikes[key.removeprefix("zernCoef ")] = number
    return metadata, zernikes


def load_measurement(path: str | Path) -> SavedMeasurement:
    """Read a file written by this program or by the MATLAB one."""
    with tifffile.TiffFile(path) as tiff:
        if len(tiff.pages) < 2:
            raise ValueError("The file does not hold a reference and a test image")
        reference, test = tiff.pages[0].asarray(), tiff.pages[1].asarray()
        metadata, zernikes = parse_metadata(tiff.pages[0].description)

    if reference.ndim != 2 or reference.shape != test.shape:
        raise ValueError("The images must be monochrome and of the same size")
    metadata.pop("imageID", None)
    return SavedMeasurement(reference, test, metadata, zernikes)


def _is_valid(name: str, value: object, default: object) -> bool:
    """Whether a value read from the settings file can be used."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    whole = isinstance(default, int)
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        return False
    low, high = {
        "frame_scale": (0.05, 1),
        "grid_points": (8, 256),
        "zernike_count": (1, len(ZERNIKE_TERMS)),
    }.get(name, (1e-6, 1e6))
    return low <= value <= high


def load_settings(path: str | Path = SETTINGS_PATH) -> tuple[SensorSettings, dict]:
    """Read the settings file.

    A missing or damaged file, or a bad value, gives the default.

    Returns
    -------
    tuple
        The sensor settings, and the other entries of the file (the camera's settings).
    """
    try:
        stored = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        stored = {}
    if not isinstance(stored, dict):
        stored = {}

    values = {}
    for item in fields(SensorSettings):
        value = stored.pop(item.name, None)
        if _is_valid(item.name, value, item.default):
            values[item.name] = value
    return SensorSettings(**values), stored


def save_settings(
    settings: SensorSettings, path: str | Path = SETTINGS_PATH, extra: dict | None = None
) -> None:
    """Write the settings, and any other entries, as JSON."""
    Path(path).write_text(json.dumps({**(extra or {}), **asdict(settings)}, indent=2))
