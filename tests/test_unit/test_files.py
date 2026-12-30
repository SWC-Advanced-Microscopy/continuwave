from datetime import datetime

import cv2
import numpy as np
import pytest
import tifffile

from continuwave.core import files
from continuwave.core.sensor import SensorSettings

TIME = datetime(2026, 1, 2, 3, 4, 5)


def test_file_name():
    assert files.default_file_name(TIME) == "dws_2026-01-02_03-04-05.tiff"
    assert files.default_file_name(TIME, "lens") == "dws_2026-01-02_03-04-05_lens.tiff"


def test_measurement_round_trip(tmp_path):
    reference = np.arange(600, dtype=np.uint8).reshape(20, 30)
    path = tmp_path / "data.tiff"
    files.save_measurement(
        path,
        reference,
        reference[::-1],
        SensorSettings(pixel_size_um=3.45),
        ["Piston", "Astigmatism 45°"],
        np.array([0, -9.4321]),
        TIME,
        "Cam: one",
    )

    with tifffile.TiffFile(path) as tiff:
        assert len(tiff.pages) == 2
        assert tiff.pages[1].description.splitlines() == [
            "imageID:testImage",
            "pixSize:3.45",
            "lambda:635.00",
            "camDistance:10.00",
            "time_acquired:2026-01-02_03-04-05",
            "camera_name:Cam  one",
            "frameDownscaleFactor:0.50",
            "zernImSize:64",
            "zernConvention:Zemax standard (waves RMS)",
            "zernCoef Piston:0.0000",
            "zernCoef Astigmatism 45 deg:-9.4321",
        ]

    loaded = files.load_measurement(path)
    np.testing.assert_array_equal(loaded.reference, reference)
    np.testing.assert_array_equal(loaded.test, reference[::-1])
    assert loaded.zernikes == {"Piston": 0, "Astigmatism 45 deg": -9.4321}
    assert loaded.settings_changes()["pixel_size_um"] == 3.45
    assert "imageID" not in loaded.metadata


def test_reads_packbits_as_matlab_writes(tmp_path):
    image = np.arange(600, dtype=np.uint8).reshape(20, 30)
    path = tmp_path / "packbits.tiff"
    cv2.imwritemulti(str(path), [image, image], [cv2.IMWRITE_TIFF_COMPRESSION, 32773])
    np.testing.assert_array_equal(files.load_measurement(path).test, image)


def test_unknown_metadata_lines_are_ignored():
    metadata, zernikes = files.parse_metadata("nonsense\nzernCoef defocus:x\nnew:a:b\nlambda:5")
    assert metadata == {"new": "a:b", "lambda": 5.0}
    assert zernikes == {}


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    settings = SensorSettings(grid_points=32, remove_shift=True)
    files.save_settings(settings, path, {"camera": "Simulated"})
    assert files.load_settings(path) == (settings, {"camera": "Simulated"})


def test_missing_or_damaged_settings(tmp_path):
    path = tmp_path / "settings.json"
    assert files.load_settings(path) == (SensorSettings(), {})
    for text in ("{not json", "[1, 2]"):
        path.write_text(text)
        assert files.load_settings(path) == (SensorSettings(), {})

    path.write_text('{"pixel_size_um": "big", "grid_points": 2.5, "wavelength_nm": 500, "x": 1}')
    assert files.load_settings(path) == (SensorSettings(wavelength_nm=500), {"x": 1})


def test_float_images_are_refused(tmp_path):
    """They would otherwise stop the program later on."""
    path = tmp_path / "float.tiff"
    with tifffile.TiffWriter(path) as tiff:
        for _ in range(2):
            tiff.write(np.zeros((32, 32), np.float32), contiguous=False)
    with pytest.raises(ValueError, match="bits per pixel"):
        files.load_measurement(path)


def test_settings_outside_the_limits_are_ignored(tmp_path):
    """The same limits as the boxes in the window, so that both always agree."""
    path = tmp_path / "settings.json"
    path.write_text('{"wavelength_nm": 100, "pixel_size_um": 3.45}')
    settings, _ = files.load_settings(path)
    assert settings.wavelength_nm == 635 and settings.pixel_size_um == 3.45
