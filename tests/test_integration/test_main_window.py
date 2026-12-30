"""The whole program, headless, with the simulated camera."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from continuwave.core import files  # noqa: E402
from continuwave.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path):
    window = MainWindow(simulated=True, settings_path=tmp_path / "settings.json")
    window.show()
    yield window
    window.close()


def wait_until(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "Timed out"
        QApplication.processEvents()
        time.sleep(0.002)


def set_scene(window, scene):
    """Change the scene and wait for a frame of it."""
    window.settings_panel.scene_box.setCurrentText(scene)
    old = window.frame
    wait_until(lambda: window.frame is not old)


def measure(window):
    old = window.measurement
    window.measure_action.trigger()
    wait_until(lambda: window.measurement is not old and not window.busy)
    wavefront = window.measurement.wavefront
    return dict(zip(wavefront.zernike_names, wavefront.zernike_rad))


def check_lens(zernikes):
    assert zernikes.pop("defocus") == pytest.approx(-9.4, abs=0.4)
    others = [value for name, value in zernikes.items() if "tilt" not in name]
    assert max(map(abs, others)) < 0.5


def take_reference(window):
    wait_until(lambda: window.frame is not None)
    window.set_reference_action.trigger()
    set_scene(window, "lens")


def test_measure_save_and_load(window, tmp_path):
    take_reference(window)
    check_lens(measure(window))
    assert window.results_view.phase_map.image_item.image is not None
    assert "Peak to valley" in window.results_view.stats_label.text()
    assert len(window.results_view.zernike_bars.opts["width"]) == 12
    window.results_view.subtract_tilt_box.setChecked(True)
    window.results_view.units_box.setCurrentText("waves")
    assert len(window.results_view.zernike_bars.opts["width"]) == 10

    path = tmp_path / "data.tiff"
    window.save(path)
    saved = files.load_measurement(path)

    window.clear_reference_action.trigger()
    window.measurement = None
    window.load(path)
    wait_until(lambda: window.measurement is not None)
    assert not window.video_running
    assert window.measurement.test.shape == saved.test.shape
    check_lens(dict(zip(saved.zernike_rad, window.measurement.wavefront.zernike_rad)))


def test_live_mode_and_region(window):
    window.live_action.setChecked(True)  # Refused without a reference
    assert not window.live_action.isChecked()

    take_reference(window)
    window.live_action.setChecked(True)
    seen = []
    window.worker.measured.connect(seen.append)
    wait_until(lambda: len(seen) >= 3)

    window.live_view.roi_box.setChecked(True)
    region = window.live_view.region()
    assert region.side == 768 and region.left == 128
    window.live_view.roi.setPos((5000, -50))  # Kept inside the image
    region = window.live_view.region()
    assert (region.left, region.top) == (1024 - region.side, 0)
    count = len(seen)
    wait_until(lambda: len(seen) >= count + 3)
    assert seen[-1].wavefront.displacement.spacing_px == pytest.approx(region.side / 64, rel=0.01)

    window.live_action.setChecked(False)
    wait_until(lambda: not window.busy)


def test_settings_are_saved_and_errors_reported(window, tmp_path):
    window.settings_panel.boxes["grid_points"].setValue(32)
    assert files.load_settings(tmp_path / "settings.json")[0].grid_points == 32

    take_reference(window)
    measure(window)
    assert window.measurement.wavefront.phase_rad.shape == (32, 32)

    window.load(tmp_path / "missing.tiff")
    assert "Not loaded" in window.statusBar().currentMessage()


def test_close_stops_the_thread(window):
    window.close()
    assert window.worker_thread.isFinished() and window.camera is None
