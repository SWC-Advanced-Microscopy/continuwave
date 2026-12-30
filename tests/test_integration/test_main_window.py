"""The whole program, headless, with the simulated camera."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from continuwave.core import files  # noqa: E402
from continuwave.core.sensor import Region  # noqa: E402
from continuwave.core.simulated_cameras import RayCrafterCamera, VirtualOptics  # noqa: E402
from continuwave.gui import style  # noqa: E402
from continuwave.gui.main_window import MainWindow  # noqa: E402
from continuwave.gui.results_view import SteadyScale  # noqa: E402


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    style.apply(application)
    return application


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
    return dict(zip(wavefront.zernike_names, wavefront.zernike_waves))


def check_lens(zernikes):
    assert zernikes.pop("Defocus") == pytest.approx(0.864, abs=0.035)
    others = [value for name, value in zernikes.items() if "Tilt" not in name]
    assert max(map(abs, others)) < 0.035


def take_reference(window):
    wait_until(lambda: window.frame is not None)
    window.set_reference_action.trigger()
    set_scene(window, "lens")


def test_measure_save_and_load(window, tmp_path):
    take_reference(window)
    check_lens(measure(window))
    assert window.results_view.wavefront_map.image_item.image is not None
    assert float(window.results_view.peak_to_valley.value()) > 1
    assert len(window.results_view.zernike_bars.opts["width"]) == 14
    window.results_view.subtract_tilt_box.setChecked(True)
    window.results_view.units_box.setCurrentText("waves")
    assert len(window.results_view.zernike_bars.opts["width"]) == 12

    path = tmp_path / "data.tiff"
    window.save(path)
    saved = files.load_measurement(path)

    window.clear_reference_action.trigger()
    window.measurement = None
    window.load(path)
    wait_until(lambda: window.measurement is not None)
    assert not window.video_running
    assert window.measurement.test.shape == saved.test.shape
    check_lens(
        dict(
            zip(
                window.measurement.wavefront.zernike_names,
                window.measurement.wavefront.zernike_waves,
            )
        )
    )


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
    assert window.measurement.wavefront.opd_waves.shape == (32, 32)

    window.load(tmp_path / "missing.tiff")
    assert "Not loaded" in window.statusBar().currentMessage()


def test_close_stops_the_thread(window):
    window.close()
    assert window.worker_thread.isFinished() and window.camera is None


def test_subtracted_terms_strehl_and_psf(window):
    """Without tilt and defocus the example lens is almost perfect, and so is its focal spot."""
    take_reference(window)
    window.psf_action.trigger()
    measure(window)
    results, psf = window.results_view, window.psf_window
    assert float(results.strehl_ratio.value()) < 0.1

    results.subtract_tilt_box.setChecked(True)
    results.term_actions[3].trigger()  # Defocus
    assert results.terms_button.text() == "Subtract terms (1)"
    assert len(results.zernike_bars.opts["width"]) == 11
    strehl = float(results.strehl_ratio.value())
    assert strehl > 0.9

    def shown_peak():
        psf.redraw()
        return float(psf.message_label.text().split()[2])

    assert shown_peak() == pytest.approx(strehl, abs=0.05)

    psf.source_box.setCurrentText("Spherical")
    psf.amplitude_box.setValue(0.2)
    assert shown_peak() < 0.6

    psf.source_box.setCurrentText("Defocus")
    psf.amplitude_box.setValue(3)
    psf.redraw()
    assert "outside the field" in psf.message_label.text()


def test_focal_length(window):
    """The example lens converges the light: 0.864 waves RMS over a radius of 2.56 mm is 1.72 m."""
    take_reference(window)
    measure(window)
    cell = window.results_view.focal_length
    assert float(cell.value()) == pytest.approx(1.72, abs=0.08)

    window.results_view.lens_distance_box.setValue(500)
    assert float(cell.value()) == pytest.approx(2.22, abs=0.08)

    set_scene(window, "reference")
    measure(window)
    assert cell.value() == "—"


def test_saved_region_camera_and_time_are_restored(window, tmp_path):
    """A loaded file gives the numbers it was saved with, and keeps its origin when saved again."""
    take_reference(window)
    window.live_view.set_region(Region(left=200, top=300, side=500))
    defocus = measure(window)["Defocus"]
    original = window.measurement
    window.save(tmp_path / "first.tiff")

    window.live_view.set_region(None)
    window.camera.name = "Another camera"
    window.load(tmp_path / "first.tiff")
    wait_until(lambda: window.measurement is not original and not window.busy)

    loaded = window.measurement
    assert loaded.region == Region(left=200, top=300, side=500)
    assert loaded.wavefront.zernike_waves[3] == pytest.approx(defocus, abs=0.001)
    assert loaded.camera_name == "Example images"
    assert loaded.acquired == original.acquired.replace(microsecond=0)


def test_failed_measurement_cannot_be_saved(window, tmp_path):
    """Old results are marked as such, and are not saved with the new images."""
    take_reference(window)
    measure(window)
    window.stop_video()
    window.frame = np.zeros_like(window.frame)
    window.measure()
    wait_until(lambda: not window.busy)

    assert window.measurement is None
    assert "old" in window.results_view.warning_label.text()
    window.save(tmp_path / "bad.tiff")
    assert not (tmp_path / "bad.tiff").exists()


def test_damaged_camera_settings(app, tmp_path):
    """A bad stored exposure does not keep a camera from opening."""
    path = tmp_path / "settings.json"
    path.write_text('{"cameras": {"Example images": {"exposure_us": null, "gain": 3}}}')
    window = MainWindow(simulated=True, settings_path=path)
    assert window.camera.exposure_us > 0
    window.settings_panel.exposure_box.setValue(1234)
    window.close()

    window = MainWindow(simulated=True, settings_path=path)
    assert window.camera.exposure_us == 1234
    window.close()


def test_changing_camera_or_wavelength(window):
    """A reference belongs to its camera, and a measured phase to its wavelength."""
    take_reference(window)
    window.psf_action.trigger()
    measure(window)
    window.settings_panel.boxes["wavelength_nm"].setValue(1000)
    assert window.psf_window._opd_wavelength_nm == 635
    assert window.psf_window._term_wavelength_nm == 1000

    window._cameras["Second"] = window._cameras["Example images"]
    window._on_camera_selected("Second")
    assert window.reference is None and window.frame is None


def test_virtual_optics(window):
    """The controls appear with their camera, and the lens they describe is measured."""
    panel = window.settings_panel
    assert not panel.optics_group.isVisible()
    window._on_camera_selected("Virtual optics")
    assert panel.optics_group.isVisible()

    def wait_for_new_optics():
        frames = window.camera._frames  # Emptied as soon as the next frame is asked for
        wait_until(lambda: window.camera._frames is not frames and window.camera._frames)
        shown = window.frame
        wait_until(lambda: window.frame is not shown)

    wait_until(lambda: window.frame is not None)
    panel.scene_box.setCurrentText("Collimated light")
    wait_for_new_optics()
    window.set_reference_action.trigger()
    panel.scene_box.setCurrentText("Optics")
    panel.focal_length_box.setValue(500)
    wait_for_new_optics()
    measure(window)
    cell = window.results_view.focal_length
    assert float(cell.value()) == pytest.approx(500, rel=0.01) and cell.unit() == "mm"

    panel.boxes["diffuser_distance_mm"].setValue(20)
    assert window.reference is None


def test_display_options_after_a_failed_measurement(window):
    """Old results can still be looked at, and stay marked as old."""
    wait_until(lambda: window.frame is not None)
    window.set_reference_action.trigger()
    measure(window)
    window._on_failed("Pattern not found")
    window.results_view.subtract_tilt_box.toggle()
    assert "old" in window.results_view.warning_label.text()


def test_loaded_file_with_a_simulated_camera(window, tmp_path):
    """The camera takes the file's geometry, and correcting that keeps the file's reference."""
    window._on_camera_selected("Virtual optics")
    wait_until(lambda: window.frame is not None)
    window.set_reference_action.trigger()
    measure(window)
    window.save(tmp_path / "saved.tiff")
    recorded_mm = window.settings_panel.settings().diffuser_distance_mm

    distance_box = window.settings_panel.boxes["diffuser_distance_mm"]
    distance_box.setValue(recorded_mm + 5)
    window.load(tmp_path / "saved.tiff")
    assert window.camera._settings.diffuser_distance_mm == recorded_mm
    wait_until(lambda: not window.busy)

    distance_box.setValue(recorded_mm + 1)
    assert window.reference is not None
    measure(window)
    assert window.measurement.settings.diffuser_distance_mm == recorded_mm + 1


def test_camera_without_an_image(window):
    """The reason is shown, and the old image cannot be measured as if it were current."""
    window._on_camera_selected("Virtual optics")
    wait_until(lambda: window.frame is not None)
    window.set_reference_action.trigger()
    measure(window)
    window.camera.optics = VirtualOptics(focal_length_mm=10)  # Focuses on the chip
    wait_until(lambda: "focus is too close" in window.live_view.message_label.text())
    assert window.frame is None
    assert "old" in window.results_view.warning_label.text()
    window._on_measured(window.measurement)  # One that was still under way
    assert "old" in window.results_view.warning_label.text()
    window.measure_action.trigger()
    assert "no image" in window.statusBar().currentMessage()

    window.camera.optics = VirtualOptics(focal_length_mm=500)
    wait_until(lambda: window.frame is not None)
    assert window.live_view.message_label.text() == ""
    assert window.results_view.warning_label.text() == ""  # Without measuring again
    measure(window)
    assert window.results_view.warning_label.text() == ""


def test_units(window):
    """Waves, as in Zemax, or radians."""
    wait_until(lambda: window.frame is not None)
    set_scene(window, "reference")
    window.set_reference_action.trigger()
    set_scene(window, "lens")
    defocus = measure(window)["Defocus"]
    view = window.results_view
    assert view.zernike_bars.opts["width"][2] == pytest.approx(defocus)
    view.units_box.setCurrentText("radians")
    assert view.zernike_bars.opts["width"][2] == pytest.approx(2 * np.pi * defocus)


def test_loading_a_file_while_the_camera_has_no_image(window, tmp_path):
    """The camera's message goes, and comes back with the video."""
    window._on_camera_selected("Virtual optics")
    wait_until(lambda: window.frame is not None)
    window.set_reference_action.trigger()
    measure(window)
    window.save(tmp_path / "saved.tiff")
    window.camera.optics = VirtualOptics(focal_length_mm=10)
    wait_until(lambda: window.frame is None)

    window.load(tmp_path / "saved.tiff")
    assert window.live_view.message_label.text() == ""
    wait_until(lambda: not window.busy)
    assert window.results_view.warning_label.text() == ""

    window.start_video()
    wait_until(lambda: window.frame is None)
    assert "focus is too close" in window.live_view.message_label.text()


def test_wavefront_map_is_centred_on_zero(window):
    """Piston cannot be measured, so it must not colour the map."""
    take_reference(window)
    measure(window)
    window.results_view.term_actions[3].trigger()  # Defocus, whose removal shifts the mean
    shown = window.results_view.wavefront_map.image_item.image
    axis = np.linspace(-1, 1, shown.shape[0])
    assert abs(shown[np.hypot(*np.meshgrid(axis, axis)) < 1].mean()) < 0.01


def test_scale_stays_put_while_values_flicker():
    scale = SteadyScale()
    first = scale.limit_for(4.0)
    assert {scale.limit_for(value) for value in (4.3, 3.7, 4.1, 3.0)} == {first}
    assert scale.limit_for(9.0) >= 9.0  # Nothing goes beyond the scale
    assert scale.limit_for(1.0) < 2.0


def test_drop_downs_show_their_whole_text(window):
    panel = window.settings_panel
    panel.camera_box.addItem("Basler acA4112-20um (24012345)")
    for camera in ("Virtual optics", "Example images"):
        window._on_camera_selected(camera)
        for box in (panel.camera_box, panel.scene_box, panel.aberration_box):
            assert box.width() >= box.sizeHint().width()
    panel.scene_box.addItems(RayCrafterCamera.scenes)
    assert panel.scene_box.width() >= panel.scene_box.sizeHint().width()


def test_strehl_ratio_says_which_circle_it_is_for(window):
    take_reference(window)
    measure(window)
    cell = window.results_view.strehl_ratio
    assert "5.12 mm" in cell.note()  # 1024 pixels of 5 um
    window.live_view.set_region(Region(200, 200, 512))
    measure(window)
    assert "2.56 mm" in cell.note()


def test_sensor_in_a_raycrafter_design(window, raycrafter_window):
    """The chip and its placement are set in the panel, which follows RayCrafter's field."""
    tools, endpoint = raycrafter_window
    tools.set_field(0, diameter_mm=20, wavelength_nm=635)
    tools.add_field()
    tools.set_field(1, angle_deg=5, diameter_mm=20, wavelength_nm=635)
    tools.set_image_z(60)
    tools.select_field(1)

    panel = window.settings_panel
    assert not panel.placement_group.isVisible()
    window._cameras["RayCrafter"] = lambda: RayCrafterCamera(str(endpoint))
    window._on_camera_selected("RayCrafter")
    assert panel.placement_group.isVisible()
    assert not panel.face_beam_button.isEnabled()  # No design yet
    wait_until(lambda: panel.field_label.text() == "Field 1", seconds=60)

    panel.face_beam_button.click()
    tilt_box = panel.placement_boxes["tilt_x_deg"]
    assert tilt_box.value() == pytest.approx(-5)
    exact_mm = window.camera.placement.offset_y_mm
    tilt_box.setValue(-4)
    assert window.camera.placement.tilt_x_deg == -4
    assert window.camera.placement.offset_y_mm == exact_mm  # Not rounded as in its box

    tools.select_field(0)
    wait_until(lambda: panel.field_label.text() == "Field 0")
    assert tilt_box.value() == 0

    panel.chip_boxes[0].setValue(700)
    panel.chip_boxes[1].setValue(600)
    wait_until(lambda: window.frame is not None and window.frame.shape == (600, 600))
    window._on_camera_selected("Example images")
    assert not panel.placement_group.isVisible()
    window._on_camera_selected("RayCrafter")
    assert window.camera.chip_px == (700, 600)
    assert panel.chip_boxes[0].value() == 700
