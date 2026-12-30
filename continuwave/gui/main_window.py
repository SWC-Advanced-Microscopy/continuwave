"""The window: connects the camera, the views and the measurement thread."""

import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent, QKeySequence
from PyQt6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QSplitter,
    QWidget,
)

from continuwave.core import files
from continuwave.core.cameras import Camera, SimulatedCamera, list_cameras
from continuwave.core.sensor import SensorSettings, square_crop
from continuwave.core.sensor_placement import SensorPlacement
from continuwave.core.simulated_cameras import (
    LARGEST_SIDE_PX,
    SMALLEST_SIDE_PX,
    RayCrafterCamera,
    VirtualOptics,
    VirtualOpticsCamera,
)
from continuwave.gui import style
from continuwave.gui.live_view import LiveView
from continuwave.gui.psf_window import PsfWindow
from continuwave.gui.results_view import ResultsView
from continuwave.gui.settings_panel import SettingsPanel
from continuwave.gui.worker import FrameSource, Measurement, MeasurementWorker

POLL_INTERVAL_MS = 5  # How often the camera is asked for a new frame


class MainWindow(QMainWindow):
    """The wavefront sensor program.

    Parameters
    ----------
    simulated : bool
        Use the simulated camera whatever the settings file says.
    settings_path : str or Path
        The settings file.
    """

    # Queued to the worker's thread
    settings_for_worker = pyqtSignal(object)
    reference_for_worker = pyqtSignal(object)
    region_for_worker = pyqtSignal(object)
    measure_requested = pyqtSignal(object, object)  # Image, FrameSource

    def __init__(self, simulated: bool = False, settings_path: str | Path = files.SETTINGS_PATH):
        super().__init__()
        self.setWindowTitle("ContinuWave")
        self._settings_path = settings_path
        settings, self._stored = files.load_settings(settings_path)
        self._cameras = list_cameras()
        self.camera: Camera | None = None

        self.frame: np.ndarray | None = None  # Square image: the next to be measured
        self._frame_source = FrameSource("unknown")
        self.reference: np.ndarray | None = None
        self.measurement: Measurement | None = None  # The last one
        self.busy = False  # A measurement is under way. Never more than one
        self._measure_again = False  # There is something newer to measure when it ends
        self._finish_times: deque[float] = deque(maxlen=10)
        self._directory = Path.cwd()

        self.live_view = LiveView()
        self.results_view = ResultsView()
        self.settings_panel = SettingsPanel(settings, list(self._cameras))
        splitter = QSplitter()
        for widget, stretch in (
            (self.settings_panel, 0),
            (self.live_view, 2),
            (self.results_view, 3),
        ):
            splitter.addWidget(widget)
            splitter.setStretchFactor(splitter.count() - 1, stretch)
        splitter.setHandleWidth(10)
        splitter.setSizes([290, 480, 700])
        splitter.setChildrenCollapsible(False)
        splitter.setContentsMargins(14, 12, 14, 8)
        self.setCentralWidget(splitter)
        self.resize(1480, 880)
        self.setMinimumWidth(1230)  # Below this some controls overlap

        self.psf_window = PsfWindow(self)
        self.psf_window.set_wavelength(settings.wavelength_nm)
        self.results_view.opd_shown.connect(self.psf_window.set_wavefront)

        self._make_actions()
        self.frame_label = QLabel()
        self._camera_state = ("", False)  # Its message, and whether it has no image
        self._frame_from_file = self._reference_from_file = False
        self.statusBar().addPermanentWidget(self.frame_label)

        self.worker_thread = QThread()
        self.worker = MeasurementWorker(settings)
        self.worker.moveToThread(self.worker_thread)
        self.settings_for_worker.connect(self.worker.set_settings)
        self.reference_for_worker.connect(self.worker.set_reference)
        self.region_for_worker.connect(self.worker.set_region)
        self.measure_requested.connect(self.worker.measure)
        self.worker.measured.connect(self._on_measured)
        self.worker.failed.connect(self._on_failed)
        self.worker_thread.start()

        self.live_view.region_changed.connect(self.region_for_worker)
        self.settings_panel.settings_changed.connect(self._on_settings)
        self.settings_panel.camera_selected.connect(self._on_camera_selected)
        self.settings_panel.camera_changed.connect(self._on_camera_changed)
        self.settings_panel.scene_box.currentTextChanged.connect(self._on_scene)
        self.settings_panel.optics_changed.connect(self._on_optics)
        self.settings_panel.chip_changed.connect(self._on_chip)
        self.settings_panel.placement_changed.connect(self._on_placement)
        self.settings_panel.face_beam_requested.connect(self._on_face_beam)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_camera)
        self.timer.start(POLL_INTERVAL_MS)

        wanted = SimulatedCamera.name if simulated else self._stored.get("camera")
        self.open_camera(wanted if wanted in self._cameras else next(iter(self._cameras)))

    # Setting up

    def _make_actions(self) -> None:
        toolbar = self.addToolBar("Actions")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        toolbar.setIconSize(QSize(16, 16))
        wordmark = QLabel("ContinuWave")
        wordmark.setObjectName("wordmark")
        toolbar.addWidget(wordmark)

        def add(text: str, icon_name: str, shortcut: str, slot, checkable: bool = False) -> QAction:
            action = QAction(style.icon(icon_name), text, self)
            action.setShortcut(QKeySequence(shortcut))
            action.setToolTip(f"{text} ({action.shortcut().toString()})")
            action.setCheckable(checkable)
            (action.toggled if checkable else action.triggered).connect(slot)
            toolbar.addAction(action)
            return action

        self.set_reference_action = add(
            "Set reference", "reference", "R", lambda: self.set_reference()
        )
        self.clear_reference_action = add("Clear", "clear", "Shift+R", self.clear_reference)
        self.measure_action = add("Measure", "measure", "M", lambda: self.measure())
        self.live_action = add("Live", "live", "L", self._on_live, checkable=True)
        toolbar.widgetForAction(self.live_action).setObjectName("live")
        toolbar.widgetForAction(self.measure_action).setObjectName("primary")
        self.clear_reference_action.setToolTip("Clear reference (Shift+R)")
        toolbar.addSeparator()
        self.video_action = add("Stop video", "video", "V", self._toggle_video)
        toolbar.addSeparator()
        self.psf_action = add("PSF", "psf", "P", self.psf_window.show)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        self.save_action = add("Save", "save", "Ctrl+S", self._ask_save)
        self.load_action = add("Load", "load", "Ctrl+O", self._ask_load)

    # Camera

    def open_camera(self, name: str) -> None:
        """Close the camera in use and open another. Falls back to the simulated one."""
        self._close_camera()
        try:
            self.camera = self._cameras[name]()
        except Exception as error:  # Camera drivers raise their own types
            self._report(f"Could not open {name}: {error}")
            self._close_camera()
            self.camera = SimulatedCamera()
        self._restore_camera_settings()
        self._shown_field: int | None = None  # Whose placement of the sensor is in the panel
        self.settings_panel.show_camera(self.camera)
        self.camera.set_geometry(self.settings_panel.settings())
        self.video_running = False
        self.start_video()

    def _restore_camera_settings(self) -> None:
        """Set the exposure and gain that this camera was last used with, if they are known."""
        try:
            stored = self._stored["cameras"][self.camera.name]
            self.camera.exposure_us = float(stored["exposure_us"])
            self.camera.gain = float(stored["gain"])
        except (KeyError, TypeError, ValueError):
            pass  # Never stored, or the file was damaged: keep the camera's own values
        except Exception as error:  # Camera drivers raise their own types
            self._report(f"Camera: {error}")

        if isinstance(self.camera, RayCrafterCamera):
            stored = self._stored.get("simulated_chip_px")
            if (
                isinstance(stored, list)
                and len(stored) == 2
                and all(type(side) is int for side in stored)
                and SMALLEST_SIDE_PX <= min(stored) <= max(stored) <= LARGEST_SIDE_PX
            ):
                self.camera.chip_px = tuple(stored)

    def start_video(self) -> None:
        """Show frames from the camera."""
        try:
            self.camera.start()
        except Exception as error:
            self._report(f"Camera: {error}")
            return
        self.video_running = True
        self.video_action.setText("Stop video")

    def stop_video(self) -> None:
        """Freeze the image."""
        try:
            self.camera.stop()
        except Exception as error:
            self._report(f"Camera: {error}")
        self.video_running = False
        self.video_action.setText("Start video")

    def _toggle_video(self) -> None:
        if self.video_running:
            self.live_action.setChecked(False)
            self.stop_video()
        else:
            self.start_video()

    def _close_camera(self) -> None:
        if self.camera is not None:
            try:
                self.camera.close()
            except Exception as error:
                self._report(f"Camera: {error}")
            self.camera = None

    def _poll_camera(self) -> None:
        if not self.video_running:
            return
        try:
            frame = self.camera.latest_frame()
        except Exception as error:
            self._report(f"Camera: {error}")
            self.live_action.setChecked(False)
            self.stop_video()
            return
        self._follow_field()
        state = (self.camera.message, self.camera.has_no_image)
        if state != self._camera_state:
            self._show_camera_state(*state)
            if self.camera.has_no_image:
                self.frame = None  # Nothing to measure
                self._measure_again = False
        if frame is None:
            return
        self._show_frame(square_crop(frame), FrameSource(self.camera.name))
        self._frame_from_file = False
        if self.live_action.isChecked():
            self.measure()

    def _show_camera_state(self, message: str, has_no_image: bool) -> None:
        self._camera_state = (message, has_no_image)
        self.live_view.show_message(message, has_no_image)
        self.results_view.show_camera_has_image(not has_no_image)

    def _show_frame(self, frame: np.ndarray, source: FrameSource) -> None:
        self.frame, self._frame_source = frame, source
        if self.reference is not None and self.reference.shape != frame.shape:
            self.clear_reference()
            self._report("The reference was cleared: the image size changed")
        self.live_view.show_frame(frame)

        region = self.live_view.region()
        analysed = frame if region is None else region.crop(frame)
        saturated = np.count_nonzero(analysed == np.iinfo(analysed.dtype).max) / analysed.size
        self.frame_label.setText(
            f"{frame.shape[1]} × {frame.shape[0]} px    saturated {saturated:.2%}"
        )

    # Reference and measurement

    def set_reference(self, image: np.ndarray | None = None) -> None:
        """Use ``image``, or else the current frame, as the reference."""
        image = self.frame if image is None else image
        if image is None:
            self._report("There is no image yet")
            return
        self.reference = image.copy()
        self._reference_from_file = self._frame_from_file
        self.reference_for_worker.emit(self.reference)
        self.live_view.set_reference(self.reference)

    def clear_reference(self) -> None:
        """Forget the reference."""
        self.live_action.setChecked(False)
        self.reference = None
        self.reference_for_worker.emit(None)
        self.live_view.set_reference(None)

    def measure(self) -> None:
        """Measure the current frame. If one is under way, measure the newest when it ends."""
        if self.reference is None:
            self._report("Set a reference image first")
        elif self.frame is None:
            self._report("There is no image to measure")
        elif self.busy:
            self._measure_again = True
        else:
            self.busy = True
            self._measure_again = False
            self.measure_requested.emit(self.frame, self._frame_source)

    def _on_live(self, on: bool) -> None:
        self._finish_times.clear()
        if not on:
            self._measure_again = False
        elif self.reference is None:
            self._report("Set a reference image first")
            self.live_action.setChecked(False)
        else:
            self.start_video()

    def _on_measured(self, measurement: Measurement) -> None:
        self.busy = False
        self.measurement = measurement
        self.results_view.show_wavefront(measurement.wavefront, measurement.settings)

        rate = None
        if self.live_action.isChecked():
            self._finish_times.append(time.perf_counter())
            if len(self._finish_times) > 1:
                elapsed = self._finish_times[-1] - self._finish_times[0]
                rate = (len(self._finish_times) - 1) / max(elapsed, 1e-6)
        self.results_view.show_timing(measurement.duration_s, rate)
        self.statusBar().clearMessage()
        if self._measure_again:
            self.measure()

    def _on_failed(self, message: str) -> None:
        self.busy = False
        self.measurement = None  # So that old results cannot be saved as if they were these
        self.results_view.show_failure(message)
        self._report(message)
        if self._measure_again:
            self.measure()

    # Settings

    def _apply_settings(self, settings: SensorSettings) -> bool:
        """Pass the settings on. True if they change the images of a simulated camera."""
        self.settings_for_worker.emit(settings)
        self.psf_window.set_wavelength(settings.wavelength_nm)
        return self.camera.set_geometry(settings)

    def _on_settings(self, settings: SensorSettings) -> None:
        camera_changed = self._apply_settings(settings)
        # A reference from a file stays: the file can be measured again with better settings
        if camera_changed and self.reference is not None and not self._reference_from_file:
            self.clear_reference()
            self._report("The reference was cleared: the simulated sensor changed")
        self._save_settings()

    def _on_camera_selected(self, name: str) -> None:
        # Selecting the same camera again reopens it if it had stopped, e.g. after unplugging it
        if name != self.camera.name or not self.video_running:
            self.live_action.setChecked(False)
            if name != self.camera.name:
                self.clear_reference()  # Every diffuser has its own pattern
                self.frame = None
            self.open_camera(name)
            self._stored["camera"] = self.camera.name
            self._save_settings()

    def _on_camera_changed(self) -> None:
        try:
            self.camera.exposure_us = self.settings_panel.exposure_box.value()
            self.camera.gain = self.settings_panel.gain_box.value()
        except Exception as error:
            self._report(f"Camera: {error}")
            return
        cameras = self._stored.get("cameras")
        self._stored["cameras"] = cameras if isinstance(cameras, dict) else {}
        self._stored["cameras"][self.camera.name] = {
            "exposure_us": self.camera.exposure_us,
            "gain": self.camera.gain,
        }
        self._save_settings()

    def _on_scene(self, scene: str) -> None:
        self.camera.scene = scene

    def _on_optics(self, optics: VirtualOptics) -> None:
        if isinstance(self.camera, VirtualOpticsCamera):
            self.camera.optics = optics

    def _on_chip(self, chip_px: tuple[int, int]) -> None:
        if isinstance(self.camera, RayCrafterCamera):
            self.camera.chip_px = chip_px
            self._stored["simulated_chip_px"] = list(chip_px)
            self._save_settings()

    def _on_placement(self, placement: SensorPlacement) -> None:
        if isinstance(self.camera, RayCrafterCamera):
            self.camera.placement = placement

    def _on_face_beam(self) -> None:
        if isinstance(self.camera, RayCrafterCamera):
            self.camera.face_beam()
            self.settings_panel.show_placement(self.camera.field_index, self.camera.placement)

    def _follow_field(self) -> None:
        """Show the placement for the field that is now selected in RayCrafter."""
        if not isinstance(self.camera, RayCrafterCamera):
            return
        if self.camera.field_index != self._shown_field:
            self._shown_field = self.camera.field_index
            self.settings_panel.show_placement(self._shown_field, self.camera.placement)

    def _save_settings(self) -> None:
        try:
            files.save_settings(self.settings_panel.settings(), self._settings_path, self._stored)
        except OSError as error:
            self._report(f"Settings not saved: {error}")

    # Files

    def save(self, path: str | Path) -> None:
        """Save the images and results of the last measurement."""
        last = self.measurement
        if last is None:
            self._report("Measure before saving")
            return
        try:
            files.save_measurement(
                path,
                last.reference,
                last.test,
                last.settings,
                last.wavefront.zernike_names,
                last.wavefront.zernike_waves,
                last.acquired,
                last.camera_name,
                last.region,
            )
        except (OSError, ValueError) as error:
            self._report(f"Not saved: {error}")
            return
        self.statusBar().showMessage(f"Saved {path}")

    def load(self, path: str | Path) -> None:
        """Show a saved pair of images, with the video paused, and measure it."""
        try:
            saved = files.load_measurement(path)
        except (OSError, ValueError) as error:
            self._report(f"Not loaded: {error}")
            return
        self.live_action.setChecked(False)
        self.stop_video()
        self._show_camera_state("", False)  # About the camera, not the file

        settings = replace(self.settings_panel.settings(), **saved.settings_changes())
        self.settings_panel.show_settings(settings)
        self._apply_settings(settings)

        self.clear_reference()
        source = FrameSource(saved.camera_name(), saved.acquired())
        self._show_frame(square_crop(saved.test), source)
        self._frame_from_file = True
        self.live_view.set_region(saved.region())
        self.set_reference(square_crop(saved.reference))
        self.measure()

    def _ask_save(self) -> None:
        if self.measurement is None:
            self._report("Measure before saving")
            return
        suggested = self._directory / files.default_file_name(self.measurement.acquired)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save measurement", str(suggested), "TIFF (*.tiff *.tif)"
        )
        if path:
            self._directory = Path(path).parent
            self.save(path)

    def _ask_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load measurement", str(self._directory), "TIFF (*.tiff *.tif)"
        )
        if path:
            self._directory = Path(path).parent
            self.load(path)

    # Other

    def _report(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop the thread and the camera before closing."""
        self.timer.stop()
        self.video_running = False
        self.worker_thread.quit()
        self.worker_thread.wait()
        self._close_camera()
        super().closeEvent(event)
