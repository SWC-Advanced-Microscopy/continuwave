"""The window: connects the camera, the views and the measurement thread."""

import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent, QKeySequence
from PyQt6.QtWidgets import QFileDialog, QLabel, QMainWindow, QSplitter

from continuwave.core import files
from continuwave.core.cameras import Camera, SimulatedCamera, list_cameras
from continuwave.core.sensor import SensorSettings, square_crop
from continuwave.gui.live_view import LiveView
from continuwave.gui.results_view import ResultsView
from continuwave.gui.settings_panel import SettingsPanel
from continuwave.gui.worker import Measurement, MeasurementWorker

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
    measure_requested = pyqtSignal(object)

    def __init__(self, simulated: bool = False, settings_path: str | Path = files.SETTINGS_PATH):
        super().__init__()
        self.setWindowTitle("ContinuWave")
        self._settings_path = settings_path
        settings, self._stored = files.load_settings(settings_path)
        self._cameras = list_cameras()
        self.camera: Camera | None = None

        self.frame: np.ndarray | None = None  # Square image: the next to be measured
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
        splitter.setSizes([250, 500, 700])
        splitter.setChildrenCollapsible(False)
        splitter.setContentsMargins(6, 0, 6, 0)
        self.setCentralWidget(splitter)
        self.resize(1450, 820)

        self._make_actions()
        self.frame_label = QLabel()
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

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_camera)
        self.timer.start(POLL_INTERVAL_MS)

        wanted = SimulatedCamera.name if simulated else self._stored.get("camera")
        self.open_camera(wanted if wanted in self._cameras else next(iter(self._cameras)))

    # Setting up

    def _make_actions(self) -> None:
        toolbar = self.addToolBar("Actions")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        def add(text: str, shortcut: str, slot, checkable: bool = False) -> QAction:
            action = QAction(text, self)
            action.setShortcut(QKeySequence(shortcut))
            action.setToolTip(f"{text} ({action.shortcut().toString()})")
            action.setCheckable(checkable)
            (action.toggled if checkable else action.triggered).connect(slot)
            toolbar.addAction(action)
            return action

        self.set_reference_action = add("Set reference", "R", lambda: self.set_reference())
        self.clear_reference_action = add("Clear reference", "Shift+R", self.clear_reference)
        self.measure_action = add("Measure", "M", lambda: self.measure())
        self.live_action = add("Live", "L", self._on_live, checkable=True)
        toolbar.addSeparator()
        self.video_action = add("Stop video", "V", self._toggle_video)
        toolbar.addSeparator()
        self.save_action = add("Save", "Ctrl+S", self._ask_save)
        self.load_action = add("Load", "Ctrl+O", self._ask_load)

    # Camera

    def open_camera(self, name: str) -> None:
        """Close the camera in use and open another. Falls back to the simulated one."""
        self._close_camera()
        try:
            self.camera = self._cameras[name]()
            if "exposure_us" in self._stored:
                self.camera.exposure_us = float(self._stored["exposure_us"])
            if "gain" in self._stored:
                self.camera.gain = float(self._stored["gain"])
        except Exception as error:  # Camera drivers raise their own types
            self._report(f"Could not open {name}: {error}")
            self._close_camera()
            self.camera = SimulatedCamera()
        self.settings_panel.show_camera(self.camera)
        self._on_scene(self.settings_panel.scene_box.currentText())
        self.video_running = False
        self.start_video()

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
        if frame is None:
            return
        self._show_frame(square_crop(frame))
        if self.live_action.isChecked():
            self.measure()

    def _show_frame(self, frame: np.ndarray) -> None:
        self.frame = frame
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
        if self.reference is None or self.frame is None:
            self._report("Set a reference image first")
        elif self.busy:
            self._measure_again = True
        else:
            self.busy = True
            self._measure_again = False
            self.measure_requested.emit(self.frame)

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
        self.results_view.show_wavefront(measurement.wavefront)

        rate = None
        if self.live_action.isChecked():
            self._finish_times.append(time.monotonic())
            if len(self._finish_times) > 1:
                elapsed = self._finish_times[-1] - self._finish_times[0]
                rate = (len(self._finish_times) - 1) / elapsed
        self.results_view.show_timing(measurement.duration_s, rate)
        self.statusBar().clearMessage()
        if self._measure_again:
            self.measure()

    def _on_failed(self, message: str) -> None:
        self.busy = False
        self._report(message)
        if self._measure_again:
            self.measure()

    # Settings

    def _on_settings(self, settings: SensorSettings) -> None:
        self.settings_for_worker.emit(settings)
        self._save_settings()

    def _on_camera_selected(self, name: str) -> None:
        if name != self.camera.name:
            self.live_action.setChecked(False)
            self._stored.pop("exposure_us", None)  # They belong to the previous camera
            self._stored.pop("gain", None)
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
        self._stored.update(exposure_us=self.camera.exposure_us, gain=self.camera.gain)
        self._save_settings()

    def _on_scene(self, scene: str) -> None:
        if isinstance(self.camera, SimulatedCamera):
            self.camera.scene = scene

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
                last.wavefront.zernike_rad,
                last.acquired,
                self.camera.name,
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

        settings = replace(self.settings_panel.settings(), **saved.settings_changes())
        self.settings_panel.show_settings(settings)
        self.settings_for_worker.emit(settings)

        self.clear_reference()
        self._show_frame(square_crop(saved.test))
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
