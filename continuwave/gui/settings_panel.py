"""Controls for the sensor and camera settings."""

from dataclasses import asdict

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from continuwave.core.cameras import Camera
from continuwave.core.sensor import SETTING_LIMITS, SensorSettings
from continuwave.core.simulated_cameras import VirtualOptics, VirtualOpticsCamera
from continuwave.core.zernike import ZERNIKE_TERMS

# name of the setting: label, decimals (None for whole numbers)
NUMBER_SETTINGS = {
    "pixel_size_um": ("Pixel size (µm)", 2),
    "wavelength_nm": ("Wavelength (nm)", 1),
    "diffuser_distance_mm": ("Diffuser distance (mm)", 2),
    "frame_scale": ("Frame scale", 2),
    "grid_points": ("Grid points", None),
    "zernike_count": ("Zernike terms", None),
}


def _number_box(low: float, high: float, decimals: int | None) -> QSpinBox | QDoubleSpinBox:
    box = QSpinBox() if decimals is None else QDoubleSpinBox()
    if decimals is not None:
        box.setDecimals(decimals)
    box.setRange(low, high)
    box.setKeyboardTracking(False)  # Act once typing is done, not on every key
    return box


class SettingsPanel(QWidget):
    """The left-hand column of the window."""

    settings_changed = pyqtSignal(object)  # SensorSettings
    camera_selected = pyqtSignal(str)
    camera_changed = pyqtSignal()  # Exposure or gain
    optics_changed = pyqtSignal(object)  # VirtualOptics

    def __init__(self, settings: SensorSettings, camera_names: list[str]):
        super().__init__()
        sensor_group = QGroupBox("Sensor")
        sensor_form = QFormLayout(sensor_group)
        self.boxes = {}
        for name, (label, decimals) in NUMBER_SETTINGS.items():
            box = _number_box(*SETTING_LIMITS[name], decimals)
            box.valueChanged.connect(self._emit_settings)
            sensor_form.addRow(label, box)
            self.boxes[name] = box
        self.shift_box = QCheckBox("Remove overall shift")
        self.shift_box.setToolTip("Subtract overall movement (loses tilt)")
        self.shift_box.toggled.connect(self._emit_settings)
        sensor_form.addRow(self.shift_box)

        camera_group = QGroupBox("Camera")
        camera_form = QFormLayout(camera_group)
        self.camera_box = QComboBox()
        self.camera_box.addItems(camera_names)
        self.camera_box.textActivated.connect(self.camera_selected)
        self.exposure_box = _number_box(0, 1e7, 0)
        self.gain_box = _number_box(0, 1000, 1)
        self.exposure_box.valueChanged.connect(self.camera_changed)
        self.gain_box.valueChanged.connect(self.camera_changed)

        self.scene_box = QComboBox()
        self.scene_box.setToolTip("What the simulated camera sees")
        # Keeps its room when hidden, so that nothing moves
        policy = self.scene_box.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.scene_box.setSizePolicy(policy)

        camera_form.addRow("Camera", self.camera_box)
        camera_form.addRow("Exposure (µs)", self.exposure_box)
        camera_form.addRow("Gain", self.gain_box)
        camera_form.addRow("Scene", self.scene_box)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(sensor_group)
        layout.addWidget(camera_group)
        layout.addWidget(self._make_optics_group())  # Last, so that hiding it moves nothing
        layout.addStretch()

        self._showing_optics = False
        self._settings = settings
        self.show_settings(settings)

    def settings(self) -> SensorSettings:
        """The settings as shown."""
        return self._settings

    def show_settings(self, settings: SensorSettings) -> None:
        """Put ``settings`` in the boxes, without emitting ``settings_changed``."""
        self._settings = settings
        for name, value in asdict(settings).items():
            box = self.shift_box if name == "remove_shift" else self.boxes[name]
            box.blockSignals(True)
            if name == "remove_shift":
                box.setChecked(value)
            else:
                box.setValue(value)
            box.blockSignals(False)

    def show_camera(self, camera: Camera) -> None:
        """Show the ranges and values of a newly opened camera."""
        self.camera_box.setCurrentText(camera.name)
        for box, limits, value in (
            (self.exposure_box, camera.exposure_range_us, camera.exposure_us),
            (self.gain_box, camera.gain_range, camera.gain),
        ):
            box.blockSignals(True)
            box.setRange(*limits)
            box.setValue(value)
            box.blockSignals(False)
        self.scene_box.blockSignals(True)
        self.scene_box.clear()
        self.scene_box.addItems(camera.scenes)
        self.scene_box.setCurrentText(camera.scene)
        self.scene_box.blockSignals(False)
        self.scene_box.setVisible(bool(camera.scenes))

        self.optics_group.setVisible(isinstance(camera, VirtualOpticsCamera))
        if isinstance(camera, VirtualOpticsCamera):
            self._show_optics(camera.optics)

    def _make_optics_group(self) -> QGroupBox:
        """Controls of the virtual optics."""
        self.optics_group = QGroupBox("Virtual optics")
        form = QFormLayout(self.optics_group)
        self.focal_length_box = _number_box(-100_000, 100_000, 0)
        self.focal_length_box.setToolTip("0 for no lens")
        self.lens_gap_box = _number_box(0, 10_000, 1)
        self.aberration_box = QComboBox()
        self.aberration_box.addItems([name for _, _, name in ZERNIKE_TERMS[1:]])
        self.amplitude_box = _number_box(-20, 20, 2)
        form.addRow("Focal length (mm)", self.focal_length_box)
        form.addRow("Lens to diffuser (mm)", self.lens_gap_box)
        form.addRow("Aberration", self.aberration_box)
        form.addRow("Amplitude (waves RMS)", self.amplitude_box)
        for box in (self.focal_length_box, self.lens_gap_box, self.amplitude_box):
            box.valueChanged.connect(self._emit_optics)
        self.aberration_box.currentIndexChanged.connect(self._emit_optics)
        return self.optics_group

    def _show_optics(self, optics: VirtualOptics) -> None:
        boxes = (
            (self.focal_length_box.setValue, optics.focal_length_mm),
            (self.lens_gap_box.setValue, optics.lens_gap_mm),
            (self.aberration_box.setCurrentIndex, optics.aberration_index - 1),
            (self.amplitude_box.setValue, optics.aberration_waves),
        )
        self._showing_optics = True
        for set_value, value in boxes:
            set_value(value)
        self._showing_optics = False

    def _emit_optics(self) -> None:
        if self._showing_optics:
            return
        self.optics_changed.emit(
            VirtualOptics(
                self.focal_length_box.value(),
                self.lens_gap_box.value(),
                self.aberration_box.currentIndex() + 1,
                self.amplitude_box.value(),
            )
        )

    def _emit_settings(self) -> None:
        values = {name: box.value() for name, box in self.boxes.items()}
        self._settings = SensorSettings(**values, remove_shift=self.shift_box.isChecked())
        self.settings_changed.emit(self._settings)
