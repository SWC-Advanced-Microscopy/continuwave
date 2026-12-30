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

from continuwave.core.cameras import Camera, SimulatedCamera
from continuwave.core.sensor import SensorSettings
from continuwave.core.zernike import ZERNIKE_TERMS

# name of the setting: label, lowest, highest, decimals (None for whole numbers)
NUMBER_SETTINGS = {
    "pixel_size_um": ("Pixel size (µm)", 0.1, 100, 2),
    "wavelength_nm": ("Wavelength (nm)", 200, 2000, 1),
    "diffuser_distance_mm": ("Diffuser distance (mm)", 0.1, 1000, 2),
    "frame_scale": ("Frame scale", 0.05, 1, 2),
    "grid_points": ("Grid points", 8, 256, None),
    "zernike_count": ("Zernike terms", 1, len(ZERNIKE_TERMS), None),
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

    def __init__(self, settings: SensorSettings, camera_names: list[str]):
        super().__init__()
        sensor_group = QGroupBox("Sensor")
        sensor_form = QFormLayout(sensor_group)
        self.boxes = {}
        for name, (label, low, high, decimals) in NUMBER_SETTINGS.items():
            box = _number_box(low, high, decimals)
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
        self.scene_box.addItems(SimulatedCamera.scenes)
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
        layout.addStretch()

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
        self.scene_box.setVisible(isinstance(camera, SimulatedCamera))

    def _emit_settings(self) -> None:
        values = {name: box.value() for name, box in self.boxes.items()}
        self._settings = SensorSettings(**values, remove_shift=self.shift_box.isChecked())
        self.settings_changed.emit(self._settings)
