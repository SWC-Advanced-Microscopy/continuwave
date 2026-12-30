"""Measurements, made away from the GUI thread."""

import time
from dataclasses import asdict, dataclass
from datetime import datetime

import cv2
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from continuwave.core.sensor import Region, SensorSettings, Wavefront, WavefrontSensor


@dataclass(frozen=True)
class FrameSource:
    """Where an image came from."""

    camera_name: str
    acquired: datetime | None = None  # None if it is live


@dataclass
class Measurement:
    """A wavefront together with everything it was calculated from."""

    wavefront: Wavefront
    reference: np.ndarray
    test: np.ndarray
    settings: SensorSettings
    region: Region | None
    camera_name: str
    acquired: datetime
    duration_s: float


class MeasurementWorker(QObject):
    """Owns the sensor. Lives in its own thread and is driven only by queued signals."""

    measured = pyqtSignal(object)  # Measurement
    failed = pyqtSignal(str)

    def __init__(self, settings: SensorSettings):
        super().__init__()
        self._sensor = WavefrontSensor(settings)

    @pyqtSlot(object)
    def set_settings(self, settings: SensorSettings) -> None:
        """Use new settings."""
        self._sensor.update_settings(**asdict(settings))

    @pyqtSlot(object)
    def set_reference(self, image: np.ndarray | None) -> None:
        """Use a new reference, or none."""
        self._sensor.set_reference(image)

    @pyqtSlot(object)
    def set_region(self, region: object) -> None:
        """Analyse a new part of the image (a ``Region``, or None for all of it)."""
        self._sensor.set_region(region)

    @pyqtSlot(object, object)
    def measure(self, test: np.ndarray, source: FrameSource) -> None:
        """Measure ``test`` and emit ``measured`` or ``failed``."""
        start = time.perf_counter()
        try:
            wavefront = self._sensor.measure(test)
        except (ValueError, cv2.error) as error:
            self.failed.emit(str(error))
            return
        self.measured.emit(
            Measurement(
                wavefront,
                self._sensor.reference,
                test,
                self._sensor.settings,
                self._sensor.region,
                source.camera_name,
                source.acquired or datetime.now(),
                time.perf_counter() - start,
            )
        )
