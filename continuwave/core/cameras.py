"""Cameras that deliver monochrome frames to the sensor: a simulated one and Basler."""

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from continuwave.core.sensor import SensorSettings

MOST_FAILED_GRABS = 10  # In a row, before the camera is reported as faulty
EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "example_images"


class Camera:
    """Base class of the cameras.

    Attributes
    ----------
    name : str
        Name shown to the user and stored in saved files.
    exposure_range_us, gain_range : tuple of float
        Smallest and largest values that can be set.
    """

    name = "camera"
    exposure_range_us = (10.0, 1_000_000.0)
    gain_range = (0.0, 24.0)
    exposure_us = 10_000.0
    gain = 0.0
    scenes: tuple[str, ...] = ()  # What a simulated camera can look at
    scene = ""
    message = ""  # Shown to the user, e.g. why there is no image
    has_no_image = False  # The message says why, and earlier frames are out of date

    def set_geometry(self, settings: SensorSettings) -> bool:
        """Tell a simulated sensor its geometry. True if that changes its images."""
        return False

    def start(self) -> None:
        """Start acquiring."""

    def stop(self) -> None:
        """Stop acquiring."""

    def latest_frame(self) -> np.ndarray | None:
        """A new monochrome 2D frame, or None if there is none since the last call."""
        raise NotImplementedError

    def close(self) -> None:
        """Release the camera."""
        self.stop()


class SimulatedCamera(Camera):
    """Plays the example reference and lens images, with a little noise.

    Exposure and gain are stored but do not change the images.
    """

    name = "Example images"
    scenes = ("reference", "lens")
    frame_rate_hz = 30.0
    noise_frames = 4  # Precomputed, so that playing them costs nothing

    def __init__(self):
        self.scene = "reference"
        self._frames = self._make_frames()
        self._running = False
        self._next_time = 0.0
        self._count = 0

    def start(self) -> None:
        """Start acquiring."""
        self._running = True

    def stop(self) -> None:
        """Stop acquiring."""
        self._running = False

    def latest_frame(self) -> np.ndarray | None:
        """A new frame of the current scene, at about ``frame_rate_hz``."""
        now = time.monotonic()
        if not self._running or now < self._next_time:
            return None
        self._next_time = now + 1 / self.frame_rate_hz
        self._count += 1
        return self._frames[self.scene][self._count % self.noise_frames]

    def _make_frames(self) -> dict[str, list[np.ndarray]]:
        rng = np.random.default_rng(1)
        images = [
            cv2.imread(str(EXAMPLE_DIR / name), cv2.IMREAD_GRAYSCALE)
            for name in ("ref.png", "lens.png")
        ]
        if any(image is None for image in images):
            images = _synthetic_speckle(rng)

        frames = {}
        for scene, image in zip(self.scenes, images):
            frames[scene] = [
                cv2.add(image, rng.normal(0, 2, image.shape), dtype=cv2.CV_8U)
                for _ in range(self.noise_frames)
            ]
        return frames


def _synthetic_speckle(rng: np.random.Generator) -> list[np.ndarray]:
    """A speckle pattern and the same pattern slightly magnified, as by a weak lens."""
    speckle = cv2.GaussianBlur(rng.random((1024, 1024)).astype(np.float32), (0, 0), 3)
    speckle = cv2.normalize(speckle, None, 0, 220, cv2.NORM_MINMAX, cv2.CV_8U)
    magnify = cv2.getRotationMatrix2D((511.5, 511.5), 0, 1.01)
    return [speckle, cv2.warpAffine(speckle, magnify, speckle.shape, borderMode=cv2.BORDER_REFLECT)]


class BaslerCamera(Camera):
    """A Basler camera, through ``pypylon``. Tested only with Basler's emulated camera.

    ``pypylon`` is imported only when needed, so it need not be installed.

    Parameters
    ----------
    serial_number : str
        Serial number of the camera to open.
    """

    def __init__(self, serial_number: str):
        from pypylon import genicam, pylon

        self._pylon, self._genicam = pylon, genicam
        self._grabbing = False
        self._failed_grabs = 0
        info = pylon.DeviceInfo()
        info.SetSerialNumber(serial_number)
        self._camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateDevice(info))
        self._camera.Open()
        self._camera.PixelFormat.SetValue("Mono8")
        self._run_freely()
        self.name = f"Basler {self._camera.GetDeviceInfo().GetModelName()} {serial_number}"

        # USB and GigE models name these settings differently
        self._exposure = self._node("ExposureTime", "ExposureTimeAbs")
        self._gain = self._node("Gain", "GainRaw")
        self.exposure_range_us = (self._exposure.GetMin(), self._exposure.GetMax())
        self.gain_range = (self._gain.GetMin(), self._gain.GetMax())

    def _run_freely(self) -> None:
        """Turn off triggers and automatic exposure, which the camera may have been left with."""
        selector, mode = self._camera.TriggerSelector, self._camera.TriggerMode
        if self._genicam.IsWritable(selector) and self._genicam.IsAvailable(mode):
            for trigger in selector.GetSymbolics():
                if selector.TrySetValue(trigger):
                    mode.TrySetValue("Off")
        elif self._genicam.IsWritable(mode):
            mode.SetValue("Off")

        for automatic in (self._camera.ExposureAuto, self._camera.GainAuto):
            if self._genicam.IsWritable(automatic):
                automatic.SetValue("Off")

    def _node(self, *names: str):
        for name in names:
            node = getattr(self._camera, name)
            if self._genicam.IsAvailable(node):
                return node
        raise RuntimeError(f"The camera has none of the settings {names}")

    @property
    def exposure_us(self) -> float:
        """Exposure time in microseconds."""
        return self._exposure.GetValue()

    @exposure_us.setter
    def exposure_us(self, value: float) -> None:
        low, high = self.exposure_range_us
        self._exposure.SetValue(min(max(value, low), high))

    @property
    def gain(self) -> float:
        """Gain, in the camera's units (dB on USB models)."""
        return self._gain.GetValue()

    @gain.setter
    def gain(self, value: float) -> None:
        low, high = self.gain_range
        value = min(max(value, low), high)
        self._gain.SetValue(type(self._gain.GetValue())(value))  # GainRaw takes integers

    def start(self) -> None:
        """Start acquiring, keeping only the latest image."""
        if not self._camera.IsGrabbing():
            self._camera.StartGrabbing(self._pylon.GrabStrategy_LatestImageOnly)
        self._grabbing = True
        self._failed_grabs = 0

    def stop(self) -> None:
        """Stop acquiring."""
        self._grabbing = False
        self._camera.StopGrabbing()

    def latest_frame(self) -> np.ndarray | None:
        """The newest frame, or None. Does not wait.

        Raises
        ------
        RuntimeError
            If the camera was disconnected or keeps failing.
        """
        if not self._grabbing:
            return None
        if self._camera.IsCameraDeviceRemoved() or not self._camera.IsGrabbing():
            raise RuntimeError("the camera stopped. Is it still connected?")
        result = self._camera.RetrieveResult(0, self._pylon.TimeoutHandling_Return)
        if not result.IsValid():
            return None
        try:
            if result.GrabSucceeded():
                self._failed_grabs = 0
                return result.Array.copy()
            self._failed_grabs += 1
            if self._failed_grabs >= MOST_FAILED_GRABS:
                raise RuntimeError(f"images are not arriving: {result.GetErrorDescription()}")
            return None
        finally:
            result.Release()

    def close(self) -> None:
        """Release the camera."""
        self.stop()
        self._camera.Close()


def list_cameras() -> dict[str, Callable[[], Camera]]:
    """Available cameras, by name, each with the function that opens it. Real ones are first."""
    from continuwave.core import raycrafter_link, simulated_cameras  # They build on this module

    cameras: dict[str, Callable[[], Camera]] = {}
    try:
        from pypylon import pylon

        for device in pylon.TlFactory.GetInstance().EnumerateDevices():
            serial = device.GetSerialNumber()
            name = f"Basler {device.GetModelName()} {serial}"
            cameras[name] = lambda serial=serial: BaslerCamera(serial)
    except Exception:  # pypylon is absent, or the Basler driver failed
        pass
    cameras[SimulatedCamera.name] = SimulatedCamera
    virtual = simulated_cameras.VirtualOpticsCamera
    cameras[virtual.name] = virtual
    if raycrafter_link.is_installed():
        cameras[simulated_cameras.RayCrafterCamera.name] = simulated_cameras.RayCrafterCamera
    return cameras
