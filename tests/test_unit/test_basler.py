"""The Basler code, with the camera that Basler's driver emulates. Needs ``pypylon``."""

import os
import time

import pytest

os.environ["PYLON_CAMEMU"] = "1"  # One emulated camera
pytest.importorskip("pypylon")

from continuwave.core.cameras import BaslerCamera, list_cameras  # noqa: E402


@pytest.fixture
def camera():
    name = next(name for name in list_cameras() if "Emu" in name)
    camera = list_cameras()[name]()
    assert isinstance(camera, BaslerCamera) and camera.name == name
    yield camera
    camera.close()


def wait_for_frame(camera, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        frame = camera.latest_frame()
        if frame is not None:
            return frame
        time.sleep(0.005)
    raise AssertionError("No frame arrived")


def test_frames_exposure_and_gain(camera):
    assert camera.latest_frame() is None
    camera.start()
    frame = wait_for_frame(camera)
    assert frame.ndim == 2 and frame.dtype == "uint8"

    camera.exposure_us = 5000
    assert camera.exposure_us == pytest.approx(5000, rel=0.01)
    camera.exposure_us = 1e12  # Limited to what the camera can do
    assert camera.exposure_us <= camera.exposure_range_us[1]
    camera.gain = camera.gain_range[0]

    camera.stop()
    assert camera.latest_frame() is None


def test_older_setting_names(camera):
    """The first name that the camera has is used, and having none is an error."""
    assert camera._node("Missing", "ExposureTimeAbs").GetValue() > 0
    with pytest.raises(RuntimeError, match="none of"):
        camera._node("Missing", "AlsoMissing")


def test_trigger_left_on_by_another_program(camera):
    camera._camera.TriggerMode.SetValue("On")
    camera._run_freely()
    camera.start()
    wait_for_frame(camera)


def test_lost_camera_is_reported(camera):
    """Not mistaken for a camera that has no new frame."""
    camera.start()
    wait_for_frame(camera)
    camera._camera.StopGrabbing()
    with pytest.raises(RuntimeError, match="connected"):
        camera.latest_frame()


def test_failed_grabs_are_reported(camera):
    camera._camera.ForceFailedBuffer.Execute()
    camera._camera.ForceFailedBufferCount.SetValue(1000)
    camera._camera.ForceFailedBuffer.Execute()
    camera.start()
    with pytest.raises(RuntimeError, match="not arriving"):
        wait_for_frame(camera)
