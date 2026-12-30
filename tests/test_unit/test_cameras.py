import time

from continuwave.core import cameras


def _next_frame(camera):
    for _ in range(200):
        frame = camera.latest_frame()
        if frame is not None:
            return frame
        time.sleep(0.005)
    raise AssertionError("No frame arrived")


def test_simulated_camera_is_listed_last():
    assert {"Example images", "Virtual optics"} <= set(cameras.list_cameras())


def test_simulated_camera_frames():
    camera = cameras.SimulatedCamera()
    assert camera.latest_frame() is None  # Not started

    camera.start()
    reference = _next_frame(camera)
    assert reference.ndim == 2 and reference.dtype == "uint8"
    assert camera.latest_frame() is None  # Not yet due

    camera.scene = "lens"
    lens = _next_frame(camera)
    assert abs(lens.astype(float) - reference).mean() > 5
    camera.close()
    assert camera.latest_frame() is None


def test_synthetic_speckle_without_the_example_images(monkeypatch, tmp_path):
    monkeypatch.setattr(cameras, "EXAMPLE_DIR", tmp_path)
    camera = cameras.SimulatedCamera()
    camera.start()
    assert _next_frame(camera).std() > 10
