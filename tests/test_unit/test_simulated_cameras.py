"""The simulated diffuser, behind virtual optics and behind a real RayCrafter design."""

import time

import numpy as np
import pytest

from continuwave.core.diffuser import ArrivingRays, SimulatedDiffuser
from continuwave.core.focal_length import focal_length_m
from continuwave.core.sensor import SensorSettings, WavefrontSensor
from continuwave.core.sensor_placement import SensorPlacement
from continuwave.core.simulated_cameras import (
    COLLIMATED,
    RayCrafterCamera,
    VirtualOptics,
    VirtualOpticsCamera,
)

SETTINGS = SensorSettings(diffuser_distance_mm=16, zernike_count=15)


def wait_for_frame(camera, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        frame = camera.latest_frame()
        if frame is not None:
            return frame
        time.sleep(0.01)
    raise AssertionError(f"No frame arrived: {camera.message}")


def wait_for_message(camera, text, seconds=20):
    end = time.monotonic() + seconds
    while text not in camera.message:
        assert time.monotonic() < end, f"The message is {camera.message!r}"
        camera.latest_frame()
        time.sleep(0.01)


def sensor_with_reference(camera, scene):
    """A sensor whose reference was taken with collimated light; the camera then sees ``scene``."""
    camera.set_geometry(SETTINGS)
    camera.scene = COLLIMATED
    camera.start()
    sensor = WavefrontSensor(SETTINGS)
    sensor.set_reference(wait_for_frame(camera))
    camera.scene = scene
    return sensor


@pytest.fixture
def virtual():
    camera = VirtualOpticsCamera()
    yield camera
    camera.close()


def test_virtual_lenses_and_aberrations(virtual):
    """What was put in is measured."""
    sensor = sensor_with_reference(virtual, "Optics")
    for focal_length_mm, gap_mm in ((150, 20), (1000, 0), (-300, 0)):
        virtual.optics = VirtualOptics(focal_length_mm, gap_mm)
        measured_m = focal_length_m(sensor.measure(wait_for_frame(virtual)), SETTINGS, gap_mm)
        assert measured_m * 1000 == pytest.approx(focal_length_mm, rel=0.005)

    for index in (1, 4, 7, 10):
        virtual.optics = VirtualOptics(aberration_index=index, aberration_waves=0.6)
        expected = np.zeros(15)
        expected[index] = 0.6
        measured = sensor.measure(wait_for_frame(virtual)).zernike_waves
        np.testing.assert_allclose(measured, expected, atol=0.02)


def test_exposure_brightens_the_image(virtual):
    virtual.start()
    normal = wait_for_frame(virtual).mean()
    virtual.exposure_us /= 2
    assert wait_for_frame(virtual).mean() == pytest.approx(normal / 2, rel=0.1)


def test_light_that_cannot_be_simulated():
    """Crossing rays and a beam that misses the chip are reported."""
    axis = np.linspace(-1, 1, 41)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    diffuser = SimulatedDiffuser((256, 256), 5, 10)
    with pytest.raises(ValueError, match="cross"):
        diffuser.image(ArrivingRays(x, y, x**3 - 0.3 * x, y, x * 0, y * 0))
    with pytest.raises(ValueError, match="Hardly any light"):
        diffuser.image(ArrivingRays(x, y, x + 50, y, x * 0, y * 0))


def test_narrow_beam_leaves_the_rest_dark():
    axis = np.linspace(-1, 1, 41)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    inside = np.hypot(x, y) <= 1
    x, y = x[inside], y[inside]
    image = SimulatedDiffuser((400, 400), 5, 10).image(
        ArrivingRays(x, y, x / 2, y / 2, 0 * x, 0 * y)
    )
    assert image[:20, :20].max() == 0
    assert image[150:250, 150:250].mean() == pytest.approx(1, abs=0.2)


def test_shadow_inside_the_beam_is_dark():
    """Blocked rays, as behind an obstruction, leave no light where they would have arrived."""
    axis = np.linspace(-1.5, 1.5, 61)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    passed = np.hypot(x, y) > 0.4
    x, y = x[passed], y[passed]
    image = SimulatedDiffuser((400, 400), 5, 10).image(ArrivingRays(x, y, x, y, 0 * x, 0 * y))
    assert image[150:250, 150:250].max() == 0
    assert image[:60].mean() == pytest.approx(1, abs=0.2)


def test_rays_that_cross_beside_the_chip_do_not_matter(virtual):
    virtual.set_geometry(SensorSettings(diffuser_distance_mm=10))
    virtual.optics = VirtualOptics(aberration_index=12, aberration_waves=2.5)
    virtual.start()
    assert wait_for_frame(virtual).mean() > 20


def test_closing_does_not_wait_for_a_drawing(virtual, monkeypatch):
    monkeypatch.setattr(virtual, "_draw", lambda *args: time.sleep(1))
    virtual.start()
    virtual.latest_frame()
    start = time.monotonic()
    virtual.close()
    assert time.monotonic() - start < 0.5


@pytest.mark.parametrize("focal_length_mm", [0, 500, -500])
def test_strong_tilt_is_followed(focal_length_mm):
    """A tilt that moves the pattern by hundreds of pixels is measured, also behind a lens."""
    side_px, distance_mm = 1024, 10
    diffuser = SimulatedDiffuser((side_px, side_px), 5, distance_mm)
    axis = np.linspace(-5, 5, 81)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    settings = SensorSettings(diffuser_distance_mm=distance_mm)
    sensor = WavefrontSensor(settings)

    def image(slope_x, slope_y):
        at_chip = x + distance_mm * slope_x, y + distance_mm * slope_y
        light = diffuser.image(ArrivingRays(x, y, *at_chip, slope_x, slope_y))
        return np.clip(light * 60, 0, 255).astype(np.uint8)

    sensor.set_reference(image(0 * x, 0 * y))
    power = 1 / focal_length_mm if focal_length_mm else 0
    for tilt in (0.04, 0.1):
        wavefront = sensor.measure(image(tilt - x * power, -y * power))
        assert np.median(wavefront.displacement.x_px) == pytest.approx(tilt * 2000, abs=1)
        assert np.median(wavefront.displacement.y_px) == pytest.approx(0, abs=1)
        assert wavefront.displacement.valid_fraction > 0.95


def test_raycrafter_design(raycrafter_window):
    """The focal length of a RayCrafter lens is measured, and follows changes to the design."""
    tools, endpoint = raycrafter_window
    camera = RayCrafterCamera(str(endpoint))
    try:
        camera.set_geometry(SETTINGS)
        camera.start()
        tools.set_field(0, diameter_mm=20, wavelength_nm=635)
        tools.add_paraxial_lens(focal_length_mm=300, front_z_mm=50)
        tools.set_image_z(50 + 60)
        sensor = sensor_with_reference(camera, "RayCrafter design")
        # The diffuser is 16 mm in front of the chip, which is 60 mm behind the lens
        measured_m = focal_length_m(sensor.measure(wait_for_frame(camera)), SETTINGS, 60 - 16)
        assert measured_m == pytest.approx(0.3, rel=0.005)

        camera.scene = COLLIMATED
        camera.chip_px = (800, 600)
        assert wait_for_frame(camera).shape == (600, 800)
        assert "reference only" in camera.message
        camera.chip_px = (4000, 4000)  # 20 mm, wider than the beam is by then
        camera.scene = "RayCrafter design"
        wait_for_message(camera, "of the chip")
        camera.set_geometry(SensorSettings(diffuser_distance_mm=16, wavelength_nm=920))
        wait_for_message(camera, "set that here too. Light fills")
        camera.set_geometry(SETTINGS)
        assert not camera.has_no_image

        tools.set_image_z(50 + 10)
        wait_for_message(camera, "No room for the diffuser")
        tools.set_image_z(50 + 300)
        wait_for_message(camera, "focus is too close")
    finally:
        camera.close()


def test_each_field_keeps_its_placement(raycrafter_window):
    """The sensor faces the beam it was put in, and stays there when the design changes."""
    tools, endpoint = raycrafter_window
    camera = RayCrafterCamera(str(endpoint))
    try:
        camera.set_geometry(SETTINGS)
        camera.start()
        tools.set_field(0, diameter_mm=20, wavelength_nm=635)
        tools.add_field()
        tools.set_field(1, angle_deg=10, diameter_mm=20, wavelength_nm=635)
        tools.set_image_z(60)

        def select(index):
            tools.select_field(index)
            end = time.monotonic() + 20
            while camera.field_index != index:
                assert time.monotonic() < end
                camera.latest_frame()
                time.sleep(0.01)

        select(1)
        camera.face_beam()
        placed = camera.placement
        assert placed.tilt_x_deg == pytest.approx(-10) and placed.offset_y_mm > 1
        sensor = sensor_with_reference(camera, "RayCrafter design")
        zernikes = sensor.measure(wait_for_frame(camera)).zernike_waves
        np.testing.assert_allclose(zernikes, 0, atol=0.01)

        select(0)
        assert camera.placement == SensorPlacement()
        select(1)
        tools.set_field(1, angle_deg=9.9)
        time.sleep(1)
        zernikes = sensor.measure(wait_for_frame(camera)).zernike_waves
        assert camera.placement == placed
        # A tilt a has a / 2 x the radius of the circle in waves RMS
        tilt_waves = np.radians(0.1) * 1024 * 5e-3 / 4 / 635e-6
        assert np.hypot(*zernikes[1:3]) == pytest.approx(tilt_waves, rel=0.02)
    finally:
        camera.close()


def test_no_raycrafter_window(tmp_path):
    pytest.importorskip("raycrafter")
    camera = RayCrafterCamera(str(tmp_path / "missing.json"))
    camera.start()
    try:
        wait_for_message(camera, "Open RayCrafter")
    finally:
        camera.close()


def test_raycrafter_design_returns_after_a_failed_call(monkeypatch):
    """A window that was busy for a moment sends its design again, although it is unchanged."""
    pytest.importorskip("raycrafter")
    from raycrafter.control import link
    from raycrafter.core import state

    from continuwave.core import raycrafter_link

    replies = iter([{"design": 1}, ValueError("busy"), {"design": 1}, {"design": 1}])

    def call(self, name, arguments):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    class Connection:
        sent = []

        def send(self, item):
            self.sent.append(item)

        def poll(self, seconds):
            return replies.__length_hint__() == 0

    monkeypatch.setattr(link.LinkClient, "call", call)
    monkeypatch.setattr(state, "state_from_dict", lambda design: design)
    monkeypatch.setattr(raycrafter_link, "trace_design", lambda design: "traced")
    raycrafter_link.watch_window(Connection())
    assert Connection.sent == ["traced", "busy", "traced"]
