"""The sensor at any place and angle behind the optics."""

from dataclasses import replace

import numpy as np
import pytest

from continuwave.core.diffuser import ArrivingRays, SimulatedDiffuser, collimated_rays
from continuwave.core.psf import strehl_ratio
from continuwave.core.sensor import SensorSettings, WavefrontSensor
from continuwave.core.sensor_placement import (
    CentralRay,
    SensorPlacement,
    facing,
    front_z_mm,
    rays_on_chip,
)
from continuwave.core.zernike import subtract_terms


def tilted_beam(slope_x, slope_y, x_mm=0.0, y_mm=0.0):
    axis = np.linspace(-5, 5, 41)
    x, y = (values.ravel() for values in np.meshgrid(axis, axis))
    return ArrivingRays(x, y, x + x_mm, y + y_mm, 0 * x + slope_x, 0 * y + slope_y)


def test_flat_centred_sensor_changes_nothing():
    rays = tilted_beam(0.1, -0.05, 1, 2)
    seen = rays_on_chip(rays, SensorPlacement())
    for name in ("x_mm", "y_mm", "slope_x", "slope_y"):
        np.testing.assert_allclose(getattr(seen, name), getattr(rays, name), atol=1e-12)


@pytest.mark.parametrize("offset_z_mm", [0, 25, -10])
def test_sensor_that_faces_a_beam_sees_it_straight(offset_z_mm):
    slope_x, slope_y = np.tan(np.radians([10, -7]))
    placement = facing(CentralRay(1.5, -2, slope_x, slope_y), offset_z_mm)
    seen = rays_on_chip(tilted_beam(slope_x, slope_y, 1.5, -2), placement)

    np.testing.assert_allclose([seen.slope_x, seen.slope_y], 0, atol=1e-12)
    middle = np.argmin(np.hypot(seen.pupil_x, seen.pupil_y))
    np.testing.assert_allclose([seen.x_mm[middle], seen.y_mm[middle]], 0, atol=1e-12)


def test_tilt_and_offsets_have_the_right_sign():
    straight = tilted_beam(0, 0)
    # By the right-hand rule: about x the chip then looks down, about y towards +x
    about_x = rays_on_chip(straight, SensorPlacement(tilt_x_deg=1))
    about_y = rays_on_chip(straight, SensorPlacement(tilt_y_deg=1))
    np.testing.assert_allclose(about_x.slope_y, np.tan(np.radians(1)), atol=1e-12)
    np.testing.assert_allclose(about_y.slope_x, -np.tan(np.radians(1)), atol=1e-12)
    np.testing.assert_allclose([about_x.slope_x, about_y.slope_y], 0, atol=1e-12)

    moved = rays_on_chip(tilted_beam(0.1, 0), SensorPlacement(1, 2, 10))
    np.testing.assert_allclose(moved.x_mm - straight.x_mm, 10 * 0.1 - 1, atol=1e-12)
    np.testing.assert_allclose(moved.y_mm - straight.y_mm, -2, atol=1e-12)


def test_light_from_behind_is_refused():
    with pytest.raises(ValueError, match="behind"):
        rays_on_chip(tilted_beam(np.tan(np.radians(30)), 0), SensorPlacement(tilt_y_deg=-70))


def test_front_of_a_tilted_diffuser():
    """One edge of a 6 x 4 mm diffuser, 10 mm in front of the chip."""
    assert front_z_mm(SensorPlacement(offset_z_mm=3), 6, 4, 10) == pytest.approx(3 - 10)
    sine, cosine = np.sin(np.radians(20)), np.cos(np.radians(20))
    about_x = front_z_mm(SensorPlacement(tilt_x_deg=20), 6, 4, 10)
    assert about_x == pytest.approx(-10 * cosine - 2 * sine)
    about_y = front_z_mm(SensorPlacement(tilt_y_deg=-20), 6, 4, 10)
    assert about_y == pytest.approx(-10 * cosine - 3 * sine)


# A relay of two parabolas, as between two scanning mirrors. The sensor stands where the second
# mirror would be, and faces the beam of the perfect design

SETTINGS = SensorSettings(pixel_size_um=3.45, wavelength_nm=790, diffuser_distance_mm=10)
CHIP_PX = 1450  # 5 mm: the beam is a little wider
CHIP_MM = CHIP_PX * SETTINGS.pixel_size_um / 1000


@pytest.fixture(scope="module")
def relay():
    pytest.importorskip("raycrafter")
    from raycrafter.core import parabolic_scan_engine, scanners
    from raycrafter.core.state import BeamField, OpticalState

    beam = BeamField(diameter_mm=5.4, wavelength_nm=SETTINGS.wavelength_nm)
    state = OpticalState(fields=[beam], source_z=60, source_gap_locked=False)
    state.elements = parabolic_scan_engine.make_mirrors(front_z=100)[:3]
    state.image_z = 100 + 4 * parabolic_scan_engine.parabola_focal_length_mm()
    scanners.change_scan(state, 0, True, {"max_angle_deg": 10, "angle_count": 3})
    return state


@pytest.fixture(scope="module")
def relay_diffuser():
    return SimulatedDiffuser((CHIP_PX, CHIP_PX), SETTINGS.pixel_size_um, 10)


def strehl_from_optical_paths(state, placement):
    """From the lengths of the rays' paths to the chip, which the sensor knows nothing of."""
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import launch_rays, trace_rays

    axis = np.linspace(-1, 1, 71)
    pupil_x, pupil_y = (values.ravel() for values in np.meshgrid(axis, axis))
    optic = build_optic(state)
    field = state.fields[state.selected_field_index]
    rays = trace_rays(optic, launch_rays(state, field, optic, pupil_x, pupil_y))
    x, y, *cosines, path_mm = (np.asarray(getattr(rays, n), float) for n in "x y L M N opd".split())
    directions = np.stack(cosines, axis=1)

    along_rows, along_columns, normal = placement.axes()
    from_centre = np.stack([x, y, 0 * x], axis=1) - placement.centre_mm()
    distance = -(from_centre @ normal) / (directions @ normal)
    on_chip = from_centre + distance[:, None] * directions
    across, down = on_chip @ along_rows, on_chip @ along_columns
    opd_waves = (path_mm + distance) / (SETTINGS.wavelength_nm * 1e-6)

    inside = np.hypot(pupil_x, pupil_y) <= 1
    inside &= np.hypot(across, down) <= CHIP_MM / 2
    opd_waves, across, down = opd_waves[inside], across[inside], down[inside]
    plane = np.stack([np.ones_like(across), across, down], axis=1)
    opd_waves = opd_waves - plane @ np.linalg.lstsq(plane, opd_waves)[0]
    return abs(np.exp(2j * np.pi * opd_waves).mean()) ** 2


@pytest.mark.parametrize("field_index", [0, 1, 2])  # 10, 0 and -10 degrees
def test_strehl_ratio_behind_misaligned_parabolas(relay, relay_diffuser, field_index):
    from raycrafter.core.perturbation import errors_from_plain, perturbed

    from continuwave.core.raycrafter_link import trace_design

    noise = np.random.default_rng(4)

    def image(rays):
        light = relay_diffuser.image(rays) * 60
        return np.clip(np.round(light + noise.normal(0, 2, light.shape)), 0, 255).astype(np.uint8)

    sensor = WavefrontSensor(SETTINGS)
    sensor.set_reference(image(collimated_rays(CHIP_MM, CHIP_MM)))
    design = replace(relay, selected_field_index=field_index)
    placement = facing(trace_design(design).central_ray)
    assert placement.tilt_y_deg == pytest.approx([10, 0, -10][field_index], abs=0.01)

    seen = []
    for errors in (
        {},
        {1: {"gap_mm": 0.4}},
        {2: {"tilt_x_deg": 0.3}},
        {2: {"tilt_y_deg": 0.3}},
    ):
        build = perturbed(design, errors_from_plain(errors))
        traced = trace_design(build)
        centred = replace(  # Moved with the beam, but not turned
            placement, offset_x_mm=traced.central_ray.x_mm, offset_y_mm=traced.central_ray.y_mm
        )
        wavefront = sensor.measure(image(rays_on_chip(traced.rays, centred)))
        strehl = strehl_ratio(subtract_terms(wavefront.opd_waves, [1, 2]))
        assert strehl == pytest.approx(strehl_from_optical_paths(build, centred), abs=0.03)
        seen.append(strehl)
    assert seen[0] > 0.98 and max(seen[2:]) < 0.85

    # Left where it was, the sensor says that the beam has gone, not that it is bad
    beam = perturbed(design, errors_from_plain({2: {"tilt_x_deg": 0.3}}))
    with pytest.raises(ValueError, match="Light fills only"):
        sensor.measure(image(rays_on_chip(trace_design(beam).rays, placement)))
