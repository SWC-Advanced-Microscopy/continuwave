"""Rays from the design that is open in RayCrafter (https://github.com/raycrafter-optical-design).

RayCrafter is an optional extra, so it is imported only inside the functions. They run in a
process of their own (``watch_window``), started by ``simulated_cameras.RayCrafterCamera``.
"""

import importlib.util
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from continuwave.core.diffuser import ArrivingRays

POLL_INTERVAL_S = 0.3  # How often the window is asked for its design
PUPIL_POINTS = 71  # Rays across the beam


@dataclass
class TracedDesign:
    """What the simulated sensor needs to know of a design."""

    rays: ArrivingRays
    width_mm: float  # Of the detector
    height_mm: float
    room_mm: float  # Free space in front of the detector, where the diffuser goes
    wavelength_nm: float


def is_installed() -> bool:
    """Whether RayCrafter can be used."""
    return importlib.util.find_spec("raycrafter") is not None


def trace_design(state) -> TracedDesign:
    """Trace the selected field of a RayCrafter ``OpticalState`` to its detector.

    Raises
    ------
    ValueError
        If the design has no rectangular detector.
    """
    from raycrafter.core.field_launch import transmitted
    from raycrafter.core.optic_builder import build_optic
    from raycrafter.core.ray_launch import launch_rays, trace_rays

    detector = state.detector
    if detector is None:
        raise ValueError("Put a detector in the RayCrafter design: it is the camera chip")
    if detector.shape.value != "rectangle":
        raise ValueError("Make the detector in RayCrafter a rectangle: it is the camera chip")

    field = state.fields[state.selected_field_index]
    axis = np.linspace(-1, 1, PUPIL_POINTS)
    pupil_x, pupil_y = (values.ravel() for values in np.meshgrid(axis, axis))
    inside = np.hypot(pupil_x, pupil_y) <= 1
    pupil_x, pupil_y = pupil_x[inside], pupil_y[inside]

    optic = build_optic(state)
    rays = trace_rays(optic, launch_rays(state, field, optic, pupil_x, pupil_y))
    arrived = transmitted(rays)
    x, y, cosine_x, cosine_y, cosine_z = (
        np.asarray(getattr(rays, name), dtype=float)[arrived] for name in "xyLMN"
    )
    return TracedDesign(
        ArrivingRays(
            pupil_x[arrived], pupil_y[arrived], x, y, cosine_x / cosine_z, cosine_y / cosine_z
        ),
        detector.width_mm,
        detector.height_mm,
        state.image_z - state.last_back_z() if state.elements else np.inf,
        field.wavelength_nm,
    )


def watch_window(connection: Connection, endpoint_path: str | None = None) -> None:
    """Send a ``TracedDesign`` whenever the design in the window changes, or a message (text).

    Runs until the other end of ``connection`` is closed.
    """
    try:
        from raycrafter.control.link import LinkClient, LinkUnavailable
        from raycrafter.core.state import state_from_dict
    except ImportError as error:
        connection.send(f"RayCrafter could not be loaded: {error}")
        return

    client = LinkClient(None if endpoint_path is None else Path(endpoint_path))
    last_design, last_sent = None, None
    try:
        while True:
            try:
                known_design, last_design = last_design, None  # Stays None if the call fails
                design = client.call("get_state", {})
                last_design = known_design
                if design != last_design:
                    last_design = design
                    last_sent = trace_design(state_from_dict(design))
                    connection.send(last_sent)
            except LinkUnavailable:
                message = "Open RayCrafter: no window is answering"
                if message != last_sent:
                    connection.send(message)
                last_sent = message
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as error:  # A design that cannot be traced must not end the link
                if str(error) != last_sent:
                    connection.send(str(error))
                last_sent = str(error)
            if connection.poll(POLL_INTERVAL_S):  # Nothing is ever sent here: it was closed
                return
    except (BrokenPipeError, ConnectionResetError, EOFError):
        return
