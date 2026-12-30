"""Cameras that do not exist: a diffuser simulated behind optics whose effect is known."""

import multiprocessing
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from continuwave.core.cameras import Camera
from continuwave.core.diffuser import (
    MEAN_LEVEL,
    ArrivingRays,
    SimulatedDiffuser,
    collimated_rays,
    virtual_optics_rays,
)
from continuwave.core.raycrafter_link import TracedDesign, watch_window
from continuwave.core.sensor import SensorSettings
from continuwave.core.sensor_placement import (
    SensorPlacement,
    facing,
    front_z_mm,
    rays_on_chip,
)

NOISE_FRAMES = 4  # Precomputed, so that playing them costs little
FRAME_RATE_HZ = 30.0
SMALLEST_SIDE_PX, LARGEST_SIDE_PX = 64, 6000
LIT_WARNING_FRACTION = 0.9  # Warn if less of the chip has light on it
VIRTUAL_SIDE_PX = 1024
COLLIMATED = "Collimated light"


class SimulatedDiffuserCamera(Camera):
    """Base class. A subclass says which rays arrive, by overriding ``_arriving_rays``.

    The pixel size and the distance to the diffuser are those of the settings.
    """

    def __init__(self):
        self.message = ""  # Why there is no image, or a warning
        self.scene = self.scenes[0]
        self._settings = SensorSettings()
        self._running = False
        self._next_time = 0.0
        self._count = 0
        self._diffuser: tuple[object, SimulatedDiffuser] | None = None  # With its geometry
        self._frames: list[np.ndarray] = []
        self._drawn_for: object = None  # What the frames were, or are being, drawn from
        # Large images take a while to draw, so that is done away from the caller's thread
        self._pool = ThreadPoolExecutor(1)
        self._drawing: Future | None = None

    def set_geometry(self, settings: SensorSettings) -> bool:
        """Take the geometry from the settings. True if the images change because of it."""
        old, self._settings = self._settings, settings
        return (old.pixel_size_um, old.diffuser_distance_mm) != (
            settings.pixel_size_um,
            settings.diffuser_distance_mm,
        )

    def start(self) -> None:
        """Start acquiring."""
        self._running = True

    def stop(self) -> None:
        """Stop acquiring."""
        self._running = False

    def latest_frame(self) -> np.ndarray | None:
        """A new frame, at about ``FRAME_RATE_HZ``, or None (``message`` may say why)."""
        now = time.monotonic()
        if not self._running or now < self._next_time:
            return None
        self._next_time = now + 1 / FRAME_RATE_HZ

        light = self._light_key()
        if light is None:
            self._frames, self._drawn_for = [], None
            self.has_no_image = True
            return None
        wanted = (light, self._settings, self.exposure_us, self.gain)
        if self._drawing is None and wanted != self._drawn_for:
            self._frames, self._drawn_for = [], wanted
            try:
                shape, (rays, self.message) = self._chip_shape(), self._arriving_rays()
            except ValueError as error:
                self.message, self.has_no_image = str(error), True
                return None
            level = MEAN_LEVEL * self.exposure_us / Camera.exposure_us * 10 ** (self.gain / 20)
            self._drawing = self._pool.submit(self._draw, shape, self._settings, rays, level)
        if self._drawing is not None and self._drawing.done():
            finished, self._drawing = self._drawing, None
            if wanted == self._drawn_for:
                try:
                    self._frames, lit = finished.result()
                    self.has_no_image = False
                    if lit < LIT_WARNING_FRACTION:
                        self.message = (f"{self.message}. " if self.message else "") + (
                            f"Light fills only {lit:.0%} of the chip. Use fewer pixels, "
                            "or put a region of interest inside the light"
                        )
                except ValueError as error:
                    self.message, self.has_no_image = str(error), True
        if not self._frames or wanted != self._drawn_for:
            return None  # Never an image of how things were before
        self._count += 1
        return self._frames[self._count % NOISE_FRAMES]

    def close(self) -> None:
        """Stop, without waiting for a drawing under way."""
        super().close()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _collimated(self) -> ArrivingRays:
        height_px, width_px = self._chip_shape()
        pixel_size_mm = self._settings.pixel_size_um / 1000
        return collimated_rays(width_px * pixel_size_mm, height_px * pixel_size_mm)

    def _chip_shape(self) -> tuple[int, int]:
        """Rows and columns."""
        raise NotImplementedError

    def _light_key(self) -> object:
        """Something that is different whenever the light is. None if there is no light yet."""
        raise NotImplementedError

    def _arriving_rays(self) -> tuple[ArrivingRays, str]:
        """The rays, and a message for the user (or an empty one)."""
        raise NotImplementedError

    def _draw(
        self, shape: tuple[int, int], settings: SensorSettings, rays: ArrivingRays, level: float
    ) -> tuple[list[np.ndarray], float]:
        """Frames with different noise, and how much of the chip has light on it.

        Runs in the drawing thread."""
        geometry = (shape, settings.pixel_size_um, settings.diffuser_distance_mm)
        if self._diffuser is None or self._diffuser[0] != geometry:
            self._diffuser = (geometry, SimulatedDiffuser(*geometry))
        clean = self._diffuser[1].image(rays) * level
        noise = np.random.default_rng(2).normal(0, 2, shape).astype(np.float32)
        frames = [
            # Shifted copies of the same noise are different enough, and much quicker
            np.clip(np.round(clean + np.roll(noise, 97 * n, axis=(0, 1))), 0, 255).astype(np.uint8)
            for n in range(NOISE_FRAMES)
        ]
        return frames, np.count_nonzero(clean) / clean.size


@dataclass(frozen=True)
class VirtualOptics:
    """What is in front of the sensor. The defaults are nothing at all."""

    focal_length_mm: float = 0.0  # 0 for no lens
    lens_gap_mm: float = 0.0  # From the lens to the diffuser
    aberration_index: int = 3  # In ZERNIKE_TERMS
    aberration_waves: float = 0.0  # RMS, with Zemax's sign


class VirtualOpticsCamera(SimulatedDiffuserCamera):
    """Collimated light through a lens and an aberration that the user chooses."""

    name = "Virtual optics"
    scenes = ("Optics", COLLIMATED)

    def __init__(self):
        super().__init__()
        self.optics = VirtualOptics(focal_length_mm=1000)

    def _chip_shape(self) -> tuple[int, int]:
        return VIRTUAL_SIDE_PX, VIRTUAL_SIDE_PX

    def _light_key(self) -> object:
        return (self.scene, self.optics)

    def _arriving_rays(self) -> tuple[ArrivingRays, str]:
        if self.scene == COLLIMATED:
            return self._collimated(), ""
        side_mm = VIRTUAL_SIDE_PX * self._settings.pixel_size_um / 1000
        rays = virtual_optics_rays(
            side_mm,
            side_mm,
            self._settings.diffuser_distance_mm,
            self.optics.focal_length_mm,
            self.optics.lens_gap_mm,
            self.optics.aberration_waves,
            self._settings.wavelength_nm,
            self.optics.aberration_index,
        )
        return rays, ""


class RayCrafterCamera(SimulatedDiffuserCamera):
    """A simulated sensor in the light of the design in the open RayCrafter window.

    The design is only read, never changed. RayCrafter runs in a process of its own, because it
    takes long to load and would hold up the window.

    Attributes
    ----------
    chip_px : tuple of int
        Width and height of the chip.
    """

    name = "RayCrafter"
    scenes = ("RayCrafter design", COLLIMATED)

    def __init__(self, endpoint_path: str | None = None):
        super().__init__()
        self.message = "Loading RayCrafter (slow the first time)"
        self._design: TracedDesign | None = None
        self._design_number = 0
        self.chip_px = (1024, 1024)
        self._placements: dict[int, SensorPlacement] = {}  # By field, so that each keeps its own
        context = multiprocessing.get_context("spawn")
        self._connection, far_end = context.Pipe()
        self._process = context.Process(
            target=watch_window, args=(far_end, endpoint_path), daemon=True
        )
        self._process.start()
        far_end.close()

    @property
    def field_index(self) -> int | None:
        """The field that is selected in RayCrafter, or None if there is no design."""
        return None if self._design is None else self._design.field_index

    @property
    def placement(self) -> SensorPlacement:
        """Where the sensor stands for the selected field."""
        return self._placements.get(self.field_index, SensorPlacement())

    @placement.setter
    def placement(self, placement: SensorPlacement) -> None:
        if self.field_index is not None:
            self._placements[self.field_index] = placement

    def face_beam(self) -> None:
        """Centre the sensor on the beam as it is now, and square to it. It then stays there."""
        if self._design is not None:
            self.placement = facing(self._design.central_ray, self.placement.offset_z_mm)

    def latest_frame(self) -> np.ndarray | None:
        """A new frame of the design as it is now."""
        try:
            while self._connection.poll():
                received = self._connection.recv()
                self._design = received if isinstance(received, TracedDesign) else None
                if isinstance(received, str):
                    self.message = received
                self._design_number += 1
        except (EOFError, OSError):
            raise RuntimeError("RayCrafter stopped unexpectedly") from None
        return super().latest_frame()

    def close(self) -> None:
        """Stop the process."""
        super().close()
        self._connection.close()
        self._process.terminate()  # Not waited for: that could hold up the window

    def _chip_shape(self) -> tuple[int, int]:
        width_px, height_px = self.chip_px
        return height_px, width_px

    def _light_key(self) -> object:
        if self._design is None:
            return None
        if self.scene == COLLIMATED:
            return self.scene, self.chip_px
        return self._design_number, self.chip_px, self.placement

    def _arriving_rays(self) -> tuple[ArrivingRays, str]:
        if self.scene == COLLIMATED:
            return self._collimated(), (
                "For the reference only: this light has not passed the lenses. "
                f'Then change the scene to "{self.scenes[0]}"'
            )
        design, settings = self._design, self._settings
        width_mm, height_mm = (side * settings.pixel_size_um / 1000 for side in self.chip_px)
        room_mm = design.room_mm + front_z_mm(
            self.placement, width_mm, height_mm, settings.diffuser_distance_mm
        )
        if room_mm < 0:
            raise ValueError(
                f"No room for the diffuser: it would reach {-room_mm:.1f} mm into the last element"
            )
        message = ""
        if abs(design.wavelength_nm - settings.wavelength_nm) > 0.5:
            message = f"RayCrafter's light is {design.wavelength_nm:.0f} nm: set that here too"
        return rays_on_chip(design.rays, self.placement), message
