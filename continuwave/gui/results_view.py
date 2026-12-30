"""Phase map, displacement maps, Zernike coefficients and summary numbers."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from continuwave.core.sensor import Wavefront
from continuwave.core.zernike import subtract_tilt

VALID_WARNING_FRACTION = 0.9
UNITS = {"radians": ("rad", 1.0), "waves": ("waves", 1 / (2 * np.pi))}


class MapPlot(pg.GraphicsLayoutWidget):
    """An image with a diverging colour scale centred on zero."""

    def __init__(self, title: str):
        super().__init__()
        self._title = title
        self.plot = self.addPlot(title=title)
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")

        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        self.bar = pg.ColorBarItem(colorMap=pg.colormap.get("CET-D1"), interactive=False, width=14)
        self.bar.setImageItem(self.image_item)
        self.addItem(self.bar)

    def set_map(self, values: np.ndarray, unit: str) -> None:
        """Show ``values``, labelled with ``unit``."""
        limit = max(float(np.abs(values).max()), 1e-3)
        self.image_item.setImage(values, autoLevels=False)
        self.image_item.setRect(QRectF(0, 0, values.shape[1], values.shape[0]))
        self.bar.setLevels((-limit, limit))
        self.plot.setTitle(f"{self._title} ({unit})")


class ResultsView(QWidget):
    """Everything calculated by a measurement."""

    def __init__(self):
        super().__init__()
        self.phase_map = MapPlot("Phase")
        self.x_map = MapPlot("x displacement")
        self.y_map = MapPlot("y displacement")

        self.zernike_plot = pg.PlotWidget(title="Zernike coefficients")
        self.zernike_plot.setMouseEnabled(False, False)
        self.zernike_plot.hideButtons()
        self.zernike_plot.invertY(True)
        self.zernike_plot.showGrid(x=True, alpha=0.3)
        self.zernike_bars = pg.BarGraphItem(x0=0, y=[], height=0.7, width=[], brush="#5b9bd5")
        self.zernike_plot.addItem(self.zernike_bars)

        self.units_box = QComboBox()
        self.units_box.addItems(list(UNITS))
        self.units_box.currentTextChanged.connect(self._redraw)
        self.subtract_tilt_box = QCheckBox("Subtract tilt")
        self.subtract_tilt_box.setToolTip("Show the wavefront without tilt")
        self.subtract_tilt_box.toggled.connect(self._redraw)

        self.stats_label = QLabel("No measurement yet")
        self.timing_label = QLabel()
        self.warning_label = QLabel()
        self.warning_label.setStyleSheet("color: #ff9f43; font-weight: bold")

        controls = QHBoxLayout()
        controls.addWidget(self.units_box)
        controls.addWidget(self.subtract_tilt_box)
        controls.addStretch()
        controls.addWidget(self.timing_label, alignment=Qt.AlignmentFlag.AlignRight)

        plots = QGridLayout()
        plots.addWidget(self.phase_map, 0, 0, 1, 2)
        plots.addWidget(self.zernike_plot, 0, 2, 1, 2)
        plots.addWidget(self.x_map, 1, 0, 1, 2)
        plots.addWidget(self.y_map, 1, 2, 1, 2)
        for column in range(4):
            plots.setColumnStretch(column, 1)
        plots.setRowStretch(0, 3)
        plots.setRowStretch(1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.stats_label)
        layout.addWidget(self.warning_label)
        layout.addLayout(plots, stretch=1)

        self._wavefront: Wavefront | None = None

    def show_wavefront(self, wavefront: Wavefront) -> None:
        """Display a new result."""
        self._wavefront = wavefront
        self._redraw()

    def show_timing(self, duration_s: float, rate_hz: float | None) -> None:
        """Display the calculation time and, in live mode, the measurement rate."""
        rate = "" if rate_hz is None else f",  {rate_hz:.1f} measurements/s"
        self.timing_label.setText(f"{duration_s * 1000:.0f} ms{rate}")

    def _redraw(self) -> None:
        wavefront = self._wavefront
        if wavefront is None:
            return
        unit, scale = UNITS[self.units_box.currentText()]
        without_tilt = self.subtract_tilt_box.isChecked()
        phase = wavefront.phase_rad
        if without_tilt:
            phase = subtract_tilt(phase)
        phase = phase * scale
        self.phase_map.set_map(phase, unit)
        self.x_map.set_map(wavefront.displacement.x_px, "px")
        self.y_map.set_map(wavefront.displacement.y_px, "px")

        inside = _inside_circle(phase.shape[0])
        values = phase[inside]
        self.stats_label.setText(
            f"Peak to valley {np.ptp(values):.3f} {unit}     RMS {values.std():.3f} {unit}"
        )

        hidden = {"piston"}
        if without_tilt:
            hidden |= {"vertical tilt", "horizontal tilt"}
        terms = [
            (name, value * scale)
            for name, value in zip(wavefront.zernike_names, wavefront.zernike_rad)
            if name not in hidden
        ]
        positions = np.arange(len(terms))
        self.zernike_bars.setOpts(y=positions, width=[value for _, value in terms])
        self.zernike_plot.getAxis("left").setTicks(
            [[(position, _short_name(name)) for position, (name, _) in zip(positions, terms)]]
        )
        limit = 1.1 * max([abs(value) for _, value in terms] + [1e-3])
        self.zernike_plot.setXRange(-limit, limit, padding=0)
        self.zernike_plot.setYRange(-0.5, max(len(terms), 1) - 0.5, padding=0)
        self.zernike_plot.setLabel("bottom", unit)

        valid = wavefront.displacement.valid_fraction
        self.warning_label.setText(
            f"Warning: only {valid:.0%} of the pattern was tracked"
            if valid < VALID_WARNING_FRACTION
            else ""
        )


def _short_name(name: str) -> str:
    """Abbreviate the longest Zernike names, so that the chart fits a small window."""
    return name.replace("secondary", "2nd").replace("astigmatism", "astig.")


def _inside_circle(side: int) -> np.ndarray:
    """Pixels of the inscribed circle, the area that the Zernike fit uses."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1
    return np.hypot(*np.meshgrid(axis, axis)) <= 1
